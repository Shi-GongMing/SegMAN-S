
import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from datasets.seg_dataset import CustomSegDataset
from models.segman_s import build_segman_s
from utils.logger import AverageMeter, CSVLogger, save_json
from utils.losses import build_loss
from utils.metrics import SegmentationMetrics, batch_metrics_from_logits
from utils.visualize import save_visual_triplet


def parse_args():
    parser = argparse.ArgumentParser(description="Train segmentation model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True


def _dataset_kwargs(cfg: Dict, training: bool) -> Dict:
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    common = dict(
        img_suffix=data_cfg.get("img_suffix", ".jpg"),
        mask_suffix=data_cfg.get("mask_suffix", ".png"),
        ignore_index=cfg.get("ignore_index", 255),
        label_map=data_cfg.get("label_map", {}),
        mean=data_cfg.get("mean"),
        std=data_cfg.get("std"),
    )
    if training:
        common.update(
            dict(
                crop_size=train_cfg.get("crop_size"),
                scale_range=tuple(train_cfg.get("scale_range", [0.5, 2.0])),
                hflip_prob=train_cfg.get("hflip_prob", 0.5),
                color_jitter_prob=train_cfg.get("color_jitter_prob", 0.2),
                training=True,
            )
        )
    else:
        common.update(
            dict(
                crop_size=None,
                val_size=data_cfg.get("val_size", train_cfg.get("crop_size")),
                training=False,
            )
        )
    return common


def build_dataloaders(cfg: Dict) -> Tuple[DataLoader, DataLoader]:
    train_dataset = CustomSegDataset(
        image_dir=cfg["data"]["train_image_dir"],
        mask_dir=cfg["data"]["train_mask_dir"],
        **_dataset_kwargs(cfg, training=True),
    )
    val_dataset = CustomSegDataset(
        image_dir=cfg["data"]["val_image_dir"],
        mask_dir=cfg["data"]["val_mask_dir"],
        **_dataset_kwargs(cfg, training=False),
    )
    pin_memory = bool(cfg.get("device", "cuda") == "cuda")
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["train"].get("batch_size", 4),
        shuffle=True,
        num_workers=cfg["train"].get("num_workers", 4),
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["train"].get("val_batch_size", 1),
        shuffle=False,
        num_workers=cfg["train"].get("num_workers", 4),
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


def build_model(cfg: Dict) -> torch.nn.Module:
    model_cfg = dict(cfg.get("model", {}))
    return build_segman_s(
        num_classes=cfg["num_classes"],
        pretrained=None,
        style=model_cfg.get("style", "pytorch"),
        in_channels=model_cfg.get("in_channels", [64, 144, 288, 512]),
        in_index=model_cfg.get("in_index", [0, 1, 2, 3]),
        decoder_channels=model_cfg.get("decoder_channels", 144),
        feat_proj_dim=model_cfg.get("feat_proj_dim", 288),
        decoder_dropout=model_cfg.get("decoder_dropout", 0.1),
        align_corners=model_cfg.get("align_corners", False),
        test_mode=model_cfg.get("test_mode", "whole"),
    )

def build_optimizer(model: torch.nn.Module, cfg: Dict):
    return AdamW(
        model.parameters(),
        lr=cfg["train"].get("base_lr", 6e-5),
        betas=(0.9, 0.999),
        weight_decay=cfg["train"].get("weight_decay", 1e-2),
    )


def build_scheduler(optimizer, total_steps: int, cfg: Dict):
    total_steps = max(1, int(total_steps))
    return CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=cfg["train"].get("min_lr", 1e-6),
    )


def save_checkpoint(state: Dict, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(save_path))


class NullScaler:
    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        return None

    def unscale_(self, optimizer):
        return None

    def state_dict(self):
        return None

    def load_state_dict(self, state_dict):
        return None


def load_checkpoint(model, optimizer, scheduler, scaler, resume_path: str, device: torch.device):
    ckpt = torch.load(resume_path, map_location=device)

    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)

    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    start_epoch = ckpt.get("epoch", 0) + 1
    best_miou = ckpt.get("best_miou", 0.0)
    return start_epoch, best_miou


def load_model_only(model, ckpt_path: str, device: torch.device, strict: bool = True):
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    incompatible = model.load_state_dict(state_dict, strict=strict)
    return incompatible


def _autocast_context(device: torch.device, enabled: bool):
    amp_enabled = bool(enabled) and device.type == "cuda"
    return torch.cuda.amp.autocast(enabled=amp_enabled)


def _extract_logits(outputs) -> torch.Tensor:
    if isinstance(outputs, dict):
        return outputs["logits"]
    return outputs


def _model_forward(model, images, masks=None):
    if getattr(model, 'accepts_masks', False):
        return model(images, masks=masks)
    try:
        return model(images, masks=masks)
    except TypeError:
        return model(images)


def _extract_loss(outputs, criterion, masks):
    if isinstance(outputs, dict) and 'loss' in outputs:
        return outputs['loss']
    return criterion(outputs, masks)



def _to_python(value: Any):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_python(v) for k, v in value.items()}
    return value


def _tensor_stats(tensor: Optional[torch.Tensor]) -> Dict[str, Any]:
    if tensor is None:
        return {"exists": False}
    detached = tensor.detach()
    stats = {
        "exists": True,
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "numel": int(detached.numel()),
        "finite": bool(torch.isfinite(detached).all().item()) if detached.numel() > 0 else True,
    }
    if detached.numel() == 0:
        return stats

    flat = detached.float()
    finite_mask = torch.isfinite(flat)
    stats["finite_ratio"] = float(finite_mask.float().mean().item())
    if finite_mask.any():
        finite_vals = flat[finite_mask]
        stats.update(
            {
                "min": float(finite_vals.min().item()),
                "max": float(finite_vals.max().item()),
                "mean": float(finite_vals.mean().item()),
                "std": float(finite_vals.std(unbiased=False).item()),
            }
        )
    else:
        stats.update({"min": None, "max": None, "mean": None, "std": None})
    return stats


def _mask_value_histogram(mask: torch.Tensor, max_items: int = 50) -> Dict[str, int]:
    unique_values, counts = torch.unique(mask.detach().cpu(), return_counts=True)
    result = {}
    for value, count in zip(unique_values.tolist(), counts.tolist()):
        result[str(int(value))] = int(count)
        if len(result) >= max_items:
            break
    return result


def _non_finite_report(
    phase: str,
    epoch: int,
    step: int,
    batch: Dict[str, Any],
    images: torch.Tensor,
    masks: torch.Tensor,
    logits: Optional[torch.Tensor],
    edge_logits: Optional[torch.Tensor],
    loss: Optional[torch.Tensor],
    lr: float,
    cfg: Dict,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ignore_index = int(cfg.get("ignore_index", 255))
    valid_mask = masks != ignore_index
    names = batch.get("name", [])
    if isinstance(names, str):
        names = [names]

    report = {
        "phase": phase,
        "epoch": int(epoch),
        "step": int(step),
        "lr": float(lr),
        "amp_enabled": bool(cfg.get("train", {}).get("amp", False)),
        "ignore_index": ignore_index,
        "sample_names": list(names),
        "valid_pixels": int(valid_mask.sum().item()),
        "ignored_pixels": int((~valid_mask).sum().item()),
        "mask_value_histogram": _mask_value_histogram(masks),
        "images": _tensor_stats(images),
        "masks": _tensor_stats(masks),
        "logits": _tensor_stats(logits),
        "edge_logits": _tensor_stats(edge_logits),
        "loss": _tensor_stats(loss if isinstance(loss, torch.Tensor) else None),
        "extra": _to_python(extra or {}),
    }
    return report


def _save_non_finite_report(save_dir: Path, report: Dict[str, Any]) -> Path:
    debug_dir = save_dir / "debug_reports"
    debug_dir.mkdir(parents=True, exist_ok=True)
    file_path = debug_dir / (
        f"{report['phase']}_epoch_{report['epoch']:03d}_step_{report['step']:04d}.json"
    )
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return file_path


def _check_for_non_finite(
    *,
    phase: str,
    epoch: int,
    step: int,
    batch: Dict[str, Any],
    images: torch.Tensor,
    masks: torch.Tensor,
    logits: Optional[torch.Tensor],
    edge_logits: Optional[torch.Tensor],
    loss: Optional[torch.Tensor],
    model: Optional[torch.nn.Module],
    optimizer,
    cfg: Dict,
    save_dir: Path,
):
    fail_on_non_finite = bool(cfg.get("train", {}).get("fail_on_non_finite", True))
    save_debug = bool(cfg.get("train", {}).get("save_debug_on_non_finite", True))

    problems: List[str] = []

    if not torch.isfinite(images).all():
        problems.append("images contains non-finite values")
    if not torch.isfinite(masks.float()).all():
        problems.append("masks contains non-finite values")

    ignore_index = int(cfg.get("ignore_index", 255))
    valid_pixels = int((masks != ignore_index).sum().item())
    if valid_pixels == 0:
        problems.append("all pixels in this batch are ignore_index")

    if logits is not None and not torch.isfinite(logits).all():
        problems.append("logits contains non-finite values")
    if edge_logits is not None and not torch.isfinite(edge_logits).all():
        problems.append("edge_logits contains non-finite values")
    if isinstance(loss, torch.Tensor) and not torch.isfinite(loss).all():
        problems.append("loss is non-finite")

    grad_bad_names: List[str] = []
    if model is not None:
        for name, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                grad_bad_names.append(name)
                if len(grad_bad_names) >= 20:
                    break
        if grad_bad_names:
            problems.append("non-finite gradients detected")

    if not problems:
        return

    lr = 0.0
    if optimizer is not None and len(optimizer.param_groups) > 0:
        lr = float(optimizer.param_groups[0]["lr"])

    report = _non_finite_report(
        phase=phase,
        epoch=epoch,
        step=step,
        batch=batch,
        images=images,
        masks=masks,
        logits=logits,
        edge_logits=edge_logits,
        loss=loss,
        lr=lr,
        cfg=cfg,
        extra={
            "problems": problems,
            "bad_grad_names": grad_bad_names,
        },
    )

    report_path = None
    if save_debug:
        report_path = _save_non_finite_report(save_dir, report)

    msg = (
        f"[{phase}] detected non-finite state at epoch={epoch}, step={step}. "
        f"Problems: {problems}. "
        f"Sample names: {report['sample_names']}. "
        f"Valid pixels: {report['valid_pixels']}. "
        f"Mask values: {report['mask_value_histogram']}."
    )
    if report_path is not None:
        msg += f" Debug report saved to: {report_path}"

    if fail_on_non_finite:
        raise RuntimeError(msg)
    else:
        print(msg)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    device,
    epoch,
    cfg,
    save_dir: Path,
    writer=None,
):
    model.train()
    loss_meter = AverageMeter()
    metric_meter = SegmentationMetrics(
        num_classes=cfg["num_classes"],
        ignore_index=cfg["ignore_index"],
        device=device,
    )
    pbar = tqdm(loader, desc=f"Train Epoch {epoch}", dynamic_ncols=True)
    global_step_base = epoch * len(loader)

    for step, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        _check_for_non_finite(
            phase="train_pre_forward",
            epoch=epoch,
            step=step,
            batch=batch,
            images=images,
            masks=masks,
            logits=None,
            edge_logits=None,
            loss=None,
            model=None,
            optimizer=optimizer,
            cfg=cfg,
            save_dir=save_dir,
        )

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device=device, enabled=cfg["train"].get("amp", False)):
            outputs = _model_forward(model, images, masks=masks)
            logits = _extract_logits(outputs)
            edge_logits = outputs.get("edge_logits") if isinstance(outputs, dict) else None
            loss = _extract_loss(outputs, criterion, masks)

        _check_for_non_finite(
            phase="train_post_forward",
            epoch=epoch,
            step=step,
            batch=batch,
            images=images,
            masks=masks,
            logits=logits,
            edge_logits=edge_logits,
            loss=loss,
            model=None,
            optimizer=optimizer,
            cfg=cfg,
            save_dir=save_dir,
        )

        scaler.scale(loss).backward()

        grad_clip = cfg["train"].get("grad_clip", None)
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        elif hasattr(scaler, "unscale_"):
            scaler.unscale_(optimizer)

        _check_for_non_finite(
            phase="train_post_backward",
            epoch=epoch,
            step=step,
            batch=batch,
            images=images,
            masks=masks,
            logits=logits,
            edge_logits=edge_logits,
            loss=loss,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            save_dir=save_dir,
        )

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        loss_meter.update(loss.item(), images.size(0))
        preds = torch.argmax(logits.detach(), dim=1)
        metric_meter.update(preds, masks)
        batch_metric = batch_metrics_from_logits(
            logits.detach(),
            masks,
            num_classes=cfg["num_classes"],
            ignore_index=cfg["ignore_index"],
        )
        lr = optimizer.param_groups[0]["lr"]
        pbar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "acc": f"{batch_metric['pixel_acc']:.4f}",
                "miou": f"{batch_metric['miou']:.4f}",
                "dice": f"{batch_metric['mdice']:.4f}",
                "lr": f"{lr:.2e}",
            }
        )

        if writer is not None:
            global_step = global_step_base + step
            writer.add_scalar("train/batch_loss", loss.item(), global_step)
            writer.add_scalar("train/batch_pixel_acc", batch_metric["pixel_acc"], global_step)
            writer.add_scalar("train/batch_miou", batch_metric["miou"], global_step)
            writer.add_scalar("train/batch_mdice", batch_metric["mdice"], global_step)
            writer.add_scalar("train/lr", lr, global_step)

    metrics = metric_meter.compute()
    return {
        "loss": loss_meter.avg,
        "pixel_acc": metrics["pixel_acc"],
        "miou": metrics["miou"],
        "mdice": metrics["mdice"],
        "per_class_iou": metrics["per_class_iou"],
        "per_class_dice": metrics["per_class_dice"],
    }


@torch.no_grad()
def validate(model, loader, criterion, device, epoch, cfg, save_dir: Path, writer=None):
    model.eval()
    loss_meter = AverageMeter()
    metric_meter = SegmentationMetrics(
        num_classes=cfg["num_classes"],
        ignore_index=cfg["ignore_index"],
        device=device,
    )
    pbar = tqdm(loader, desc=f"Val Epoch {epoch}", dynamic_ncols=True)
    first_batch_saved = False

    for step, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        outputs = _model_forward(model, images, masks=masks)
        logits = _extract_logits(outputs)
        loss = _extract_loss(outputs, criterion, masks)

        _check_for_non_finite(
            phase="val_forward",
            epoch=epoch,
            step=step,
            batch=batch,
            images=images,
            masks=masks,
            logits=logits,
            edge_logits=None,
            loss=loss,
            model=None,
            optimizer=None,
            cfg=cfg,
            save_dir=save_dir,
        )

        loss_meter.update(loss.item(), images.size(0))
        preds = torch.argmax(logits, dim=1)
        metric_meter.update(preds, masks)
        batch_metric = batch_metrics_from_logits(
            logits,
            masks,
            num_classes=cfg["num_classes"],
            ignore_index=cfg["ignore_index"],
        )
        pbar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "acc": f"{batch_metric['pixel_acc']:.4f}",
                "miou": f"{batch_metric['miou']:.4f}",
                "dice": f"{batch_metric['mdice']:.4f}",
            }
        )

        if (not first_batch_saved) and (epoch % cfg["train"].get("save_visuals_every", 1) == 0):
            vis_dir = save_dir / "visuals"
            vis_dir.mkdir(parents=True, exist_ok=True)
            for i in range(min(images.size(0), 2)):
                save_visual_triplet(
                    image_tensor=images[i].cpu(),
                    pred_mask=preds[i].cpu(),
                    gt_mask=masks[i].cpu(),
                    save_path=str(vis_dir / f"epoch_{epoch:03d}_sample_{i}.png"),
                    class_names=cfg.get("class_names"),
                    mean=cfg["data"].get("mean"),
                    std=cfg["data"].get("std"),
                )
            first_batch_saved = True

    metrics = metric_meter.compute()
    result = {
        "loss": loss_meter.avg,
        "pixel_acc": metrics["pixel_acc"],
        "miou": metrics["miou"],
        "mdice": metrics["mdice"],
        "per_class_iou": metrics["per_class_iou"],
        "per_class_dice": metrics["per_class_dice"],
    }

    if writer is not None:
        writer.add_scalar("val/loss", result["loss"], epoch)
        writer.add_scalar("val/pixel_acc", result["pixel_acc"], epoch)
        writer.add_scalar("val/miou", result["miou"], epoch)
        writer.add_scalar("val/mdice", result["mdice"], epoch)
    return result


def print_epoch_summary(epoch: int, train_result: Dict, val_result: Dict, class_names=None):
    line = (
        f"[Epoch {epoch:03d}] "
        f"Train loss={train_result['loss']:.4f}, acc={train_result['pixel_acc']:.4f}, "
        f"mIoU={train_result['miou']:.4f}, Dice={train_result['mdice']:.4f} | "
        f"Val loss={val_result['loss']:.4f}, acc={val_result['pixel_acc']:.4f}, "
        f"mIoU={val_result['miou']:.4f}, Dice={val_result['mdice']:.4f}"
    )
    print(line)
    if class_names and len(class_names) == len(val_result["per_class_iou"]):
        print("Per-class IoU:")
        for name, iou in zip(class_names, val_result["per_class_iou"]):
            print(f" - {name}: {iou:.4f}")


def copy_config(config_path: str, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, save_dir / Path(config_path).name)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    print("=" * 60)
    print(f"Config file : {args.config}")
    print(f"Experiment  : {cfg.get('experiment_name', 'unknown')}")
    print(f"Save dir    : {cfg.get('save_dir', 'unknown')}")
    print(f"Variant     : {cfg.get('model', {}).get('variant', 'light')}")
    print(f"Num classes : {cfg.get('num_classes', 'unknown')}")
    print("=" * 60)

    seed_everything(cfg.get("seed", 42))

    device_name = cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available, fallback to CPU.")
        device_name = "cpu"
    device = torch.device(device_name)

    if bool(cfg["train"].get("detect_anomaly", False)):
        torch.autograd.set_detect_anomaly(True)

    save_dir = Path(cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    copy_config(args.config, save_dir)

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_model(cfg).to(device)

    if cfg["train"].get("compile_model", False) and hasattr(torch, "compile"):
        model = torch.compile(model)

    criterion = build_loss(cfg)
    optimizer = build_optimizer(model, cfg)
    total_steps = cfg["train"].get("epochs", 200) * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps=total_steps, cfg=cfg)

    if device.type == "cuda":
        scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", False)))
    else:
        scaler = NullScaler()

    writer = None
    if cfg["train"].get("use_tensorboard", True):
        writer = SummaryWriter(log_dir=str(save_dir / "tensorboard"))

    csv_logger = CSVLogger(
        csv_path=str(save_dir / "metrics.csv"),
        fieldnames=[
            "epoch",
            "train_loss",
            "train_pixel_acc",
            "train_miou",
            "train_mdice",
            "val_loss",
            "val_pixel_acc",
            "val_miou",
            "val_mdice",
            "lr",
            "time_sec",
        ],
    )

    start_epoch = 0
    best_miou = 0.0

    init_cfg = cfg.get("init", {})
    init_mode = str(init_cfg.get("mode", "scratch")).lower().strip()
    init_ckpt = str(init_cfg.get("checkpoint", "")).strip()
    strict = bool(init_cfg.get("strict", True))

    if init_mode == "scratch":
        print("Init mode: scratch -> random initialization.")

    elif init_mode == "resume":
        if not init_ckpt:
            raise ValueError("When init.mode=resume, init.checkpoint cannot be empty.")
        start_epoch, best_miou = load_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            resume_path=init_ckpt,
            device=device,
        )
        print(
            f"Init mode: resume -> loaded full training state from {init_ckpt}, "
            f"start_epoch={start_epoch}, best_miou={best_miou:.4f}"
        )

    elif init_mode == "pretrained":
        if not init_ckpt:
            raise ValueError("When init.mode=pretrained, init.checkpoint cannot be empty.")
        incompatible = load_model_only(
            model=model,
            ckpt_path=init_ckpt,
            device=device,
            strict=strict,
        )
        print(f"Init mode: pretrained -> loaded model weights only from {init_ckpt}")
        if hasattr(incompatible, "missing_keys") and incompatible.missing_keys:
            print("Missing keys:", incompatible.missing_keys)
        if hasattr(incompatible, "unexpected_keys") and incompatible.unexpected_keys:
            print("Unexpected keys:", incompatible.unexpected_keys)
    else:
        raise ValueError(f"Unsupported init.mode: {init_mode}")

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 90)
    print("Training configuration")
    print(f"Save dir      : {save_dir}")
    print(f"Device        : {device}")
    print(f"Num classes   : {cfg['num_classes']}")
    print(f"Train samples : {len(train_loader.dataset)}")
    print(f"Val samples   : {len(val_loader.dataset)}")
    print(f"Parameters    : {num_params / 1e6:.2f}M")
    print("=" * 90)

    for epoch in range(start_epoch, cfg["train"].get("epochs", 200)):
        warmup_epochs = int(cfg["train"].get("tbcc_warmup_epochs", 5))
        if hasattr(model, "set_runtime_tbcc_scale"):
            if warmup_epochs > 0:
                tbcc_scale = min(1.0, float(epoch + 1) / float(warmup_epochs))
            else:
                tbcc_scale = 1.0
            model.set_runtime_tbcc_scale(tbcc_scale)
            print(f"TBCC runtime scale: {tbcc_scale:.4f}")
        tic = time.time()
        train_result = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            cfg=cfg,
            save_dir=save_dir,
            writer=writer,
        )
        val_result = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            cfg=cfg,
            save_dir=save_dir,
            writer=writer,
        )
        print_epoch_summary(epoch, train_result, val_result, class_names=cfg.get("class_names"))

        elapsed = time.time() - tic
        lr = optimizer.param_groups[0]["lr"]
        csv_logger.log(
            {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "train_pixel_acc": train_result["pixel_acc"],
                "train_miou": train_result["miou"],
                "train_mdice": train_result["mdice"],
                "val_loss": val_result["loss"],
                "val_pixel_acc": val_result["pixel_acc"],
                "val_miou": val_result["miou"],
                "val_mdice": val_result["mdice"],
                "lr": lr,
                "time_sec": elapsed,
            }
        )

        if writer is not None:
            writer.add_scalar("train/epoch_loss", train_result["loss"], epoch)
            writer.add_scalar("train/epoch_pixel_acc", train_result["pixel_acc"], epoch)
            writer.add_scalar("train/epoch_miou", train_result["miou"], epoch)
            writer.add_scalar("train/epoch_mdice", train_result["mdice"], epoch)

        checkpoint_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_miou": best_miou,
            "config": cfg,
        }

        save_checkpoint(checkpoint_state, save_dir / "last.pth")

        if val_result["miou"] >= best_miou:
            best_miou = val_result["miou"]
            checkpoint_state["best_miou"] = best_miou
            save_checkpoint(checkpoint_state, save_dir / "best_miou.pth")
            save_json(
                {
                    "epoch": epoch,
                    "best_miou": best_miou,
                    "val_result": val_result,
                },
                save_dir / "best_metrics.json",
            )
            print(f"New best checkpoint saved. best_miou={best_miou:.4f}")

    if writer is not None:
        writer.close()

    print("Training finished.")
    print(f"Best mIoU: {best_miou:.4f}")
    print(f"Artifacts saved to: {save_dir}")


if __name__ == "__main__":
    main()
