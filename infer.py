
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from models.segman_s import build_segman_s
from utils.visualize import get_default_palette, mask_to_color


def parse_args():
    parser = argparse.ArgumentParser(description="Inference for segmentation model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path")
    parser.add_argument("--input", type=str, required=True, help="Image file or directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default="", help="Override device, e.g. cuda or cpu")
    parser.add_argument("--save_color", action="store_true", help="Save colorized masks")
    parser.add_argument("--save_as_original_size", action="store_true", help="Resize saved mask to original image size")
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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

def collect_images(path: str) -> List[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    return sorted([x for x in p.iterdir() if x.suffix.lower() in exts])


def choose_device(cfg: Dict, override: str = "") -> torch.device:
    device_name = override or cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    return torch.device(device_name)


def preprocess_image(image_path: Path, cfg: Dict) -> Tuple[torch.Tensor, Image.Image, Tuple[int, int]]:
    image = Image.open(image_path).convert("RGB")
    original_size = (image.height, image.width)
    val_size = cfg.get("data", {}).get("val_size", None)
    if val_size is not None:
        image = TF.resize(image, val_size, interpolation=InterpolationMode.BILINEAR)
    tensor = TF.to_tensor(image)
    mean = cfg.get("data", {}).get("mean", [0.485, 0.456, 0.406])
    std = cfg.get("data", {}).get("std", [0.229, 0.224, 0.225])
    tensor = TF.normalize(tensor, mean=mean, std=std)
    tensor = tensor.unsqueeze(0)
    return tensor, image, original_size


def resize_mask(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(mask.astype(np.uint8))
    img = img.resize((target_hw[1], target_hw[0]), resample=Image.NEAREST)
    return np.array(img, dtype=np.uint8)


def save_outputs(
    pred_mask: np.ndarray,
    image_path: Path,
    output_dir: Path,
    num_classes: int,
    save_color: bool,
):
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred_mask).save(mask_dir / f"{image_path.stem}.png")

    if save_color:
        color_dir = output_dir / "color_masks"
        color_dir.mkdir(parents=True, exist_ok=True)
        palette = get_default_palette(num_classes)
        color_mask = mask_to_color(pred_mask.astype(np.int64), palette)
        Image.fromarray(color_mask).save(color_dir / f"{image_path.stem}.png")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = choose_device(cfg, override=args.device)
    checkpoint_path = args.checkpoint or cfg.get("checkpoint_for_infer", "")
    if not checkpoint_path:
        raise ValueError("Checkpoint path is empty. Please pass --checkpoint or set checkpoint_for_infer in YAML.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    image_paths = collect_images(args.input)
    if not image_paths:
        raise RuntimeError(f"No images found at: {args.input}")

    metadata = {
        "config": args.config,
        "checkpoint": checkpoint_path,
        "device": str(device),
        "images": [],
    }

    with torch.no_grad():
        for image_path in image_paths:
            tensor, resized_image, original_size = preprocess_image(image_path, cfg)
            tensor = tensor.to(device)
            outputs = model(tensor)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            if args.save_as_original_size:
                pred_mask = resize_mask(pred, original_size)
            else:
                pred_mask = pred

            save_outputs(
                pred_mask=pred_mask,
                image_path=image_path,
                output_dir=output_dir,
                num_classes=cfg["num_classes"],
                save_color=args.save_color,
            )
            metadata["images"].append(
                {
                    "name": image_path.name,
                    "input_size": list(tensor.shape[-2:]),
                    "saved_size": list(pred_mask.shape),
                    "original_size": list(original_size),
                }
            )
            print(f"Saved prediction for {image_path.name}")

    with open(output_dir / "infer_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Inference finished. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
