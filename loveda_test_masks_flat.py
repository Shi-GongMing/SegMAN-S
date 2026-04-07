#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from models.segman_s import build_segman_s


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate LoveDA test masks directly into a flat folder with no extra subfolders."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
    parser.add_argument("--test_dir", type=str, required=True, help="Flat LoveDA test image folder.")
    parser.add_argument("--output_dir", type=str, required=True, help="Flat output folder for predicted PNG masks.")
    parser.add_argument("--device", type=str, default="", help="Override device, e.g. cuda or cpu.")
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def choose_device(cfg: Dict, override: str = "") -> torch.device:
    device_name = override or cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available, fallback to CPU.")
        device_name = "cpu"
    return torch.device(device_name)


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

def collect_images(folder: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    if not folder.exists():
        raise FileNotFoundError(f"Test image folder does not exist: {folder}")
    image_paths = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])
    if not image_paths:
        raise RuntimeError(f"No images found in: {folder}")
    return image_paths


def preprocess_image(image_path: Path, cfg: Dict) -> Tuple[torch.Tensor, Tuple[int, int]]:
    image = Image.open(image_path).convert("RGB")
    original_size = (image.height, image.width)

    val_size = cfg.get("data", {}).get("val_size", None)
    if val_size is not None:
        image = TF.resize(image, val_size, interpolation=InterpolationMode.BILINEAR)

    tensor = TF.to_tensor(image)
    mean = cfg.get("data", {}).get("mean", [0.485, 0.456, 0.406])
    std = cfg.get("data", {}).get("std", [0.229, 0.224, 0.225])
    tensor = TF.normalize(tensor, mean=mean, std=std).unsqueeze(0)
    return tensor, original_size


def resize_mask(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(mask.astype(np.uint8))
    img = img.resize((target_hw[1], target_hw[0]), resample=Image.NEAREST)
    return np.array(img, dtype=np.uint8)


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = choose_device(cfg, override=args.device)

    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    test_dir = Path(args.test_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(test_dir)
    print(f"Found {len(image_paths)} test images in: {test_dir}")

    for idx, image_path in enumerate(image_paths, start=1):
        tensor, original_size = preprocess_image(image_path, cfg)
        tensor = tensor.to(device)

        outputs = model(tensor)
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        pred = resize_mask(pred, original_size)

        save_path = output_dir / f"{image_path.stem}.png"
        Image.fromarray(pred).save(save_path)

        if idx % 50 == 0 or idx == len(image_paths):
            print(f"{idx}/{len(image_paths)} saved -> {save_path}")

    print("=" * 80)
    print("LoveDA test masks have been generated into a flat folder.")
    print(f"Output dir: {output_dir}")
    print("=" * 80)
    print("Zip command with no folders inside the zip:")
    print(f'cd "{output_dir}" && zip -j ../loveda_submission_no_folders.zip ./*.png')


if __name__ == "__main__":
    main()
