
import argparse

import torch
import yaml

from models.segman_s import build_segman_s


def parse_args():
    parser = argparse.ArgumentParser(description="Count parameters for segmentation model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--input_size", type=int, nargs=2, default=[256, 256], help="Dummy input size: H W")
    parser.add_argument("--run_forward", action="store_true", help="Run a dummy forward pass")
    return parser.parse_args()


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    model_cfg = dict(cfg.get("model", {}))
    in_chans = model_cfg.get("in_chans", 3)
    model = build_segman_s(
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
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 60)
    print(f"Config       : {args.config}")
    print(f"Model        : {cfg.get('model', {}).get('name', cfg.get('model', {}).get('variant', 'unknown'))}")
    print(f"Input size   : {args.input_size[0]} x {args.input_size[1]}")
    print(f"Total params : {total_params:,} ({total_params / 1e6:.2f} M)")
    print(f"Trainable    : {trainable_params:,} ({trainable_params / 1e6:.2f} M)")
    if args.run_forward:
        dummy = torch.randn(1, in_chans, args.input_size[0], args.input_size[1])
        with torch.no_grad():
            out = model(dummy)
        if isinstance(out, dict):
            print(f"Output shape : {tuple(out['logits'].shape)}")
        else:
            print(f"Output shape : {tuple(out.shape)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
