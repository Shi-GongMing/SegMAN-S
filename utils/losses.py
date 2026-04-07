
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MulticlassDiceLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0

        target_clamped = target.clamp(min=0, max=num_classes - 1)
        one_hot = F.one_hot(target_clamped, num_classes=num_classes).permute(0, 3, 1, 2).float()
        valid_mask = valid.unsqueeze(1)
        probs = probs * valid_mask
        one_hot = one_hot * valid_mask

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        cardinality = probs.sum(dims) + one_hot.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class SafeCrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index: int = 255):
        super().__init__()
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0

        logits_valid = logits.permute(0, 2, 3, 1)[valid]
        target_valid = target[valid]
        return F.cross_entropy(logits_valid, target_valid, reduction="mean")


class SafeBinaryCrossEntropyLoss(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        if valid_mask is None:
            return loss.mean()
        valid_mask = valid_mask.float()
        denom = valid_mask.sum().clamp(min=1.0)
        return (loss * valid_mask).sum() / denom


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, gamma: float = 2.0):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, reduction="none", ignore_index=self.ignore_index)
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        ce_valid = ce[valid]
        pt = torch.exp(-ce_valid)
        loss = ((1.0 - pt) ** self.gamma) * ce_valid
        return loss.mean()


def _normalize_boundary_width(width: int) -> int:
    width = max(1, int(width))
    if width % 2 == 0:
        width += 1
    return width


@torch.no_grad()
def build_boundary_target(target: torch.Tensor, ignore_index: int = 255, boundary_width: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
    boundary_width = _normalize_boundary_width(boundary_width)
    pad = boundary_width // 2

    valid = (target != ignore_index)
    target_safe = target.clone()
    target_safe[~valid] = 0
    target_f = target_safe.float().unsqueeze(1)

    max_v = F.max_pool2d(target_f, kernel_size=boundary_width, stride=1, padding=pad)
    min_v = -F.max_pool2d(-target_f, kernel_size=boundary_width, stride=1, padding=pad)
    boundary = (max_v != min_v).float()

    invalid = (~valid).float().unsqueeze(1)
    invalid_dilate = F.max_pool2d(invalid, kernel_size=boundary_width, stride=1, padding=pad)
    valid_boundary = (invalid_dilate == 0).float()
    boundary = boundary * valid_boundary
    return boundary, valid_boundary


def semantic_boundary_from_logits(logits: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    kernel_size = _normalize_boundary_width(kernel_size)
    pad = kernel_size // 2
    probs = torch.softmax(logits, dim=1)
    confidence = probs.max(dim=1, keepdim=True)[0]
    max_v = F.max_pool2d(confidence, kernel_size=kernel_size, stride=1, padding=pad)
    min_v = -F.max_pool2d(-confidence, kernel_size=kernel_size, stride=1, padding=pad)
    return (max_v - min_v).clamp(min=0.0, max=1.0)


class CompoundSegLoss(nn.Module):
    def __init__(self, cfg: Dict, ignore_index: int = 255):
        super().__init__()
        loss_cfg = cfg.get("loss", {})
        self.name = str(loss_cfg.get("name", "ce_dice_boundary")).lower()
        self.ce_weight = float(loss_cfg.get("ce_weight", 1.0))
        self.dice_weight = float(loss_cfg.get("dice_weight", loss_cfg.get("lambda_dice", 0.5)))
        self.focal_weight = float(loss_cfg.get("focal_weight", 1.0))
        self.boundary_weight = float(loss_cfg.get("boundary_weight", loss_cfg.get("lambda_bnd", 0.10)))
        self.edge_consistency_weight = float(loss_cfg.get("edge_consistency_weight", loss_cfg.get("lambda_cons", 0.0)))
        self.coarse_weight = float(loss_cfg.get("coarse_weight", loss_cfg.get("lambda_coarse", 0.0)))
        self.boundary_width = int(loss_cfg.get("boundary_width", 3))
        self.ignore_index = int(ignore_index)

        self.ce = SafeCrossEntropyLoss(ignore_index=self.ignore_index)
        self.dice = MulticlassDiceLoss(ignore_index=self.ignore_index)
        self.focal = FocalCrossEntropyLoss(
            ignore_index=self.ignore_index,
            gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        )
        self.bce = SafeBinaryCrossEntropyLoss()

    def forward(self, outputs, target: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, dict):
            logits = outputs["logits"]
            edge_logits = outputs.get("edge_logits")
            coarse_logits = outputs.get("coarse_logits")
        else:
            logits = outputs
            edge_logits = None
            coarse_logits = None

        if self.name == "focal_dice":
            main_loss = self.focal_weight * self.focal(logits, target) + self.dice_weight * self.dice(logits, target)
        else:
            main_loss = self.ce_weight * self.ce(logits, target) + self.dice_weight * self.dice(logits, target)

        if coarse_logits is not None and self.coarse_weight > 0:
            main_loss = main_loss + self.coarse_weight * self.ce(coarse_logits, target)

        if edge_logits is None or self.boundary_weight <= 0:
            return main_loss

        boundary_target, valid_boundary = build_boundary_target(
            target=target,
            ignore_index=self.ignore_index,
            boundary_width=self.boundary_width,
        )
        boundary_loss = self.bce(edge_logits, boundary_target, valid_mask=valid_boundary)
        total = main_loss + self.boundary_weight * boundary_loss

        if self.edge_consistency_weight > 0:
            pred_boundary = semantic_boundary_from_logits(logits, kernel_size=self.boundary_width)
            edge_prob = torch.sigmoid(edge_logits)
            consistency_map = torch.abs(edge_prob - pred_boundary)
            denom = valid_boundary.sum().clamp(min=1.0)
            consistency_loss = (consistency_map * valid_boundary).sum() / denom
            total = total + self.edge_consistency_weight * consistency_loss
        return total


def build_loss(cfg: Dict) -> nn.Module:
    return CompoundSegLoss(cfg, ignore_index=cfg.get("ignore_index", 255))
