from __future__ import annotations
import torch


@torch.no_grad()
def iou_hair_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """
    logits: (B,2,H,W)
    target: (B,H,W) {0,1}
    """
    pred = logits.argmax(dim=1)  # (B,H,W)
    pred_h = (pred == 1)
    tgt_h = (target == 1)

    inter = (pred_h & tgt_h).sum().item()
    union = (pred_h | tgt_h).sum().item()
    return float(inter) / float(union + eps)


@torch.no_grad()
def dice_hair_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    pred = logits.argmax(dim=1)
    pred_h = (pred == 1)
    tgt_h = (target == 1)
    inter = (pred_h & tgt_h).sum().item()
    denom = pred_h.sum().item() + tgt_h.sum().item()
    return float(2 * inter) / float(denom + eps)
