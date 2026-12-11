"""Segmentation metrics from a confusion matrix.

All metrics are computed from one confusion matrix accumulated over **all
pixels of the whole split** (dataset-level, not averaged per image). For class c:

    IoU_c       = TP / (TP + FP + FN)
    Dice_c      = 2TP / (2TP + FP + FN)        (= F1 score)
    Precision_c = TP / (TP + FP)
    Recall_c    = TP / (TP + FN)
    Pixel acc.  = sum_c TP_c / total pixels

The "macro" (m*) values are the unweighted mean over the 3 classes.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import CLASS_NAMES


class ConfusionMatrix:
    def __init__(self, num_classes: int = 3, device="cpu"):
        self.n = num_classes
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """pred, target: integer label tensors of equal shape. Rows = true, cols = predicted."""
        idx = target.flatten() * self.n + pred.flatten()
        self.mat += torch.bincount(idx, minlength=self.n ** 2).view(self.n, self.n)

    def compute(self) -> dict:
        return metrics_from_confusion(self.mat.cpu().numpy())


def metrics_from_confusion(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    div = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    iou, dice = div(tp, tp + fp + fn), div(2 * tp, 2 * tp + fp + fn)
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    out = {
        "pixel_acc": float(tp.sum() / cm.sum()),
        "miou": float(iou.mean()), "mdice": float(dice.mean()),
        "mprecision": float(prec.mean()), "mrecall": float(rec.mean()),
        "per_class": {name: {"iou": float(iou[i]), "dice": float(dice[i]),
                             "precision": float(prec[i]), "recall": float(rec[i])}
                      for i, name in enumerate(CLASS_NAMES)},
        "confusion_matrix": cm.astype(np.int64).tolist(),
    }
    return out


@torch.no_grad()
def per_image_scores(pred: torch.Tensor, target: torch.Tensor, cls: int = 1) -> dict:
    """Per-image IoU of one class (default: pet) and pixel accuracy, for the
    failure-case analysis. pred/target: [B,H,W]. Returns lists of length B."""
    p, t = pred == cls, target == cls
    inter = (p & t).flatten(1).sum(1).float()
    union = (p | t).flatten(1).sum(1).float()
    iou = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
    acc = (pred == target).flatten(1).float().mean(1)
    frac = t.flatten(1).float().mean(1)                       # how much of the image is pet
    return {"pet_iou": iou.tolist(), "pixel_acc": acc.tolist(), "pet_fraction": frac.tolist()}
