"""Loss functions compared in ablation 3: Cross-Entropy, Dice and CE + Dice."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft multi-class Dice loss.

    With softmax probabilities p and one-hot targets g, for each class c:
        Dice_c = (2 * sum(p_c * g_c) + eps) / (sum(p_c) + sum(g_c) + eps)
    and the loss is 1 - mean_c Dice_c. The sums run over the whole batch, so a
    class missing from one image does not produce an unstable 0/0 term.
    Dice directly optimises overlap and is insensitive to class imbalance
    (background vs. the thin border class), unlike per-pixel CE.
    """

    def __init__(self, eps: float = 1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = logits.float().softmax(dim=1)
        onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """w_ce * CrossEntropy + w_dice * Dice: CE gives smooth per-pixel gradients early
    in training, Dice pushes region overlap (the metric we care about)."""

    def __init__(self, w_ce: float = 1.0, w_dice: float = 1.0):
        super().__init__()
        self.ce, self.dice = nn.CrossEntropyLoss(), DiceLoss()
        self.w_ce, self.w_dice = w_ce, w_dice

    def forward(self, logits, target):
        return self.w_ce * self.ce(logits, target) + self.w_dice * self.dice(logits, target)


def build_loss(loss_cfg: dict) -> nn.Module:
    name = loss_cfg["name"]
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "dice":
        return DiceLoss()
    if name == "combined":
        return CombinedLoss(loss_cfg.get("w_ce", 1.0), loss_cfg.get("w_dice", 1.0))
    raise ValueError(f"Unknown loss '{name}'")
