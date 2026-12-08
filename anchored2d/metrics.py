"""Pertes (CE + Lovász-softmax) et métriques (matrice de confusion, IoU par classe)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .nuscenes import IGNORE


def lovasz_softmax(logits: torch.Tensor, labels: torch.Tensor, ignore: int = IGNORE) -> torch.Tensor:
    """Lovász-softmax (Berman et al., 2018), version « classes présentes »."""
    valid = labels != ignore
    if valid.sum() == 0:
        return logits.sum() * 0
    probs = logits[valid].float().softmax(1)
    labels = labels[valid]
    losses = []
    for c in labels.unique():
        fg = (labels == c).float()
        errors = (fg - probs[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg[perm]
        gts = fg_sorted.sum()
        inter = gts - fg_sorted.cumsum(0)
        union = gts + (1 - fg_sorted).cumsum(0)
        jaccard = 1 - inter / union
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
        losses.append(torch.dot(errors_sorted, jaccard))
    return torch.stack(losses).mean()


def seg_loss(logits, labels, lovasz_weight: float = 1.0):
    loss = F.cross_entropy(logits.float(), labels, ignore_index=IGNORE)
    if lovasz_weight > 0:
        loss = loss + lovasz_weight * lovasz_softmax(logits, labels)
    return loss


class Confusion:
    def __init__(self, num_classes: int):
        self.n = num_classes
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        m = gt != IGNORE
        idx = gt[m].astype(np.int64) * self.n + pred[m].astype(np.int64)
        self.mat += np.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        """IoU par classe ; NaN pour les classes ABSENTES DE LA VÉRITÉ TERRAIN.
        Ainsi le mIoU est toujours moyenné sur le même ensemble de classes (celles présentes dans
        la vérité terrain du jeu évalué), quel que soit le modèle : un modèle qui prédit quelques
        points d'une classe absente n'est pas puni d'un 0 dont un autre modèle serait exempté.
        Les faux positifs sur une classe absente restent comptés dans l'IoU des classes présentes."""
        tp = np.diag(self.mat).astype(np.float64)
        gt_count = self.mat.sum(1)
        denom = self.mat.sum(0) + gt_count - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / denom
        iou[gt_count == 0] = np.nan
        return iou

    def miou(self) -> float:
        return float(np.nanmean(self.iou()))

    def accuracy(self) -> float:
        return float(np.diag(self.mat).sum() / max(self.mat.sum(), 1))
