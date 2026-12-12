import numpy as np
import torch
from torch.nn import functional as F


def ssim(predicted, target):
    """Per-image SSIM on single-channel images with data range [0, 1]."""
    coordinates = torch.arange(-5, 6, device=target.device, dtype=target.dtype)
    gaussian = torch.exp(-coordinates.square() / (2 * 1.5**2))
    gaussian = gaussian / gaussian.sum()
    window = (gaussian[:, None] * gaussian[None, :])[None, None]
    images = torch.stack((predicted, target, predicted.square(), target.square(), predicted * target))
    filtered = F.conv2d(images.flatten(0, 1).unsqueeze(1), window).unflatten(0, (5, -1))
    mu1, mu2, second1, second2, cross = filtered.unbind(0)
    numerator = (2 * mu1 * mu2 + 0.01**2) * (2 * (cross - mu1 * mu2) + 0.03**2)
    denominator = (mu1.square() + mu2.square() + 0.01**2) * (
        (second1 - mu1.square()).clamp_min(0) + (second2 - mu2.square()).clamp_min(0) + 0.03**2
    )
    return (numerator / denominator).mean(dim=(1, 2, 3))


def image_iou(predicted, target, threshold=0.5):
    pred = predicted >= threshold
    ref = target >= threshold
    intersection = (pred & ref).sum(dim=(-1, -2))
    union = (pred | ref).sum(dim=(-1, -2))
    return torch.where(union > 0, intersection / union.clamp_min(1), 1.0)


def roc_curve(labels, scores, weights=None):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    weights = np.ones(len(labels)) if weights is None else np.asarray(weights, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or weights.shape != labels.shape:
        raise ValueError("ROC requires matching label, score, and weight vectors.")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all() or (weights < 0).any():
        raise ValueError("ROC requires binary labels, finite scores, and nonnegative weights.")
    included = weights > 0
    labels, scores, weights = labels[included], scores[included], weights[included]
    if np.unique(labels).size < 2:
        raise ValueError("ROC requires both classes.")
    order = np.argsort(-scores, kind="stable")
    labels, scores, weights = labels[order], scores[order], weights[order]
    points = np.r_[np.flatnonzero(np.diff(scores) != 0), len(scores) - 1]
    positives = np.cumsum(weights * labels)[points]
    negatives = np.cumsum(weights * (1 - labels))[points]
    return np.r_[0, negatives / negatives[-1]], np.r_[0, positives / positives[-1]], np.r_[np.inf, scores[points]]


def auc(labels, scores, weights=None):
    fpr, tpr, _ = roc_curve(labels, scores, weights)
    return float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))


def roc_summary(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    crossing = fpr + tpr - 1
    return {
        "auc": float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2)),
        "eer": float(np.interp(0, crossing, fpr)),
        "tpr_at_fpr_1pct": float(np.interp(0.01, fpr, tpr)),
    }
