import torch
from torch.nn import functional as F

from models.sgra import LEVELS


def batch_hard_triplet(embeddings, labels, margin=0.2):
    distances = torch.cdist(embeddings, embeddings)
    pair = labels[:, None] == labels[None, :]
    positive = pair & ~torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    negative = ~pair
    usable = positive.any(1) & negative.any(1)
    hardest_positive = distances.masked_fill(~positive, -torch.inf).amax(1)
    hardest_negative = distances.masked_fill(~negative, torch.inf).amin(1)
    losses = F.relu(hardest_positive - hardest_negative + margin)
    return losses.masked_fill(~usable, 0).sum() / usable.sum().clamp_min(1)


def _entropy(weights):
    return -(weights * weights.clamp_min(1e-8).log()).sum(dim=-1)


def sparsity_loss(reliability, attention, valid):
    spatial = []
    valid_count = valid.sum(dim=1, keepdim=True).clamp_min(1)
    for level in LEVELS:
        weights = reliability[:, :, level]
        weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1e-8)
        spatial.append(_entropy(weights.sum(dim=1) / valid_count))
    return (torch.stack(spatial).mean(dim=0) + _entropy(attention)).mean()
