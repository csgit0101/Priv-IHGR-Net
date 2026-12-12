import torch
from torch import nn

from .sgra import LEVELS


class KeyFrameAttention(nn.Module):
    """Semantic Key-Frame Aligner with a masked two-layer temporal scorer."""

    def __init__(self, channels, hidden):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    @staticmethod
    def frame_descriptors(local):
        return torch.stack([local[:, :, level].mean(dim=2) for level in LEVELS]).mean(dim=0)

    def forward(self, local, valid):
        scores = self.scorer(self.frame_descriptors(local)).squeeze(-1)
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(dim=1)
        return weights * valid

    def pool(self, local, attention):
        return (self.frame_descriptors(local) * attention[..., None]).sum(dim=1)
