import torch
from torch import nn


LEVELS = (slice(0, 1), slice(1, 3), slice(3, 7))


class SpatialReliability(nn.Module):
    """Saliency-Guided Reliability Assessment for the 1/2/4 hierarchy."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, maps, valid):
        # maps: [batch, time, channels, height, width]
        local, reliability = [], []
        for count in (1, 2, 4):
            strips = maps.unflatten(-2, (count, -1))
            energy = strips.abs().mean(dim=(2, 4, 5))
            weight = torch.sigmoid(self.gain * energy + self.bias) * valid[..., None]
            local.append(strips.mean(dim=(-1, -2)).transpose(-2, -1) * weight[..., None])
            reliability.append(weight)
        return torch.cat(local, dim=2), torch.cat(reliability, dim=2)
