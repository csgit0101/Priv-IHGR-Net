import torch
from torch import nn
from torch.nn import functional as F


def gei_target(silhouettes):
    """The mean includes the zero padding of the shared 30-slot model input."""
    if silhouettes.shape[-3:] != (30, 64, 44):
        raise ValueError("GEI needs the aligned 30 x 64 x 44 input.")
    return silhouettes.mean(dim=-3)


class GEIDecoder(nn.Module):
    """D0 architecture for the auxiliary player or independent evaluation."""

    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, 192 * 4 * 3), nn.ReLU())
        self.sizes = ((8, 6), (16, 11), (32, 22), (64, 44))
        channels = (192, 160, 112, 64, 32)
        self.upsample = nn.ModuleList([
            nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU())
            for cin, cout in zip(channels, channels[1:])
        ])
        self.image = nn.Conv2d(32, 1, 3, padding=1)

    def forward(self, template):
        features = self.fc(template).reshape(-1, 192, 4, 3)
        for block, size in zip(self.upsample, self.sizes):
            features = block(F.interpolate(features, size=size, mode="bilinear", align_corners=False))
        return self.image(features)[:, 0].sigmoid()


class _ConvResidualBlock(nn.Module):
    def __init__(self, channels, groups=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, features):
        return features + self.net(features)


class ResidualGEIDecoder(nn.Module):
    """Independent heterogeneous D1 decoder (4-layer residual MLP + 2 spatial residual conv blocks)."""

    def __init__(self, dim, hidden=576, channels=44):
        super().__init__()
        self.input = nn.Linear(dim, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            for _ in range(2)
        ])
        self.output = nn.Linear(hidden, 64 * 44)
        self.refine_in = nn.Conv2d(1, channels, 3, padding=1)
        self.refine_blocks = nn.ModuleList([_ConvResidualBlock(channels, groups=4) for _ in range(2)])
        self.refine_out = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, template):
        features = self.input(template)
        for block in self.blocks:
            features = features + block(features)
        coarse = self.output(features).reshape(-1, 1, 64, 44)
        spatial = self.refine_in(coarse)
        for block in self.refine_blocks:
            spatial = block(spatial)
        return (coarse + self.refine_out(spatial))[:, 0].sigmoid()
