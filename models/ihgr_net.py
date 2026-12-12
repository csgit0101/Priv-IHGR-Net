from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import yaml

from .sgra import SpatialReliability
from .ska import KeyFrameAttention


@dataclass
class BackboneEvidence:
    """Contract between any IHGR-Net backbone and PrivIHGRNet's protection layers.

    Attributes:
        local: Refined hierarchical local strip features, shape [B, 30, 7, C]
            ordered as 1 + 2 + 4 horizontal strips per slot (L1-1, L2-1..2, L4-1..4).
        reliability: Spatial reliability weights from SGRA, shape [B, 30, 7] in [0, 1].
        attention: Normalized temporal attention weights from SKA, shape [B, 30].
        embedding: Unprotected pooled sequence representation, shape [B, C].
        logits: Training-class logits used for attribution, shape [B, num_classes].
    """

    local: torch.Tensor
    reliability: torch.Tensor
    attention: torch.Tensor
    embedding: torch.Tensor
    logits: torch.Tensor


class IHGRNet(nn.Module):
    """IHGR-Net backbone exposing the SGRA (1/2/4-strip) and SKA evidence interface.

    This module provides a clean PyTorch implementation of the hierarchical
    recognition evidence layout described in "Towards Trustworthy Gait Recognition:
    Visualizing and Refining Hierarchical Motion Dependencies"
    (DOI: 10.1007/s40747-026-02381-6). Loading weights
    from an upstream IHGR-Net checkpoint with different layer names requires passing an
    explicit parameter-name mapping via load_backbone_checkpoint(..., key_map=...).
    """

    channels = 256

    def __init__(self, num_classes, width=32):
        super().__init__()
        layers = []
        for source, target, kernel, stride in (
            (1, width, 5, 2),
            (width, width * 2, 3, 2),
            (width * 2, width * 4, 3, 2),
            (width * 4, self.channels, 1, 1),
        ):
            layers.extend([
                nn.Conv2d(source, target, kernel, stride=stride, padding=kernel // 2, bias=False),
                nn.GroupNorm(1, target),
                nn.ReLU(inplace=True),
            ])
        self.encoder = nn.Sequential(*layers)
        self.sgra = SpatialReliability()
        self.ska = KeyFrameAttention(self.channels, width * 2)
        self.classifier = nn.Linear(self.channels, num_classes)

    def forward(self, silhouettes, valid):
        if silhouettes.ndim != 4 or silhouettes.shape[1:] != (30, 64, 44):
            raise ValueError("Expected silhouettes with shape [B, 30, 64, 44].")
        if valid.shape != silhouettes.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Expected a boolean [B, 30] validity mask.")
        frames = self.encoder(silhouettes.flatten(0, 1).unsqueeze(1))
        maps = frames.unflatten(0, silhouettes.shape[:2])
        local, reliability = self.sgra(maps, valid)
        # Frozen backbones still need a gradient with respect to the local activations.
        if torch.is_grad_enabled() and not local.requires_grad:
            local.requires_grad_(True)
        attention = self.ska(local, valid)
        embedding = self.ska.pool(local, attention)
        return BackboneEvidence(local, reliability, attention, embedding, self.classifier(embedding))


def _extract_backbone_state(raw):
    if not isinstance(raw, dict):
        raise ValueError("Backbone checkpoint must be a state_dict mapping or checkpoint dictionary.")
    for field in ("model", "state_dict", "model_state_dict"):
        if isinstance(raw.get(field), dict):
            state = raw[field]
            break
    else:
        state = raw
    cleaned = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = name
        for prefix in ("module.", "backbone."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    if not cleaned:
        raise ValueError("Backbone checkpoint contains no tensor parameters.")
    return cleaned


def load_backbone_checkpoint(backbone, path, *, dataset=None, labels=None, key_map=None, strict=True):
    """Load compatible weights into IHGRNet with explicit key mapping and shape checks."""
    raw = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(raw, dict) and raw.get("format") == 1:
        if dataset is not None and raw.get("config", {}).get("dataset") != dataset:
            raise ValueError("The initialized backbone requires the same dataset as the target run.")
        if labels is not None and raw.get("labels") != labels:
            raise ValueError("The initialized backbone requires the same identity mapping.")
        state = {
            name[len("backbone."):]: value
            for name, value in raw["model"].items() if name.startswith("backbone.")
        }
    else:
        state = _extract_backbone_state(raw)

    if key_map is not None:
        mapping = key_map
        if isinstance(key_map, (str, Path)):
            with Path(key_map).open(encoding="utf-8") as stream:
                mapping = yaml.safe_load(stream)
        if not isinstance(mapping, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
            raise ValueError("A backbone key map must map source parameter names to target IHGRNet parameter names.")
        state = {mapping.get(name, name): tensor for name, tensor in state.items()}

    expected = backbone.state_dict()
    shape_mismatches = [
        f"{name}: checkpoint {tuple(state[name].shape)} != model {tuple(expected[name].shape)}"
        for name in expected
        if name in state and tuple(state[name].shape) != tuple(expected[name].shape)
    ]
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if shape_mismatches or (strict and (missing or unexpected)):
        details = []
        if shape_mismatches:
            details.append("shape mismatches: " + "; ".join(shape_mismatches[:8]))
        if missing:
            details.append(f"missing keys ({len(missing)}): " + ", ".join(missing[:8]))
        if unexpected:
            details.append(f"unexpected keys ({len(unexpected)}): " + ", ".join(unexpected[:8]))
        raise ValueError(
            "Incompatible IHGR-Net backbone checkpoint ("
            + " | ".join(details)
            + "). Provide an aligned checkpoint or --backbone-key-map for upstream parameter names."
        )
    filtered = {name: state[name] for name in expected if name in state}
    backbone.load_state_dict(filtered, strict=strict)
    return {"loaded_keys": len(filtered), "missing_keys": missing, "unexpected_keys": unexpected}
