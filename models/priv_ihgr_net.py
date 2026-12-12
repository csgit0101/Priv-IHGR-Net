from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .attribution import gradient_contribution
from .ihgr_net import BackboneEvidence, IHGRNet
from .krtp import KRTPHead, orthogonal_blocks
from .risk_estimation import risk_map
from .sanitization import feature_noise, sanitize


VARIANTS = ("full", "ihgr", "uniform", "projection", "inversion", "pgfs", "krtp", "biohash")


@dataclass
class ProtectionResult:
    template: torch.Tensor
    codes: torch.Tensor
    logits: torch.Tensor
    backbone: BackboneEvidence
    contribution: torch.Tensor
    risk: torch.Tensor
    sanitized: torch.Tensor
    quantization: dict


class PrivIHGRNet(nn.Module):
    def __init__(self, num_classes, options):
        super().__init__()
        self.variant = options["variant"]
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown model variant: {self.variant}")
        self.backbone = IHGRNet(num_classes, width=options["encoder_width"])
        self.risk_mode = options["risk"]
        self.gamma = options["gamma"]
        self.noise_scale = options["noise_scale"]
        self.permutation_seed = options["permutation_seed"]
        self.has_pgfs = self.variant in ("full", "pgfs")
        self.has_unlink = self.variant in ("full", "krtp")
        self.has_inversion = self.variant in ("full", "pgfs", "inversion")
        self.krtp = None
        self.recognition = None
        self.bits = 1 if self.variant == "biohash" else 0
        self.output_dim = self.backbone.channels
        if self.variant in ("full", "krtp", "projection"):
            self.bits = 0 if self.variant == "projection" else options["bits"]
            self.output_dim = options["template_dim"]
            self.krtp = KRTPHead(self.backbone.channels, self.output_dim, options["blocks"], self.bits)
            self.recognition = nn.Linear(self.output_dim, num_classes)
        self._rotations = {}

    @property
    def requires_domain(self):
        return self.has_pgfs or self.krtp is not None or self.variant in ("uniform", "biohash")

    def _apply(self, function, recurse=True):
        self._rotations.clear()
        return super()._apply(function, recurse=recurse)

    def _rotation(self, key, value, count, purpose):
        slot = (key.fingerprint, value.device, value.dtype, purpose)
        if slot not in self._rotations:
            # Bound the cache for sequential experiments with many replacement keys.
            if len(self._rotations) >= 8:
                self._rotations.pop(next(iter(self._rotations)))
            self._rotations[slot] = orthogonal_blocks(
                key, value.shape[-1] if purpose == "biohash" else self.output_dim,
                count, value.device, value.dtype, purpose,
            )
        return self._rotations[slot]

    def encode(self, silhouettes, valid, targets=None, need_attribution=False):
        wants_gradient = self.has_pgfs or need_attribution
        with torch.set_grad_enabled(torch.is_grad_enabled() or wants_gradient):
            evidence = self.backbone(silhouettes, valid)
            contribution = (
                gradient_contribution(evidence.logits, evidence.local, targets)
                if wants_gradient else torch.zeros_like(evidence.reliability)
            )
        if targets is None and not self.training:
            evidence = BackboneEvidence(
                evidence.local.detach(), evidence.reliability.detach(), evidence.attention.detach(),
                evidence.embedding.detach(), evidence.logits.detach(),
            )
        return evidence, contribution

    def protect(self, evidence, contribution, valid, key, sequence_ids, *, training=False, risk_mode=None):
        if self.requires_domain and key is None:
            raise ValueError("This model requires a recorded protection domain.")
        mode = (risk_mode or self.risk_mode) if self.has_pgfs else "R-PROD"
        local = evidence.local
        generators = None
        if mode == "R-SHUF" and not training:
            generators = [
                key.generator(local.device, f"risk-permutation/{self.permutation_seed}", identifier)
                for identifier in sequence_ids
            ]
        risk = risk_map(evidence.reliability, evidence.attention, contribution, valid, mode, generators)
        clean = local
        if self.has_pgfs or self.variant == "uniform":
            streams = None if training else [
                key.generator(local.device, "pgfs-noise", identifier) for identifier in sequence_ids
            ]
            noise = feature_noise(local, streams)
            if self.has_pgfs:
                clean = sanitize(local, risk, valid, self.gamma, self.noise_scale, noise)
            else:
                clean = sanitize(local, valid[..., None].expand_as(risk), valid, 0, 0.15, noise)
        embedding = self.backbone.ska.pool(clean, evidence.attention)
        codes, quantization = None, {}
        if self.krtp is not None:
            rotation = self._rotation(key, embedding, self.krtp.blocks, "krtp")
            template, codes, quantization = self.krtp(embedding, rotation, use_ste=training)
            logits = self.recognition(template)
        elif self.variant == "biohash":
            rotation = self._rotation(key, embedding, 1, "biohash")[0]
            codes = (F.normalize(embedding, dim=-1) @ rotation.T >= 0).to(torch.uint8)
            template, logits = codes.to(embedding.dtype), evidence.logits
        else:
            template = embedding
            logits = evidence.logits if clean is local else self.backbone.classifier(template)
        return ProtectionResult(template, codes, logits, evidence, contribution, risk, clean, quantization)

    def forward(self, silhouettes, valid, key, sequence_ids, targets=None):
        evidence, contribution = self.encode(silhouettes, valid, targets)
        return self.protect(evidence, contribution, valid, key, sequence_ids, training=self.training)

    @torch.no_grad()
    def enroll(self, silhouettes, valid, key, sequence_ids, *, with_explanation=True, risk_mode=None):
        if self.training:
            raise RuntimeError("Enrollment requires model.eval().")
        evidence, contribution = self.encode(silhouettes, valid, need_attribution=with_explanation)
        return self.protect(evidence, contribution, valid, key, sequence_ids, risk_mode=risk_mode)
