import hashlib

import numpy as np
import torch

from .risk_estimation import valid_minmax


ZONES = ("Head-Shoulder", "Torso-Arms", "Thigh", "Lower-Leg")
WINDOWS = ("Early", "Mid", "Late")


def raw_evidence(reliability, attention, contribution, valid):
    """Pre-sanitization finest-level structured recognition evidence (omega * alpha * c)."""
    mask = valid[..., None]
    raw = reliability[:, :, -4:] * attention[:, :, None] * contribution[:, :, -4:]
    return raw.masked_fill(~mask, 0.0)


def local_evidence(cleaned, valid):
    """Section 3.7 pre-pooling local evidence definition."""
    finest = cleaned[:, :, -4:]
    mask = valid[..., None, None]
    count = (4 * valid.sum(dim=1)).clamp_min(1)[:, None, None, None]
    center = finest.masked_fill(~mask, 0).sum(dim=(1, 2), keepdim=True) / count
    residual = (finest - center).abs().mean(dim=-1)
    return (valid_minmax(residual, valid, inclusive=True) * 15).round() / 15


def release_risk(risk, logits, valid):
    """Eq. (20), evaluated only on valid cells."""
    top = risk.masked_fill(~valid[..., None], -torch.inf).flatten(1).topk(20, dim=1).values
    count = (valid.sum(dim=1) * risk.shape[-1]).clamp(1, 20)
    score = top.masked_fill(~top.isfinite(), 0).sum(dim=1) / count
    return score * logits.softmax(dim=1).amax(dim=1)


def release_thresholds(validation_risk):
    values = np.asarray(validation_risk, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Release calibration requires finite validation scores.")
    return np.quantile(values, (0.33, 0.66), method="linear").tolist()


def risk_tiers(risks, thresholds):
    lower, upper = thresholds
    if not 0 <= lower <= upper <= 1:
        raise ValueError("Release thresholds must be ordered and within [0, 1].")
    return np.searchsorted((lower, upper), risks, side="right")


def summaries(evidence, valid):
    valid = np.asarray(valid, dtype=bool)
    evidence = np.asarray(evidence, dtype=float)
    zone = evidence[valid].sum(axis=0)
    if zone.sum() < 1e-8:
        zone = np.ones(4)
    windows = evidence.mean(axis=-1).reshape(3, 10)
    mask = valid.reshape(3, 10)
    counts = mask.sum(axis=1)
    active = counts > 0
    temporal = (windows * mask).sum(axis=1) / np.maximum(counts, 1)
    if temporal.sum() < 1e-8:
        temporal = active.astype(float)
    return zone / zone.sum(), temporal / max(temporal.sum(), 1e-8), active


def round_zone_weights(weights):
    # Keep the paper's first-three rounding whenever the last weight is feasible.
    cents = np.array([int(round(round(float(x), 2) * 100)) for x in weights[:3]])
    if cents.sum() > 100:
        excess = cents - weights[:3] * 100
        for index in np.argsort(-excess, kind="stable")[:int(cents.sum() - 100)]:
            cents[index] -= 1
    return [*list(cents / 100), (100 - int(cents.sum())) / 100]


def release_payload(evidence, valid, tier, model_seed, sequence_id):
    """The public payload contains only fields permitted by the selected tier."""
    if tier == 2 or not np.any(valid):
        return {"risk_flag": 2, "disclosure_status": "high_risk_nonlocalized_audit_only"}
    if tier not in (0, 1):
        raise ValueError("Expected tier 0, 1, or 2.")

    zone, temporal, active = summaries(evidence, valid)
    # Identical granularity shares draws across policies for the same sequence.
    tag = "coarse" if tier == 0 else "restricted"
    digest = hashlib.sha256(f"{model_seed}:{sequence_id}:{tag}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:4], "big"))
    sigma = 0.035 if tier == 0 else 0.0875

    noisy_zone = np.clip(zone + rng.normal(0, sigma, size=zone.size), 0, 1)
    zone = noisy_zone / noisy_zone.sum() if noisy_zone.sum() >= 1e-8 else np.full(4, 0.25)
    noisy_time = np.zeros(3)
    noisy_time[active] = np.clip(
        temporal[active] + rng.normal(0, sigma, size=int(active.sum())), 0, 1,
    )
    if noisy_time.sum() >= 1e-8:
        temporal = noisy_time / noisy_time.sum()
    order = sorted(np.flatnonzero(active), key=lambda index: (-temporal[index], index))

    if tier == 1:
        return {
            "risk_flag": 1,
            "disclosure_status": "localized_restricted",
            "dominant_zone": ZONES[int(zone.argmax())],
            "dominant_interval": WINDOWS[order[0]],
        }
    chosen = order[:2] if len(order) > 1 and temporal[order[1]] >= 0.28 else order[:1]
    return {
        "risk_flag": 0,
        "disclosure_status": "localized_coarse",
        "zone_weights": dict(zip(ZONES, map(float, round_zone_weights(zone)))),
        "temporal_intervals": [WINDOWS[index] for index in sorted(chosen)],
    }
