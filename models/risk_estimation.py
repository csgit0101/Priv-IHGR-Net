import torch

from .sgra import LEVELS


def valid_minmax(values, valid, *, inclusive=False):
    """Normalize each sample over all valid time/strip cells."""
    mask = valid[..., None].expand_as(values)
    low = values.masked_fill(~mask, torch.inf).amin(dim=(1, 2), keepdim=True)
    high = values.masked_fill(~mask, -torch.inf).amax(dim=(1, 2), keepdim=True)
    span = high - low
    usable = span >= 1e-8 if inclusive else span > 1e-8
    center = torch.where(usable, low, 0.0)
    scale = torch.where(usable, span, 1.0)
    return torch.where(mask & usable, (values - center) / scale, 0.0)


def risk_map(reliability, attention, contribution, valid, mode="R-PROD", generators=None):
    """Eq. (6) and the nine masks in Appendix S6."""
    reliability = reliability.detach()
    attention = attention.detach()[..., None].expand_as(reliability)
    contribution = contribution.detach()
    factors = {
        "R-W": reliability, "R-A": attention, "R-C": contribution,
        "R-WA": reliability * attention,
        "R-PROD": reliability * attention * contribution,
    }
    if mode in factors:
        return valid_minmax(factors[mode], valid)
    if mode in ("R-ADD", "R-MAX"):
        mask = valid[..., None]
        count = valid.sum(dim=1)[:, None, None].clamp_min(1) * reliability.shape[-1]
        scaled = []
        for factor in (reliability, attention, contribution):
            mean = factor.masked_fill(~mask, 0).sum(dim=(1, 2), keepdim=True) / count
            scaled.append(factor / (mean + 1e-8))
        stacked = torch.stack(scaled)
        fused = stacked.sum(dim=0) if mode == "R-ADD" else stacked.amax(dim=0)
        return valid_minmax(fused, valid)
    if mode not in ("R-SHUF", "R-UNI"):
        raise ValueError(f"Unknown risk mask: {mode}")
    product = valid_minmax(factors["R-PROD"], valid)
    if mode == "R-UNI":
        denominator = valid.sum(1)[:, None, None].clamp_min(1)
        for level in LEVELS:
            region = product[:, :, level]
            mean = region.sum(dim=(1, 2), keepdim=True) / (denominator * region.shape[-1])
            product[:, :, level] = mean * valid[..., None]
        return product
    for i, series in enumerate(product):
        for level in LEVELS:
            region = series[valid[i], level]
            generator = None if generators is None else generators[i]
            order = torch.randperm(region.numel(), device=product.device, generator=generator)
            series[valid[i], level] = region.reshape(-1)[order].reshape_as(region)
    return product
