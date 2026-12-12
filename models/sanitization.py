import torch


def feature_noise(local, generators=None):
    if generators is None:
        return torch.randn_like(local)
    return torch.stack([
        torch.randn(value.shape, dtype=value.dtype, device=value.device, generator=generator)
        for value, generator in zip(local, generators)
    ])


def sanitize(local, risk, valid, gamma=0.30, noise_scale=0.05, noise=None):
    """Eq. (8) with per-sequence population standard deviation."""
    mask = valid[..., None, None]
    local = local.masked_fill(~mask, 0)
    priority = risk.detach()[..., None]
    spread = local.std(dim=(1, 2, 3), correction=0, keepdim=True)
    if noise is None:
        noise = torch.randn_like(local)
    cleaned = (1 - gamma * priority) * local + noise_scale * spread * priority * noise
    return cleaned.masked_fill(~mask, 0)


def sanitization_loss(local, cleaned, risk):
    """Equations (9) through (11), normalized by the common padded feature size."""
    weight = risk.detach()[..., None]
    high = (weight * cleaned.square()).mean()
    low = ((1 - weight) * (cleaned - local).square()).mean()
    return high + 0.5 * low
