import torch


def gradient_contribution(logits, local, targets=None):
    """Eq. (5), using the true class in training or the top logit at inference."""
    if targets is None:
        objective = logits.max(dim=-1).values
    else:
        objective = logits.gather(1, targets[:, None]).squeeze(1)
    (gradient,) = torch.autograd.grad(objective.sum(), local, retain_graph=targets is not None)
    return (gradient * local.detach()).abs().sum(dim=-1)


def attribution_score(logits, mode):
    if mode == "max":
        return logits.max(dim=1).values
    if mode == "centered":
        return logits.max(dim=1).values - logits.mean(dim=1)
    if mode == "margin" and logits.shape[1] > 1:
        top = logits.topk(2, dim=1).values
        return top[:, 0] - top[:, 1]
    raise ValueError("Attribution mode must be max, centered, or margin (two classes required).")
