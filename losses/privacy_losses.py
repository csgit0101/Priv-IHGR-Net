from torch.nn import functional as F

from models.sanitization import sanitization_loss
from utils.metrics import ssim

from .recognition import batch_hard_triplet, sparsity_loss


def inversion_loss(predicted, target):
    return F.l1_loss(predicted, target) + 0.5 * (1 - ssim(predicted, target).mean())


def protector_loss(main, alternate, labels, valid, prediction, gei, cfg):
    recog = F.cross_entropy(main.logits, labels)
    if main.logits is not main.backbone.logits:
        # Train the unprotected attribution head from scratch alongside the recognition head.
        recog = 0.5 * (recog + F.cross_entropy(main.backbone.logits, labels))
    recog = recog + batch_hard_triplet(main.template, labels, cfg["margin"])
    sparse = sparsity_loss(main.backbone.reliability, main.backbone.attention, valid)
    terms = {"recognition": recog, "sparse": sparse}
    loss = recog + cfg["sparse_weight"] * sparse
    if main.sanitized is not main.backbone.local and cfg["variant"] in ("full", "pgfs"):
        terms["sanitization"] = sanitization_loss(main.backbone.local, main.sanitized, main.risk)
        loss = loss + cfg["san_weight"] * terms["sanitization"]
    if alternate is not None:
        cosine = F.cosine_similarity(main.template, alternate.template, dim=-1)
        terms["unlink"] = F.relu(cosine - cfg["unlink_margin"]).mean()
        loss = loss + cfg["unlink_weight"] * terms["unlink"]
    if prediction is not None:
        terms["inversion"] = inversion_loss(prediction, gei)
        loss = loss + cfg["inversion_weight"] * terms["inversion"]
    return loss, terms
