from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from models.explanation_release import local_evidence, raw_evidence, release_risk
from models.inversion_decoder import gei_target
from models.krtp import pack_codes


@dataclass
class EncodedSequences:
    templates: torch.Tensor
    packed: torch.Tensor
    release_scores: np.ndarray
    evidence: np.ndarray
    valid: np.ndarray
    gei: torch.Tensor
    quantization: dict
    backbone_embeddings: torch.Tensor = None
    raw_evidence: np.ndarray = None


@torch.no_grad()
def collect_encodings(
    model, loader, device, key, *, details=False, packed_codes=False, gei=False, backbone_embedding=False, risk_mode=None,
):
    templates, packed, scores = [], [], []
    evidence, raw_ev, mask, images, unprotected = [], [], [], [], []
    quantization = {}
    for batch in loader:
        x = batch["silhouettes"].to(device, dtype=torch.float32, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        result = model.enroll(
            x, valid, key, batch["sequence_id"], with_explanation=details, risk_mode=risk_mode,
        )
        templates.append(result.template.cpu())
        if backbone_embedding:
            unprotected.append(result.backbone.embedding.cpu())
        if details:
            scores.append(release_risk(result.risk, result.backbone.logits, valid).cpu().numpy())
            evidence.append(local_evidence(result.sanitized, valid).cpu().numpy())
            raw_ev.append(raw_evidence(
                result.backbone.reliability, result.backbone.attention, result.contribution, valid,
            ).cpu().numpy())
            mask.append(valid.cpu().numpy())
        if packed_codes and result.codes is not None:
            packed.append(pack_codes(result.codes, model.bits).cpu())
        for name, metric in result.quantization.items():
            quantization.setdefault(name, []).append(metric.cpu())
        if gei:
            images.append(gei_target(x).cpu())
    if not templates:
        raise ValueError("The evaluation split contains no sequences.")
    return EncodedSequences(
        torch.cat(templates), torch.cat(packed) if packed else None,
        np.concatenate(scores) if scores else None,
        np.concatenate(evidence) if evidence else None,
        np.concatenate(mask) if mask else None,
        torch.cat(images) if images else None,
        {name: float(torch.cat(values).mean()) for name, values in quantization.items()},
        torch.cat(unprotected) if unprotected else None,
        np.concatenate(raw_ev) if raw_ev else None,
    )


def similarity(probe, gallery, mode):
    if mode == "hamming":
        return 1 - torch.cdist(probe, gallery, p=1) / probe.shape[-1]
    if mode == "cosine":
        return F.normalize(probe, dim=1) @ F.normalize(gallery, dim=1).T
    raise ValueError(f"Unknown similarity measure: {mode}")


def match_same_domain(probe, gallery, probe_key, gallery_key, mode="cosine"):
    if probe_key.fingerprint != gallery_key.fingerprint:
        raise ValueError("Recognition requires a shared active protection domain.")
    return similarity(probe, gallery, mode)


@torch.no_grad()
def cross_view_rank(probe, probe_rows, gallery, gallery_rows, device, *, mode="cosine", ranks=(1, 5)):
    """Rank identities within each gallery view and macro-average off-diagonal pairs."""
    if not probe_rows or not gallery_rows or len(probe) != len(probe_rows) or len(gallery) != len(gallery_rows):
        raise ValueError("Recognition needs corresponding probe and gallery observations.")
    subject_index = {p: i for i, p in enumerate(sorted({row.subject for row in gallery_rows + probe_rows}))}
    conditions = sorted({row.condition for row in probe_rows})
    gallery_views = sorted({row.view for row in gallery_rows})
    results = {}
    for condition in conditions:
        probe_views = sorted({row.view for row in probe_rows if row.condition == condition})
        values = []
        matrix = {}
        for view in probe_views:
            p_indices = [i for i, row in enumerate(probe_rows) if row.view == view and row.condition == condition]
            p_ids = torch.tensor([subject_index[probe_rows[i].subject] for i in p_indices], device=device)
            by_gallery_view = []
            matrix[view] = {}
            for g_view in gallery_views:
                if view == g_view:
                    continue
                g_indices = [i for i, row in enumerate(gallery_rows) if row.view == g_view]
                g_ids = torch.tensor([subject_index[gallery_rows[i].subject] for i in g_indices], device=device)
                candidates = g_ids.unique()
                gallery_view = gallery[g_indices].to(device)
                count = torch.zeros(len(ranks), device=device)
                for offset in range(0, len(p_indices), 256):
                    ids = p_ids[offset:offset + 256]
                    probe_view = probe[p_indices[offset:offset + 256]].to(device)
                    scores = similarity(probe_view, gallery_view, mode)
                    best = scores.new_full((len(scores), len(subject_index)), -torch.inf)
                    best.scatter_reduce_(1, g_ids.expand_as(scores), scores, reduce="amax")
                    neighbors = candidates[best[:, candidates].topk(min(max(ranks), len(candidates))).indices]
                    for index, rank in enumerate(ranks):
                        count[index] += (neighbors[:, :rank] == ids[:, None]).any(dim=1).sum()
                view_pair = (count / len(p_indices)).cpu().numpy()
                by_gallery_view.append(view_pair)
                matrix[view][g_view] = {
                    f"rank{rank}_pct": float(rate * 100) for rank, rate in zip(ranks, view_pair)
                }
            if by_gallery_view:
                values.append(np.mean(by_gallery_view, axis=0))
        if values:
            results[condition] = {
                f"rank{rank}_pct": float(rate * 100) for rank, rate in zip(ranks, np.mean(values, axis=0))
            }
            results[condition]["view_pairs"] = matrix
    if not results:
        raise ValueError("No off-diagonal gallery/probe view comparisons are available.")
    summary = {
        f"rank{r}_pct": float(np.mean([items[f"rank{r}_pct"] for items in results.values()]))
        for r in ranks
    }
    summary["conditions"] = results
    return summary


def recognition_report(templates, rows, device, mode):
    gallery = [i for i, row in enumerate(rows) if row.recognition_role == "gallery"]
    probes = [i for i, row in enumerate(rows) if row.recognition_role == "probe"]
    return cross_view_rank(
        templates[probes], [rows[i] for i in probes], templates[gallery],
        [rows[i] for i in gallery], device, mode=mode,
    )
