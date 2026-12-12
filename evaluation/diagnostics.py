import hashlib
import time

import numpy as np
import torch

from models.attribution import attribution_score
from models.explanation_release import local_evidence, release_payload, release_risk, risk_tiers
from utils.visualization import local_deviation, save_local_case

from .recognition import cross_view_rank, similarity


@torch.no_grad()
def local_cases(model, dataset, device, key, output, indices):
    if not model.has_pgfs:
        raise ValueError("Local protection diagnostics require a PGFS model.")
    for position, index in enumerate(indices, start=1):
        item = dataset[index]
        x = item["silhouettes"].unsqueeze(0).to(device, dtype=torch.float32)
        valid = item["valid"].unsqueeze(0).to(device)
        identifiers = [item["sequence_id"]]
        evidence, contribution = model.encode(x, valid)
        aligned, shuffled = (
            model.protect(evidence, contribution, valid, key, identifiers, risk_mode=mode)
            for mode in ("R-PROD", "R-SHUF")
        )
        deviations = [
            local_deviation(result.sanitized, evidence.local, valid)[0].cpu().numpy()
            for result in (aligned, shuffled)
        ]
        save_local_case(
            output / f"local-{position:02d}.npz", identifiers[0], x[0].cpu().numpy(),
            valid[0].cpu().numpy(), aligned.risk[0].cpu().numpy(), shuffled.risk[0].cpu().numpy(),
            evidence.reliability[0].cpu().numpy(), contribution[0].cpu().numpy(), *deviations,
        )


def deletion_masks(priorities, valid, fractions, seed, ids):
    flat = priorities.flatten(1)
    valid_flat = valid[..., None].expand_as(priorities).flatten(1)
    draws = []
    for identifier in ids:
        digest = hashlib.sha256(f"deletion/{seed}/{identifier}".encode()).digest()
        generator = torch.Generator(device=flat.device).manual_seed(int.from_bytes(digest[:8], "big"))
        draws.append(torch.rand(flat.shape[1], device=flat.device, generator=generator))
    random = torch.stack(draws)
    orders = {
        order: scores.masked_fill(~valid_flat, -torch.inf).argsort(dim=1, descending=True, stable=True)
        for order, scores in (("top", flat), ("bottom", -flat), ("random", random))
    }
    for fraction in fractions:
        count = (valid_flat.sum(dim=1) * fraction).round().long()
        for order, index in orders.items():
            removal = torch.zeros_like(valid_flat).scatter(
                1, index, torch.arange(flat.shape[1], device=flat.device)[None, :] < count[:, None],
            )
            yield fraction, order, removal.reshape_as(priorities)


@torch.no_grad()
def deletion_audit(model, loader, device, seed, target="max"):
    rows = loader.dataset.rows
    gallery_ids = [i for i, row in enumerate(rows) if row.recognition_role == "gallery"]
    probe_ids = [i for i, row in enumerate(rows) if row.recognition_role == "probe"]
    gallery_rows, probe_rows = [rows[i] for i in gallery_ids], [rows[i] for i in probe_ids]
    source = []
    features, energy = {}, {}
    for batch in loader:
        x = batch["silhouettes"].to(device, dtype=torch.float32)
        mask = batch["valid"].to(device)
        with torch.enable_grad():
            raw = model.backbone(x, mask)
            score = attribution_score(raw.logits, target)
            (gradient,) = torch.autograd.grad(score.sum(), raw.local)
        local = raw.local.detach()
        priorities = (gradient * local).abs().sum(dim=-1)
        source.append(raw.embedding.detach().cpu())
        cell_energy = local.square().sum(dim=-1)
        total = cell_energy.sum(dim=(1, 2)).clamp_min(1e-8)
        for fraction, order, removal in deletion_masks(priorities, mask, (0.10, 0.20), seed, batch["sequence_id"]):
            slot = f"{fraction:.2f}/{order}"
            modified = local.masked_fill(removal[..., None], 0)
            features.setdefault(slot, []).append(model.backbone.ska.pool(modified, raw.attention).cpu())
            energy.setdefault(slot, []).append(((removal * cell_energy).sum(dim=(1, 2)) / total).cpu())
    source = torch.cat(source)
    gallery = source[gallery_ids]
    clean = cross_view_rank(source[probe_ids], probe_rows, gallery, gallery_rows, device)
    report = {"target": target, "clean_rank1_pct": clean["rank1_pct"], "deletions": {}}
    for slot, chunks in features.items():
        perturbed = torch.cat(chunks)[probe_ids]
        metrics = cross_view_rank(perturbed, probe_rows, gallery, gallery_rows, device)
        report["deletions"][slot] = {
            "rank1_pct": metrics["rank1_pct"], "removed_energy_fraction": float(torch.cat(energy[slot])[probe_ids].mean()),
        }
    return report


@torch.no_grad()
def latency_audit(model, dataset, device, key, seed, thresholds, template_gallery, indices):
    warmup = 30
    if len(indices) <= warmup or not len(template_gallery):
        raise ValueError("Latency measurement needs 30 warm-up observations, timed observations, and a gallery.")
    gallery = template_gallery.to(device)
    mode = "hamming" if model.variant == "biohash" else "cosine"

    def load(index):
        item = dataset[index]
        x = item["silhouettes"].unsqueeze(0).to(device, dtype=torch.float32)
        valid = item["valid"].unsqueeze(0).to(device)
        return x, valid, [item["sequence_id"]]

    def run(workflow, x, valid, ids):
        encoded = model.enroll(x, valid, key, ids, with_explanation=workflow == "probe_explanation")
        if workflow != "enrollment":
            similarity(encoded.template, gallery, mode).argmax(dim=1)
        if workflow == "probe_explanation":
            score = release_risk(encoded.risk, encoded.backbone.logits, valid).cpu().numpy()
            q = local_evidence(encoded.sanitized, valid)[0].cpu().numpy()
            tier = risk_tiers(score, thresholds)[0]
            release_payload(q, valid[0].cpu().numpy(), tier, seed, ids[0])

    report = {}
    workflows = ["enrollment", "probe"]
    if model.variant == "full":
        if thresholds is None:
            raise ValueError("Adaptive disclosure requires validation thresholds in the checkpoint.")
        workflows.append("probe_explanation")
    for workflow in workflows:
        for index in indices[:warmup]:
            run(workflow, *load(index))
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times = []
        for index in indices[warmup:]:
            inputs = load(index)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            run(workflow, *inputs)
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - start) * 1000)
        report[workflow] = {
            "mean_ms": float(np.mean(times)), "p50_ms": float(np.quantile(times, 0.50)),
            "p95_ms": float(np.quantile(times, 0.95)), "peak_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "warmup_observations": warmup, "timed_observations": len(times),
        }
    return report
