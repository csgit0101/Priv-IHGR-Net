import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.manifest import SilhouetteDataset, class_mapping, manifest_digest, read_manifest
from datasets.sampler import IdentityBatchSampler
from evaluation.recognition import collect_encodings, recognition_report
from losses.privacy_losses import inversion_loss, protector_loss
from models.explanation_release import release_thresholds
from models.ihgr_net import load_backbone_checkpoint
from models.inversion_decoder import GEIDecoder, gei_target
from models.priv_ihgr_net import PrivIHGRNet, VARIANTS
from utils.domains import domain_plan
from utils.reproducibility import (
    ROOT, json_write, load_config, read_checkpoint, save_checkpoint, seed_everything, select_cuda,
)


def evaluation_loader(dataset, cfg, device=None):
    pin = (device.type == "cuda") if device is not None else torch.cuda.is_available()
    return DataLoader(
        dataset, batch_size=cfg["eval_batch_size"], num_workers=cfg["workers"],
        pin_memory=pin, persistent_workers=cfg["workers"] > 0,
    )


def data_splits(cfg, manifest):
    rows = read_manifest(manifest, cfg["dataset"])
    labels = class_mapping(rows)
    fit = SilhouetteDataset((row for row in rows if row.split == "fit"), labels)
    val = SilhouetteDataset(row for row in rows if row.split == "val")
    if len(labels) < 2 or not len(val):
        raise ValueError("Training needs at least two fitting identities and a validation partition.")
    return fit, val, labels


def _inspect_gradients(parameters):
    """Verify all parameter gradients are finite and compute their total L2 norm."""
    sq_sum = 0.0
    for param in parameters:
        grad = param.grad
        if grad is None:
            continue
        if not torch.isfinite(grad).all():
            return False, float("nan")
        sq_sum += float(grad.detach().float().pow(2).sum().item())
    return True, math.sqrt(sq_sum)


@torch.no_grad()
def validation_decoder_loss(model, decoder, loader, device, key):
    model.eval()
    decoder.eval()
    total, count = 0.0, 0
    for batch in loader:
        x = batch["silhouettes"].to(device, dtype=torch.float32, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        encoded = model.enroll(x, valid, key, batch["sequence_id"], with_explanation=False)
        loss = inversion_loss(decoder(encoded.template), gei_target(x))
        total += float(loss.item()) * len(x)
        count += len(x)
    return total / max(count, 1)


def train_epoch(model, decoder, loader, optimizer, decoder_optimizer, cfg, device, epoch, keys):
    model.train()
    if decoder is not None:
        decoder.train()
    warmup = decoder is not None and epoch < cfg["warmup_epochs"]
    total_loss = 0.0
    finite_steps = 0
    outer_iterations = 0
    nonfinite_losses = 0
    nonfinite_gradients = 0
    skipped_updates = 0
    grad_norms = []

    for number, batch in enumerate(loader):
        outer_iterations += 1
        x = batch["silhouettes"].to(device, dtype=torch.float32, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)
        ids = batch["sequence_id"]
        selected = (number + epoch) % len(keys)
        primary, alternate = keys[selected], keys[(selected + 1) % len(keys)]
        with torch.set_grad_enabled(not warmup):
            result = model(x, valid, primary, ids, y)
        gei = gei_target(x)
        if decoder is not None:
            decoder_optimizer.zero_grad(set_to_none=True)
            decoder_loss = inversion_loss(decoder(result.template.detach()), gei)
            if not torch.isfinite(decoder_loss):
                nonfinite_losses += 1
                skipped_updates += 1
                if warmup:
                    continue
            else:
                decoder_loss.backward()
                dec_finite, _ = _inspect_gradients(decoder.parameters())
                if dec_finite:
                    decoder_optimizer.step()
                    if warmup:
                        total_loss += float(decoder_loss.detach().item())
                        finite_steps += 1
                else:
                    nonfinite_gradients += 1
                    skipped_updates += 1
                    decoder_optimizer.zero_grad(set_to_none=True)
                if warmup:
                    continue

        if decoder is not None:
            decoder.requires_grad_(False)
        try:
            optimizer.zero_grad(set_to_none=True)
            other = None
            if model.has_unlink:
                # Encode the same authorized observation under a second training domain.
                other = model.protect(result.backbone, result.contribution, valid, alternate, ids, training=True)
            reconstruction = decoder(result.template) if decoder is not None else None
            loss, _ = protector_loss(result, other, y, valid, reconstruction, gei, cfg)
            if not torch.isfinite(loss):
                nonfinite_losses += 1
                skipped_updates += 1
                continue
            loss.backward()
            prot_finite, gnorm = _inspect_gradients(model.parameters())
            if not prot_finite:
                nonfinite_gradients += 1
                skipped_updates += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            grad_norms.append(gnorm)
            total_loss += float(loss.detach().item())
            finite_steps += 1
        finally:
            if decoder is not None:
                decoder.requires_grad_(True)

    return {
        "loss": total_loss / finite_steps if finite_steps else float("nan"),
        "outer_iterations": outer_iterations,
        "nonfinite_losses": nonfinite_losses,
        "nonfinite_gradients": nonfinite_gradients,
        "skipped_updates": skipped_updates,
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
        "warmup": warmup,
    }


def fit_experiment(
    cfg, manifest, output, device, *, domains=None, resume=None, backbone_checkpoint=None, backbone_key_map=None,
):
    seed_everything(cfg["seed"])
    fit, val, labels = data_splits(cfg, manifest)
    sampler = IdentityBatchSampler(
        [row.subject for row in fit.rows],
        cfg["identities_per_batch"], cfg["observations_per_identity"], cfg["seed"], cfg.get("steps_per_epoch"),
    )
    loader = DataLoader(
        fit, batch_sampler=sampler, num_workers=cfg["workers"], pin_memory=device.type == "cuda",
        persistent_workers=cfg["workers"] > 0,
    )
    validation = evaluation_loader(val, cfg, device)
    model = PrivIHGRNet(len(labels), cfg).to(device)
    if model.variant == "biohash":
        raise ValueError("BioHashing uses a frozen IHGR checkpoint. Run evaluate.py --variant biohash.")
    if model.has_inversion and cfg["warmup_epochs"] >= cfg["epochs"]:
        raise ValueError("Train the protector for at least one epoch after decoder warm-up.")
    eval_interval = int(cfg.get("eval_interval", 5))
    if eval_interval < 1:
        raise ValueError("Validation interval (eval_interval) must be at least 1.")

    plan = domain_plan(domains, model.requires_domain)
    enrollment = plan.enrollment() if model.requires_domain else None
    training_keys = (
        plan.training(2 if model.has_unlink else 1) if model.krtp is not None else [enrollment]
    )
    provenance = {
        "fit_manifest_sha256": manifest_digest(fit.rows),
        "validation_manifest_sha256": manifest_digest(val.rows),
        "enrollment_domain_fingerprint": enrollment.fingerprint if enrollment is not None else None,
        "training_domain_fingerprints": [key.fingerprint for key in training_keys if key is not None],
    }
    decoder = GEIDecoder(model.output_dim).to(device) if model.has_inversion else None
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    decoder_optimizer = (
        torch.optim.Adam(decoder.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        if decoder is not None else None
    )
    start, best, best_epoch = 0, -math.inf, None
    stability = {
        "outer_iterations": 0,
        "nonfinite_losses": 0,
        "nonfinite_gradients": 0,
        "skipped_updates": 0,
        "evaluated_epochs": [],
        "late_decoder_val_losses": [],
    }
    if backbone_checkpoint is not None:
        load_backbone_checkpoint(
            model.backbone, backbone_checkpoint, dataset=cfg["dataset"], labels=labels, key_map=backbone_key_map,
        )
    if resume is not None:
        old = read_checkpoint(resume)
        ignored = ("epochs", "workers", "eval_batch_size", "eval_interval")
        if old.get("provenance") != provenance or old["labels"] != labels or any(
            old["config"].get(k) != v for k, v in cfg.items() if k not in ignored
        ):
            raise ValueError("Resume requires the checkpoint's model, manifest, domain, and optimizer settings.")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        if decoder is not None:
            decoder.load_state_dict(old["decoder"])
            decoder_optimizer.load_state_dict(old["decoder_optimizer"])
        start, best = old["epoch"], -math.inf if old["best"] is None else old["best"]
        best_epoch = old.get("best_epoch")
        if isinstance(old.get("stability"), dict):
            stability.update(old["stability"])
        torch.set_rng_state(old["torch_rng"])
        if device.type == "cuda" and old.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(old["cuda_rng"], device)

    output = Path(output)
    best_file = output / "best.pt"
    have_best = False
    if resume is not None:
        previous_best = resume if old["selected"] else resume.with_name("best.pt")
        if previous_best.is_file():
            previous = old if previous_best == resume else read_checkpoint(previous_best)
            ignored = ("epochs", "workers", "eval_batch_size", "eval_interval")
            if (
                previous["selected"] and previous["epoch"] <= start and previous["best"] == best
                and previous.get("provenance") == provenance and previous["labels"] == labels
                and all(previous["config"].get(k) == v for k, v in cfg.items() if k not in ignored)
            ):
                if previous_best.resolve() != best_file.resolve():
                    save_checkpoint(best_file, previous)
                have_best = True
                best_epoch = previous["epoch"]
    if start >= cfg["epochs"]:
        if have_best:
            return best_file
        raise ValueError("A completed run requires its selected checkpoint.")
    if not have_best:
        best = -math.inf

    late_start = max(cfg["warmup_epochs"], cfg["epochs"] - 10)
    last_thresholds = old.get("thresholds") if resume is not None else None
    for epoch in range(start, cfg["epochs"]):
        sampler.epoch = epoch
        reductions = sum(epoch >= milestone for milestone in cfg["milestones"])
        for group in optimizer.param_groups:
            group["lr"] = cfg["learning_rate"] * 0.1**reductions
        stats = train_epoch(model, decoder, loader, optimizer, decoder_optimizer, cfg, device, epoch, training_keys)
        stability["outer_iterations"] += stats["outer_iterations"]
        stability["nonfinite_losses"] += stats["nonfinite_losses"]
        stability["nonfinite_gradients"] += stats["nonfinite_gradients"]
        stability["skipped_updates"] += stats["skipped_updates"]

        if decoder is not None and epoch >= late_start:
            val_dec = validation_decoder_loss(model, decoder, validation, device, enrollment)
            stability["late_decoder_val_losses"].append(float(val_dec))

        should_validate = ((epoch + 1) % eval_interval == 0) or (epoch + 1 == cfg["epochs"])
        rank1, report, selected = None, None, False
        if should_validate:
            model.eval()
            has_gate = model.variant == "full"
            evaluation = collect_encodings(model, validation, device, enrollment, details=has_gate)
            report = recognition_report(evaluation.templates, val.rows, device, "cosine")
            rank1 = report["rank1_pct"]
            stability["evaluated_epochs"].append(epoch + 1)
            last_thresholds = release_thresholds(evaluation.release_scores) if has_gate else None
            selected = (decoder is None or epoch >= cfg["warmup_epochs"]) and rank1 > best
            if selected:
                best = rank1
                best_epoch = epoch + 1

        checkpoint = {
            "format": 1, "epoch": epoch + 1, "best": best if math.isfinite(best) else None,
            "best_epoch": best_epoch, "selected": selected, "config": cfg, "labels": labels,
            "provenance": provenance, "stability": stability,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "decoder": decoder.state_dict() if decoder is not None else None,
            "decoder_optimizer": decoder_optimizer.state_dict() if decoder is not None else None,
            "thresholds": last_thresholds,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        save_checkpoint(output / "last.pt", checkpoint)
        if selected:
            save_checkpoint(best_file, checkpoint)
            have_best = True
            json_write(output / "validation.json", report)
        val_text = f"validation Rank-1 {rank1:.2f}%" if rank1 is not None else "validation skipped (cadence)"
        print(
            f"Epoch {epoch + 1}/{cfg['epochs']}  loss {stats['loss']:.4f}  {val_text}  "
            f"skipped {stats['skipped_updates']}",
            flush=True,
        )

    late_losses = stability["late_decoder_val_losses"]
    summary = {
        "dataset": cfg["dataset"], "variant": model.variant, "seed": cfg["seed"],
        "epochs": cfg["epochs"], "warmup_epochs": cfg["warmup_epochs"], "eval_interval": eval_interval,
        "best_epoch": best_epoch, "best_validation_rank1_pct": best if math.isfinite(best) else None,
        "outer_iterations": stability["outer_iterations"],
        "nonfinite_losses": stability["nonfinite_losses"],
        "nonfinite_gradients": stability["nonfinite_gradients"],
        "skipped_updates": stability["skipped_updates"],
        "evaluated_epochs": stability["evaluated_epochs"],
        "late_decoder_val_loss_mean": float(np.mean(late_losses)) if late_losses else None,
        "late_decoder_val_loss_sd": float(np.std(late_losses, ddof=1)) if len(late_losses) > 1 else None,
    }
    json_write(output / "training_summary.json", summary)
    return best_file if have_best else output / "last.pt"


def main():
    parser = argparse.ArgumentParser(description="Train Priv-IHGR-Net on Linux with CUDA.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/casia_b.yaml")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--domains", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/casia-b"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--risk-mask", choices=list(load_config(ROOT / "configs/ablation.yaml")))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--backbone-checkpoint", type=Path)
    parser.add_argument("--backbone-key-map", type=Path)
    args = parser.parse_args()

    if args.resume and args.backbone_checkpoint:
        parser.error("Specify --resume or --backbone-checkpoint.")
    if args.backbone_key_map and not args.backbone_checkpoint:
        parser.error("--backbone-key-map requires --backbone-checkpoint.")
    cfg = read_checkpoint(args.resume)["config"].copy() if args.resume else load_config(args.config)
    if args.risk_mask:
        cfg["risk"] = args.risk_mask
        cfg["gamma"] = load_config(ROOT / "configs/ablation.yaml")[args.risk_mask]
    for key in ("seed", "variant", "epochs", "eval_interval", "warmup_epochs", "gamma"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if cfg["epochs"] < 1 or cfg["warmup_epochs"] < 0 or cfg.get("eval_interval", 5) < 1 or not 0 <= cfg["gamma"] <= 1:
        parser.error("Specify positive epochs/eval-interval, nonnegative warm-up, and a gamma between 0 and 1.")
    device = select_cuda(args.device)
    checkpoint = fit_experiment(
        cfg, args.manifest, args.output, device, domains=args.domains,
        resume=args.resume, backbone_checkpoint=args.backbone_checkpoint, backbone_key_map=args.backbone_key_map,
    )
    print(checkpoint)


if __name__ == "__main__":
    main()
