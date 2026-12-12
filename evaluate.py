import argparse
import json
from pathlib import Path

import numpy as np
import torch

from datasets.manifest import SilhouetteDataset, manifest_digest, read_manifest
from evaluation.explanation import evaluate_policies, retention
from evaluation.recognition import collect_encodings, recognition_report
from models.priv_ihgr_net import PrivIHGRNet
from train import evaluation_loader
from utils.domains import domain_plan
from utils.reproducibility import json_write, read_checkpoint, select_cuda


def load_model(checkpoint, device, variant=None):
    stored = read_checkpoint(checkpoint)
    cfg = stored["config"].copy()
    if variant == "biohash":
        if cfg["variant"] != "ihgr":
            raise ValueError("BioHashing uses an unprotected IHGR checkpoint.")
        cfg["variant"] = variant
    model = PrivIHGRNet(len(stored["labels"]), cfg).to(device)
    model.load_state_dict(stored["model"])
    return model.eval(), cfg, stored["thresholds"]


def evaluation_dataset(cfg, manifest, split):
    return SilhouetteDataset(row for row in read_manifest(manifest, cfg["dataset"]) if row.split == split)


def export_observations(path, observations, rows, model, key, policies):
    """Export the reported representation and the corresponding public policy payload."""
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "templates.npz", template=observations.templates.numpy(),
        sequence_id=np.asarray([row.sequence_id for row in rows]),
        subject=np.asarray([row.subject for row in rows]),
        view=np.asarray([row.view for row in rows]),
        sequence=np.asarray([row.sequence for row in rows]),
        role=np.asarray([row.recognition_role for row in rows]),
        domain_fingerprint=key.fingerprint if key is not None else "", bits=model.bits, **(
            {"packed": observations.packed.numpy()} if observations.packed is not None else {}
        ),
    )
    policy = {"full": "Adaptive", "pgfs": "Coarse"}.get(model.variant)
    if policy is not None:
        with (destination / "released.jsonl").open("w", encoding="utf-8") as stream:
            for row, payload in zip(rows, policies[policy]):
                stream.write(json.dumps({"sequence_id": row.sequence_id, **payload}, ensure_ascii=False) + "\n")


def evaluate_checkpoint(
    checkpoint, manifest, split, device, *, domains=None, variant=None, output=None, export=None, risk_mask=None,
):
    model, cfg, thresholds = load_model(checkpoint, device, variant)
    data = evaluation_dataset(cfg, manifest, split)
    plan = domain_plan(domains, model.requires_domain)
    key = plan.enrollment() if model.requires_domain else None
    if risk_mask and not model.has_pgfs:
        raise ValueError("Risk-mask interventions require PGFS.")
    encoded = collect_encodings(
        model, evaluation_loader(data, cfg, device), device, key, details=model.has_pgfs,
        packed_codes=export is not None, risk_mode=risk_mask,
    )
    mode = "hamming" if cfg["variant"] == "biohash" else "cosine"
    recognition = recognition_report(encoded.templates, data.rows, device, mode)
    result = {
        "dataset": cfg["dataset"], "split": split, "variant": model.variant, "seed": cfg["seed"],
        "count": len(data), "manifest_sha256": manifest_digest(data.rows),
        "domain_fingerprint": key.fingerprint if key is not None else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "checkpoint": str(checkpoint),
        "recognition": recognition,
        "quantization": encoded.quantization,
    }
    policies = {}
    if model.has_pgfs:
        if model.variant == "full" and thresholds is None:
            raise ValueError("Adaptive disclosure requires validation thresholds in the checkpoint.")
        gate_thresholds = thresholds if model.variant == "full" else None
        perm_seed = cfg.get("permutation_seed", 101)
        policies, tiers = evaluate_policies(
            encoded, data.rows, gate_thresholds, cfg["seed"], permutation_seed=perm_seed,
        )
        result.update({
            "risk_mask": risk_mask or cfg["risk"], "gamma": cfg["gamma"],
            "explanation": {name: retention(values, policies["Raw"]) for name, values in policies.items()},
        })
        if tiers is not None:
            result["release_thresholds"] = gate_thresholds
            result["risk_tier_counts"] = np.bincount(tiers, minlength=3).tolist()
    if output is not None:
        json_write(output, result)
    if export is not None:
        export_observations(export, encoded, data.rows, model, key, policies)
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate a Priv-IHGR-Net checkpoint on CUDA.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--domains", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", choices=("biohash",))
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation.json"))
    parser.add_argument("--export", type=Path)
    parser.add_argument("--risk-mask", choices=("R-PROD", "R-W", "R-A", "R-C", "R-WA", "R-ADD", "R-SHUF", "R-UNI", "R-MAX"))
    args = parser.parse_args()

    device = select_cuda(args.device)
    result = evaluate_checkpoint(
        args.checkpoint, args.manifest, args.split, device,
        domains=args.domains, variant=args.variant, output=args.output, export=args.export, risk_mask=args.risk_mask,
    )
    print(f"Rank-1 {result['recognition']['rank1_pct']:.2f}%")
    print(args.output)


if __name__ == "__main__":
    main()
