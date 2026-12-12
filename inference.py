import argparse
import base64
from pathlib import Path

import numpy as np
import torch

from datasets.preprocessing import load_window
from evaluate import load_model
from evaluation.recognition import similarity
from models.explanation_release import local_evidence, release_payload, release_risk, risk_tiers
from models.krtp import DomainKey, pack_codes
from utils.domains import domain_plan
from utils.reproducibility import json_write, select_cuda


@torch.no_grad()
def infer(model, array, mask, sequence_id, key, seed, thresholds, device, gallery=None):
    x = torch.as_tensor(array, dtype=torch.float32, device=device)[None]
    valid = torch.as_tensor(mask, dtype=torch.bool, device=device)[None]
    matched = model.enroll(x, valid, key, [sequence_id], with_explanation=model.has_pgfs)
    fingerprint = key.fingerprint if key is not None else ""
    response = {"sequence_id": sequence_id, "domain_fingerprint": fingerprint, "bits": model.bits}
    if matched.codes is not None:
        packed = pack_codes(matched.codes, model.bits)[0].cpu().numpy().tobytes()
        response["template_base64"] = base64.b64encode(packed).decode("ascii")
        response["template_bytes"] = len(packed)
    else:
        response["template"] = matched.template[0].cpu().tolist()

    if model.has_pgfs:
        if model.variant == "full" and thresholds is None:
            raise ValueError("Adaptive disclosure requires validation thresholds in the checkpoint.")
        q = local_evidence(matched.sanitized, valid)[0].cpu().numpy()
        risk = release_risk(matched.risk, matched.backbone.logits, valid).cpu().numpy()
        tier = int(risk_tiers(risk, thresholds)[0]) if model.variant == "full" else 0
        response["explanation"] = release_payload(q, mask, tier, seed, sequence_id)

    if gallery is not None:
        with np.load(gallery, allow_pickle=False) as cache:
            if cache["domain_fingerprint"].item() != fingerprint:
                raise ValueError("The gallery belongs to a different protection domain.")
            if cache["bits"].item() != model.bits:
                raise ValueError("The gallery uses a different template encoding.")
            keep = cache["sequence_id"].astype(str) != sequence_id
            if "role" in cache.files:
                keep &= cache["role"].astype(str) == "gallery"
            gallery_template = torch.as_tensor(cache["template"][keep], device=device, dtype=torch.float32)
            subjects = cache["subject"][keep].astype(str)
        if not len(subjects) or len(subjects) != len(gallery_template):
            raise ValueError("The gallery needs at least one template with a corresponding subject.")
        mode = "hamming" if model.variant == "biohash" else "cosine"
        scores = similarity(matched.template, gallery_template, mode)[0]
        score, index = scores.max(dim=0)
        response["match"] = {"subject": str(subjects[int(index)]), "score": float(score)}
    return response


def main():
    parser = argparse.ArgumentParser(description="Encode an aligned gait observation on CUDA.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sequence-id")
    parser.add_argument("--device", default="cuda:0")
    domains = parser.add_mutually_exclusive_group()
    domains.add_argument("--domains", type=Path)
    domains.add_argument("--key-file", type=Path)
    parser.add_argument("--domain")
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/inference.json"))
    args = parser.parse_args()

    device = select_cuda(args.device)
    model, cfg, thresholds = load_model(args.checkpoint, device)
    key = None
    if args.key_file:
        key = DomainKey.from_hex(args.domain or "enrollment", args.key_file.read_text(encoding="utf-8"))
    elif model.requires_domain:
        plan = domain_plan(args.domains, required=True)
        key = plan.key(args.domain) if args.domain else plan.enrollment()
    array, valid = load_window(args.input)
    response = infer(
        model, array, valid, args.sequence_id or args.input.stem, key,
        cfg["seed"], thresholds, device, args.gallery,
    )
    json_write(args.output, response)
    print(args.output)


if __name__ == "__main__":
    main()
