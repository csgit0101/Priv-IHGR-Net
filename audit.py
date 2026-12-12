import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from datasets.manifest import SilhouetteDataset, manifest_digest, read_manifest
from evaluate import load_model
from evaluation.diagnostics import deletion_audit, latency_audit, local_cases
from evaluation.explanation import evaluate_policies, payload_features, retention
from evaluation.inversion import InversionEvaluator, fit_decoder_tensors, run_inversion
from evaluation.linkage import (
    apply_adapter, fit_joint_scorer, fit_linkage, fit_mapping_adapter, fit_scores,
    fit_siamese_bilinear, l0_scores, learned_scores, read_pairs, score_kpf_linkage,
    score_kpx_linkage, score_linkage, select_known_pair_indices, select_pair_features,
    summarize_keys,
)
from evaluation.membership import membership_report, summarize_observations
from evaluation.recognition import collect_encodings
from evaluation.revocation import successive_reissue
from evaluation.statistics import (
    holm_adjust, paired_auc_difference, paired_subject_difference,
    select_privacy_setting, subject_auc_interval,
)
from models.explanation_release import release_thresholds
from models.krtp import orthogonal_blocks
from train import evaluation_loader
from utils.domains import domain_plan
from utils.metrics import roc_summary, ssim
from utils.reproducibility import file_sha256, json_write, seed_everything, select_cuda
from utils.visualization import save_gei_comparison


TASKS = ("explanation", "linkage", "known_pairs", "inversion", "diagnostics", "latency")


def observations_in_order(path, dataset):
    indices = {row.sequence_id: index for index, row in enumerate(dataset.rows)}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "sequence_id" not in (reader.fieldnames or []):
            raise ValueError(f"{path} requires a sequence_id column.")
        identifiers = [row["sequence_id"].strip() for row in reader]
    if not identifiers or any(identifier not in indices for identifier in identifiers):
        raise ValueError(f"All recordings in {path} must belong to the evaluation partition.")
    return [indices[identifier] for identifier in identifiers]


def partition_summary(data):
    """Record split counts, unique subjects, views, and gallery/probe roles for cohort verification."""
    summary = {}
    for split, dataset in data.items():
        rows = dataset.rows
        roles = {}
        for row in rows:
            role = row.recognition_role
            roles[role] = roles.get(role, 0) + 1
        summary[split] = {
            "observations": len(rows),
            "unique_subjects": len({row.subject for row in rows}),
            "views": sorted({row.view for row in rows}),
            "roles": roles,
        }
    return summary


def pair_metrics(labels, scores, pairs, rows, options, seed):
    report = roc_summary(labels, scores)
    if options.bootstrap:
        subjects = np.asarray([row.subject for row in rows])
        report["auc_ci95"] = subject_auc_interval(
            labels, scores, subjects[pairs.left], subjects[pairs.right],
            seed=seed, replicates=options.bootstrap,
        )
    return report


def _paired_comparison(labels, first_scores, second_scores, pairs, rows, options, seed):
    subjects = np.asarray([row.subject for row in rows])
    resamples = options.bootstrap if options.bootstrap else 0
    perms = getattr(options, "permutations", 10000)
    unit = getattr(options, "permutation_unit", "subject_cluster")
    method = getattr(options, "permutation_method", "delong_cluster")
    return paired_auc_difference(
        labels, first_scores, second_scores, subjects[pairs.left], subjects[pairs.right],
        seed=seed, resamples=resamples, permutations=perms,
        permutation_unit=unit, permutation_method=method,
    )


def explanation_audit(
    encoded, data, thresholds, seed, pairs, device, options, *,
    paired_encoded=None, pair_fingerprints=None, permutation_seed=101,
):
    """Evaluate standalone explanation policies and matched J1 template-explanation linkage.

    When paired_encoded provides (left_encoded, right_encoded) encoded with details=True
    under two protection domains, J1 pairs each endpoint's template with the explanation
    payload derived from the exact same sanitization call and domain key. Standalone
    retention statistics continue to evaluate the fixed enrollment domain in encoded.
    """
    enrollment_policies = {
        name: evaluate_policies(value, data[name].rows, thresholds, seed, permutation_seed=permutation_seed)[0]
        for name, value in encoded.items()
    }
    if paired_encoded is not None:
        for split in ("fit", "val", "test"):
            left_enc, right_enc = paired_encoded[split]
            n_rows = len(data[split].rows)
            if len(left_enc.templates) != n_rows or len(right_enc.templates) != n_rows:
                raise ValueError(f"J1 dual-domain encodings for split '{split}' do not align with manifest rows.")
        left_policies = {
            name: evaluate_policies(
                paired_encoded[name][0], data[name].rows, thresholds, seed, permutation_seed=permutation_seed,
            )[0]
            for name in ("fit", "val", "test")
        }
        right_policies = {
            name: evaluate_policies(
                paired_encoded[name][1], data[name].rows, thresholds, seed, permutation_seed=permutation_seed,
            )[0]
            for name in ("fit", "val", "test")
        }
        template_pairs = {
            name: (paired_encoded[name][0].templates, paired_encoded[name][1].templates)
            for name in ("fit", "val", "test")
        }
        alignment_mode = "matched_dual_domain_same_sanitization"
    else:
        left_policies = enrollment_policies
        right_policies = enrollment_policies
        template_pairs = {name: (value.templates, value.templates) for name, value in encoded.items()}
        alignment_mode = "enrollment_domain_same_sanitization"

    # Fit shared template-only baseline on the exact matched pair list (J1 reference).
    t_fit_l = template_pairs["fit"][0][pairs["fit"].left].to(device, dtype=torch.float32)
    t_fit_r = template_pairs["fit"][1][pairs["fit"].right].to(device, dtype=torch.float32)
    t_val_l = template_pairs["val"][0][pairs["val"].left].to(device, dtype=torch.float32)
    t_val_r = template_pairs["val"][1][pairs["val"].right].to(device, dtype=torch.float32)
    t_test_l = template_pairs["test"][0][pairs["test"].left].to(device, dtype=torch.float32)
    t_test_r = template_pairs["test"][1][pairs["test"].right].to(device, dtype=torch.float32)

    template_scorer = fit_siamese_bilinear(
        t_fit_l, t_fit_r, pairs["fit"].labels, t_val_l, t_val_r, pairs["val"].labels, epochs=options.score_epochs,
    )
    template_scores = learned_scores(template_scorer, *template_pairs["test"], pairs["test"], device)
    template_only_summary = pair_metrics(pairs["test"].labels, template_scores, pairs["test"], data["test"].rows, options, seed)

    results = {
        "domain_alignment": alignment_mode,
        "sequence_alignment_verified": True,
        "template_domain_pair": pair_fingerprints,
        "template_only": template_only_summary,
        "policies": {},
    }
    for policy, payloads in enrollment_policies["test"].items():
        # Preserve Table 10 standalone retention on the fixed enrollment domain.
        item = retention(payloads, enrollment_policies["test"]["Raw"])
        left_vec = {name: torch.from_numpy(payload_features(left_policies[name][policy])) for name in ("fit", "val", "test")}
        right_vec = {name: torch.from_numpy(payload_features(right_policies[name][policy])) for name in ("fit", "val", "test")}

        exp_inputs = {
            name: select_pair_features(left_vec[name], right_vec[name], pairs[name], device)
            for name in ("fit", "val", "test")
        }
        exp_scorer = fit_scores(
            exp_inputs["fit"], pairs["fit"].labels, exp_inputs["val"],
            pairs["val"].labels, epochs=options.score_epochs,
        )
        with torch.no_grad():
            exp_scores = exp_scorer(exp_inputs["test"]).cpu().numpy()

        e_fit_l = left_vec["fit"][pairs["fit"].left].to(device, dtype=torch.float32)
        e_fit_r = right_vec["fit"][pairs["fit"].right].to(device, dtype=torch.float32)
        e_val_l = left_vec["val"][pairs["val"].left].to(device, dtype=torch.float32)
        e_val_r = right_vec["val"][pairs["val"].right].to(device, dtype=torch.float32)
        e_test_l = left_vec["test"][pairs["test"].left].to(device, dtype=torch.float32)
        e_test_r = right_vec["test"][pairs["test"].right].to(device, dtype=torch.float32)
        joint_scorer = fit_joint_scorer(
            t_fit_l, t_fit_r, e_fit_l, e_fit_r, pairs["fit"].labels,
            t_val_l, t_val_r, e_val_l, e_val_r, pairs["val"].labels,
            epochs=options.score_epochs,
        )
        with torch.no_grad():
            joint_chunks = []
            for start in range(0, len(t_test_l), 512):
                joint_chunks.append(joint_scorer(
                    t_test_l[start:start + 512], t_test_r[start:start + 512],
                    e_test_l[start:start + 512], e_test_r[start:start + 512],
                ).cpu())
            joint_scores = torch.cat(joint_chunks).numpy()

        item["template_only"] = template_only_summary
        item["explanation_only"] = pair_metrics(pairs["test"].labels, exp_scores, pairs["test"], data["test"].rows, options, seed)
        item["template_and_explanation"] = pair_metrics(
            pairs["test"].labels, joint_scores, pairs["test"], data["test"].rows, options, seed,
        )
        if paired_encoded is not None:
            enroll_vec = {
                name: torch.from_numpy(payload_features(enrollment_policies[name][policy]))
                for name in ("fit", "val", "test")
            }
            enroll_inputs = {
                name: select_pair_features(enroll_vec[name], enroll_vec[name], pairs[name], device)
                for name in ("fit", "val", "test")
            }
            enroll_scorer = fit_scores(
                enroll_inputs["fit"], pairs["fit"].labels, enroll_inputs["val"],
                pairs["val"].labels, epochs=options.score_epochs,
            )
            with torch.no_grad():
                enroll_scores = enroll_scorer(enroll_inputs["test"]).cpu().numpy()
            item["enrollment_explanation_only"] = pair_metrics(
                pairs["test"].labels, enroll_scores, pairs["test"], data["test"].rows, options, seed,
            )

        if getattr(options, "permutations", 0) > 0 or options.bootstrap:
            diff_tpl = _paired_comparison(pairs["test"].labels, joint_scores, template_scores, pairs["test"], data["test"].rows, options, seed)
            diff_exp = _paired_comparison(pairs["test"].labels, joint_scores, exp_scores, pairs["test"], data["test"].rows, options, seed + 1)
            adjusted = holm_adjust([diff_tpl["p"], diff_exp["p"]])
            diff_tpl["holm_p"] = float(adjusted[0])
            diff_exp["holm_p"] = float(adjusted[1])
            item["paired_comparisons"] = {
                "family_size": 2,
                "joint_minus_template_only": diff_tpl,
                "joint_minus_explanation_only": diff_exp,
            }
        results["policies"][policy] = item
    return results


@torch.no_grad()
def expose_rotation(templates, model, key, device):
    dim = templates.shape[-1]
    if model.variant == "biohash":
        blocks, purpose = 1, "biohash"
        templates = templates * 2 - 1
    else:
        blocks, purpose = model.krtp.blocks, "krtp"
    rotation = orthogonal_blocks(key, dim, blocks, device, purpose=purpose)
    value = templates.to(device, dtype=torch.float32).unflatten(-1, (blocks, -1))
    return torch.einsum("kij,bki->bkj", rotation, value).flatten(1).cpu()


def _encode_cached(cache, encode, split, key, *, gei=False, backbone_embedding=False):
    slot = (split, key.fingerprint)
    if slot not in cache:
        cache[slot] = encode(split, key, gei=gei, backbone_embedding=backbone_embedding)
    else:
        entry = cache[slot]
        if (gei and entry.gei is None) or (backbone_embedding and entry.backbone_embeddings is None):
            cache[slot] = encode(
                split, key,
                gei=gei or entry.gei is not None,
                backbone_embedding=backbone_embedding or entry.backbone_embeddings is not None,
            )
    return cache[slot]


def linkage_audit(model, data, encode, pairs, domains, device, options, seed, mode, *, batch_size=64, with_inversion=True):
    if model.krtp is None and model.variant != "biohash":
        raise ValueError("Cross-domain linkage needs KRTP, Projection Only, or BioHashing.")
    blocks = model.krtp.blocks if model.krtp is not None else 8
    keys, fresh_pairs, reissuance = domains
    cache = {}

    fit_pair_sets = [
        (_encode_cached(cache, encode, "fit", a).templates, _encode_cached(cache, encode, "fit", b).templates)
        for a, b in keys["fit"]
    ]
    val_pair_sets = [
        (_encode_cached(cache, encode, "val", a).templates, _encode_cached(cache, encode, "val", b).templates)
        for a, b in keys["val"]
    ]
    models = fit_linkage(
        fit_pair_sets, val_pair_sets, pairs["fit"], pairs["val"], device, blocks,
        options.score_epochs, mode=mode, bits=model.bits,
    )

    score_sets = []
    for pair in fresh_pairs:
        a = _encode_cached(cache, encode, "test", pair[0]).templates
        b = _encode_cached(cache, encode, "test", pair[1]).templates
        score_sets.append(score_linkage(models, a, b, pairs["test"], device, blocks, mode))

    result = {
        "key_schedule_counts": {
            "fit_pairs": len(keys["fit"]),
            "val_pairs": len(keys["val"]),
            "fresh_pairs": len(fresh_pairs),
            "has_explicit_retired_pair": keys["retired"] is not None,
        },
        "l1_model": models["L1"].summary(),
        "fresh_key_pairs": summarize_keys(score_sets, pairs["test"].labels),
        "fresh_domain_fingerprints": [[key.fingerprint for key in pair] for pair in fresh_pairs],
        "test_pair_count": int(len(pairs["test"].labels)),
    }

    # Key-access audit on the fixed audit pair (Table 9B and Table S4A).
    test_keys = keys["test"]
    retired_keys = keys["retired"] or test_keys
    fit_k0 = _encode_cached(cache, encode, "fit", test_keys[0], gei=with_inversion)
    fit_k1 = _encode_cached(cache, encode, "fit", test_keys[1])
    val_k0 = _encode_cached(cache, encode, "val", test_keys[0], gei=with_inversion)
    val_k1 = _encode_cached(cache, encode, "val", test_keys[1])
    test_k0 = _encode_cached(cache, encode, "test", test_keys[0], gei=with_inversion)
    test_k1 = _encode_cached(cache, encode, "test", test_keys[1])

    enrollment = {
        "fit": [fit_k0.templates, fit_k1.templates],
        "val": [val_k0.templates, val_k1.templates],
        "test": [test_k0.templates, test_k1.templates],
    }
    exposed = {
        split: [expose_rotation(val, model, key, device) for val, key in zip(values, test_keys)]
        for split, values in enrollment.items()
    }
    if keys["retired"] is not None:
        k2_mode = "retired_pair"
        k2_enrollment = {
            split: [
                _encode_cached(cache, encode, split, retired_keys[0]).templates,
                _encode_cached(cache, encode, split, retired_keys[1]).templates,
            ]
            for split in ("fit", "val", "test")
        }
        k2_inputs = {
            split: [expose_rotation(values[0], model, retired_keys[0], device), values[1]]
            for split, values in k2_enrollment.items()
        }
        k2_fps = [retired_keys[0].fingerprint, retired_keys[1].fingerprint]
    else:
        k2_mode = "test_pair_fallback"
        k2_inputs = {split: [values[0], exposed[split][1]] for split, values in enrollment.items()}
        k2_fps = [test_keys[0].fingerprint, test_keys[1].fingerprint]

    evaluator = None
    if with_inversion:
        evaluator = InversionEvaluator(
            fit_k0.gei, data["fit"].rows, test_k0.gei, data["test"].rows, device,
            epochs=options.decoder_epochs, batch_size=batch_size, use_lpips=options.lpips,
        )

    access_configs = {
        "K0": {split: [enrollment[split][0], enrollment[split][1]] for split in ("fit", "val", "test")},
        "K1": {split: [exposed[split][0], enrollment[split][1]] for split in ("fit", "val", "test")},
        "K2": k2_inputs,
        "K3": {split: [exposed[split][0], exposed[split][1]] for split in ("fit", "val", "test")},
    }
    access_results = {}
    for access, inputs in access_configs.items():
        if access == "K0":
            # Table 9B: K0 is the fixed-comparator (L0) reference, separate from learned L2.
            scores = l0_scores(*inputs["test"], pairs["test"], device, mode)
            comparator_kind = "fixed_l0"
        else:
            fit_l = inputs["fit"][0][pairs["fit"].left].to(device, dtype=torch.float32)
            fit_r = inputs["fit"][1][pairs["fit"].right].to(device, dtype=torch.float32)
            val_l = inputs["val"][0][pairs["val"].left].to(device, dtype=torch.float32)
            val_r = inputs["val"][1][pairs["val"].right].to(device, dtype=torch.float32)
            scorer = fit_siamese_bilinear(
                fit_l, fit_r, pairs["fit"].labels, val_l, val_r, pairs["val"].labels, epochs=options.score_epochs,
            )
            scores = learned_scores(scorer, *inputs["test"], pairs["test"], device)
            comparator_kind = "learned_siamese_bilinear"
        entry = {
            "comparator": comparator_kind,
            **pair_metrics(pairs["test"].labels, scores, pairs["test"], data["test"].rows, options, seed),
        }
        if access == "K2":
            entry["k2_domain_mode"] = k2_mode
            entry["k2_domain_fingerprints"] = k2_fps
        if evaluator is not None:
            if access == "K0":
                inv_fit, inv_val, inv_test = inputs["fit"][0], inputs["val"][0], inputs["test"][0]
            else:
                inv_fit = torch.cat(inputs["fit"], dim=-1)
                inv_val = torch.cat(inputs["val"], dim=-1)
                inv_test = torch.cat(inputs["test"], dim=-1)
            d1_decoder = fit_decoder_tensors(
                "D1", inv_fit, fit_k0.gei, inv_val, val_k0.gei, device, options.decoder_epochs, batch_size,
            )
            entry["inversion_d1"], _ = evaluator.evaluate_decoder(d1_decoder, inv_test, evaluate_identity=True)
        access_results[access] = entry
    result["access_conditions"] = access_results

    if reissuance:
        result["reissuance"] = successive_reissue(
            reissuance, lambda key: _encode_cached(cache, encode, "test", key).templates, data["test"].rows,
            pairs["test"], models["L2"], device, mode,
        )
    return result


def known_pairs_audit(model, data, encode, pairs, domains, device, options, seed, *, batch_size=64):
    """Table S1B & Table S4B KP-F and KP-X effective mapping adaptation across pair budgets.

    Records both the fitting pair budget m and whether additional validation pairs were
    used for residual early stopping and fusion selection (--strict-known-budget restricts
    adaptation strictly to the m known fitting pairs with zero auxiliary validation pairs).
    """
    if model.krtp is None and model.variant != "biohash":
        raise ValueError("Known-pair adaptation requires a keyed template variant.")
    keys, _, _ = domains
    key_a, key_b = keys["test"]
    budgets = tuple(options.known_pair_budgets)
    strict_budget = bool(getattr(options, "strict_known_budget", False))

    fit_a = encode("fit", key_a, gei=True, backbone_embedding=True)
    fit_b = encode("fit", key_b)
    val_a = encode("val", key_a, gei=True, backbone_embedding=True)
    val_b = encode("val", key_b)
    test_a = encode("test", key_a, gei=True, backbone_embedding=True)
    test_b = encode("test", key_b)

    evaluator = InversionEvaluator(
        fit_a.gei, data["fit"].rows, test_a.gei, data["test"].rows, device,
        epochs=options.decoder_epochs, batch_size=batch_size, use_lpips=options.lpips,
    )
    d1_unprot = fit_decoder_tensors(
        "D1", fit_a.backbone_embeddings, fit_a.gei, val_a.backbone_embeddings, val_a.gei,
        device, options.decoder_epochs, batch_size,
    )
    d1_dom_b = fit_decoder_tensors(
        "D1", fit_b.templates, fit_a.gei, val_b.templates, val_a.gei,
        device, options.decoder_epochs, batch_size,
    )
    val_pred_b = evaluator.predict(d1_dom_b, val_b.templates) if not strict_budget else None
    test_pred_b = evaluator.predict(d1_dom_b, test_b.templates)

    val_pairs_count = 0 if strict_budget else int(len(val_a.templates))
    results = {
        "domain_pair_fingerprints": [key_a.fingerprint, key_b.fingerprint],
        "strict_known_budget": strict_budget,
        "validation_pairs_used": val_pairs_count,
        "KP-F": {},
        "KP-X": {},
    }
    for budget in budgets:
        known_idx = select_known_pair_indices(data["fit"].rows, budget, seed=seed + budget)
        distinct_subjects = len({data["fit"].rows[int(i)].subject for i in known_idx})

        # KP-F: m known same-acquisition (f, z) pairs -> adapt z -> f_hat.
        kpf_a = fit_mapping_adapter(
            fit_a.templates[known_idx], fit_a.backbone_embeddings[known_idx], device,
            val_source=None if strict_budget else val_a.templates,
            val_target=None if strict_budget else val_a.backbone_embeddings,
            epochs=0 if strict_budget else options.adapter_epochs,
        )
        kpf_b = fit_mapping_adapter(
            fit_b.templates[known_idx], fit_a.backbone_embeddings[known_idx], device,
            val_source=None if strict_budget else val_b.templates,
            val_target=None if strict_budget else val_a.backbone_embeddings,
            epochs=0 if strict_budget else options.adapter_epochs,
        )
        kpf_scores = score_kpf_linkage(kpf_a, kpf_b, test_a.templates, test_b.templates, pairs["test"], device)
        kpf_f_hat = apply_adapter(kpf_a, test_a.templates, device, batch_size=batch_size)
        kpf_inv, _ = evaluator.evaluate_decoder(d1_unprot, kpf_f_hat, evaluate_identity=True)
        results["KP-F"][str(budget)] = {
            "pair_budget": int(budget),
            "distinct_fitting_identities": int(distinct_subjects),
            "validation_pairs_used": val_pairs_count,
            "linkage": pair_metrics(pairs["test"].labels, kpf_scores, pairs["test"], data["test"].rows, options, seed),
            "inversion_d1": kpf_inv,
        }

        # KP-X: m known same-acquisition cross-domain (z_a, z_b) pairs -> adapt z_a <-> z_b.
        kpx_ab = fit_mapping_adapter(
            fit_a.templates[known_idx], fit_b.templates[known_idx], device,
            val_source=None if strict_budget else val_a.templates,
            val_target=None if strict_budget else val_b.templates,
            epochs=0 if strict_budget else options.adapter_epochs,
            bilinear=True,
        )
        kpx_ba = fit_mapping_adapter(
            fit_b.templates[known_idx], fit_a.templates[known_idx], device,
            val_source=None if strict_budget else val_b.templates,
            val_target=None if strict_budget else val_a.templates,
            epochs=0 if strict_budget else options.adapter_epochs,
            bilinear=True,
        )
        kpx_scores = score_kpx_linkage(kpx_ab, kpx_ba, test_a.templates, test_b.templates, pairs["test"], device)
        if strict_budget:
            best_w = 0.5
        else:
            val_aligned = apply_adapter(kpx_ab, val_a.templates, device, batch_size=batch_size)
            val_pred_aligned = evaluator.predict(d1_dom_b, val_aligned)
            best_w, best_ssim = 0.0, -1.0
            for weight in (0.0, 0.1, 0.25, 0.5):
                fused_val = (1.0 - weight) * val_pred_b + weight * val_pred_aligned
                score = float(ssim(fused_val.to(device), val_a.gei.to(device)).mean())
                if score > best_ssim:
                    best_ssim, best_w = score, weight
        test_aligned = apply_adapter(kpx_ab, test_a.templates, device, batch_size=batch_size)
        test_pred_aligned = evaluator.predict(d1_dom_b, test_aligned)
        fused_test = (1.0 - best_w) * test_pred_b + best_w * test_pred_aligned
        kpx_inv = evaluator.evaluate_images(fused_test, evaluate_identity=True)
        results["KP-X"][str(budget)] = {
            "pair_budget": int(budget),
            "distinct_fitting_identities": int(distinct_subjects),
            "validation_pairs_used": val_pairs_count,
            "fusion_weight": float(best_w),
            "linkage": pair_metrics(pairs["test"].labels, kpx_scores, pairs["test"], data["test"].rows, options, seed),
            "inversion_d1": kpx_inv,
        }
    return results


def model_audit(args):
    device = select_cuda(args.device)
    model, config, thresholds = load_model(args.checkpoint, device, args.variant)
    seed = config["seed"]
    seed_everything(seed)
    output = args.output
    tasks = TASKS if args.task == "all" else (args.task,)
    needs_pairs = any(name in tasks for name in ("explanation", "linkage", "known_pairs"))
    if "explanation" in tasks and model.variant != "full":
        raise ValueError("The explanation policy audit requires a Full checkpoint.")
    if "explanation" in tasks and not args.calibrate_thresholds_from_val and thresholds is None:
        raise ValueError("The explanation policy audit requires stored validation thresholds or --calibrate-thresholds-from-val.")
    if any(name in tasks for name in ("linkage", "known_pairs")) and model.krtp is None and model.variant != "biohash":
        raise ValueError("Cross-domain linkage and known-pair audits require a keyed template variant.")
    plan = domain_plan(args.domains, model.requires_domain)
    primary = plan.enrollment() if model.requires_domain else None
    needs_linkage_plan = any(name in tasks for name in ("linkage", "known_pairs"))
    if "explanation" in tasks and args.strict_protocol and (plan is None or not plan.has_linkage()):
        raise ValueError("Strict J1 explanation audit requires a domain plan with linkage.test cross-domain keys.")
    linkage_domains = plan.linkage(strict_counts=args.strict_protocol) if needs_linkage_plan else (
        plan.linkage(strict_counts=False) if ("explanation" in tasks and plan is not None and plan.has_linkage()) else None
    )
    rows = read_manifest(args.manifest, config["dataset"])
    splits = ("fit", "val", "test") if needs_pairs or "inversion" in tasks else ("test",)
    data = {name: SilhouetteDataset(row for row in rows if row.split == name) for name in splits}
    if any(not len(dataset) for dataset in data.values()):
        raise ValueError("Every partition required by the audit must contain recordings.")
    loaders = {name: evaluation_loader(dataset, config, device) for name, dataset in data.items()}
    mode = "hamming" if model.variant == "biohash" else "cosine"
    result = {
        "dataset": config["dataset"],
        "variant": model.variant,
        "seed": seed,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_training_classes": int(model.backbone.classifier.out_features),
        "manifest_path": str(args.manifest),
        "manifest_sha256": manifest_digest(rows),
        "domain_fingerprint": primary.fingerprint if primary is not None else None,
        "observations": {name: len(dataset) for name, dataset in data.items()},
        "partition_summary": partition_summary(data),
    }

    def encode(split, key, *, details=False, gei=False, backbone_embedding=False):
        return collect_encodings(
            model, loaders[split], device, key,
            details=details, gei=gei, backbone_embedding=backbone_embedding,
        )

    if needs_pairs:
        pairs = {name: read_pairs(args.pairs / f"{name}.csv", dataset.rows) for name, dataset in data.items()}
        result["pair_manifest_sha256"] = {
            name: file_sha256(args.pairs / f"{name}.csv") for name in ("fit", "val", "test")
        }
    figures = observations_in_order(args.figure_sequences, data["test"]) if args.figure_sequences else []
    needs_gei = "inversion" in tasks
    needs_details = "explanation" in tasks
    encoded = {
        name: encode(name, primary, details=needs_details, gei=needs_gei)
        for name in data
    } if needs_gei or needs_details else {}

    if "explanation" in tasks:
        active_thresholds = thresholds
        threshold_source = "checkpoint_stored"
        if args.calibrate_thresholds_from_val:
            # Calibrate disclosure thresholds strictly from the manifest's val split (e.g., OU-MVLP 128-ID atk_val).
            active_thresholds = release_thresholds(encoded["val"].release_scores)
            threshold_source = "manifest_val_split"
        paired_enc, pair_fps = None, [primary.fingerprint, primary.fingerprint] if primary is not None else None
        if linkage_domains is not None:
            j1_keys = linkage_domains[0]["test"]
            # Encode both endpoints with details=True so each template and payload share the exact same sanitization call.
            paired_enc = {
                split: (encode(split, j1_keys[0], details=True), encode(split, j1_keys[1], details=True))
                for split in ("fit", "val", "test")
            }
            pair_fps = [j1_keys[0].fingerprint, j1_keys[1].fingerprint]
        perm_seed = config.get("permutation_seed", 101) if args.permutation_seed is None else args.permutation_seed
        exp_report = explanation_audit(
            encoded, data, active_thresholds, seed, pairs, device, args,
            paired_encoded=paired_enc, pair_fingerprints=pair_fps, permutation_seed=perm_seed,
        )
        exp_report["permutation_seed"] = int(perm_seed)
        exp_report["release_thresholds"] = active_thresholds
        exp_report["threshold_source"] = threshold_source
        if args.calibrate_thresholds_from_val:
            exp_report["calibration_subjects"] = len({row.subject for row in data["val"].rows})
            exp_report["calibration_sequences"] = len(data["val"].rows)
        result["explanation"] = exp_report
    if "linkage" in tasks:
        result["linkage"] = linkage_audit(
            model, data, encode, pairs, linkage_domains, device, args, seed, mode,
            batch_size=config["eval_batch_size"], with_inversion=not args.skip_key_inversion,
        )
    if "known_pairs" in tasks:
        result["known_pairs"] = known_pairs_audit(
            model, data, encode, pairs, linkage_domains, device, args, seed,
            batch_size=config["eval_batch_size"],
        )
    if needs_gei:
        result["inversion"], reconstructed = run_inversion(
            encoded["fit"], encoded["val"], encoded["test"], data["fit"].rows, data["test"].rows, device,
            epochs=args.decoder_epochs, batch_size=config["eval_batch_size"], use_lpips=args.lpips,
        )
        if figures:
            save_gei_comparison(
                output / "gei-comparison.png", data["test"].rows, encoded["test"].gei, reconstructed, figures,
            )
    if "diagnostics" in tasks:
        if model.has_pgfs:
            local_cases(model, data["test"], device, primary, output, figures)
        result["deletion"] = deletion_audit(model, loaders["test"], device, seed, args.attribution_target)
    if "latency" in tasks:
        test = encoded.get("test") or encode("test", primary)
        gallery = [index for index, row in enumerate(data["test"].rows) if row.recognition_role == "gallery"]
        measurements = observations_in_order(args.latency_sequences, data["test"])
        result["latency"] = latency_audit(
            model, data["test"], device, primary, seed, thresholds,
            test.templates[gallery], measurements,
        )
    json_write(output / "audit.json", result)
    print(output / "audit.json")


def membership_observations(path, device, access):
    with path.open(encoding="utf-8") as stream:
        specification = json.load(stream)
    base = path.resolve().parent
    collected = {"bb_features": [], "labels": [], "subjects": [], "split": []}
    if access == "TA":
        collected["ta_features"] = []
    for split in ("fit", "val", "test"):
        item = specification[split]
        model, cfg, _ = load_model(base / item["checkpoint"], device)
        all_rows = {row.sequence_id: row for row in read_manifest(base / item["manifest"], cfg["dataset"])}
        with (base / item["observations"]).open(encoding="utf-8-sig", newline="") as stream:
            observation = list(csv.DictReader(stream))
        ids = [row["sequence_id"] for row in observation]
        roles = [row["role"] for row in observation]
        if len(set(ids)) != len(ids) or not set(roles) <= {"query", "gallery"}:
            raise ValueError("The membership plan needs distinct sequence IDs and query/gallery roles.")
        dataset = SilhouetteDataset(all_rows[sequence_id] for sequence_id in ids)
        dom_path = base / item["domains"] if "domains" in item else None
        plan = domain_plan(dom_path, model.requires_domain)
        key = plan.enrollment() if model.requires_domain else None
        value = collect_encodings(model, evaluation_loader(dataset, cfg, device), device, key)
        mode = "hamming" if model.variant == "biohash" else "cosine"
        bb, ta = summarize_observations(value.templates, roles, dataset.rows, access, device, mode)
        queries = [(entry, row) for entry, row in zip(observation, dataset.rows) if entry["role"] == "query"]
        collected["bb_features"].append(bb)
        if ta is not None:
            collected["ta_features"].append(ta)
        collected["labels"].append(np.asarray([int(entry["label"]) for entry, _ in queries]))
        collected["subjects"].append(np.asarray([entry.get("subject_key") or row.subject for entry, row in queries]))
        collected["split"].append(np.repeat(split, len(queries)))
    return {name: np.concatenate(values) for name, values in collected.items()}


def membership_audit(args):
    device = select_cuda(args.device)
    seed_everything(args.seed)
    score_epochs = args.score_epochs if args.score_epochs is not None else (60 if args.access == "TA" else 50)
    settings = (args.protocol, args.unit, args.access, device, score_epochs, args.bootstrap, args.seed)
    if args.plan:
        result = membership_report(
            membership_observations(args.plan, device, args.access), *settings, attacker=args.attacker,
        )
    else:
        with np.load(args.cache, allow_pickle=False) as cache:
            result = membership_report(cache, *settings, attacker=args.attacker)
    json_write(args.output, result)
    print(args.output)


def statistics_audit(args):
    with np.load(args.cache, allow_pickle=False) as data:
        names = data["names"].astype(str)
        first, second = data["first"], data["second"]
        if names.ndim != 1 or first.ndim != 2 or first.shape != second.shape or len(names) != len(first):
            raise ValueError("The comparison archive requires named and aligned subject arrays.")
        if len(names) == 0 or len(set(names)) != len(names):
            raise ValueError("Each comparison requires a unique name.")
        result = {
            name: paired_subject_difference(a, b, seed=args.seed)
            for name, a, b in zip(names, first, second)
        }
    for item, corrected in zip(result.values(), holm_adjust([item["p"] for item in result.values()])):
        item["holm_p"] = float(corrected)
    json_write(args.output, result)
    print(args.output)


def operating_point(args):
    with args.candidates.open(encoding="utf-8") as input_file:
        result = select_privacy_setting(json.load(input_file), args.min_rank1)
    json_write(args.output, result)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description="Offline privacy and reproducibility evaluation.")
    actions = parser.add_subparsers(dest="command", required=True)
    model = actions.add_parser("model")
    model.add_argument("--checkpoint", type=Path, required=True)
    model.add_argument("--manifest", type=Path, required=True)
    model.add_argument("--domains", type=Path)
    model.add_argument("--device", default="cuda:0")
    model.add_argument("--task", choices=("all", *TASKS), default="all")
    model.add_argument("--variant", choices=("biohash",))
    model.add_argument("--pairs", type=Path)
    model.add_argument("--figure-sequences", type=Path)
    model.add_argument("--latency-sequences", type=Path)
    model.add_argument("--output", type=Path, default=Path("runs/audit"))
    model.add_argument("--score-epochs", type=int, default=60)
    model.add_argument("--decoder-epochs", type=int, default=80)
    model.add_argument("--adapter-epochs", type=int, default=100)
    model.add_argument("--bootstrap", type=int, default=2000)
    model.add_argument("--permutations", type=int, default=10000)
    model.add_argument("--permutation-unit", choices=("subject_cluster", "pair"), default="subject_cluster")
    model.add_argument("--permutation-method", choices=("delong_cluster", "exact_score_swap"), default="delong_cluster")
    model.add_argument("--permutation-seed", type=int, default=None)
    model.add_argument("--calibrate-thresholds-from-val", action="store_true")
    model.add_argument("--known-pair-budgets", type=int, nargs="+", default=[5, 10, 20, 40])
    model.add_argument("--strict-known-budget", action="store_true")
    model.add_argument("--strict-protocol", action="store_true")
    model.add_argument("--skip-key-inversion", action="store_true")
    model.add_argument("--attribution-target", choices=("max", "centered", "margin"), default="max")
    model.add_argument("--lpips", action="store_true")
    model.set_defaults(run=model_audit)

    membership = actions.add_parser("membership")
    source = membership.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path)
    source.add_argument("--plan", type=Path)
    membership.add_argument("--protocol", choices=("P", "S"), default="P")
    membership.add_argument("--unit", choices=("sequence", "subject"), default="sequence")
    membership.add_argument("--access", choices=("BB", "TA"), default="BB")
    membership.add_argument("--attacker", choices=("auto", "logistic", "mlp", "gbdt"), default="auto")
    membership.add_argument("--device", default="cuda:0")
    membership.add_argument("--output", type=Path, default=Path("runs/membership.json"))
    membership.add_argument("--score-epochs", type=int, default=None)
    membership.add_argument("--bootstrap", type=int, default=2000)
    membership.add_argument("--seed", type=int, default=42)
    membership.set_defaults(run=membership_audit)

    statistics = actions.add_parser("statistics")
    statistics.add_argument("--cache", type=Path, required=True)
    statistics.add_argument("--seed", type=int, default=42)
    statistics.add_argument("--output", type=Path, default=Path("runs/statistics.json"))
    statistics.set_defaults(run=statistics_audit)

    selection = actions.add_parser("select")
    selection.add_argument("--candidates", type=Path, required=True)
    selection.add_argument("--min-rank1", type=float, default=93.7)
    selection.add_argument("--output", type=Path, default=Path("runs/selected.json"))
    selection.set_defaults(run=operating_point)

    args = parser.parse_args()
    if any(
        getattr(args, key, None) is not None and getattr(args, key) < 1
        for key in ("score_epochs", "decoder_epochs", "adapter_epochs")
    ) or getattr(args, "bootstrap", 0) < 0:
        parser.error("Epoch budgets must be positive and bootstrap counts nonnegative.")
    if args.command == "model":
        if args.permutations < 0 or any(b < 2 for b in args.known_pair_budgets):
            model.error("Permutation counts must be nonnegative and known-pair budgets must be at least 2.")
        if args.task in ("all", "explanation", "linkage", "known_pairs") and args.pairs is None:
            model.error("This audit requires the recorded fitting, validation, and evaluation pair files (--pairs).")
        if args.task in ("all", "latency") and args.latency_sequences is None:
            model.error("Latency measurement requires the ordered observation list (--latency-sequences).")
    args.run(args)


if __name__ == "__main__":
    main()
