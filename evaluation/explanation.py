import numpy as np

from models.explanation_release import WINDOWS, ZONES, release_payload, risk_tiers, summaries


def evaluate_policies(encodings, rows, thresholds, seed, *, permutation_seed=101):
    """Apply all policies to one shared set of protected representations."""
    if thresholds is None:
        assigned = {"Coarse": np.zeros(len(rows), dtype=int)}
        return _policy_payloads(encodings, rows, assigned, seed), None
    tiers = risk_tiers(encodings.release_scores, thresholds)
    conditions = np.asarray([row.condition for row in rows])
    rng = np.random.default_rng(permutation_seed)
    permuted = tiers.copy()
    for condition in np.unique(conditions):
        in_condition = conditions == condition
        permuted[in_condition] = rng.permutation(tiers[in_condition])
    assigned = {
        "Coarse": np.zeros_like(tiers),
        "Restricted": np.ones_like(tiers),
        "Adaptive": tiers,
        "Restricted-Gated": np.where(tiers == 2, 2, 1),
        "Permuted-Gate": permuted,
    }
    return _policy_payloads(encodings, rows, assigned, seed), tiers


def _policy_payloads(encodings, rows, assigned, seed):
    output = {name: [] for name in ("Raw", *assigned)}
    raw_source = encodings.raw_evidence if encodings.raw_evidence is not None else encodings.evidence
    for index, row in enumerate(rows):
        q, valid = encodings.evidence[index], encodings.valid[index]
        raw_zone, raw_time, _ = summaries(raw_source[index], valid)
        output["Raw"].append({
            "risk_flag": -1, "disclosure_status": "offline_raw",
            "zone_weights": dict(zip(ZONES, map(float, raw_zone))),
            "window_weights": dict(zip(WINDOWS, map(float, raw_time))),
            "temporal_intervals": [WINDOWS[int(raw_time.argmax())]] if valid.any() else [],
        })
        cached = [release_payload(q, valid, tier, seed, row.sequence_id) for tier in range(3)]
        for policy, selected in assigned.items():
            output[policy].append(cached[selected[index]])
    return output


def dominant_zone(payload):
    if "dominant_zone" in payload:
        return payload["dominant_zone"]
    if "zone_weights" in payload:
        return max(ZONES, key=payload["zone_weights"].get)
    return None


def retention(payloads, reference):
    if not payloads or len(payloads) != len(reference):
        raise ValueError("Retention requires matching, nonempty policy and reference releases.")
    observed = [dominant_zone(payload) for payload in payloads]
    disclosed = sum(zone is not None for zone in observed)
    agreement = sum(zone is not None and zone == dominant_zone(ref) for zone, ref in zip(observed, reference))
    return {
        "count": len(payloads), "disclosed": disclosed, "agreement": agreement,
        "coverage_pct": 100 * disclosed / len(payloads),
        "conditional_dr_pct": 100 * agreement / disclosed if disclosed else None,
        "effective_dr_pct": 100 * agreement / len(payloads),
    }


def payload_features(payloads):
    """Encode only observable policy fields, including explicit missing values."""
    vectors = []
    for payload in payloads:
        zone = payload.get("zone_weights", {})
        dense = [zone.get(name, -1.0) for name in ZONES]
        dominant = [float(payload["dominant_zone"] == name) if "dominant_zone" in payload else -1.0 for name in ZONES]
        selected = set(payload.get("temporal_intervals", ()))
        has_time = "temporal_intervals" in payload or "dominant_interval" in payload
        if "dominant_interval" in payload:
            selected.add(payload["dominant_interval"])
        times = [float(name in selected) if has_time else -1.0 for name in WINDOWS]
        window_weights = [payload.get("window_weights", {}).get(name, -1.0) for name in WINDOWS]
        vectors.append([float(payload["risk_flag"]), *dense, *dominant, *times, *window_weights])
    return np.asarray(vectors, dtype=np.float32)
