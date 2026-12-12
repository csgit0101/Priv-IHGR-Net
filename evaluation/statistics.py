import numpy as np

from utils.metrics import auc


def subject_auc_interval(labels, scores, left_subjects, right_subjects=None, *, seed=42, replicates=2000):
    """Cluster bootstrap with shared weights for repeated subjects and pair endpoints."""
    left_subjects = np.asarray(left_subjects, dtype=str)
    right_subjects = left_subjects if right_subjects is None else np.asarray(right_subjects, dtype=str)
    subjects, groups = np.unique(np.r_[left_subjects, right_subjects], return_inverse=True)
    left, right = np.split(groups, 2)
    rng = np.random.default_rng(seed)
    distribution = []
    for _ in range(replicates):
        counts = np.bincount(rng.integers(len(subjects), size=len(subjects)), minlength=len(subjects))
        weights = counts[left] * np.where(left == right, 1, counts[right])
        if np.unique(np.asarray(labels)[weights > 0]).size == 2:
            distribution.append(auc(labels, scores, weights))
    return np.quantile(distribution, (0.025, 0.975)).tolist() if distribution else None


def _midranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = len(values)
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _delong_placements(labels, scores):
    """Exact O(N log N) DeLong structural components V10 (positives) and V01 (negatives)."""
    pos_mask = labels == 1
    neg_mask = ~pos_mask
    pos_scores = scores[pos_mask]
    neg_scores = scores[neg_mask]
    m, n = len(pos_scores), len(neg_scores)
    if m == 0 or n == 0:
        raise ValueError("DeLong placement computation requires both positive and negative examples.")
    tx = _midranks(pos_scores)
    ty = _midranks(neg_scores)
    tz = _midranks(np.concatenate((pos_scores, neg_scores)))
    v10 = (tz[:m] - tx) / float(n)
    v01 = 1.0 - (tz[m:] - ty) / float(m)
    return v10, v01


def _rank_normalize(scores):
    ranks = _midranks(scores)
    return (ranks - 1.0) / max(len(scores) - 1, 1)


def paired_auc_difference(
    labels, first_scores, second_scores, left_subjects, right_subjects=None,
    *, seed=42, resamples=2000, permutations=10000,
    permutation_unit="subject_cluster", permutation_method="delong_cluster",
):
    """Paired AUC difference (first - second) with cluster bootstrap CI and permutation test.

    permutation_method='delong_cluster' attributes exact DeLong structural differences
    across endpoint subjects (summing identically to the observed AUC difference) and
    applies Rademacher sign flips at the selected unit level.
    permutation_method='exact_score_swap' swaps rank-normalized comparator scores and
    recomputes ROC-AUC on each permutation.
    """
    labels = np.asarray(labels, dtype=int)
    first_scores = np.asarray(first_scores, dtype=np.float64)
    second_scores = np.asarray(second_scores, dtype=np.float64)
    if not (len(labels) == len(first_scores) == len(second_scores)):
        raise ValueError("Paired AUC comparison requires aligned labels and score vectors.")
    if permutation_unit not in ("subject_cluster", "pair"):
        raise ValueError("permutation_unit must be 'subject_cluster' or 'pair'.")
    if permutation_method not in ("delong_cluster", "exact_score_swap"):
        raise ValueError("permutation_method must be 'delong_cluster' or 'exact_score_swap'.")

    left_subjects = np.asarray(left_subjects, dtype=str)
    right_subjects = left_subjects if right_subjects is None else np.asarray(right_subjects, dtype=str)
    subjects, groups = np.unique(np.r_[left_subjects, right_subjects], return_inverse=True)
    left, right = np.split(groups, 2)
    estimate = float(auc(labels, first_scores) - auc(labels, second_scores))
    rng = np.random.default_rng(seed)

    bootstrap = []
    for _ in range(resamples):
        counts = np.bincount(rng.integers(len(subjects), size=len(subjects)), minlength=len(subjects))
        weights = counts[left] * np.where(left == right, 1, counts[right])
        if np.unique(labels[weights > 0]).size == 2:
            bootstrap.append(auc(labels, first_scores, weights) - auc(labels, second_scores, weights))

    extreme = 0
    threshold = abs(estimate) - 1e-12
    if permutations > 0:
        if permutation_method == "delong_cluster":
            v10_a, v01_a = _delong_placements(labels, first_scores)
            v10_b, v01_b = _delong_placements(labels, second_scores)
            pos_mask = labels == 1
            pair_contrib = np.empty(len(labels), dtype=np.float64)
            pair_contrib[pos_mask] = 0.5 * (v10_a - v10_b) / float(pos_mask.sum())
            pair_contrib[~pos_mask] = 0.5 * (v01_a - v01_b) / float((~pos_mask).sum())

            if permutation_unit == "subject_cluster":
                unit_contrib = np.zeros(len(subjects), dtype=np.float64)
                np.add.at(unit_contrib, left, 0.5 * pair_contrib)
                np.add.at(unit_contrib, right, 0.5 * pair_contrib)
            else:
                unit_contrib = pair_contrib

            batch = 1000
            remaining = int(permutations)
            while remaining > 0:
                step = min(batch, remaining)
                signs = rng.integers(0, 2, size=(step, len(unit_contrib)), dtype=np.int8) * 2 - 1
                stats = np.abs(signs @ unit_contrib)
                extreme += int((stats >= threshold).sum())
                remaining -= step
        else:
            r_first, r_second = _rank_normalize(first_scores), _rank_normalize(second_scores)
            for _ in range(int(permutations)):
                if permutation_unit == "subject_cluster":
                    subj_swap = rng.integers(0, 2, size=len(subjects), dtype=np.int8)
                    swap = (subj_swap[left] + subj_swap[right]) >= 1
                    # Keep exact 50/50 marginal swap rate on cross-subject pairs while clustering same-subject pairs.
                    diff_end = left != right
                    if diff_end.any():
                        swap[diff_end] = rng.integers(0, 2, size=int(diff_end.sum()), dtype=np.int8).astype(bool)
                else:
                    swap = rng.integers(0, 2, size=len(labels), dtype=np.int8).astype(bool)
                perm_a = np.where(swap, r_second, r_first)
                perm_b = np.where(swap, r_first, r_second)
                if abs(auc(labels, perm_a) - auc(labels, perm_b)) >= threshold:
                    extreme += 1

    return {
        "difference": estimate,
        "ci95": np.quantile(bootstrap, (0.025, 0.975)).tolist() if bootstrap else None,
        "exceedance_count": int(extreme),
        "permutations": int(permutations),
        "bootstrap_replicates": int(resamples),
        "permutation_unit": permutation_unit,
        "permutation_method": permutation_method,
        "subject_count": int(len(subjects)),
        "pair_count": int(len(labels)),
        "p": float((extreme + 1) / (permutations + 1)),
    }


def paired_subject_difference(first, second, *, seed=42, resamples=2000, permutations=10000):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape:
        raise ValueError("Paired statistics require the same subjects in the same order.")
    difference = first - second
    if difference.ndim != 1 or not len(difference) or not np.isfinite(difference).all():
        raise ValueError("Pass corresponding finite differences for each subject.")
    rng = np.random.default_rng(seed)
    estimate = float(difference.mean())
    bootstrap = [rng.choice(difference, size=len(difference)).mean() for _ in range(resamples)]
    extreme = 0
    for _ in range(permutations):
        signs = rng.integers(2, size=len(difference)) * 2 - 1
        extreme += int(abs((signs * difference).mean()) >= abs(estimate) - 1e-12)
    return {
        "difference": estimate,
        "ci95": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
        "exceedance_count": int(extreme),
        "permutations": int(permutations),
        "subject_count": int(len(difference)),
        "p": float((extreme + 1) / (permutations + 1)),
    }


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    ordered = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    adjusted[ordered] = np.maximum.accumulate(
        p_values[ordered] * (len(p_values) - np.arange(len(p_values)))
    ).clip(0, 1)
    return adjusted


def select_privacy_setting(candidates, min_rank1_pct=93.7):
    eligible = [item for item in candidates if item["validation_rank1_pct"] >= min_rank1_pct]
    if not eligible:
        raise ValueError("No validation candidate meets the Rank-1 constraint.")

    def criterion(item):
        cost = (item["validation_bb_auc"] + item["validation_linkage_auc"] + item["validation_ssim"]) / 3
        return cost, item["validation_linkage_auc"]

    winner = min(eligible, key=criterion)
    return {**winner, "selection_cost": criterion(winner)[0]}
