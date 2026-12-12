import numpy as np

from utils.metrics import roc_summary

from .linkage import l0_scores, learned_scores
from .recognition import recognition_report


def successive_reissue(keys, encode, rows, pairs, scorer, device, mode="cosine"):
    """Regenerate each domain from authorized source data and audit saved historical codes."""
    if len({key.fingerprint for key in keys}) != len(keys):
        raise ValueError("Each re-issuance cycle requires a distinct domain.")
    history, results = [], []
    for cycle, key in enumerate(keys):
        current = encode(key)
        utility = recognition_report(current, rows, device, mode)
        entry = {"cycle": cycle, "domain_fingerprint": key.fingerprint, "rank1_pct": utility["rank1_pct"]}
        if history:
            previous = history[-1]
            adjacent = l0_scores(previous, current, pairs, device, mode)
            previous_scores = [learned_scores(scorer, old, current, pairs, device) for old in history]
            entry.update({
                "adjacent_l0": roc_summary(pairs.labels, adjacent),
                "adjacent_l2": roc_summary(pairs.labels, previous_scores[-1]),
                "history_l2": roc_summary(pairs.labels, np.max(previous_scores, axis=0)),
            })
        results.append(entry)
        history.append(current)
    return results
