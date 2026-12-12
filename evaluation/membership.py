import numpy as np
import torch

from utils.metrics import auc as roc_auc
from utils.metrics import roc_curve, roc_summary

from .linkage import GBDTBinaryClassifier, fit_scores
from .recognition import similarity
from .statistics import subject_auc_interval


def gallery_statistics(distinct_scores):
    scores = np.asarray(distinct_scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("Provide at least two finite gallery-matching scores per observation.")
    ordered = np.sort(scores, axis=1)[:, ::-1]
    return np.column_stack((
        ordered[:, 0], ordered[:, 1], ordered[:, 0] - ordered[:, 1],
        ordered[:, :5].mean(axis=1), scores.mean(axis=1), scores.std(axis=1),
    ))


def template_statistics(templates, centroid_scores):
    templates = np.asarray(templates, dtype=np.float32)
    if templates.ndim != 2 or not np.isfinite(templates).all():
        raise ValueError("Template-assisted evaluation needs finite [observations, features] values.")
    return np.column_stack((
        templates.mean(axis=1), templates.std(axis=1), np.linalg.norm(templates, axis=1),
        (templates == 0).mean(axis=1), gallery_statistics(centroid_scores),
    ))


@torch.no_grad()
def summarize_observations(templates, roles, rows, access, device, mode):
    query = [i for i, role in enumerate(roles) if role == "query"]
    gallery = [i for i, role in enumerate(roles) if role == "gallery"]
    if not query or len(gallery) < 2:
        raise ValueError("A membership observation list needs queries and at least two separate gallery sequences.")
    gallery_values = templates[gallery].to(device)
    if access == "TA":
        subjects = np.asarray([rows[i].subject for i in gallery])
        groups = np.unique(subjects)
        if len(groups) < 2:
            raise ValueError("A TA gallery needs two or more identities.")
        centroids = torch.stack([gallery_values[subjects == name].mean(dim=0) for name in groups])
    bb, ta = [], []
    for start in range(0, len(query), 256):
        batch = templates[query[start:start + 256]].to(device)
        bb.append(gallery_statistics(similarity(batch, gallery_values, mode).cpu().numpy()))
        if access == "TA":
            scores = similarity(batch, centroids, mode).cpu().numpy()
            ta.append(template_statistics(batch.cpu().numpy(), scores))
    return np.concatenate(bb), np.concatenate(ta) if ta else None


def aggregate_subjects(labels, scores, subjects):
    unique, index = np.unique(subjects, return_inverse=True)
    result = []
    for position in range(len(unique)):
        selected = index == position
        known = np.unique(labels[selected])
        if len(known) != 1:
            raise ValueError("Subject membership must have a single label per person.")
        result.append((known[0], scores[selected].mean()))
    labels, scores = np.asarray(result).T
    return labels.astype(int), scores, unique


def _fit_membership_attacker(family, tensor, features, labels, train, val, test, *, access, epochs):
    if family == "logistic":
        model = fit_scores(tensor[train], labels[train], tensor[val], labels[val], linear=True, epochs=epochs)
        with torch.no_grad():
            return model(tensor[val]).cpu().numpy(), model(tensor[test]).cpu().numpy()
    if family == "mlp":
        hidden = (448, 384) if access == "TA" else (192, 192)
        model = fit_scores(
            tensor[train], labels[train], tensor[val], labels[val], linear=False, epochs=epochs, width=hidden,
        )
        with torch.no_grad():
            return model(tensor[val]).cpu().numpy(), model(tensor[test]).cpu().numpy()
    if family == "gbdt":
        model = GBDTBinaryClassifier(n_estimators=max(20, epochs * 2), max_depth=2, learning_rate=0.1, reg_lambda=1.0)
        model.fit(features[train], labels[train], features[val], labels[val])
        return model.predict_logits(features[val]), model.predict_logits(features[test])
    raise ValueError(f"Unknown membership attacker family: {family}")


def membership_report(cache, protocol, unit, access, device, epochs, bootstrap, seed, *, attacker="auto"):
    labels = np.asarray(cache["labels"], dtype=int)
    subjects = cache["subjects"].astype(str)
    partitions = cache["split"].astype(str)
    features = cache["bb_features"] if "bb_features" in cache else gallery_statistics(cache["gallery_scores"])
    if access == "TA":
        template = cache["ta_features"] if "ta_features" in cache else template_statistics(
            cache["templates"], cache["centroid_scores"],
        )
        features = np.column_stack((features, template))
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Membership features must be a finite matrix.")
    if not (len(partitions) == len(labels) == len(subjects) == len(features)):
        raise ValueError("Audit features, labels, subjects, and splits must be aligned.")
    train, val, test = (partitions == name for name in ("fit", "val", "test"))
    if not (train | val | test).all() or any(set(labels[mask]) != {0, 1} for mask in (train, val, test)):
        raise ValueError("Each membership split fit/val/test requires member and nonmember observations.")
    if protocol == "P" and set(subjects[train | val]) & set(subjects[test]):
        raise ValueError("Protocol P requires auxiliary identities disjoint from target identities.")
    if set(subjects[train]) & set(subjects[val]):
        raise ValueError("Use separate auxiliary fitting and validation subjects.")
    tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
    candidates = ("logistic", "mlp") if attacker == "auto" else (attacker,)
    val_aucs, scores_by_family = {}, {}
    for family in candidates:
        raw_val_s, raw_test_s = _fit_membership_attacker(
            family, tensor, features, labels, train, val, test, access=access, epochs=epochs,
        )
        val_y_cand, val_s_cand = labels[val], raw_val_s
        if unit == "subject":
            val_y_cand, val_s_cand, _ = aggregate_subjects(val_y_cand, val_s_cand, subjects[val])
        val_aucs[family] = float(roc_auc(val_y_cand, val_s_cand))
        scores_by_family[family] = (val_y_cand, val_s_cand, raw_test_s)
    selected_family = max(candidates, key=lambda name: val_aucs[name])
    val_y, val_s, test_s = scores_by_family[selected_family]
    test_y, test_subjects = labels[test], subjects[test]
    if unit == "subject":
        test_y, test_s, test_subjects = aggregate_subjects(test_y, test_s, test_subjects)
    fpr, tpr, thresholds = roc_curve(val_y, val_s)
    eligible = np.flatnonzero(fpr <= 0.01)
    threshold = thresholds[eligible[tpr[eligible].argmax()]]
    selected = test_s >= threshold
    positive = test_y == 1
    output = {
        "protocol": protocol, "unit": unit, "access": access,
        "attacker_mode": attacker, "selected_attacker": selected_family, "validation_auc": val_aucs,
        **roc_summary(test_y, test_s),
        "validation_threshold": float(threshold) if np.isfinite(threshold) else None,
        "true_positive": int((selected & positive).sum()),
        "false_positive": int((selected & ~positive).sum()),
        "positive_count": int(positive.sum()), "negative_count": int((~positive).sum()),
    }
    if bootstrap:
        output["auc_ci95"] = subject_auc_interval(test_y, test_s, test_subjects, seed=seed, replicates=bootstrap)
    return output
