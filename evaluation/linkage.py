import csv
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utils.metrics import auc as roc_auc
from utils.metrics import roc_summary


@dataclass
class PairIndex:
    left: np.ndarray
    right: np.ndarray
    labels: np.ndarray


def read_pairs(path, rows):
    indices = {row.sequence_id: i for i, row in enumerate(rows)}
    left, right, labels = [], [], []
    observed = set()
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"left", "right", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} requires left, right, and label columns.")
        for row in reader:
            if row["left"] not in indices or row["right"] not in indices:
                raise ValueError(f"Pair endpoints must belong to the partition in {path}.")
            i, j = indices[row["left"]], indices[row["right"]]
            label = int(row["label"])
            if i == j or (i, j) in observed or label != int(rows[i].subject == rows[j].subject):
                raise ValueError(f"Invalid cross-observation pair: {row}")
            observed.add((i, j))
            left.append(i)
            right.append(j)
            labels.append(label)
    if set(labels) != {0, 1}:
        raise ValueError("A pair list must include both label classes.")
    return PairIndex(np.asarray(left), np.asarray(right), np.asarray(labels))


def block_features(templates, count=8, *, mode="cosine", bits=4):
    """16-dimensional per-template block-statistic descriptor (8 blocks x [weight/norm, Shannon entropy])."""
    dim = templates.shape[-1]
    if dim % count != 0:
        raise ValueError(f"Template dimension {dim} must be divisible by block count {count}.")
    blocks = templates.to(dtype=torch.float32).unflatten(-1, (count, -1))
    width = blocks.shape[-1]
    if mode == "hamming":
        # Binary BioHashing codes in {0, 1}: per-block bit weight and binary Shannon entropy.
        prob = (blocks > 0.5).to(dtype=torch.float32).mean(dim=-1)
        p_clamped = prob.clamp(1e-7, 1.0 - 1e-7)
        entropy = -(p_clamped * torch.log2(p_clamped) + (1.0 - p_clamped) * torch.log2(1.0 - p_clamped))
        entropy = torch.where((prob <= 0.0) | (prob >= 1.0), torch.zeros_like(entropy), entropy)
        return torch.cat((prob, entropy), dim=-1)

    norms = blocks.norm(dim=-1)
    if bits > 0:
        levels = 2**bits
        half = (levels - 1) / 2.0
        codes = torch.round((blocks.clamp(-1.0, 1.0) + 1.0) * half).long().clamp(0, levels - 1)
    else:
        levels = 16
        scaled = ((blocks.clamp(-1.5, 1.5) + 1.5) / 3.0) * (levels - 1)
        codes = torch.round(scaled).long().clamp(0, levels - 1)
    one_hot = F.one_hot(codes, num_classes=levels).to(dtype=torch.float32)
    probs = one_hot.sum(dim=-2) / float(width)
    entropy = -(probs * torch.log2(probs.clamp_min(1e-12))).sum(dim=-1)
    return torch.cat((norms, entropy), dim=-1)


def symmetric_pair_features(left, right):
    return torch.cat(((left - right).abs(), left * right), dim=-1)


def select_pair_features(first, second, pairs, device):
    left = first[pairs.left].to(device, dtype=torch.float32)
    right = second[pairs.right].to(device, dtype=torch.float32)
    return symmetric_pair_features(left, right)


def _select_endpoints(first, second, pairs, device):
    left = first[pairs.left].to(device, dtype=torch.float32)
    right = second[pairs.right].to(device, dtype=torch.float32)
    return left, right


class ScoreModel(nn.Module):
    def __init__(self, center, scale, linear=False, width=64):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        if linear:
            self.network = nn.Linear(center.numel(), 1)
        else:
            dims = (width,) if isinstance(width, int) else tuple(width)
            layers = []
            prev = center.numel()
            for hidden in dims:
                layers.extend([nn.Linear(prev, hidden), nn.ReLU()])
                prev = hidden
            layers.append(nn.Linear(prev, 1))
            self.network = nn.Sequential(*layers)

    def forward(self, features):
        return self.network((features - self.center) / self.scale).squeeze(-1)


def fit_scores(features, labels, validation, validation_labels, *, linear=False, epochs=20, width=64):
    y = torch.as_tensor(labels, dtype=features.dtype, device=features.device)
    y_val = torch.as_tensor(validation_labels, dtype=features.dtype, device=features.device)
    if y.unique().numel() != 2 or y_val.unique().numel() != 2:
        raise ValueError("Fitting and validation each need positive and negative examples.")
    model = ScoreModel(
        features.mean(0), features.std(0, correction=0).clamp_min(1e-6), linear, width=width,
    ).to(features.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=0.0001)
    best, state = float("inf"), None
    for _ in range(epochs):
        for batch in torch.randperm(len(y), device=y.device).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(features[batch]), y[batch])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            cost = float(F.binary_cross_entropy_with_logits(model(validation), y_val))
        if cost < best:
            best = cost
            state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    if state is None:
        raise ValueError("Score fitting needs a positive epoch budget and finite observations.")
    model.load_state_dict(state)
    return model.eval()


class _DecisionNode:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, *, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class GBDTBinaryClassifier:
    """Second-order gradient-boosted regression trees for binary log-loss."""

    def __init__(self, *, n_estimators=60, max_depth=2, learning_rate=0.1, reg_lambda=1.0, max_bins=16, patience=10):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.max_bins = int(max_bins)
        self.patience = int(patience)
        self.base_score = 0.0
        self.trees = []

    @staticmethod
    def _sigmoid(logits):
        clipped = np.clip(logits, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    @staticmethod
    def _log_loss(y, logits):
        clipped = np.clip(logits, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, clipped) - y * clipped))

    def _candidate_thresholds(self, x):
        quantiles = np.linspace(1.0 / (self.max_bins + 1), self.max_bins / (self.max_bins + 1), self.max_bins)
        candidates = []
        for col in range(x.shape[1]):
            vals = np.unique(np.quantile(x[:, col], quantiles))
            candidates.append(vals)
        return candidates

    def _fit_node(self, x, g, h, indices, candidates, depth):
        g_sum = float(g[indices].sum())
        h_sum = float(h[indices].sum())
        leaf_value = -g_sum / (h_sum + self.reg_lambda)
        if depth >= self.max_depth or len(indices) < 4 or h_sum < 1e-6:
            return _DecisionNode(value=leaf_value)

        parent_score = (g_sum * g_sum) / (h_sum + self.reg_lambda)
        best_gain = 1e-7
        best_split = None
        x_sub, g_sub, h_sub = x[indices], g[indices], h[indices]
        for col, thresholds in enumerate(candidates):
            if thresholds.size == 0:
                continue
            col_vals = x_sub[:, col]
            for thr in thresholds:
                left_mask = col_vals <= thr
                n_left = int(left_mask.sum())
                if n_left < 2 or n_left > len(indices) - 2:
                    continue
                g_l = float(g_sub[left_mask].sum())
                h_l = float(h_sub[left_mask].sum())
                g_r = g_sum - g_l
                h_r = h_sum - h_l
                gain = 0.5 * (
                    (g_l * g_l) / (h_l + self.reg_lambda)
                    + (g_r * g_r) / (h_r + self.reg_lambda)
                    - parent_score
                )
                if gain > best_gain:
                    best_gain = gain
                    best_split = (col, float(thr), left_mask)
        if best_split is None:
            return _DecisionNode(value=leaf_value)
        col, thr, left_mask = best_split
        left_node = self._fit_node(x, g, h, indices[left_mask], candidates, depth + 1)
        right_node = self._fit_node(x, g, h, indices[~left_mask], candidates, depth + 1)
        return _DecisionNode(feature=col, threshold=thr, left=left_node, right=right_node)

    def _predict_tree(self, node, x):
        if node.value is not None:
            return np.full(len(x), node.value, dtype=np.float64)
        mask = x[:, node.feature] <= node.threshold
        output = np.empty(len(x), dtype=np.float64)
        if mask.any():
            output[mask] = self._predict_tree(node.left, x[mask])
        if (~mask).any():
            output[~mask] = self._predict_tree(node.right, x[~mask])
        return output

    def fit(self, x_train, y_train, x_val, y_val):
        x_tr = np.asarray(x_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64)
        x_va = np.asarray(x_val, dtype=np.float64)
        y_va = np.asarray(y_val, dtype=np.float64)
        if np.unique(y_tr).size != 2 or np.unique(y_va).size != 2:
            raise ValueError("GBDT fitting and validation each need positive and negative examples.")

        pos_rate = float(np.clip(y_tr.mean(), 1e-6, 1.0 - 1e-6))
        self.base_score = float(np.log(pos_rate / (1.0 - pos_rate)))
        pred_tr = np.full(len(y_tr), self.base_score, dtype=np.float64)
        pred_va = np.full(len(y_va), self.base_score, dtype=np.float64)
        candidates = self._candidate_thresholds(x_tr)
        all_idx = np.arange(len(y_tr))

        best_loss = self._log_loss(y_va, pred_va)
        best_count = 0
        stale = 0
        self.trees = []
        for _ in range(self.n_estimators):
            prob = self._sigmoid(pred_tr)
            grad = prob - y_tr
            hess = np.maximum(prob * (1.0 - prob), 1e-6)
            tree = self._fit_node(x_tr, grad, hess, all_idx, candidates, 0)
            pred_tr = pred_tr + self.learning_rate * self._predict_tree(tree, x_tr)
            pred_va = pred_va + self.learning_rate * self._predict_tree(tree, x_va)
            self.trees.append(tree)
            val_loss = self._log_loss(y_va, pred_va)
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_count = len(self.trees)
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.trees = self.trees[:best_count]
        return self

    def predict_logits(self, x):
        arr = np.asarray(x, dtype=np.float64)
        scores = np.full(len(arr), self.base_score, dtype=np.float64)
        for tree in self.trees:
            scores = scores + self.learning_rate * self._predict_tree(tree, arr)
        return scores


class L1BlockLinker:
    """Table S1C L1 block-statistic linker comparing Logistic and GBDT on validation AUC."""

    def __init__(self, logistic, gbdt, selected_family, val_aucs, *, count=8, mode="cosine", bits=4):
        self.logistic = logistic
        self.gbdt = gbdt
        self.selected_family = selected_family
        self.val_aucs = dict(val_aucs)
        self.count = count
        self.mode = mode
        self.bits = bits

    @torch.no_grad()
    def score_features(self, pair_features, family=None):
        chosen = family or self.selected_family
        if chosen == "logistic":
            return self.logistic(pair_features).cpu().numpy()
        if chosen == "gbdt":
            return self.gbdt.predict_logits(pair_features.cpu().numpy())
        raise ValueError(f"Unknown L1 linker family: {chosen}")

    @torch.no_grad()
    def score(self, first, second, pairs, device, family=None):
        a = block_features(first.to(device), self.count, mode=self.mode, bits=self.bits)
        b = block_features(second.to(device), self.count, mode=self.mode, bits=self.bits)
        pair_feats = select_pair_features(a, b, pairs, device)
        return self.score_features(pair_feats, family=family)

    def summary(self):
        return {
            "selected_family": self.selected_family,
            "descriptor_dim": 2 * self.count,
            "validation_auc": self.val_aucs,
        }


class SiameseBilinearScorer(nn.Module):
    """Table S1C/S1D L2 symmetric Siamese and bilinear-interaction MLP pair scorer."""

    def __init__(self, center, scale, hidden=320, embed_dim=128, bilinear_dim=20, head_hidden=160):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        dim = center.numel()
        self.encoder = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )
        self.bilinear = nn.Bilinear(embed_dim, embed_dim, bilinear_dim)
        self.head = nn.Sequential(
            nn.Linear(3 * embed_dim + bilinear_dim, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, 1),
        )

    def encode_branch(self, x):
        return self.encoder((x - self.center) / self.scale)

    def forward(self, left, right):
        ha = self.encode_branch(left)
        hb = self.encode_branch(right)
        sym_bilinear = 0.5 * (self.bilinear(ha, hb) + self.bilinear(hb, ha))
        interaction = torch.cat(((ha - hb).abs(), ha * hb, 0.5 * (ha + hb), sym_bilinear), dim=-1)
        return self.head(interaction).squeeze(-1)


def fit_siamese_bilinear(
    fit_left, fit_right, fit_labels, val_left, val_right, val_labels, *, epochs=20, lr=0.001, weight_decay=0.0001,
):
    device = fit_left.device
    y_fit = torch.as_tensor(fit_labels, dtype=fit_left.dtype, device=device)
    y_val = torch.as_tensor(val_labels, dtype=fit_left.dtype, device=device)
    if y_fit.unique().numel() != 2 or y_val.unique().numel() != 2:
        raise ValueError("Fitting and validation each need positive and negative examples.")
    pooled = torch.cat((fit_left, fit_right), dim=0)
    model = SiameseBilinearScorer(
        pooled.mean(0), pooled.std(0, correction=0).clamp_min(1e-6),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(y_fit), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(fit_left[batch], fit_right[batch])
            loss = F.binary_cross_entropy_with_logits(logits, y_fit[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = []
            for start in range(0, len(y_val), 512):
                val_logits.append(model(val_left[start:start + 512], val_right[start:start + 512]))
            cost = float(F.binary_cross_entropy_with_logits(torch.cat(val_logits), y_val))
        if cost < best:
            best = cost
            state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    if state is None:
        raise ValueError("Pair scorer fitting needs a positive epoch budget and finite observations.")
    model.load_state_dict(state)
    return model.eval()


class DualBranchJointScorer(nn.Module):
    """Symmetric J1 dual-branch scorer combining template and explanation pairs."""

    def __init__(
        self, t_center, t_scale, e_center, e_scale,
        t_hidden=384, t_embed=160, e_hidden=128, e_embed=64, bilinear_dim=22, head_hidden=176,
    ):
        super().__init__()
        self.register_buffer("t_center", t_center)
        self.register_buffer("t_scale", t_scale)
        self.register_buffer("e_center", e_center)
        self.register_buffer("e_scale", e_scale)
        self.template_branch = nn.Sequential(
            nn.Linear(t_center.numel(), t_hidden),
            nn.LayerNorm(t_hidden),
            nn.ReLU(),
            nn.Linear(t_hidden, t_embed),
            nn.LayerNorm(t_embed),
            nn.ReLU(),
        )
        self.template_bilinear = nn.Bilinear(t_embed, t_embed, bilinear_dim)
        self.explanation_branch = nn.Sequential(
            nn.Linear(e_center.numel(), e_hidden),
            nn.LayerNorm(e_hidden),
            nn.ReLU(),
            nn.Linear(e_hidden, e_embed),
            nn.LayerNorm(e_embed),
            nn.ReLU(),
        )
        fusion_in = 3 * t_embed + bilinear_dim + 3 * e_embed
        self.head = nn.Sequential(nn.Linear(fusion_in, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, t_left, t_right, e_left, e_right):
        ta = self.template_branch((t_left - self.t_center) / self.t_scale)
        tb = self.template_branch((t_right - self.t_center) / self.t_scale)
        t_bil = 0.5 * (self.template_bilinear(ta, tb) + self.template_bilinear(tb, ta))
        ea = self.explanation_branch((e_left - self.e_center) / self.e_scale)
        eb = self.explanation_branch((e_right - self.e_center) / self.e_scale)
        fused = torch.cat(
            ((ta - tb).abs(), ta * tb, 0.5 * (ta + tb), t_bil, (ea - eb).abs(), ea * eb, 0.5 * (ea + eb)),
            dim=-1,
        )
        return self.head(fused).squeeze(-1)


def fit_joint_scorer(
    fit_t_left, fit_t_right, fit_e_left, fit_e_right, fit_labels,
    val_t_left, val_t_right, val_e_left, val_e_right, val_labels,
    *, epochs=20, lr=0.001, weight_decay=0.0001,
):
    device = fit_t_left.device
    y_fit = torch.as_tensor(fit_labels, dtype=fit_t_left.dtype, device=device)
    y_val = torch.as_tensor(val_labels, dtype=fit_t_left.dtype, device=device)
    if y_fit.unique().numel() != 2 or y_val.unique().numel() != 2:
        raise ValueError("Joint scorer fitting and validation each need positive and negative examples.")
    t_pool = torch.cat((fit_t_left, fit_t_right), dim=0)
    e_pool = torch.cat((fit_e_left, fit_e_right), dim=0)
    model = DualBranchJointScorer(
        t_pool.mean(0), t_pool.std(0, correction=0).clamp_min(1e-6),
        e_pool.mean(0), e_pool.std(0, correction=0).clamp_min(1e-6),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(y_fit), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(fit_t_left[batch], fit_t_right[batch], fit_e_left[batch], fit_e_right[batch])
            loss = F.binary_cross_entropy_with_logits(logits, y_fit[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = []
            for start in range(0, len(y_val), 512):
                val_logits.append(model(
                    val_t_left[start:start + 512], val_t_right[start:start + 512],
                    val_e_left[start:start + 512], val_e_right[start:start + 512],
                ))
            cost = float(F.binary_cross_entropy_with_logits(torch.cat(val_logits), y_val))
        if cost < best:
            best = cost
            state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    if state is None:
        raise ValueError("Joint scorer fitting needs a positive epoch budget and finite observations.")
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def l0_scores(first, second, pairs, device, mode="cosine"):
    a, b = first[pairs.left].to(device), second[pairs.right].to(device)
    if mode == "hamming":
        scores = 1 - (a != b).float().mean(dim=-1)
    else:
        scores = F.cosine_similarity(a, b, dim=-1)
    return scores.cpu().numpy()


@torch.no_grad()
def learned_scores(model, first, second, pairs, device):
    if isinstance(model, SiameseBilinearScorer):
        left, right = _select_endpoints(first, second, pairs, device)
        outputs = []
        for start in range(0, len(left), 512):
            outputs.append(model(left[start:start + 512], right[start:start + 512]).cpu())
        return torch.cat(outputs).numpy()
    return model(select_pair_features(first, second, pairs, device)).cpu().numpy()


def _pool_domain_pairs(pair_sets, pairs, device):
    lefts, rights, labels = [], [], []
    for first, second in pair_sets:
        left, right = _select_endpoints(first, second, pairs, device)
        lefts.append(left)
        rights.append(right)
        labels.append(pairs.labels)
    return torch.cat(lefts, dim=0), torch.cat(rights, dim=0), np.concatenate(labels)


def _normalize_pair_sets(fit_pair_sets, val_pair_sets=None):
    if val_pair_sets is None:
        # Backward compatibility for flat [fit_a, fit_b, val_a, val_b] input.
        if len(fit_pair_sets) != 4:
            raise ValueError("Pass (fit_pair_sets, val_pair_sets) or a 4-tensor [fit_a, fit_b, val_a, val_b] list.")
        return [(fit_pair_sets[0], fit_pair_sets[1])], [(fit_pair_sets[2], fit_pair_sets[3])]
    return list(fit_pair_sets), list(val_pair_sets)


def fit_linkage(
    fit_pair_sets, val_pair_sets, fit_pair, val_pair, device, blocks=8, epochs=20, *, mode="cosine", bits=4,
):
    fit_sets, val_sets = _normalize_pair_sets(fit_pair_sets, val_pair_sets)
    stat_blocks = blocks if blocks > 1 else 8
    l1_fit_sets = [
        (block_features(a.to(device), stat_blocks, mode=mode, bits=bits),
         block_features(b.to(device), stat_blocks, mode=mode, bits=bits))
        for a, b in fit_sets
    ]
    l1_val_sets = [
        (block_features(a.to(device), stat_blocks, mode=mode, bits=bits),
         block_features(b.to(device), stat_blocks, mode=mode, bits=bits))
        for a, b in val_sets
    ]
    l1_tr_l, l1_tr_r, l1_y_tr = _pool_domain_pairs(l1_fit_sets, fit_pair, device)
    l1_va_l, l1_va_r, l1_y_va = _pool_domain_pairs(l1_val_sets, val_pair, device)
    l1_x_tr = symmetric_pair_features(l1_tr_l, l1_tr_r)
    l1_x_va = symmetric_pair_features(l1_va_l, l1_va_r)

    logistic = fit_scores(l1_x_tr, l1_y_tr, l1_x_va, l1_y_va, linear=True, epochs=epochs)
    gbdt = GBDTBinaryClassifier(n_estimators=max(20, epochs * 2), max_depth=2, learning_rate=0.1, reg_lambda=1.0)
    gbdt.fit(l1_x_tr.cpu().numpy(), l1_y_tr, l1_x_va.cpu().numpy(), l1_y_va)
    with torch.no_grad():
        val_aucs = {
            "logistic": roc_auc(l1_y_va, logistic(l1_x_va).cpu().numpy()),
            "gbdt": roc_auc(l1_y_va, gbdt.predict_logits(l1_x_va.cpu().numpy())),
        }
    selected = "gbdt" if val_aucs["gbdt"] > val_aucs["logistic"] else "logistic"
    l1_model = L1BlockLinker(logistic, gbdt, selected, val_aucs, count=stat_blocks, mode=mode, bits=bits)

    l2_tr_l, l2_tr_r, l2_y_tr = _pool_domain_pairs(fit_sets, fit_pair, device)
    l2_va_l, l2_va_r, l2_y_va = _pool_domain_pairs(val_sets, val_pair, device)
    l2_model = fit_siamese_bilinear(l2_tr_l, l2_tr_r, l2_y_tr, l2_va_l, l2_va_r, l2_y_va, epochs=epochs)
    return {"L1": l1_model, "L2": l2_model}


def score_linkage(models, first, second, pairs, device, blocks=8, mode="cosine"):
    l1 = models["L1"]
    l1_scores = (
        l1.score(first, second, pairs, device) if isinstance(l1, L1BlockLinker)
        else learned_scores(l1, block_features(first.to(device), blocks), block_features(second.to(device), blocks), pairs, device)
    )
    return {
        "L0": l0_scores(first, second, pairs, device, mode),
        "L1": l1_scores,
        "L2": learned_scores(models["L2"], first, second, pairs, device),
    }


def summarize_keys(evaluations, labels):
    summary = {}
    for method in evaluations[0]:
        results = [roc_summary(labels, scores[method]) for scores in evaluations]
        aucs = [item["auc"] for item in results]
        summary[method] = {
            "mean_auc": float(np.mean(aucs)),
            "sample_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
            "max_auc": max(aucs), "by_key_pair": results,
        }
    return summary


def select_known_pair_indices(rows, budget, *, seed=42):
    """Select one same-acquisition observation per distinct development subject."""
    by_subject = {}
    for idx, row in enumerate(rows):
        by_subject.setdefault(row.subject, []).append(idx)
    subjects = sorted(by_subject)
    if budget < 1 or budget > len(subjects):
        raise ValueError(f"Known-pair budget {budget} requires at least {budget} distinct fitting subjects (found {len(subjects)}).")
    rng = np.random.default_rng(seed)
    chosen_subjects = rng.choice(len(subjects), size=budget, replace=False)
    selected = []
    for subj_idx in sorted(chosen_subjects.tolist()):
        candidates = by_subject[subjects[subj_idx]]
        selected.append(int(candidates[int(rng.integers(len(candidates)))]))
    return np.asarray(selected, dtype=np.int64)


class ResidualMappingAdapter(nn.Module):
    """Closed-form Ridge warm-start plus regularized two-layer residual MLP adapter for KP-F."""

    def __init__(self, weight, bias, x_mean, y_mean, hidden=352):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.register_buffer("x_mean", x_mean)
        self.register_buffer("y_mean", y_mean)
        in_dim, out_dim = weight.shape
        self.residual = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        centered = x - self.x_mean
        linear = centered @ self.weight + self.bias + self.y_mean
        return linear + 0.1 * self.residual(centered)


class BilinearPairAdapter(ResidualMappingAdapter):
    """Bilinear and two-layer residual MLP pair adapter for KP-X cross-domain adaptation."""

    def __init__(self, weight, bias, x_mean, y_mean, hidden=320, bilinear_rank=64, bilinear_dim=16):
        super().__init__(weight, bias, x_mean, y_mean, hidden=hidden)
        out_dim = weight.shape[1]
        self.pair_proj = nn.Sequential(nn.Linear(out_dim, bilinear_rank), nn.ReLU())
        self.pair_bilinear = nn.Bilinear(bilinear_rank, bilinear_rank, bilinear_dim)
        self.pair_head = nn.Linear(bilinear_dim, 1)
        nn.init.zeros_(self.pair_head.weight)
        nn.init.zeros_(self.pair_head.bias)

    def score_pair(self, source, target):
        adapted = self.forward(source)
        cosine = F.cosine_similarity(adapted, target, dim=-1)
        pa = self.pair_proj(F.normalize(adapted, dim=-1))
        pb = self.pair_proj(F.normalize(target, dim=-1))
        sym_bil = 0.5 * (self.pair_bilinear(pa, pb) + self.pair_bilinear(pb, pa))
        return cosine + 0.1 * self.pair_head(sym_bil).squeeze(-1)


def fit_mapping_adapter(
    source_known, target_known, device, *, val_source=None, val_target=None,
    ridge_grid=(0.1, 1.0, 10.0, 50.0, 200.0), epochs=100, lr=0.001, bilinear=False,
):
    """Fit effective mapping on the m supplied known pairs using LOO-selected Ridge + validation-gated adapter."""
    x = source_known.to(device=device, dtype=torch.float32)
    y = target_known.to(device=device, dtype=torch.float32)
    m = len(x)
    if m < 2:
        raise ValueError("Mapping adaptation requires at least two known pairs.")
    x_mean = x.mean(dim=0, keepdim=True)
    y_mean = y.mean(dim=0, keepdim=True)
    xc = x - x_mean
    yc = y - y_mean
    # Dual-form Ridge regression via m x m Gram matrix K = xc @ xc.T with exact LOO error selection.
    gram = xc @ xc.T
    eye_m = torch.eye(m, device=device, dtype=torch.float32)
    best_loo, best_weight = float("inf"), None
    for lam in ridge_grid:
        inv = torch.linalg.solve(gram + lam * eye_m, eye_m)
        alpha = inv @ yc
        # Exact leave-one-out residual for kernel Ridge: alpha_i / inv_ii
        loo_err = float((alpha / inv.diagonal().clamp_min(1e-8)[:, None]).square().mean())
        if loo_err < best_loo:
            best_loo = loo_err
            best_weight = xc.T @ alpha
    bias = torch.zeros(y.shape[-1], device=device, dtype=torch.float32)
    adapter_cls = BilinearPairAdapter if bilinear else ResidualMappingAdapter
    adapter = adapter_cls(
        best_weight.detach(), bias, x_mean.squeeze(0).detach(), y_mean.squeeze(0).detach(),
    ).to(device)
    if val_source is None or val_target is None or epochs <= 0:
        return adapter.eval()

    xv = val_source.to(device=device, dtype=torch.float32)
    yv = val_target.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        best_val = float(F.mse_loss(adapter(xv), yv))
    best_state = {name: tensor.detach().clone() for name, tensor in adapter.state_dict().items()}
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(epochs):
        adapter.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(adapter(x), y)
        if bilinear and m >= 4:
            # Contrastive bilinear pair alignment on the m known pairs (matched vs rolled mismatched).
            pos_score = adapter.score_pair(x, y)
            neg_score = adapter.score_pair(x, torch.roll(y, shifts=1, dims=0))
            pair_loss = F.softplus(neg_score - pos_score + 0.1).mean()
            loss = loss + 0.1 * pair_loss
        loss.backward()
        optimizer.step()
        adapter.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(adapter(xv), yv))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {name: tensor.detach().clone() for name, tensor in adapter.state_dict().items()}
    adapter.load_state_dict(best_state)
    return adapter.eval()


@torch.no_grad()
def apply_adapter(adapter, tensors, device, batch_size=256):
    outputs = []
    for chunk in tensors.split(batch_size):
        outputs.append(adapter(chunk.to(device, dtype=torch.float32)).cpu())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def score_kpf_linkage(adapter_left, adapter_right, first, second, pairs, device):
    """Map both domains into the unprotected feature space via KP-F adapters and score cross-observation pairs."""
    left = adapter_left(first[pairs.left].to(device, dtype=torch.float32))
    right = adapter_right(second[pairs.right].to(device, dtype=torch.float32))
    return F.cosine_similarity(left, right, dim=-1).cpu().numpy()


@torch.no_grad()
def score_kpx_linkage(adapter_ab, adapter_ba, first, second, pairs, device):
    """Score cross-domain pairs symmetrically via KP-X forward/reverse bilinear pair adapters."""
    a = first[pairs.left].to(device, dtype=torch.float32)
    b = second[pairs.right].to(device, dtype=torch.float32)
    s_ab = adapter_ab.score_pair(a, b) if hasattr(adapter_ab, "score_pair") else F.cosine_similarity(adapter_ab(a), b, dim=-1)
    s_ba = adapter_ba.score_pair(b, a) if hasattr(adapter_ba, "score_pair") else F.cosine_similarity(a, adapter_ba(b), dim=-1)
    return (0.5 * (s_ab + s_ba)).cpu().numpy()
