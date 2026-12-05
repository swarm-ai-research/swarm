"""Stage 1: Five Genuinely Diverse Base Model Families + Level-2 Stacker & Calibration.

All implemented in clean, vectorized, BLAS-accelerated NumPy/SciPy with exact parameter
accounting and deterministic seeding:
  1. SparseTFIDFLogistic : L2 Multinomial L-BFGS over ~27k sparse Char/Word TF-IDF + dense
  2. HistGBDT            : 2nd-order Newton-Raphson Histogram GBDT (64 bins, depth=6, 100 rounds)
  3. ExtraTreesBagged    : Bagged Randomized Multi-Class Extra-Trees (80 deep trees, Gini)
  4. ResidualMLP         : 3-Block Residual MLP (width=256, LayerNorm, SiLU, AdamW, Cosine, EMA)
  5. NystromMultiKernel  : Multi-scale Nyström RBF Kernel Logistic (500 landmarks x 3 scales)
  + Level-2 Stacker      : Meta-Logistic + Meta-HistGBDT blend + Temperature Scaling + Nested Thresholds
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from data_and_cv import NUM_CLASSES
from scipy import optimize, sparse


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


# =============================================================================
# MODEL 1: Sparse Multi-Field Char+Word TF-IDF L2 Multinomial Logistic (L-BFGS)
# =============================================================================
class SparseTFIDFLogistic:
    def __init__(self, reg_lambda: float = 1e-4, maxiter: int = 120, n_classes: int = NUM_CLASSES):
        self.reg_lambda = reg_lambda
        self.maxiter = maxiter
        self.n_classes = n_classes
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    @property
    def n_params(self) -> int:
        if self.W is None or self.b is None:
            return 0
        return int(self.W.size + self.b.size)

    def fit(self, X: sparse.csr_matrix, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "SparseTFIDFLogistic":
        n, d = X.shape
        K = self.n_classes
        Y_oh = np.zeros((n, K), dtype=np.float64)
        Y_oh[np.arange(n), y] = 1.0
        if sample_weight is None:
            w = np.ones(n, dtype=np.float64) / n
        else:
            w = sample_weight.astype(np.float64)
            w = w / np.sum(w)

        Xt = X.T.tocsr()
        lam = self.reg_lambda

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[: d * K].reshape(d, K)
            b = theta[d * K :]
            logits = X.dot(W) + b[None, :]
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            P = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            # Weighted cross-entropy
            log_p = logits - np.log(np.sum(exp_l, axis=1, keepdims=True))
            ce = -float(np.sum(w * log_p[np.arange(n), y]))
            reg = 0.5 * lam * float(np.sum(W * W))
            diff = (P - Y_oh) * w[:, None]
            gW = Xt.dot(diff) + lam * W
            gb = np.sum(diff, axis=0)
            return ce + reg, np.concatenate([gW.ravel(), gb])

        theta0 = np.zeros(d * K + K, dtype=np.float64)
        res = optimize.minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.maxiter, "ftol": 1e-7},
        )
        self.W = res.x[: d * K].reshape(d, K).astype(np.float32)
        self.b = res.x[d * K :].astype(np.float32)
        return self

    def predict_logits(self, X: sparse.csr_matrix) -> np.ndarray:
        assert self.W is not None and self.b is not None
        return (X.dot(self.W) + self.b[None, :]).astype(np.float64)

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        return softmax(self.predict_logits(X))


# =============================================================================
# MODEL 2: 2nd-Order Newton-Raphson Multi-Class Histogram GBDT
# =============================================================================
@dataclass
class _FastHistTree:
    feat: np.ndarray      # (n_nodes,) int32, -1 for leaf
    thresh: np.ndarray    # (n_nodes,) int32 bin threshold (<= goes left)
    left: np.ndarray      # (n_nodes,) int32
    right: np.ndarray     # (n_nodes,) int32
    val: np.ndarray       # (n_nodes,) float32 leaf values

    def predict_bins(self, X_bins: np.ndarray) -> np.ndarray:
        n = X_bins.shape[0]
        nodes = np.zeros(n, dtype=np.int32)
        feat = self.feat
        thresh = self.thresh
        left = self.left
        right = self.right
        while True:
            f = feat[nodes]
            active = f >= 0
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            go_left = X_bins[idx, f[idx]] <= thresh[nodes[idx]]
            nodes[idx] = np.where(go_left, left[nodes[idx]], right[nodes[idx]])
        return self.val[nodes]


class QuantileBinner:
    def __init__(self, n_bins: int = 64):
        self.n_bins = n_bins
        self.edges: list[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "QuantileBinner":
        d = X.shape[1]
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.edges = []
        # Subsample for fast quantile estimation
        sub = X[:: max(1, len(X) // 25000)]
        for j in range(d):
            col = sub[:, j]
            e = np.unique(np.quantile(col, qs))
            self.edges.append(e.astype(np.float32))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        out = np.empty((n, d), dtype=np.uint8)
        for j, e in enumerate(self.edges):
            if len(e) == 0:
                out[:, j] = 0
            else:
                out[:, j] = np.searchsorted(e, X[:, j], side="right").astype(np.uint8)
        return out


class HistGBDT:
    """Vectorized 2nd-order Newton-Raphson Multi-Class Histogram GBDT."""

    def __init__(
        self,
        n_rounds: int = 90,
        max_depth: int = 6,
        lr: float = 0.10,
        n_bins: int = 64,
        reg_lambda: float = 2.0,
        min_child_weight: float = 5.0,
        min_gain: float = 1e-4,
        colsample: float = 0.50,
        subsample: float = 0.80,
        n_classes: int = NUM_CLASSES,
        seed: int = 42,
    ):
        self.n_rounds = n_rounds
        self.max_depth = max_depth
        self.lr = lr
        self.n_bins = n_bins
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.min_gain = min_gain
        self.colsample = colsample
        self.subsample = subsample
        self.n_classes = n_classes
        self.seed = seed
        self.binner = QuantileBinner(n_bins=n_bins)
        self.init_logits: np.ndarray | None = None
        self.trees: list[list[_FastHistTree]] = []

    @property
    def n_params(self) -> int:
        total = self.n_classes
        for rnd in self.trees:
            for t in rnd:
                # Each internal node has (feat, thresh), each leaf has val
                n_int = int(np.sum(t.feat >= 0))
                n_leaf = int(np.sum(t.feat < 0))
                total += 2 * n_int + n_leaf
        return total

    def _fit_one_tree(
        self,
        X_cols: list[np.ndarray],
        g: np.ndarray,
        h: np.ndarray,
        row_idx: np.ndarray,
        col_idx: np.ndarray,
    ) -> _FastHistTree:
        max_nodes = (1 << (self.max_depth + 1)) - 1
        feat = np.full(max_nodes, -1, dtype=np.int32)
        thresh = np.zeros(max_nodes, dtype=np.int32)
        left = np.full(max_nodes, -1, dtype=np.int32)
        right = np.full(max_nodes, -1, dtype=np.int32)
        val = np.zeros(max_nodes, dtype=np.float32)

        B = self.n_bins
        lam = self.reg_lambda
        mcw = self.min_child_weight
        mg = self.min_gain
        C = len(col_idx)

        def build_hists(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            g_sub = g[idxs]
            h_sub = h[idxs]
            gh = np.empty((C, B), dtype=np.float64)
            hh = np.empty((C, B), dtype=np.float64)
            for ci, f in enumerate(col_idx):
                c_vals = X_cols[f][idxs]
                gh[ci] = np.bincount(c_vals, weights=g_sub, minlength=B)
                hh[ci] = np.bincount(c_vals, weights=h_sub, minlength=B)
            return gh, hh

        node_cnt = 1
        root_gh, root_hh = build_hists(row_idx)
        # Stack of (node_id, depth, indices, gh_hist, hh_hist)
        stack: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = [
            (0, 0, row_idx, root_gh, root_hh)
        ]

        while stack:
            nid, depth, idxs, gh, hh = stack.pop()
            G_tot = float(gh[0].sum())
            H_tot = float(hh[0].sum())
            val[nid] = float(-G_tot / (H_tot + lam))

            if depth >= self.max_depth or len(idxs) < 20 or H_tot < 2.0 * mcw:
                continue

            # Vectorized gain scan across ALL C features and B-1 split thresholds simultaneously!
            parent_score = (G_tot * G_tot) / (H_tot + lam)
            GL = np.cumsum(gh[:, :-1], axis=1)
            HL = np.cumsum(hh[:, :-1], axis=1)
            GR = G_tot - GL
            HR = H_tot - HL
            valid = (HL >= mcw) & (HR >= mcw)
            if not np.any(valid):
                continue

            gains = np.where(
                valid,
                0.5 * ((GL * GL) / (HL + lam) + (GR * GR) / (HR + lam) - parent_score),
                -1.0,
            )
            flat_best = int(np.argmax(gains))
            best_ci, best_b = divmod(flat_best, B - 1)
            best_gain = float(gains[best_ci, best_b])
            if best_gain <= mg:
                continue

            best_f = int(col_idx[best_ci])
            go_left = X_cols[best_f][idxs] <= best_b
            l_idx = idxs[go_left]
            r_idx = idxs[~go_left]
            if len(l_idx) == 0 or len(r_idx) == 0:
                continue

            lid = node_cnt
            rid = node_cnt + 1
            node_cnt += 2
            feat[nid] = best_f
            thresh[nid] = best_b
            left[nid] = lid
            right[nid] = rid

            # LightGBM histogram subtraction trick: build ONLY for smaller child!
            if depth + 1 < self.max_depth:
                if len(l_idx) <= len(r_idx):
                    l_gh, l_hh = build_hists(l_idx)
                    r_gh, r_hh = gh - l_gh, hh - l_hh
                else:
                    r_gh, r_hh = build_hists(r_idx)
                    l_gh, l_hh = gh - r_gh, hh - r_hh
                stack.append((rid, depth + 1, r_idx, r_gh, r_hh))
                stack.append((lid, depth + 1, l_idx, l_gh, l_hh))
            else:
                # At max_depth leaves, compute exact Newton leaf weights directly without building histograms
                val[lid] = float(-g[l_idx].sum() / (h[l_idx].sum() + lam))
                val[rid] = float(-g[r_idx].sum() / (h[r_idx].sum() + lam))

        return _FastHistTree(
            feat=feat[:node_cnt].copy(),
            thresh=thresh[:node_cnt].copy(),
            left=left[:node_cnt].copy(),
            right=right[:node_cnt].copy(),
            val=val[:node_cnt].copy(),
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        soft_targets: np.ndarray | None = None,
    ) -> "HistGBDT":
        """Fit on hard labels y OR soft probability matrix soft_targets (for distillation!)."""
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        K = self.n_classes
        X_bins = self.binner.fit(X).transform(X)
        X_cols = [np.ascontiguousarray(X_bins[:, j]) for j in range(d)]

        if soft_targets is not None:
            Y = soft_targets.astype(np.float64)
        else:
            assert y is not None
            Y = np.zeros((n, K), dtype=np.float64)
            Y[np.arange(n), y] = 1.0

        priors = np.clip(Y.mean(axis=0), 1e-6, 1.0)
        self.init_logits = np.log(priors).astype(np.float64)
        F = np.tile(self.init_logits, (n, 1))
        self.trees = []

        n_cols = max(1, int(round(d * self.colsample)))
        n_rows = max(1, int(round(n * self.subsample)))

        for _ in range(self.n_rounds):
            P = softmax(F)
            rnd_trees: list[_FastHistTree] = []
            for k in range(K):
                g = P[:, k] - Y[:, k]
                h = np.maximum(2.0 * P[:, k] * (1.0 - P[:, k]), 1e-4)
                if n_rows < n:
                    r_idx = rng.choice(n, size=n_rows, replace=False)
                else:
                    r_idx = np.arange(n)
                c_idx = rng.choice(d, size=n_cols, replace=False) if n_cols < d else np.arange(d)
                tree = self._fit_one_tree(X_cols, g, h, r_idx, c_idx)
                F[:, k] += self.lr * tree.predict_bins(X_bins)
                rnd_trees.append(tree)
            self.trees.append(rnd_trees)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.init_logits is not None
        X_bins = self.binner.transform(X)
        F = np.tile(self.init_logits, (X.shape[0], 1))
        lr = self.lr
        for rnd in self.trees:
            for k, tree in enumerate(rnd):
                F[:, k] += lr * tree.predict_bins(X_bins)
        return F

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X))


# =============================================================================
# MODEL 3: Bagged Multi-Class Randomized Extra-Trees Forest
# =============================================================================
@dataclass
class _ExtraTree:
    feat: np.ndarray
    thresh: np.ndarray
    left: np.ndarray
    right: np.ndarray
    probs: np.ndarray  # (n_nodes, K) float32

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        nodes = np.zeros(n, dtype=np.int32)
        feat = self.feat
        thresh = self.thresh
        left = self.left
        right = self.right
        while True:
            f = feat[nodes]
            active = f >= 0
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            go_left = X[idx, f[idx]] <= thresh[nodes[idx]]
            nodes[idx] = np.where(go_left, left[nodes[idx]], right[nodes[idx]])
        return self.probs[nodes]


class ExtraTreesBagged:
    """Fast vectorized Extra-Trees (Geurts et al.) with multi-class Gini impurity."""

    def __init__(
        self,
        n_trees: int = 80,
        max_depth: int = 12,
        max_features: int = 24,
        min_samples_leaf: int = 12,
        subsample: float = 0.70,
        n_classes: int = NUM_CLASSES,
        seed: int = 42,
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.n_classes = n_classes
        self.seed = seed
        self.trees: list[_ExtraTree] = []

    @property
    def n_params(self) -> int:
        total = 0
        for t in self.trees:
            n_int = int(np.sum(t.feat >= 0))
            n_leaf = int(np.sum(t.feat < 0))
            total += 2 * n_int + n_leaf * self.n_classes
        return total

    def _fit_tree(self, X: np.ndarray, Y_oh: np.ndarray, rng: np.random.Generator) -> _ExtraTree:
        n, d = X.shape
        K = self.n_classes
        n_sub = max(1, int(round(n * self.subsample)))
        root_idx = rng.choice(n, size=n_sub, replace=False)

        max_nodes = min((1 << (self.max_depth + 1)) - 1, 2 * (n_sub // max(self.min_samples_leaf, 1)) + 16)
        feat = np.full(max_nodes, -1, dtype=np.int32)
        thresh = np.zeros(max_nodes, dtype=np.float32)
        left = np.full(max_nodes, -1, dtype=np.int32)
        right = np.full(max_nodes, -1, dtype=np.int32)
        probs = np.zeros((max_nodes, K), dtype=np.float32)

        node_cnt = 1
        stack: list[tuple[int, int, np.ndarray]] = [(0, 0, root_idx)]
        m_feat = min(self.max_features, d)
        min_leaf = self.min_samples_leaf

        while stack:
            nid, depth, idxs = stack.pop()
            cnts = Y_oh[idxs].sum(axis=0)
            tot = float(cnts.sum())
            probs[nid] = (cnts + 0.1) / (tot + 0.1 * K)

            if depth >= self.max_depth or len(idxs) < 2 * min_leaf or node_cnt + 2 > max_nodes:
                continue
            # Pure node check
            if cnts.max() >= tot - 1e-6:
                continue

            parent_gini = 1.0 - float(np.sum((cnts / tot) ** 2))
            cands = rng.choice(d, size=m_feat, replace=False)
            X_sub = X[idxs][:, cands]
            # Vectorized random thresholds between min and max of each candidate feature
            c_min = X_sub.min(axis=0)
            c_max = X_sub.max(axis=0)
            span = c_max - c_min
            valid_c = span > 1e-7
            if not np.any(valid_c):
                continue

            # Draw 2 random thresholds per candidate feature for sharper Extra-Trees splits
            best_imp = 1e-6
            best_f = -1
            best_t = 0.0
            Y_sub = Y_oh[idxs]

            for _ in range(2):
                ts = c_min + rng.uniform(0.05, 0.95, size=m_feat).astype(np.float32) * span
                L_mask = X_sub <= ts[None, :]  # (m, m_feat)
                nL = L_mask.sum(axis=0).astype(np.float64)
                nR = tot - nL
                ok = valid_c & (nL >= min_leaf) & (nR >= min_leaf)
                if not np.any(ok):
                    continue
                # Matrix multiply: (m_feat, m) @ (m, K) -> (m_feat, K) class counts on left!
                ok_idx = np.flatnonzero(ok)
                cL = L_mask[:, ok_idx].T.astype(np.float32) @ Y_sub  # (n_ok, K)
                cR = cnts[None, :] - cL
                nL_ok = nL[ok_idx]
                nR_ok = nR[ok_idx]
                gini_L = 1.0 - np.sum(cL * cL, axis=1) / (nL_ok * nL_ok)
                gini_R = 1.0 - np.sum(cR * cR, axis=1) / (nR_ok * nR_ok)
                imp = parent_gini - (nL_ok * gini_L + nR_ok * gini_R) / tot
                j_best = int(np.argmax(imp))
                if imp[j_best] > best_imp:
                    best_imp = float(imp[j_best])
                    ci = ok_idx[j_best]
                    best_f = int(cands[ci])
                    best_t = float(ts[ci])

            if best_f < 0:
                continue
            go_l = X[idxs, best_f] <= best_t
            l_idx = idxs[go_l]
            r_idx = idxs[~go_l]
            lid, rid = node_cnt, node_cnt + 1
            node_cnt += 2
            feat[nid] = best_f
            thresh[nid] = best_t
            left[nid] = lid
            right[nid] = rid
            stack.append((rid, depth + 1, r_idx))
            stack.append((lid, depth + 1, l_idx))

        return _ExtraTree(
            feat=feat[:node_cnt].copy(),
            thresh=thresh[:node_cnt].copy(),
            left=left[:node_cnt].copy(),
            right=right[:node_cnt].copy(),
            probs=probs[:node_cnt].copy(),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExtraTreesBagged":
        rng = np.random.default_rng(self.seed)
        n = len(y)
        Y_oh = np.zeros((n, self.n_classes), dtype=np.float32)
        Y_oh[np.arange(n), y] = 1.0
        self.trees = [self._fit_tree(X, Y_oh, rng) for _ in range(self.n_trees)]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        acc = np.zeros((X.shape[0], self.n_classes), dtype=np.float64)
        for t in self.trees:
            acc += t.predict_proba(X)
        return acc / len(self.trees)


# =============================================================================
# MODEL 4: Deep Residual MLP (LayerNorm + SiLU + Dropout + Cosine AdamW + EMA)
# =============================================================================
class ResidualMLP:
    """Pure NumPy BLAS-accelerated 3-Block Residual MLP."""

    def __init__(
        self,
        hidden_dim: int = 256,
        n_blocks: int = 3,
        epochs: int = 22,
        batch_size: int = 512,
        lr: float = 2.5e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.15,
        label_smoothing: float = 0.015,
        n_classes: int = NUM_CLASSES,
        seed: int = 42,
    ):
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.label_smoothing = label_smoothing
        self.n_classes = n_classes
        self.seed = seed
        self.params: dict[str, np.ndarray] = {}

    @property
    def n_params(self) -> int:
        return sum(int(v.size) for v in self.params.values())

    @staticmethod
    def _silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
        return x * sig, sig

    @staticmethod
    def _ln_fwd(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
        mu = x.mean(axis=1, keepdims=True)
        xc = x - mu
        var = np.mean(xc * xc, axis=1, keepdims=True)
        inv = 1.0 / np.sqrt(var + eps)
        xh = xc * inv
        return xh * g[None, :] + b[None, :], (xh, inv, g)

    @staticmethod
    def _ln_bwd(dy: np.ndarray, cache):
        xh, inv, g = cache
        d = xh.shape[1]
        dg = np.sum(dy * xh, axis=0)
        db = np.sum(dy, axis=0)
        dxh = dy * g[None, :]
        dx = (inv / d) * (d * dxh - np.sum(dxh, axis=1, keepdims=True) - xh * np.sum(dxh * xh, axis=1, keepdims=True))
        return dx, dg, db

    def _init_params(self, d_in: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        H = self.hidden_dim
        K = self.n_classes
        p: dict[str, np.ndarray] = {
            "W_in": (rng.standard_normal((d_in, H)) * math.sqrt(2.0 / d_in)).astype(np.float32),
            "b_in": np.zeros(H, dtype=np.float32),
            "ln_in_g": np.ones(H, dtype=np.float32),
            "ln_in_b": np.zeros(H, dtype=np.float32),
            "W_out": (rng.standard_normal((H, K)) * math.sqrt(1.0 / H)).astype(np.float32),
            "b_out": np.zeros(K, dtype=np.float32),
        }
        for i in range(self.n_blocks):
            scale = math.sqrt(2.0 / H)
            p[f"b{i}_W1"] = (rng.standard_normal((H, H)) * scale).astype(np.float32)
            p[f"b{i}_b1"] = np.zeros(H, dtype=np.float32)
            p[f"b{i}_W2"] = (rng.standard_normal((H, H)) * scale * 0.5).astype(np.float32)
            p[f"b{i}_b2"] = np.zeros(H, dtype=np.float32)
            p[f"b{i}_lng"] = np.ones(H, dtype=np.float32)
            p[f"b{i}_lnb"] = np.zeros(H, dtype=np.float32)
        return p

    def _forward(self, X: np.ndarray, p: dict[str, np.ndarray], train: bool, rng: np.random.Generator | None = None):
        caches: dict[str, Any] = {}
        z0 = X @ p["W_in"] + p["b_in"][None, :]
        h0, ln0_c = self._ln_fwd(z0, p["ln_in_g"], p["ln_in_b"])
        a0, sig0 = self._silu(h0)
        caches["in"] = (X, h0, sig0, ln0_c)
        h = a0

        keep = 1.0 - self.dropout
        for i in range(self.n_blocks):
            hn, lnc = self._ln_fwd(h, p[f"b{i}_lng"], p[f"b{i}_lnb"])
            u1 = hn @ p[f"b{i}_W1"] + p[f"b{i}_b1"][None, :]
            a1, s1 = self._silu(u1)
            if train and self.dropout > 0.0 and rng is not None:
                mask = (rng.random(a1.shape, dtype=np.float32) < keep).astype(np.float32) / keep
                a1_d = a1 * mask
            else:
                mask = None
                a1_d = a1
            u2 = a1_d @ p[f"b{i}_W2"] + p[f"b{i}_b2"][None, :]
            caches[f"b{i}"] = (hn, u1, s1, mask, a1_d, lnc)
            h = h + u2

        logits = h @ p["W_out"] + p["b_out"][None, :]
        caches["out"] = h
        return logits, caches

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ResidualMLP":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        K = self.n_classes
        p = self._init_params(d, rng)
        ema = {k: v.copy() for k, v in p.items()}
        m_adam = {k: np.zeros_like(v) for k, v in p.items()}
        v_adam = {k: np.zeros_like(v) for k, v in p.items()}

        eps_ls = self.label_smoothing
        Y_smooth = np.full((n, K), eps_ls / K, dtype=np.float32)
        Y_smooth[np.arange(n), y] += 1.0 - eps_ls

        total_steps = self.epochs * max(1, (n + self.batch_size - 1) // self.batch_size)
        step = 0
        b1, b2 = 0.9, 0.999

        for _ep in range(self.epochs):
            perm = rng.permutation(n)
            for st in range(0, n, self.batch_size):
                step += 1
                idx = perm[st : st + self.batch_size]
                xb = X[idx]
                yb = Y_smooth[idx]
                B = len(idx)

                logits, caches = self._forward(xb, p, train=True, rng=rng)
                P = softmax(logits.astype(np.float64)).astype(np.float32)
                dlogits = (P - yb) / B

                grads: dict[str, np.ndarray] = {}
                h_last = caches["out"]
                grads["W_out"] = h_last.T @ dlogits
                grads["b_out"] = dlogits.sum(axis=0)
                dh = dlogits @ p["W_out"].T

                for i in range(self.n_blocks - 1, -1, -1):
                    hn, u1, s1, mask, a1_d, lnc = caches[f"b{i}"]
                    grads[f"b{i}_W2"] = a1_d.T @ dh
                    grads[f"b{i}_b2"] = dh.sum(axis=0)
                    da1_d = dh @ p[f"b{i}_W2"].T
                    da1 = da1_d * mask if mask is not None else da1_d
                    du1 = da1 * (s1 + u1 * s1 * (1.0 - s1))
                    grads[f"b{i}_W1"] = hn.T @ du1
                    grads[f"b{i}_b1"] = du1.sum(axis=0)
                    dhn = du1 @ p[f"b{i}_W1"].T
                    dh_res, dg, db = self._ln_bwd(dhn, lnc)
                    grads[f"b{i}_lng"] = dg
                    grads[f"b{i}_lnb"] = db
                    dh = dh + dh_res

                x_in, h0, sig0, ln0_c = caches["in"]
                dh0 = dh * (sig0 + h0 * sig0 * (1.0 - sig0))
                dz0, dg0, db0 = self._ln_bwd(dh0, ln0_c)
                grads["ln_in_g"] = dg0
                grads["ln_in_b"] = db0
                grads["W_in"] = x_in.T @ dz0
                grads["b_in"] = dz0.sum(axis=0)

                # Cosine LR schedule + AdamW
                lr_t = 1e-4 + 0.5 * (self.lr - 1e-4) * (1.0 + math.cos(math.pi * step / total_steps))
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for k, g in grads.items():
                    m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * g
                    v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (g * g)
                    mh = m_adam[k] / bc1
                    vh = v_adam[k] / bc2
                    if k.startswith("W") or "_W" in k:
                        p[k] -= lr_t * self.weight_decay * p[k]
                    p[k] -= lr_t * mh / (np.sqrt(vh) + 1e-8)
                    ema[k] = 0.99 * ema[k] + 0.01 * p[k]

        self.params = ema
        return self

    def predict_logits(self, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        n = X.shape[0]
        out = np.empty((n, self.n_classes), dtype=np.float64)
        for st in range(0, n, batch_size):
            logits, _ = self._forward(X[st : st + batch_size], self.params, train=False)
            out[st : st + batch_size] = logits
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X))


# =============================================================================
# MODEL 5: Multi-Scale Nyström RBF Kernel Multinomial Logistic Classifier
# =============================================================================
class NystromMultiKernel:
    """Smooth non-parametric multi-scale Nyström RBF kernel model (L-BFGS)."""

    def __init__(
        self,
        n_landmarks: int = 450,
        scales: tuple[float, ...] = (0.4, 1.0, 2.5),
        reg_lambda: float = 3e-4,
        maxiter: int = 120,
        n_classes: int = NUM_CLASSES,
        seed: int = 42,
    ):
        self.n_landmarks = n_landmarks
        self.scales = scales
        self.reg_lambda = reg_lambda
        self.maxiter = maxiter
        self.n_classes = n_classes
        self.seed = seed
        self.landmarks: np.ndarray | None = None
        self.gammas: list[float] = []
        self.whiten: list[np.ndarray] = []
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    @property
    def n_params(self) -> int:
        if self.landmarks is None or self.W is None or self.b is None:
            return 0
        return int(self.landmarks.size + sum(w.size for w in self.whiten) + self.W.size + self.b.size)

    @staticmethod
    def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        aa = np.sum(A * A, axis=1, keepdims=True)
        bb = np.sum(B * B, axis=1, keepdims=True).T
        return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        assert self.landmarks is not None
        D2 = self._sq_dists(X.astype(np.float32), self.landmarks)
        blocks = []
        for g, W_inv in zip(self.gammas, self.whiten, strict=True):
            K = np.exp(-g * D2)
            blocks.append((K @ W_inv).astype(np.float32))
        return np.hstack(blocks)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NystromMultiKernel":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        K = self.n_classes

        # Stratified landmark sampling so minority classes have rich kernel support
        lm_idxs = []
        per_cls = max(25, self.n_landmarks // (K * 2))
        chosen = np.zeros(n, dtype=bool)
        for c in range(K):
            c_idx = np.flatnonzero(y == c)
            take = min(len(c_idx), per_cls)
            pick = rng.choice(c_idx, size=take, replace=False)
            lm_idxs.append(pick)
            chosen[pick] = True
        rem = self.n_landmarks - sum(len(a) for a in lm_idxs)
        if rem > 0:
            avail = np.flatnonzero(~chosen)
            lm_idxs.append(rng.choice(avail, size=min(rem, len(avail)), replace=False))
        lm_idx = np.concatenate(lm_idxs)
        self.landmarks = X[lm_idx].astype(np.float32).copy()

        # Median heuristic bandwidth
        D2_mm = self._sq_dists(self.landmarks, self.landmarks)
        med_d2 = float(np.median(D2_mm[D2_mm > 0]))
        base_gamma = 1.0 / max(med_d2, 1.0)
        self.gammas = [base_gamma * s for s in self.scales]
        self.whiten = []
        for g in self.gammas:
            K_mm = np.exp(-g * D2_mm).astype(np.float64)
            eigvals, eigvecs = np.linalg.eigh(K_mm)
            eigvals = np.maximum(eigvals, 1e-4)
            W_inv = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
            self.whiten.append(W_inv.astype(np.float32))

        Z = self._transform(X).astype(np.float64)
        dz = Z.shape[1]
        Y_oh = np.zeros((n, K), dtype=np.float64)
        Y_oh[np.arange(n), y] = 1.0
        lam = self.reg_lambda
        inv_n = 1.0 / n

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[: dz * K].reshape(dz, K)
            b = theta[dz * K :]
            logits = Z @ W + b[None, :]
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            P = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            log_p = logits - np.log(np.sum(exp_l, axis=1, keepdims=True))
            ce = -float(np.mean(log_p[np.arange(n), y]))
            reg = 0.5 * lam * float(np.sum(W * W))
            diff = (P - Y_oh) * inv_n
            gW = Z.T @ diff + lam * W
            gb = np.sum(diff, axis=0)
            return ce + reg, np.concatenate([gW.ravel(), gb])

        res = optimize.minimize(
            loss_and_grad,
            np.zeros(dz * K + K, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.maxiter, "ftol": 1e-7},
        )
        self.W = res.x[: dz * K].reshape(dz, K).astype(np.float32)
        self.b = res.x[dz * K :].astype(np.float32)
        return self

    def predict_logits(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        assert self.W is not None and self.b is not None
        n = X.shape[0]
        out = np.empty((n, self.n_classes), dtype=np.float64)
        for st in range(0, n, batch_size):
            Z = self._transform(X[st : st + batch_size])
            out[st : st + batch_size] = Z @ self.W + self.b[None, :]
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X))


# =============================================================================
# LEVEL-2 STACKER + TEMPERATURE SCALING + NESTED CLASS-MULTIPLIER TUNING
# =============================================================================
def build_meta_features(
    oof_probs_list: list[np.ndarray],
    regime_context: np.ndarray,
) -> np.ndarray:
    """Build rich Level-2 meta-features: log-probs, entropies, margins, pairwise L1 disagreements."""
    eps = 1e-6
    blocks = []
    for P in oof_probs_list:
        Pc = np.clip(P, eps, 1.0 - eps)
        Pc = Pc / Pc.sum(axis=1, keepdims=True)
        logP = np.log(Pc)
        ent = -np.sum(Pc * logP, axis=1, keepdims=True)
        part = np.sort(Pc, axis=1)
        margin = (part[:, -1] - part[:, -2])[:, None]
        blocks.extend([logP, ent, margin])

    # Pairwise L1 disagreement across all model pairs
    M = len(oof_probs_list)
    for i in range(M):
        for j in range(i + 1, M):
            l1 = np.sum(np.abs(oof_probs_list[i] - oof_probs_list[j]), axis=1, keepdims=True)
            blocks.append(l1)

    blocks.append(regime_context.astype(np.float64))
    return np.hstack(blocks).astype(np.float32)


def fit_dense_multinomial_logistic(
    X: np.ndarray,
    y: np.ndarray | None = None,
    soft_targets: np.ndarray | None = None,
    reg_lambda: float = 1e-3,
    maxiter: int = 120,
    n_classes: int = NUM_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """Reusable L2 Multinomial Logistic Regression supporting hard OR soft distillation targets."""
    X64 = X.astype(np.float64)
    n, d = X64.shape
    K = n_classes
    if soft_targets is not None:
        Y = soft_targets.astype(np.float64)
    else:
        assert y is not None
        Y = np.zeros((n, K), dtype=np.float64)
        Y[np.arange(n), y] = 1.0
    inv_n = 1.0 / n

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        W = theta[: d * K].reshape(d, K)
        b = theta[d * K :]
        logits = X64 @ W + b[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        Z_sum = np.sum(exp_l, axis=1, keepdims=True)
        P = exp_l / Z_sum
        log_p = logits - np.log(Z_sum)
        ce = -float(np.sum(Y * log_p)) * inv_n
        reg = 0.5 * reg_lambda * float(np.sum(W * W))
        diff = (P - Y) * inv_n
        gW = X64.T @ diff + reg_lambda * W
        gb = np.sum(diff, axis=0)
        return ce + reg, np.concatenate([gW.ravel(), gb])

    res = optimize.minimize(
        loss_and_grad,
        np.zeros(d * K + K, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-8},
    )
    W = res.x[: d * K].reshape(d, K).astype(np.float32)
    b = res.x[d * K :].astype(np.float32)
    return W, b


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit scalar temperature T minimizing NLL on logits / T."""
    def nll(log_t: float) -> float:
        t = math.exp(float(log_t))
        z = logits / t
        z -= np.max(z, axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(z), axis=1))
        return float(np.mean(lse - z[np.arange(len(y)), y]))

    res = optimize.minimize_scalar(nll, bounds=(-2.0, 2.0), method="bounded")
    return float(math.exp(res.x))


def tune_class_multipliers(probs: np.ndarray, y: np.ndarray, n_passes: int = 3) -> np.ndarray:
    """Coordinate ascent over per-class multipliers maximizing Macro-F1 (run strictly inside train folds!)."""
    mult = np.ones(probs.shape[1], dtype=np.float64)
    grid = np.exp(np.linspace(-0.9, 1.4, 31))

    def macro_f1(m: np.ndarray) -> float:
        preds = np.argmax(probs * m[None, :], axis=1)
        tot = 0.0
        for c in range(probs.shape[1]):
            tp = np.sum((preds == c) & (y == c))
            fp = np.sum((preds == c) & (y != c))
            fn = np.sum((preds != c) & (y == c))
            tot += (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        return tot / probs.shape[1]

    best_score = macro_f1(mult)
    for _ in range(n_passes):
        for c in range(1, probs.shape[1]):  # Fix class 0 at 1.0 for identifiability
            best_v = mult[c]
            for v in grid:
                cand = mult.copy()
                cand[c] = v
                s = macro_f1(cand)
                if s > best_score + 1e-6:
                    best_score = s
                    best_v = v
            mult[c] = best_v
    return mult


def run_level2_stacker(
    oof_probs_list: list[np.ndarray],
    regime_context: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit leak-free 5-fold Level-2 stacker (Logistic + Meta-HistGBDT blend) + Temperature + Thresholds."""
    t0 = time.perf_counter()
    X_meta = build_meta_features(oof_probs_list, regime_context)
    n = len(y)
    n_splits = int(folds.max()) + 1

    meta_logits_oof = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    meta_probs_cal = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    meta_preds_tuned = np.zeros(n, dtype=np.int32)
    meta_params_total = 0
    infer_seconds = 0.0

    for f in range(n_splits):
        tr = np.flatnonzero(folds != f)
        va = np.flatnonzero(folds == f)

        # Standardize meta features per fold
        mu = X_meta[tr].mean(axis=0)
        sd = X_meta[tr].std(axis=0)
        sd[sd < 1e-6] = 1.0
        X_tr_s = np.clip((X_meta[tr] - mu) / sd, -8.0, 8.0)
        X_va_s = np.clip((X_meta[va] - mu) / sd, -8.0, 8.0)

        # Meta Model A: L2 Multinomial Logistic
        W_m, b_m = fit_dense_multinomial_logistic(X_tr_s, y=y[tr], reg_lambda=2e-3, maxiter=100)
        # Meta Model B: Shallow Nonlinear HistGBDT over meta features
        gbdt_m = HistGBDT(
            n_rounds=35,
            max_depth=3,
            lr=0.08,
            n_bins=32,
            reg_lambda=5.0,
            min_child_weight=10.0,
            colsample=0.75,
            subsample=0.80,
            seed=seed + 100 + f,
        ).fit(X_meta[tr], y=y[tr])

        meta_params_total += int(W_m.size + b_m.size + gbdt_m.n_params)

        # Blend logits 50/50 on train to fit temperature & multipliers strictly out-of-fold
        tr_logits = 0.5 * (X_tr_s @ W_m + b_m[None, :]) + 0.5 * gbdt_m.predict_logits(X_meta[tr])
        T_opt = fit_temperature(tr_logits, y[tr])
        tr_probs_cal = softmax(tr_logits / T_opt)
        mult = tune_class_multipliers(tr_probs_cal, y[tr], n_passes=2)

        ti0 = time.perf_counter()
        va_logits = 0.5 * (X_va_s @ W_m + b_m[None, :]) + 0.5 * gbdt_m.predict_logits(X_meta[va])
        va_probs = softmax(va_logits / T_opt)
        va_preds = np.argmax(va_probs * mult[None, :], axis=1).astype(np.int32)
        infer_seconds += time.perf_counter() - ti0

        meta_logits_oof[va] = va_logits / T_opt
        meta_probs_cal[va] = va_probs
        meta_preds_tuned[va] = va_preds

    return {
        "oof_logits": meta_logits_oof,
        "oof_probs": meta_probs_cal,
        "oof_preds_tuned": meta_preds_tuned,
        "train_seconds": time.perf_counter() - t0 - infer_seconds,
        "infer_seconds": infer_seconds,
        "n_params_avg_fold": meta_params_total // n_splits,
    }
