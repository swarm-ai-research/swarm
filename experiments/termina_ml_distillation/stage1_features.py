"""Stage 1: Heavyweight Multi-Modal Feature Engineering Pipeline.

Extracts ~180+ dense features + ~28,000 sparse Char/Word TF-IDF features across 5 modalities:
  1. Lexical & Morphological signals (title, summary, actor_name)
  2. Temporal & Multi-Window Burst Dynamics (5s/60s/600s/3600s/86400s + inter-arrival CV)
  3. Actor / IP16 / Page / Venue Behavioral Aggregations & Venue-Relative Z-Scores
  4. Relational Graph & Bipartite Spectral Centrality (edge table + Actor-IP16 & Actor-Page)
  5. Fold-Safe Sparse Char(2-4)+Word(1-2) TF-IDF + Randomized SVD (48 dims) + Nested OOF Bayesian TE

Strictly leak-free:
  - Unsupervised modalities (1-4) never touch target y.
  - Supervised/vocabulary transforms (TF-IDF IDF weights, SVD basis, Bayesian Target Encoding,
    standardization) are fit strictly inside each fold's training split.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from data_and_cv import NUM_CLASSES
from scipy import sparse

# Regex patterns capturing observable structural/syntactic cues (not campaign labels)
RE_MONTH = re.compile(r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.I)
RE_YEAR = re.compile(r"202[0-9]")
RE_PART = re.compile(r"(?:_p\d+|v\d+(?:\.\d+)?|r[1-5]\b|part\d+)", re.I)
RE_TECH = re.compile(r"(?:agent|bot|coord|helper|probe|bridge|proxy|research|data|test|cache|relay|link|wiki|json|csv|http|curl)", re.I)
RE_SIGNOFF = re.compile(r"--\s*[A-Za-z]")
RE_CAMEL = re.compile(r"[a-z][A-Z]")
RE_DIGIT_RUN = re.compile(r"\d+")
RE_WORD = re.compile(r"[a-z0-9_]{2,}")


def _char_entropy(s: str) -> float:
    n = len(s)
    if n <= 1:
        return 0.0
    counts = Counter(s)
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


def _extract_string_morphology(series: pd.Series, prefix: str) -> dict[str, np.ndarray]:
    vals = series.values
    n = len(vals)
    length = np.empty(n, dtype=np.float32)
    is_empty = np.empty(n, dtype=np.float32)
    upper_r = np.empty(n, dtype=np.float32)
    lower_r = np.empty(n, dtype=np.float32)
    digit_r = np.empty(n, dtype=np.float32)
    punct_r = np.empty(n, dtype=np.float32)
    slash_c = np.empty(n, dtype=np.float32)
    under_c = np.empty(n, dtype=np.float32)
    dash_c = np.empty(n, dtype=np.float32)
    space_c = np.empty(n, dtype=np.float32)
    ent = np.empty(n, dtype=np.float32)
    camel_c = np.empty(n, dtype=np.float32)
    max_dig = np.empty(n, dtype=np.float32)
    has_mon = np.empty(n, dtype=np.float32)
    has_yr = np.empty(n, dtype=np.float32)
    has_part = np.empty(n, dtype=np.float32)
    tech_hits = np.empty(n, dtype=np.float32)
    has_sign = np.empty(n, dtype=np.float32)
    n_tokens = np.empty(n, dtype=np.float32)

    for i, s in enumerate(vals):
        L = len(s)
        length[i] = math.log1p(L)
        if L == 0:
            is_empty[i] = 1.0
            upper_r[i] = lower_r[i] = digit_r[i] = punct_r[i] = 0.0
            slash_c[i] = under_c[i] = dash_c[i] = space_c[i] = 0.0
            ent[i] = camel_c[i] = max_dig[i] = 0.0
            has_mon[i] = has_yr[i] = has_part[i] = tech_hits[i] = has_sign[i] = n_tokens[i] = 0.0
            continue
        is_empty[i] = 0.0
        nu = nl = nd = ns = nu_ = nda = nsp = 0
        for ch in s:
            if "A" <= ch <= "Z":
                nu += 1
            elif "a" <= ch <= "z":
                nl += 1
            elif "0" <= ch <= "9":
                nd += 1
            elif ch == "/":
                ns += 1
            elif ch == "_":
                nu_ += 1
            elif ch == "-":
                nda += 1
            elif ch == " ":
                nsp += 1
        invL = 1.0 / L
        upper_r[i] = nu * invL
        lower_r[i] = nl * invL
        digit_r[i] = nd * invL
        punct_r[i] = (L - nu - nl - nd - nsp) * invL
        slash_c[i] = ns
        under_c[i] = nu_
        dash_c[i] = nda
        space_c[i] = nsp
        ent[i] = _char_entropy(s)
        camel_c[i] = len(RE_CAMEL.findall(s))
        digs = RE_DIGIT_RUN.findall(s)
        max_dig[i] = max((len(d) for d in digs), default=0)
        has_mon[i] = 1.0 if RE_MONTH.search(s) else 0.0
        has_yr[i] = 1.0 if RE_YEAR.search(s) else 0.0
        has_part[i] = 1.0 if RE_PART.search(s) else 0.0
        tech_hits[i] = len(RE_TECH.findall(s))
        has_sign[i] = 1.0 if RE_SIGNOFF.search(s) else 0.0
        n_tokens[i] = len(RE_WORD.findall(s.lower()))

    return {
        f"{prefix}_loglen": length,
        f"{prefix}_empty": is_empty,
        f"{prefix}_upper_r": upper_r,
        f"{prefix}_lower_r": lower_r,
        f"{prefix}_digit_r": digit_r,
        f"{prefix}_punct_r": punct_r,
        f"{prefix}_slash": slash_c,
        f"{prefix}_under": under_c,
        f"{prefix}_dash": dash_c,
        f"{prefix}_space": space_c,
        f"{prefix}_entropy": ent,
        f"{prefix}_camel": camel_c,
        f"{prefix}_max_dig": max_dig,
        f"{prefix}_has_mon": has_mon,
        f"{prefix}_has_yr": has_yr,
        f"{prefix}_has_part": has_part,
        f"{prefix}_tech_hits": tech_hits,
        f"{prefix}_has_sign": has_sign,
        f"{prefix}_n_tokens": n_tokens,
    }


def _group_temporal_bursts(
    group_codes: np.ndarray,
    ts_sec: np.ndarray,
    windows: tuple[float, ...] = (5.0, 60.0, 600.0, 3600.0, 86400.0),
    prefix: str = "grp",
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute vectorized O(N log N) inter-arrival gaps, rolling burst counts, and gap CV."""
    n = len(ts_sec)
    dt_prev = np.full(n, -1.0, dtype=np.float32)
    dt_next = np.full(n, -1.0, dtype=np.float32)
    cv_gap = np.full(n, -1.0, dtype=np.float32)
    w_counts = {w: np.zeros(n, dtype=np.float32) for w in windows}

    has_t = ~np.isnan(ts_sec)
    if valid_mask is not None:
        has_t = has_t & valid_mask
    idx_valid = np.flatnonzero(has_t)
    if len(idx_valid) == 0:
        out = {f"{prefix}_dt_prev": dt_prev, f"{prefix}_dt_next": dt_next, f"{prefix}_gap_cv": cv_gap}
        for w in windows:
            out[f"{prefix}_burst_{int(w)}s"] = w_counts[w]
        return out

    g_v = group_codes[idx_valid]
    t_v = ts_sec[idx_valid]
    order = np.lexsort((t_v, g_v))
    orig_idx = idx_valid[order]
    g_s = g_v[order]
    t_s = t_v[order]

    # Find contiguous group spans
    boundaries = np.flatnonzero(np.diff(g_s) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(g_s)]))

    dt_p_s = np.full(len(g_s), -1.0, dtype=np.float32)
    dt_n_s = np.full(len(g_s), -1.0, dtype=np.float32)
    cv_s = np.full(len(g_s), -1.0, dtype=np.float32)
    w_s = {w: np.zeros(len(g_s), dtype=np.float32) for w in windows}

    for st, en in zip(starts, ends, strict=True):
        m = en - st
        ts_slice = t_s[st:en]
        if m > 1:
            diffs = np.diff(ts_slice)
            dt_p_s[st + 1 : en] = np.log1p(np.maximum(diffs, 0.0))
            dt_n_s[st : en - 1] = np.log1p(np.maximum(diffs, 0.0))
            # Local rolling CV over trailing 5 gaps (detects robotic fixed-cadence scripts)
            if m >= 4:
                d_pad = np.maximum(diffs, 0.0)
                csum = np.concatenate(([0.0], np.cumsum(d_pad)))
                csum2 = np.concatenate(([0.0], np.cumsum(d_pad * d_pad)))
                k_end = np.arange(1, len(d_pad) + 1)
                k_start = np.maximum(0, k_end - 5)
                cnt = (k_end - k_start).astype(np.float64)
                mean_d = (csum[k_end] - csum[k_start]) / cnt
                var_d = np.maximum((csum2[k_end] - csum2[k_start]) / cnt - mean_d * mean_d, 0.0)
                cv_vals = np.sqrt(var_d) / (mean_d + 1e-3)
                cv_s[st + 1 : en] = np.minimum(cv_vals, 10.0).astype(np.float32)

        for w in windows:
            left = np.searchsorted(ts_slice, ts_slice - w, side="left")
            right = np.searchsorted(ts_slice, ts_slice + w, side="right")
            w_s[w][st:en] = np.log1p(np.maximum(right - left - 1, 0))

    dt_prev[orig_idx] = dt_p_s
    dt_next[orig_idx] = dt_n_s
    cv_gap[orig_idx] = cv_s
    out = {f"{prefix}_dt_prev": dt_prev, f"{prefix}_dt_next": dt_next, f"{prefix}_gap_cv": cv_gap}
    for w in windows:
        w_counts[w][orig_idx] = w_s[w]
        out[f"{prefix}_burst_{int(w)}s"] = w_counts[w]
    return out


def _bipartite_spectral_features(
    left_codes: np.ndarray,
    right_codes: np.ndarray,
    n_left: int,
    n_right: int,
    valid_mask: np.ndarray,
    prefix: str,
    n_iter: int = 8,
) -> dict[str, np.ndarray]:
    """Compute bipartite degrees, 2-hop average neighbor degree, and power-iter centrality."""
    n = len(left_codes)
    l_deg = np.zeros(n, dtype=np.float32)
    r_deg = np.zeros(n, dtype=np.float32)
    l_2hop = np.zeros(n, dtype=np.float32)
    r_2hop = np.zeros(n, dtype=np.float32)
    l_pr = np.zeros(n, dtype=np.float32)
    r_pr = np.zeros(n, dtype=np.float32)

    idx = np.flatnonzero(valid_mask)
    if len(idx) == 0:
        return {
            f"{prefix}_ldeg": l_deg,
            f"{prefix}_rdeg": r_deg,
            f"{prefix}_l2hop": l_2hop,
            f"{prefix}_r2hop": r_2hop,
            f"{prefix}_lpr": l_pr,
            f"{prefix}_rpr": r_pr,
        }

    lc = left_codes[idx]
    rc = right_codes[idx]
    # Unique binary incidence matrix A (n_left x n_right)
    A = sparse.coo_matrix(
        (np.ones(len(idx), dtype=np.float64), (lc, rc)),
        shape=(n_left, n_right),
    ).tocsr()
    A.data[:] = 1.0  # unweighted unique pairs

    dl = np.asarray(A.sum(axis=1)).ravel()
    dr = np.asarray(A.sum(axis=0)).ravel()

    # Average neighbor degree (2-hop co-sharing density)
    avg_r_of_l = np.asarray(A.dot(dr)).ravel() / np.maximum(dl, 1.0)
    avg_l_of_r = np.asarray(A.T.dot(dl)).ravel() / np.maximum(dr, 1.0)

    # Power-iteration bipartite PageRank / HITS-like centrality
    u = np.ones(n_left, dtype=np.float64) / max(n_left, 1)
    v = np.ones(n_right, dtype=np.float64) / max(n_right, 1)
    inv_dl = 1.0 / np.maximum(dl, 1.0)
    inv_dr = 1.0 / np.maximum(dr, 1.0)
    alpha = 0.85
    base_u = (1.0 - alpha) / max(n_left, 1)
    base_v = (1.0 - alpha) / max(n_right, 1)
    for _ in range(n_iter):
        v_new = alpha * A.T.dot(u * inv_dl) + base_v
        u_new = alpha * A.dot(v_new * inv_dr) + base_u
        u, v = u_new, v_new

    l_deg[idx] = np.log1p(dl[lc]).astype(np.float32)
    r_deg[idx] = np.log1p(dr[rc]).astype(np.float32)
    l_2hop[idx] = np.log1p(avg_r_of_l[lc]).astype(np.float32)
    r_2hop[idx] = np.log1p(avg_l_of_r[rc]).astype(np.float32)
    l_pr[idx] = np.log1p(u[lc] * n_left).astype(np.float32)
    r_pr[idx] = np.log1p(v[rc] * n_right).astype(np.float32)

    return {
        f"{prefix}_ldeg": l_deg,
        f"{prefix}_rdeg": r_deg,
        f"{prefix}_l2hop": l_2hop,
        f"{prefix}_r2hop": r_2hop,
        f"{prefix}_lpr": l_pr,
        f"{prefix}_rpr": r_pr,
    }


def _hash_ngrams_csr(
    texts: list[str],
    n_buckets: int,
    field_tag: str,
    char_ns: tuple[int, ...] = (3, 4),
    include_words: bool = True,
) -> sparse.csr_matrix:
    """Fast feature-hashed multi-scale char + word count matrix in CSR format."""
    rows: list[int] = []
    cols: list[int] = []
    # Use fast deterministic FNV-like / blake2b? Built-in zlib.crc32 is C-speed & deterministic!
    import zlib

    tag_bytes = (field_tag + "|").encode("utf-8")
    for i, s in enumerate(texts):
        if not s:
            continue
        sl = s.lower()
        padded = "^" + sl + "$"
        L = len(padded)
        seen_cols: list[int] = []
        for ng in char_ns:
            if L >= ng:
                for k in range(L - ng + 1):
                    tok = padded[k : k + ng]
                    h = zlib.crc32(tag_bytes + tok.encode("utf-8")) % n_buckets
                    seen_cols.append(h)
        if include_words:
            for w in RE_WORD.findall(sl):
                h = zlib.crc32(tag_bytes + b"W:" + w.encode("utf-8")) % n_buckets
                seen_cols.append(h)
        if seen_cols:
            rows.extend([i] * len(seen_cols))
            cols.extend(seen_cols)

    data = np.ones(len(rows), dtype=np.float32)
    mat = sparse.coo_matrix((data, (rows, cols)), shape=(len(texts), n_buckets), dtype=np.float32).tocsr()
    mat.sum_duplicates()
    # Sublinear TF: 1 + log(tf)
    if mat.nnz > 0:
        mat.data = 1.0 + np.log(mat.data)
    return mat


def fit_apply_tfidf(
    X_tf: sparse.csr_matrix,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Fit IDF strictly on train_idx, transform train & val with L2 row normalization."""
    X_tr = X_tf[train_idx].copy()
    X_va = X_tf[val_idx].copy()
    n_tr = X_tr.shape[0]
    df = np.bincount(X_tr.indices, minlength=X_tr.shape[1]).astype(np.float32)
    idf = np.log((1.0 + n_tr) / (1.0 + df)) + 1.0
    # Zero out columns absent from train
    idf[df < 2] = 0.0

    for M in (X_tr, X_va):
        M.data *= idf[M.indices]
        row_norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        row_norms[row_norms == 0] = 1.0
        inv_norms = (1.0 / row_norms).astype(np.float32)
        M.data *= np.repeat(inv_norms, np.diff(M.indptr))
    return X_tr, X_va


def randomized_svd_sparse(
    X_tr: sparse.csr_matrix,
    X_va: sparse.csr_matrix,
    n_components: int = 32,
    n_oversamples: int = 10,
    n_power: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast randomized truncated SVD (Halko-Martinsson-Tropp) fit strictly on X_tr."""
    rng = np.random.default_rng(seed)
    n_features = X_tr.shape[1]
    k = n_components + n_oversamples
    Omega = rng.standard_normal((n_features, k)).astype(np.float64)
    Y = X_tr.dot(Omega)
    for _ in range(n_power):
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Z = X_tr.T.dot(Q)
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = X_tr.dot(Qz)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    Bt = X_tr.T.dot(Q)  # (n_features, k)
    U_b, S, Vt_b = np.linalg.svd(Bt.T, full_matrices=False)
    V = Vt_b[:n_components].T  # (n_features, n_components)
    # Deterministic sign flip
    max_abs_rows = np.argmax(np.abs(V), axis=0)
    signs = np.sign(V[max_abs_rows, np.arange(n_components)])
    signs[signs == 0] = 1.0
    V = V * signs[None, :]
    Z_tr = X_tr.dot(V).astype(np.float32)
    Z_va = X_va.dot(V).astype(np.float32)
    return Z_tr, Z_va


def compute_nested_oof_target_encoding(
    cat_codes: dict[str, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    smoothing: float = 20.0,
    n_inner: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Leak-free smoothed Bayesian target encoding for multi-class y.

    Inside train_idx, uses nested group-hashed inner folds so tree/MLP models
    never overfit training-set target encodings. For val_idx, uses full train_idx stats.
    """
    n_tr = len(train_idx)
    y_tr = y[train_idx]
    priors = np.bincount(y_tr, minlength=NUM_CLASSES).astype(np.float64) / max(n_tr, 1)

    # Deterministic inner fold per group (so same group never leaks inside train TE)
    tr_groups = groups[train_idx]
    _, g_inv = np.unique(tr_groups, return_inverse=True)
    inner_fold = g_inv % n_inner

    tr_blocks = []
    va_blocks = []
    names = []

    for col_name, codes in cat_codes.items():
        c_tr = codes[train_idx]
        c_va = codes[val_idx]
        n_cats = int(max(c_tr.max(), c_va.max())) + 1

        # Full train counts for val encoding
        tot_cnt = np.bincount(c_tr, minlength=n_cats).astype(np.float64)
        cls_cnt = np.zeros((n_cats, NUM_CLASSES), dtype=np.float64)
        np.add.at(cls_cnt, (c_tr, y_tr), 1.0)

        va_enc = (cls_cnt[c_va] + smoothing * priors[None, :]) / (tot_cnt[c_va, None] + smoothing)

        # Nested inner-fold OOF encoding for train
        tr_enc = np.empty((n_tr, NUM_CLASSES), dtype=np.float32)
        for f in range(n_inner):
            m_val = inner_fold == f
            m_fit = ~m_val
            f_tot = np.bincount(c_tr[m_fit], minlength=n_cats).astype(np.float64)
            f_cls = np.zeros((n_cats, NUM_CLASSES), dtype=np.float64)
            np.add.at(f_cls, (c_tr[m_fit], y_tr[m_fit]), 1.0)
            c_sub = c_tr[m_val]
            tr_enc[m_val] = (
                (f_cls[c_sub] + smoothing * priors[None, :])
                / (f_tot[c_sub, None] + smoothing)
            ).astype(np.float32)

        tr_blocks.append(tr_enc)
        va_blocks.append(va_enc.astype(np.float32))
        for k in range(NUM_CLASSES):
            names.append(f"te_{col_name}_c{k}")

    return np.hstack(tr_blocks), np.hstack(va_blocks), names


@dataclass
class Stage1Precomputed:
    X_base_dense: np.ndarray
    base_feature_names: list[str]
    X_tfidf_title: sparse.csr_matrix
    X_tfidf_actor: sparse.csr_matrix
    X_tfidf_summary: sparse.csr_matrix
    X_cat_onehot: sparse.csr_matrix
    te_cat_codes: dict[str, np.ndarray]
    extract_seconds: float


def build_stage1_unsupervised_features(
    df: pd.DataFrame,
    edges: pd.DataFrame,
) -> Stage1Precomputed:
    """Build all leak-free unsupervised dense, graph, temporal, and sparse TF matrices."""
    t0 = time.perf_counter()
    n = len(df)
    feats: dict[str, np.ndarray] = {}

    # --- 1. Lexical & Morphological features ---
    feats.update(_extract_string_morphology(df["title"], "title"))
    feats.update(_extract_string_morphology(df["summary"], "summ"))
    feats.update(_extract_string_morphology(df["actor_name"], "actor"))

    # Cross-field lexical ratios
    feats["title_actor_len_ratio"] = feats["title_loglen"] / (feats["actor_loglen"] + 0.5)
    feats["has_ip16"] = (df["ip16"].str.len() > 0).values.astype(np.float32)
    feats["has_actor"] = (df["actor_name"].str.len() > 0).values.astype(np.float32)
    feats["has_summary"] = (df["summary"].str.len() > 0).values.astype(np.float32)
    feats["has_time"] = (~np.isnan(df["ts_sec"].values)).astype(np.float32)

    # body_len features
    bl = df["body_len"].values.astype(np.float64)
    has_bl = ~np.isnan(bl)
    feats["has_body_len"] = has_bl.astype(np.float32)
    bl_fill = np.where(has_bl, np.maximum(bl, 0.0), 0.0)
    feats["log_body_len"] = np.where(has_bl, np.log1p(bl_fill), -1.0).astype(np.float32)
    feats["body_len_mod10"] = np.where(has_bl, bl_fill % 10.0, -1.0).astype(np.float32)
    feats["body_len_is_tiny"] = np.where(has_bl & (bl_fill <= 64), 1.0, 0.0).astype(np.float32)
    feats["body_len_is_fixed_small"] = np.where(
        has_bl & (bl_fill >= 100) & (bl_fill <= 600), 1.0, 0.0
    ).astype(np.float32)

    # --- 2. Temporal & Cyclical features ---
    ts = df["ts_sec"].values
    valid_t = ~np.isnan(ts)
    ts_med = float(np.nanmedian(ts))
    ts_norm = np.where(valid_t, (ts - ts_med) / 86400.0, 0.0)  # days relative to median
    feats["ts_days_rel"] = ts_norm.astype(np.float32)
    feats["ts_days_rel_sq"] = np.clip(ts_norm / 365.0, -5.0, 5.0).astype(np.float32) ** 2

    sec_of_day = np.where(valid_t, ts % 86400.0, 0.0)
    hour_ang = 2.0 * np.pi * (sec_of_day / 86400.0)
    dow_ang = 2.0 * np.pi * (((ts // 86400.0) % 7.0) / 7.0)
    doy_ang = 2.0 * np.pi * (((ts // 86400.0) % 365.25) / 365.25)
    feats["hour_sin"] = np.where(valid_t, np.sin(hour_ang), 0.0).astype(np.float32)
    feats["hour_cos"] = np.where(valid_t, np.cos(hour_ang), 0.0).astype(np.float32)
    feats["dow_sin"] = np.where(valid_t, np.sin(dow_ang), 0.0).astype(np.float32)
    feats["dow_cos"] = np.where(valid_t, np.cos(dow_ang), 0.0).astype(np.float32)
    feats["doy_sin"] = np.where(valid_t, np.sin(doy_ang), 0.0).astype(np.float32)
    feats["doy_cos"] = np.where(valid_t, np.cos(doy_ang), 0.0).astype(np.float32)
    feats["sec_mod60"] = np.where(valid_t, ts % 60.0, -1.0).astype(np.float32)
    feats["sec_mod300"] = np.where(valid_t, ts % 300.0, -1.0).astype(np.float32)

    # Encode entities to integer codes
    venue_codes, _ = pd.factorize(df["venue_id"], sort=False)
    actor_codes, _ = pd.factorize(df["actor_name"], sort=False)
    ip16_codes, _ = pd.factorize(df["ip16"], sort=False)
    page_key = df["venue_id"].values + "||" + df["title"].values
    page_codes, _ = pd.factorize(page_key, sort=False)
    kind_codes, _ = pd.factorize(df["kind"], sort=False)
    vsoft_codes, _ = pd.factorize(df["venue_software"], sort=False)
    vkind_codes, _ = pd.factorize(df["venue_kind"], sort=False)

    has_actor_b = (df["actor_name"].str.len() > 0).values
    has_ip_b = (df["ip16"].str.len() > 0).values
    has_title_b = (df["title"].str.len() > 0).values

    # Multi-window burst & inter-arrival dynamics
    feats.update(_group_temporal_bursts(venue_codes, ts, (5, 60, 600, 3600, 86400), "ven"))
    feats.update(_group_temporal_bursts(actor_codes, ts, (5, 60, 600, 3600, 86400), "act", has_actor_b))
    feats.update(_group_temporal_bursts(ip16_codes, ts, (5, 60, 600, 3600, 86400), "ip16", has_ip_b))
    feats.update(_group_temporal_bursts(page_codes, ts, (5, 60, 600, 3600), "page", has_title_b))

    # --- 3. Entity Behavioral Aggregations (unsupervised) ---
    # Fast vectorized count/nunique aggregations via pandas groupby
    tmp = pd.DataFrame({
        "venue": venue_codes,
        "actor": np.where(has_actor_b, actor_codes, -1),
        "ip16": np.where(has_ip_b, ip16_codes, -1),
        "page": np.where(has_title_b, page_codes, -1),
        "bl": np.where(has_bl, np.log1p(bl_fill), np.nan),
        "has_summ": feats["has_summary"],
        "has_ip": feats["has_ip16"],
        "ts": ts,
    })

    # Venue-level stats & venue-relative z-scores
    v_cnt = tmp.groupby("venue")["venue"].transform("count").values
    v_bl_mean = tmp.groupby("venue")["bl"].transform("mean").fillna(0.0).values
    v_bl_std = tmp.groupby("venue")["bl"].transform("std").fillna(1.0).values + 1e-3
    feats["venue_log_cnt"] = np.log1p(v_cnt).astype(np.float32)
    feats["bl_venue_z"] = np.where(has_bl, (np.log1p(bl_fill) - v_bl_mean) / v_bl_std, 0.0).astype(np.float32)

    # Actor-level behavioral profile (only for non-empty actors)
    act_sub = tmp[tmp["actor"] >= 0]
    act_agg = act_sub.groupby("actor").agg(
        act_cnt=("venue", "size"),
        act_n_pages=("page", "nunique"),
        act_n_venues=("venue", "nunique"),
        act_n_ip16=("ip16", "nunique"),
        act_summ_rate=("has_summ", "mean"),
        act_bl_mean=("bl", "mean"),
        act_bl_std=("bl", "std"),
        act_ts_min=("ts", "min"),
        act_ts_max=("ts", "max"),
    )
    act_map = tmp["actor"].map(act_agg["act_cnt"]).fillna(0.0).values
    feats["act_log_cnt"] = np.log1p(act_map).astype(np.float32)
    feats["act_log_pages"] = np.log1p(tmp["actor"].map(act_agg["act_n_pages"]).fillna(0.0).values).astype(np.float32)
    feats["act_n_venues"] = tmp["actor"].map(act_agg["act_n_venues"]).fillna(0.0).values.astype(np.float32)
    feats["act_log_ip16s"] = np.log1p(tmp["actor"].map(act_agg["act_n_ip16"]).fillna(0.0).values).astype(np.float32)
    feats["act_edits_per_page"] = (
        act_map / np.maximum(tmp["actor"].map(act_agg["act_n_pages"]).fillna(1.0).values, 1.0)
    ).astype(np.float32)
    feats["act_summ_rate"] = tmp["actor"].map(act_agg["act_summ_rate"]).fillna(-1.0).values.astype(np.float32)
    feats["act_bl_mean"] = tmp["actor"].map(act_agg["act_bl_mean"]).fillna(-1.0).values.astype(np.float32)
    feats["act_bl_std"] = tmp["actor"].map(act_agg["act_bl_std"]).fillna(-1.0).values.astype(np.float32)
    act_span = (
        tmp["actor"].map(act_agg["act_ts_max"]).values - tmp["actor"].map(act_agg["act_ts_min"]).values
    )
    feats["act_log_span"] = np.where(np.isnan(act_span), -1.0, np.log1p(np.maximum(act_span, 0.0))).astype(np.float32)
    feats["act_rate_per_hour"] = np.where(
        np.isnan(act_span) | (act_map == 0),
        -1.0,
        np.log1p(act_map / (np.maximum(act_span, 1.0) / 3600.0)),
    ).astype(np.float32)

    # IP/16 subnet behavioral profile
    ip_sub = tmp[tmp["ip16"] >= 0]
    ip_agg = ip_sub.groupby("ip16").agg(
        ip_cnt=("venue", "size"),
        ip_n_actors=("actor", "nunique"),
        ip_n_pages=("page", "nunique"),
        ip_n_venues=("venue", "nunique"),
    )
    ip_cnt_v = tmp["ip16"].map(ip_agg["ip_cnt"]).fillna(0.0).values
    ip_nact_v = tmp["ip16"].map(ip_agg["ip_n_actors"]).fillna(0.0).values
    feats["ip_log_cnt"] = np.log1p(ip_cnt_v).astype(np.float32)
    feats["ip_log_actors"] = np.log1p(ip_nact_v).astype(np.float32)
    feats["ip_log_pages"] = np.log1p(tmp["ip16"].map(ip_agg["ip_n_pages"]).fillna(0.0).values).astype(np.float32)
    feats["ip_n_venues"] = tmp["ip16"].map(ip_agg["ip_n_venues"]).fillna(0.0).values.astype(np.float32)
    feats["ip_actors_per_edit"] = (ip_nact_v / np.maximum(ip_cnt_v, 1.0)).astype(np.float32)

    # Page lifecycle behavioral profile
    pg_sub = tmp[tmp["page"] >= 0]
    pg_agg = pg_sub.groupby("page").agg(
        pg_cnt=("venue", "size"),
        pg_n_actors=("actor", "nunique"),
        pg_n_ip16=("ip16", "nunique"),
        pg_summ_rate=("has_summ", "mean"),
        pg_bl_mean=("bl", "mean"),
        pg_bl_std=("bl", "std"),
        pg_ts_min=("ts", "min"),
        pg_ts_max=("ts", "max"),
    )
    pg_cnt_v = tmp["page"].map(pg_agg["pg_cnt"]).fillna(0.0).values
    feats["pg_log_cnt"] = np.log1p(pg_cnt_v).astype(np.float32)
    feats["pg_log_actors"] = np.log1p(tmp["page"].map(pg_agg["pg_n_actors"]).fillna(0.0).values).astype(np.float32)
    feats["pg_log_ip16s"] = np.log1p(tmp["page"].map(pg_agg["pg_n_ip16"]).fillna(0.0).values).astype(np.float32)
    feats["pg_summ_rate"] = tmp["page"].map(pg_agg["pg_summ_rate"]).fillna(-1.0).values.astype(np.float32)
    feats["pg_bl_mean"] = tmp["page"].map(pg_agg["pg_bl_mean"]).fillna(-1.0).values.astype(np.float32)
    feats["pg_bl_std"] = tmp["page"].map(pg_agg["pg_bl_std"]).fillna(-1.0).values.astype(np.float32)
    pg_span = tmp["page"].map(pg_agg["pg_ts_max"]).values - tmp["page"].map(pg_agg["pg_ts_min"]).values
    feats["pg_log_span"] = np.where(np.isnan(pg_span), -1.0, np.log1p(np.maximum(pg_span, 0.0))).astype(np.float32)
    pg_ts_min = tmp["page"].map(pg_agg["pg_ts_min"]).values
    feats["pg_age_at_edit"] = np.where(
        np.isnan(ts) | np.isnan(pg_ts_min), -1.0, np.log1p(np.maximum(ts - pg_ts_min, 0.0))
    ).astype(np.float32)

    # --- 4. Relational Graph & Bipartite Spectral Features ---
    rec_to_idx = pd.Series(np.arange(n, dtype=np.int32), index=df["record_id"].values)
    for ek in ("logs", "revert", "restore", "same-body", "reply"):
        sub_e = edges[edges["kind"] == ek]
        out_deg = np.zeros(n, dtype=np.float32)
        in_deg = np.zeros(n, dtype=np.float32)
        if len(sub_e) > 0:
            fi = sub_e["from_record"].map(rec_to_idx).dropna().values.astype(np.int32)
            ti = sub_e["to_record"].map(rec_to_idx).dropna().values.astype(np.int32)
            if len(fi) > 0:
                np.add.at(out_deg, fi, 1.0)
            if len(ti) > 0:
                np.add.at(in_deg, ti, 1.0)
        ek_clean = ek.replace("-", "_")
        feats[f"edge_{ek_clean}_out"] = np.log1p(out_deg)
        feats[f"edge_{ek_clean}_in"] = np.log1p(in_deg)

    # Bipartite Actor-IP16 and Actor-Page spectral features
    feats.update(
        _bipartite_spectral_features(
            actor_codes,
            ip16_codes,
            int(actor_codes.max()) + 1,
            int(ip16_codes.max()) + 1,
            has_actor_b & has_ip_b,
            "bip_act_ip",
        )
    )
    feats.update(
        _bipartite_spectral_features(
            actor_codes,
            page_codes,
            int(actor_codes.max()) + 1,
            int(page_codes.max()) + 1,
            has_actor_b & has_title_b,
            "bip_act_pg",
        )
    )

    # Assemble base dense feature matrix
    base_feature_names = list(feats.keys())
    X_base_dense = np.column_stack([feats[k] for k in base_feature_names]).astype(np.float32)
    X_base_dense = np.nan_to_num(X_base_dense, nan=0.0, posinf=0.0, neginf=0.0)

    # --- 5. Sparse Multi-Field Char+Word TF Matrices ---
    # 12,000 title buckets + 8,000 actor buckets + 6,000 summary buckets = 26,000 sparse text features
    X_tfidf_title = _hash_ngrams_csr(df["title"].tolist(), 12000, "T", char_ns=(3, 4), include_words=True)
    X_tfidf_actor = _hash_ngrams_csr(df["actor_name"].tolist(), 8000, "A", char_ns=(3, 4), include_words=True)
    X_tfidf_summary = _hash_ngrams_csr(df["summary"].tolist(), 6000, "S", char_ns=(3, 4), include_words=True)

    # One-hot categoricals for sparse linear model
    cat_mats = []
    for codes in (venue_codes, kind_codes, vsoft_codes, vkind_codes, ip16_codes):
        nc = int(codes.max()) + 1
        cat_mats.append(
            sparse.csr_matrix(
                (np.ones(n, dtype=np.float32), (np.arange(n), codes)),
                shape=(n, nc),
            )
        )
    X_cat_onehot = sparse.hstack(cat_mats, format="csr")

    # Categorical keys for leak-free nested Bayesian Target Encoding
    act_pref3 = df["actor_name"].str.slice(0, 3).str.lower()
    tit_pref4 = df["title"].str.slice(0, 4).str.lower()
    ven_x_kind = df["venue_id"] + "||" + df["kind"]
    te_cat_codes = {
        "venue": venue_codes.astype(np.int32),
        "kind": kind_codes.astype(np.int32),
        "vsoft": vsoft_codes.astype(np.int32),
        "vkind": vkind_codes.astype(np.int32),
        "ip16": ip16_codes.astype(np.int32),
        "act_p3": pd.factorize(act_pref3, sort=False)[0].astype(np.int32),
        "tit_p4": pd.factorize(tit_pref4, sort=False)[0].astype(np.int32),
        "ven_kind": pd.factorize(ven_x_kind, sort=False)[0].astype(np.int32),
    }

    extract_seconds = time.perf_counter() - t0
    return Stage1Precomputed(
        X_base_dense=X_base_dense,
        base_feature_names=base_feature_names,
        X_tfidf_title=X_tfidf_title,
        X_tfidf_actor=X_tfidf_actor,
        X_tfidf_summary=X_tfidf_summary,
        X_cat_onehot=X_cat_onehot,
        te_cat_codes=te_cat_codes,
        extract_seconds=extract_seconds,
    )


def build_fold_features(
    pre: Stage1Precomputed,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble strictly leak-free per-fold dense + sparse matrices."""
    t0 = time.perf_counter()

    # Fit TF-IDF strictly on train fold
    T_tr, T_va = fit_apply_tfidf(pre.X_tfidf_title, train_idx, val_idx)
    A_tr, A_va = fit_apply_tfidf(pre.X_tfidf_actor, train_idx, val_idx)
    S_tr, S_va = fit_apply_tfidf(pre.X_tfidf_summary, train_idx, val_idx)

    # Randomized SVD dense embeddings (20 title + 16 actor + 12 summary = 48 dims)
    svd_t_tr, svd_t_va = randomized_svd_sparse(T_tr, T_va, n_components=20, seed=seed)
    svd_a_tr, svd_a_va = randomized_svd_sparse(A_tr, A_va, n_components=16, seed=seed + 1)
    svd_s_tr, svd_s_va = randomized_svd_sparse(S_tr, S_va, n_components=12, seed=seed + 2)

    # Nested OOF Bayesian Target Encoding (8 keys x 5 classes = 40 dims)
    te_tr, te_va, te_names = compute_nested_oof_target_encoding(
        pre.te_cat_codes, y, groups, train_idx, val_idx, smoothing=20.0, n_inner=4
    )

    # Combine dense matrix
    X_tr_dense = np.hstack([pre.X_base_dense[train_idx], svd_t_tr, svd_a_tr, svd_s_tr, te_tr]).astype(np.float32)
    X_va_dense = np.hstack([pre.X_base_dense[val_idx], svd_t_va, svd_a_va, svd_s_va, te_va]).astype(np.float32)

    # Standardized dense matrix (fit mean/std strictly on train)
    mu = X_tr_dense.mean(axis=0)
    sd = X_tr_dense.std(axis=0)
    sd[sd < 1e-6] = 1.0
    X_tr_std = np.clip((X_tr_dense - mu) / sd, -8.0, 8.0).astype(np.float32)
    X_va_std = np.clip((X_va_dense - mu) / sd, -8.0, 8.0).astype(np.float32)

    # Sparse mega-matrix for Sparse Linear model (26,000 TF-IDF + cat one-hot + standardized dense)
    X_tr_sparse = sparse.hstack(
        [T_tr, A_tr, S_tr, pre.X_cat_onehot[train_idx], sparse.csr_matrix(X_tr_std * 0.2)],
        format="csr",
    )
    X_va_sparse = sparse.hstack(
        [T_va, A_va, S_va, pre.X_cat_onehot[val_idx], sparse.csr_matrix(X_va_std * 0.2)],
        format="csr",
    )

    dense_names = (
        list(pre.base_feature_names)
        + [f"svd_title_{i}" for i in range(20)]
        + [f"svd_actor_{i}" for i in range(16)]
        + [f"svd_summ_{i}" for i in range(12)]
        + te_names
    )

    return {
        "X_tr_dense": X_tr_dense,
        "X_va_dense": X_va_dense,
        "X_tr_std": X_tr_std,
        "X_va_std": X_va_std,
        "X_tr_sparse": X_tr_sparse,
        "X_va_sparse": X_va_sparse,
        "dense_names": dense_names,
        "fold_feat_seconds": time.perf_counter() - t0,
    }
