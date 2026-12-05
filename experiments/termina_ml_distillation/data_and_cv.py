"""Data loading, strict anti-leakage schema, Stratified GroupKFold CV, and metrics.

Dataset: runs/data/termina/incidents.sqlite (91,320 real-world multi-agent swarm & human records).
Target: 5-class campaign attribution:
  0: NONE (organic / non-campaign baseline)
  1: swarm-retrieval
  2: swarm-cohort
  3: xinzhai-2026-07
  4: other (venue-probes, visitors, paste-qa-early, usemod-fleet)

Anti-leakage firewall:
  - All post-hoc analyst columns are strictly excluded:
    campaign_basis, cluster_id, cluster_basis, population_id, population_basis,
    incident_id, content_kind, source, source_ref, collection_id,
    actor.kind (analyst human/handle tag), venue.default_human, phase.
  - GroupKFold groups by (venue_id, title) for titled records and (venue_id, date_day)
    for untitled records so zero pages or same-day paste bursts cross train/val splits.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CLASS_NAMES = [
    "NONE",
    "swarm-retrieval",
    "swarm-cohort",
    "xinzhai-2026-07",
    "other",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def map_campaign_to_idx(campaign_id: str | None) -> int:
    if campaign_id is None or (isinstance(campaign_id, float) and np.isnan(campaign_id)):
        return 0
    if campaign_id in CLASS_TO_IDX:
        return CLASS_TO_IDX[campaign_id]
    return 4  # other rare campaigns


@dataclass
class TerminaDataset:
    df: pd.DataFrame
    edges: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    folds: np.ndarray


def load_termina_dataset(
    db_path: str | Path = "runs/data/termina/incidents.sqlite",
    n_splits: int = 5,
    seed: int = 42,
) -> TerminaDataset:
    """Load strictly observable runtime columns and construct Stratified GroupKFold."""
    conn = sqlite3.connect(str(db_path))
    # Strictly observable runtime fields ONLY — zero analyst annotation columns.
    df = pd.read_sql_query(
        """
        SELECT
            r.id AS record_id,
            r.venue_id,
            r.kind,
            r.title,
            r.summary,
            a.name AS actor_name,
            r.ip_actor_id,
            r.observed_time,
            r.body_len,
            v.software AS venue_software,
            v.kind AS venue_kind,
            r.campaign_id
        FROM record r
        LEFT JOIN actor a ON r.actor_id = a.id
        LEFT JOIN venue v ON r.venue_id = v.id
        ORDER BY r.rowid
        """,
        conn,
    )
    edges = pd.read_sql_query(
        "SELECT from_record, to_record, kind FROM edge",
        conn,
    )
    conn.close()

    # Target vector
    y = np.array([map_campaign_to_idx(c) for c in df["campaign_id"]], dtype=np.int32)

    # Drop target column from feature dataframe immediately to prevent accidental use
    df = df.drop(columns=["campaign_id"])

    # Clean observable strings (strip ip16: prefix to keep raw subnet token)
    df["title"] = df["title"].fillna("").astype(str)
    df["summary"] = df["summary"].fillna("").astype(str)
    df["actor_name"] = df["actor_name"].fillna("").astype(str)
    df["ip16"] = (
        df["ip_actor_id"]
        .fillna("")
        .astype(str)
        .str.replace("^ip16:", "", regex=True)
    )
    df["venue_id"] = df["venue_id"].fillna("unknown").astype(str)
    df["venue_software"] = df["venue_software"].fillna("unknown").astype(str)
    df["venue_kind"] = df["venue_kind"].fillna("unknown").astype(str)
    df["kind"] = df["kind"].fillna("unknown").astype(str)

    # Parse observed_time into Unix seconds (NaN if missing)
    ts = pd.to_datetime(df["observed_time"], utc=True, errors="coerce", format="ISO8601")
    ts_sec = np.where(ts.notna(), ts.astype("int64") / 1e9, np.nan).astype(np.float64)
    df["ts_sec"] = ts_sec
    date_day = df["observed_time"].fillna("NO_DATE").astype(str).str.slice(0, 10)

    # Construct leak-free group keys:
    # - Titled records: (venue_id, title) so all revisions of a page stay in one fold.
    # - Untitled records (e.g. paste-ubuntu-cn): (venue_id, date_day) so same-day bursts stay together.
    is_untitled = df["title"].str.len() == 0
    groups = np.where(
        is_untitled,
        df["venue_id"].values + "||DAY||" + date_day.values,
        df["venue_id"].values + "||PAGE||" + df["title"].values,
    )

    folds = make_stratified_group_kfold(y, groups, n_splits=n_splits, seed=seed)
    return TerminaDataset(df=df, edges=edges, y=y, groups=groups, folds=folds)


def make_stratified_group_kfold(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic Stratified GroupKFold greedy balancer over class histograms."""
    rng = np.random.default_rng(seed)
    unique_groups, inv = np.unique(groups, return_inverse=True)
    n_groups = len(unique_groups)

    # Build per-group class counts (n_groups, NUM_CLASSES)
    g_counts = np.zeros((n_groups, NUM_CLASSES), dtype=np.int64)
    np.add.at(g_counts, (inv, y), 1)
    g_sizes = g_counts.sum(axis=1)

    # Sort groups: rarest class present first, then largest size, with deterministic jitter
    # This guarantees minority classes (especially 'other' and 'xinzhai') balance across all folds.
    global_counts = g_counts.sum(axis=0)
    rarity = 1.0 / np.maximum(global_counts, 1)
    g_rarity_score = (g_counts > 0) @ rarity
    jitter = rng.uniform(0, 1e-9, size=n_groups)
    order = np.lexsort((jitter, -g_sizes, -g_rarity_score))

    fold_counts = np.zeros((n_splits, NUM_CLASSES), dtype=np.float64)
    target_per_fold = global_counts.astype(np.float64) / n_splits
    group_to_fold = np.empty(n_groups, dtype=np.int32)

    # Greedy assignment minimizing marginal increase in global weighted L2 imbalance
    inv_target = 1.0 / np.maximum(target_per_fold, 1.0)
    for g_idx in order:
        gc = g_counts[g_idx]
        cur_err = ((fold_counts - target_per_fold[None, :]) * inv_target[None, :]) ** 2
        new_err = ((fold_counts + gc[None, :] - target_per_fold[None, :]) * inv_target[None, :]) ** 2
        marginal_cost = (new_err - cur_err).sum(axis=1)
        best_fold = int(np.argmin(marginal_cost))
        group_to_fold[g_idx] = best_fold
        fold_counts[best_fold] += gc

    return group_to_fold[inv]


def multiclass_log_loss(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(probs, eps, 1.0 - eps)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def binary_roc_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U / tie-aware rank ROC-AUC."""
    y_bin = np.asarray(y_bin, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(y_bin.sum())
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y_bin[order]

    # Average ranks for ties
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-indexed
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[sorted_y == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_pr_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Exact Average Precision (step-wise PR-AUC)."""
    y_bin = np.asarray(y_bin, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(y_bin.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_bin[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float(precision[y_sorted == 1].sum() / n_pos)


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute comprehensive multi-class + derived binary campaign detection metrics."""
    probs = np.asarray(probs, dtype=np.float64)
    if preds is None:
        preds = np.argmax(probs, axis=1)
    else:
        preds = np.asarray(preds, dtype=np.int32)

    acc = float(np.mean(preds == y_true))
    logloss = multiclass_log_loss(y_true, probs)

    per_class_f1: dict[str, float] = {}
    f1s = []
    supports = []
    for c in range(NUM_CLASSES):
        tp = int(np.sum((preds == c) & (y_true == c)))
        fp = int(np.sum((preds == c) & (y_true != c)))
        fn = int(np.sum((preds != c) & (y_true == c)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        per_class_f1[CLASS_NAMES[c]] = float(f1)
        f1s.append(f1)
        supports.append(tp + fn)

    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(np.average(f1s, weights=supports))

    y_bin = (y_true > 0).astype(np.int32)
    p_campaign = 1.0 - probs[:, 0]
    roc_auc = binary_roc_auc(y_bin, p_campaign)
    pr_auc = binary_pr_auc(y_bin, p_campaign)

    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": acc,
        "log_loss": logloss,
        "binary_roc_auc": roc_auc,
        "binary_pr_auc": pr_auc,
        "per_class_f1": per_class_f1,
    }


def paired_bootstrap_ci(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    preds_a: np.ndarray,
    probs_b: np.ndarray,
    preds_b: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI on Macro-F1 and Log-Loss difference (B - A)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    eps = 1e-15
    pa = np.clip(probs_a, eps, 1.0 - eps)
    pa /= pa.sum(axis=1, keepdims=True)
    pb = np.clip(probs_b, eps, 1.0 - eps)
    pb /= pb.sum(axis=1, keepdims=True)
    ll_a = -np.log(pa[np.arange(n), y_true])
    ll_b = -np.log(pb[np.arange(n), y_true])

    d_f1 = np.empty(n_boot, dtype=np.float64)
    d_ll = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ya = preds_a[idx]
        yb = preds_b[idx]
        f1a, f1b = 0.0, 0.0
        for c in range(NUM_CLASSES):
            tpa = np.sum((ya == c) & (yt == c))
            fpa = np.sum((ya == c) & (yt != c))
            fna = np.sum((ya != c) & (yt == c))
            f1a += (2.0 * tpa / (2 * tpa + fpa + fna)) if (2 * tpa + fpa + fna) > 0 else 0.0

            tpb = np.sum((yb == c) & (yt == c))
            fpb = np.sum((yb == c) & (yt != c))
            fnb = np.sum((yb != c) & (yt == c))
            f1b += (2.0 * tpb / (2 * tpb + fpb + fnb)) if (2 * tpb + fpb + fnb) > 0 else 0.0
        d_f1[b] = (f1b - f1a) / NUM_CLASSES
        d_ll[b] = float(np.mean(ll_b[idx] - ll_a[idx]))

    return {
        "delta_macro_f1_mean": float(d_f1.mean()),
        "delta_macro_f1_ci95": [float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5))],
        "delta_log_loss_mean": float(d_ll.mean()),
        "delta_log_loss_ci95": [float(np.percentile(d_ll, 2.5)), float(np.percentile(d_ll, 97.5))],
    }
