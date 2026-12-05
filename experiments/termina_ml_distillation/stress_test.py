"""Comprehensive OOD, Adversarial Evasion, False-Positive, and Scaling Stress Test Suite.

Evaluates BOTH Stage 1 Teacher (HistGBDT + SparseTFIDF ensemble) and Stage 2 100x Distilled
Student (DistilledMicroResNet32) + Hard-Label Student across 6 brutal stress regimes:
  1. Leave-One-Venue-Out (LOVO) Spatial OOD (probier, vanderbilt, fractal, paste-linuxiarz, dse)
  2. Strict Future-Time Temporal Splits (Mid-June forward + Zero-shot unseen xinzhai + Post-disclosure)
  3. Zero-Actor-Overlap Disjoint Split (actor-grouped OOD generalization)
  4. Pure-Organic Unseen-Venue False-Positive Audit (bead 19n0 denominator check)
  5. Adaptive Evasion Red-Teaming (5 inference-time evasion attacks on held-out Fold 0)
  6. Input Corruption & 500k-Row Throughput Scaling Stress Test

Strict anti-leakage discipline:
  - Every OOD split refits TF-IDF, SVD, scalers, target encodings, Stage 1 Teacher, and
    Stage 2 Distilled Student strictly on that split's training data (zero test leakage).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_and_cv import (
    CLASS_NAMES,
    NUM_CLASSES,
    binary_roc_auc,
    evaluate_predictions,
    load_termina_dataset,
    make_stratified_group_kfold,
)
from stage1_features import (
    Stage1Precomputed,
    build_fold_features,
    build_stage1_unsupervised_features,
)
from stage1_models import (
    HistGBDT,
    SparseTFIDFLogistic,
    fit_temperature,
    softmax,
)
from stage2_student import (
    DistilledMicroResNet,
    FastFeatureSpec,
    GroupSafeLookupEncoder,
    extract_stage2_fast_features,
    make_distillation_targets,
)


def _tpr_at_fpr(y_bin: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    neg = scores[y_bin == 0]
    pos = scores[y_bin == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    thresh = float(np.quantile(neg, 1.0 - target_fpr))
    return float(np.mean(pos >= thresh))


def _fit_eval_ood_pair(
    pre: Stage1Precomputed,
    spec: FastFeatureSpec,
    y: np.ndarray,
    groups: np.ndarray,
    group_ids: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit leak-free Stage 1 Teacher (HistGBDT + SparseTFIDF) and Stage 2 Distilled & Hard Students on tr -> te."""
    y_tr = y[tr]
    y_te = y[te]
    d_raw = int(spec.raw_scalars.shape[1])

    # --- Stage 1 Teacher (2-family strong ensemble: HistGBDT + SparseTFIDF) ---
    ff = build_fold_features(pre, y, groups, tr, te, seed=seed)
    m_lin = SparseTFIDFLogistic(reg_lambda=8e-5, maxiter=65).fit(ff["X_tr_sparse"], y_tr)
    m_gbdt = HistGBDT(
        n_rounds=45,
        max_depth=6,
        lr=0.12,
        n_bins=48,
        reg_lambda=2.0,
        min_child_weight=5.0,
        colsample=0.45,
        subsample=0.80,
        seed=seed + 1,
    ).fit(ff["X_tr_dense"], y=y_tr)

    # Blend teacher logits (0.65 HistGBDT + 0.35 SparseTFIDF)
    tr_t_logits = 0.65 * m_gbdt.predict_logits(ff["X_tr_dense"]) + 0.35 * m_lin.predict_logits(ff["X_tr_sparse"])
    te_t_logits = 0.65 * m_gbdt.predict_logits(ff["X_va_dense"]) + 0.35 * m_lin.predict_logits(ff["X_va_sparse"])
    rng = np.random.default_rng(seed + 7)
    sub_m = rng.choice(len(tr), size=min(20000, len(tr)), replace=False)
    T_t = fit_temperature(tr_t_logits[sub_m], y_tr[sub_m])
    te_t_probs = softmax(te_t_logits / T_t)
    te_t_preds = np.argmax(te_t_probs, axis=1)

    # Build strictly train-side teacher soft targets via 2-fold internal split of tr
    # (prevents teacher overconfidence when distilling!)
    inner_half = (group_ids[tr] & 1) == 0
    tr_teacher_oof_logits = np.empty((len(tr), NUM_CLASSES), dtype=np.float64)
    for mask_val in (inner_half, ~inner_half):
        idx_i_tr = tr[~mask_val]
        idx_i_va = tr[mask_val]
        if len(idx_i_tr) == 0 or len(idx_i_va) == 0:
            tr_teacher_oof_logits[mask_val] = tr_t_logits[mask_val]
            continue
        ff_i = build_fold_features(pre, y, groups, idx_i_tr, idx_i_va, seed=seed + 19)
        mi_gbdt = HistGBDT(
            n_rounds=30, max_depth=6, lr=0.14, n_bins=48, reg_lambda=2.0,
            min_child_weight=5.0, colsample=0.45, subsample=0.80, seed=seed + 23,
        ).fit(ff_i["X_tr_dense"], y=y[idx_i_tr])
        mi_lin = SparseTFIDFLogistic(reg_lambda=8e-5, maxiter=50).fit(ff_i["X_tr_sparse"], y[idx_i_tr])
        tr_teacher_oof_logits[mask_val] = (
            0.65 * mi_gbdt.predict_logits(ff_i["X_va_dense"])
            + 0.35 * mi_lin.predict_logits(ff_i["X_va_sparse"])
        )

    soft_tr = make_distillation_targets(tr_teacher_oof_logits / T_t, y_tr, alpha=0.85, temperature=1.25)
    y_oh_tr = np.zeros((len(tr), NUM_CLASSES), dtype=np.float64)
    y_oh_tr[np.arange(len(tr)), y_tr] = 1.0

    # --- Stage 2 Distilled Student ---
    enc_d = GroupSafeLookupEncoder(smoothing=20.0, n_inner=3)
    X_tr_d = enc_d.fit_transform(spec, tr, group_ids, soft_tr)
    stu_d = DistilledMicroResNet(hidden_dim=32, epochs=20, batch_size=1024, lr=8e-3, weight_decay=5e-4, seed=seed).fit(X_tr_d, soft_tr)
    tr_d_log = stu_d.predict_logits_train(X_tr_d)
    T_d = fit_temperature(tr_d_log[sub_m], y_tr[sub_m])
    stu_d.compile_folded(enc_d, d_raw, T_d)
    te_d_probs = stu_d.predict_proba_folded(spec, te)
    te_d_preds = np.argmax(te_d_probs, axis=1)

    # --- Stage 2 Hard-Label Student (ablation) ---
    enc_h = GroupSafeLookupEncoder(smoothing=20.0, n_inner=3)
    X_tr_h = enc_h.fit_transform(spec, tr, group_ids, y_oh_tr)
    stu_h = DistilledMicroResNet(hidden_dim=32, epochs=20, batch_size=1024, lr=8e-3, weight_decay=5e-4, seed=seed).fit(X_tr_h, y_oh_tr)
    tr_h_log = stu_h.predict_logits_train(X_tr_h)
    T_h = fit_temperature(tr_h_log[sub_m], y_tr[sub_m])
    stu_h.compile_folded(enc_h, d_raw, T_h)
    te_h_probs = stu_h.predict_proba_folded(spec, te)
    te_h_preds = np.argmax(te_h_probs, axis=1)

    def summarize(probs: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
        y_bin = (y_te > 0).astype(np.int32)
        p_camp = 1.0 - probs[:, 0]
        res = evaluate_predictions(y_te, probs, preds=preds)
        # Also compute present-class Macro-F1 (only over classes that exist in y_te!)
        present = [c for c in range(NUM_CLASSES) if np.sum(y_te == c) > 0]
        res["present_classes_macro_f1"] = float(np.mean([res["per_class_f1"][CLASS_NAMES[c]] for c in present]))
        res["binary_f1_at_05"] = _binary_f1(y_bin, (p_camp >= 0.5).astype(np.int32))
        res["tpr_at_fpr_1pct"] = _tpr_at_fpr(y_bin, p_camp, 0.01)
        res["tpr_at_fpr_5pct"] = _tpr_at_fpr(y_bin, p_camp, 0.05)
        res["fpr_at_05"] = float(np.mean(p_camp[y_bin == 0] >= 0.5)) if np.any(y_bin == 0) else float("nan")
        res["fpr_at_09"] = float(np.mean(p_camp[y_bin == 0] >= 0.9)) if np.any(y_bin == 0) else float("nan")
        res["fpr_argmax"] = float(np.mean(preds[y_bin == 0] > 0)) if np.any(y_bin == 0) else float("nan")
        return res

    return {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "test_pos_rate": float(np.mean(y_te > 0)),
        "stage1_teacher": summarize(te_t_probs, te_t_preds),
        "stage2_distilled": summarize(te_d_probs, te_d_preds),
        "stage2_hardlabel": summarize(te_h_probs, te_h_preds),
        "probs_teacher": te_t_probs,
        "probs_distilled": te_d_probs,
    }


def _binary_f1(y_bin: np.ndarray, pred_bin: np.ndarray) -> float:
    tp = int(np.sum((pred_bin == 1) & (y_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (y_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (y_bin == 1)))
    denom = 2 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0 else 0.0


def run_adversarial_evasion_suite(
    ds_df: pd.DataFrame,
    ds_edges: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    pre_clean: Stage1Precomputed,
    spec_clean: FastFeatureSpec,
    seed: int = 42,
) -> dict[str, Any]:
    """Red-team inference-time adaptive evasion attacks on held-out Fold 0."""
    tr = np.flatnonzero(folds != 0)
    va = np.flatnonzero(folds == 0)
    y_tr = y[tr]
    y_va = y[va]
    _, group_ids = np.unique(groups, return_inverse=True)
    d_raw = int(spec_clean.raw_scalars.shape[1])

    # Load Stage 1 saved teacher OOF logits for training Fold-0 distilled student cleanly
    teacher_npz = np.load("runs/termina_ml_distillation/stage1_teacher_oof.npz")
    teacher_oof_logits = teacher_npz["oof_logits"].astype(np.float64)
    soft_tr = make_distillation_targets(teacher_oof_logits[tr], y_tr, alpha=0.85, temperature=1.25)

    # Fit Stage 1 Teacher (HistGBDT + SparseTFIDF) on Fold 0 train
    ff_clean = build_fold_features(pre_clean, y, groups, tr, va, seed=seed)
    m_lin = SparseTFIDFLogistic(reg_lambda=8e-5, maxiter=85).fit(ff_clean["X_tr_sparse"], y_tr)
    m_gbdt = HistGBDT(
        n_rounds=65, max_depth=6, lr=0.10, n_bins=48, reg_lambda=2.0,
        min_child_weight=5.0, colsample=0.45, subsample=0.80, seed=seed + 1,
    ).fit(ff_clean["X_tr_dense"], y=y_tr)
    tr_t_log = 0.65 * m_gbdt.predict_logits(ff_clean["X_tr_dense"]) + 0.35 * m_lin.predict_logits(ff_clean["X_tr_sparse"])
    rng = np.random.default_rng(seed)
    sub_m = rng.choice(len(tr), size=min(20000, len(tr)), replace=False)
    T_t = fit_temperature(tr_t_log[sub_m], y_tr[sub_m])

    # Fit Stage 2 Distilled Student on Fold 0 train
    enc_d = GroupSafeLookupEncoder(smoothing=20.0, n_inner=3)
    X_tr_d = enc_d.fit_transform(spec_clean, tr, group_ids, soft_tr)
    stu_d = DistilledMicroResNet(hidden_dim=32, epochs=20, batch_size=1024, lr=8e-3, weight_decay=5e-4, seed=seed).fit(X_tr_d, soft_tr)
    tr_d_log = stu_d.predict_logits_train(X_tr_d)
    T_d = fit_temperature(tr_d_log[sub_m], y_tr[sub_m])
    stu_d.compile_folded(enc_d, d_raw, T_d)

    # Helper: score any perturbed df using the FIXED trained Stage 1 & Stage 2 models!
    # For Stage 2, apply exact training top-K mappings!
    # For clean feature consistency, perturb ONLY va campaign rows in a copy of df
    va_camp_mask = np.zeros(len(ds_df), dtype=bool)
    va_camp_mask[va] = y_va > 0
    camp_idx = np.flatnonzero(va_camp_mask)

    # Organic pool from Fold 0 NONE rows for realistic mimicry
    va_org_idx = va[y_va == 0]
    org_titles = ds_df["title"].values[va_org_idx]
    org_actors = ds_df["actor_name"].values[va_org_idx]
    org_summs = ds_df["summary"].values[va_org_idx]
    org_bl = ds_df["body_len"].values[va_org_idx]
    org_ts = ds_df["ts_sec"].values[va_org_idx]
    org_ts_valid = org_ts[~np.isnan(org_ts)]

    # Pre-fit Stage 2 top-K string->code maps from clean df so unseen attacked strings map to bucket 0!
    def build_clean_code_map(series: pd.Series, clean_codes: np.ndarray) -> dict[str, int]:
        # Take first occurrence of each string -> its clean top-K code
        s_vals = series.values
        df_m = pd.DataFrame({"s": s_vals, "c": clean_codes}).drop_duplicates("s")
        return dict(zip(df_m["s"].values, df_m["c"].values, strict=True))

    vk_map = build_clean_code_map(ds_df["venue_id"] + "|" + ds_df["kind"], spec_clean.cat_codes["ven_kind"])
    ip_map = build_clean_code_map(ds_df["ip16"], spec_clean.cat_codes["ip16"])
    ap_map = build_clean_code_map(ds_df["actor_name"].str.slice(0, 4), spec_clean.cat_codes["act_p4"])
    tp_map = build_clean_code_map(ds_df["title"].str.slice(0, 4), spec_clean.cat_codes["tit_p4"])

    # Pre-fit Stage 1 clean categorical one-hot vocab so perturbed df ALWAYS matches X_cat_onehot width!
    from scipy import sparse as _sp
    clean_cat_maps = {}
    clean_cat_sizes = {}
    for cname in ("venue_id", "kind", "venue_software", "venue_kind", "ip16"):
        vals = ds_df[cname].values
        uniq = pd.unique(vals)
        clean_cat_maps[cname] = pd.Series(np.arange(len(uniq), dtype=np.int32), index=uniq)
        clean_cat_sizes[cname] = len(uniq)

    def _aligned_cat_onehot(df_p: pd.DataFrame) -> _sp.csr_matrix:
        n_p = len(df_p)
        mats = []
        for cname in ("venue_id", "kind", "venue_software", "venue_kind", "ip16"):
            codes = df_p[cname].map(clean_cat_maps[cname]).fillna(-1).values.astype(np.int32)
            ok = codes >= 0
            rows = np.flatnonzero(ok)
            mats.append(
                _sp.csr_matrix(
                    (np.ones(len(rows), dtype=np.float32), (rows, codes[ok])),
                    shape=(n_p, clean_cat_sizes[cname]),
                )
            )
        return _sp.hstack(mats, format="csr")

    def score_perturbed_df(df_pert: pd.DataFrame, name: str) -> dict[str, Any]:
        # Stage 2: recompute scalars on perturbed df, map categoricals with FROZEN clean maps!
        spec_p = extract_stage2_fast_features(df_pert)
        spec_p.cat_codes["ven_kind"] = (df_pert["venue_id"] + "|" + df_pert["kind"]).map(vk_map).fillna(0).values.astype(np.int32)
        spec_p.cat_codes["ip16"] = df_pert["ip16"].map(ip_map).fillna(0).values.astype(np.int32)
        spec_p.cat_codes["act_p4"] = df_pert["actor_name"].str.slice(0, 4).map(ap_map).fillna(0).values.astype(np.int32)
        spec_p.cat_codes["tit_p4"] = df_pert["title"].str.slice(0, 4).map(tp_map).fillna(0).values.astype(np.int32)
        p_stu = stu_d.predict_proba_folded(spec_p, va)

        # Stage 1: recompute features on perturbed df with FROZEN cat_onehot schema so column count matches!
        pre_p = build_stage1_unsupervised_features(df_pert, ds_edges)
        pre_p.X_cat_onehot = _aligned_cat_onehot(df_pert)
        ff_p = build_fold_features(pre_p, y, groups, tr, va, seed=seed)
        log_t = 0.65 * m_gbdt.predict_logits(ff_p["X_va_dense"]) + 0.35 * m_lin.predict_logits(ff_p["X_va_sparse"])
        p_tea = softmax(log_t / T_t)

        y_bin = (y_va > 0).astype(np.int32)
        out = {}
        for label, probs in (("stage1_teacher", p_tea), ("stage2_distilled", p_stu)):
            ev = evaluate_predictions(y_va, probs)
            p_camp = 1.0 - probs[:, 0]
            out[label] = {
                "macro_f1": ev["macro_f1"],
                "binary_roc_auc": ev["binary_roc_auc"],
                "binary_pr_auc": ev["binary_pr_auc"],
                "recall_at_05": float(np.mean(p_camp[y_bin == 1] >= 0.5)),
                "tpr_at_fpr_1pct": _tpr_at_fpr(y_bin, p_camp, 0.01),
                "tpr_at_fpr_5pct": _tpr_at_fpr(y_bin, p_camp, 0.05),
            }
        print(
            f"  [Evasion: {name:24s}] "
            f"Teacher AUC={out['stage1_teacher']['binary_roc_auc']:.4f} TPR@5%FPR={out['stage1_teacher']['tpr_at_fpr_5pct']:.3f} | "
            f"Student AUC={out['stage2_distilled']['binary_roc_auc']:.4f} TPR@5%FPR={out['stage2_distilled']['tpr_at_fpr_5pct']:.3f}"
        )
        return out

    attacks: dict[str, Any] = {}
    attacks["0_Clean_Baseline"] = score_perturbed_df(ds_df.copy(), "0_Clean_Baseline")

    # Attack A: Lexical Camouflage (organic titles + organic actor handles)
    df_a = ds_df.copy()
    pick_a = rng.integers(0, len(org_titles), size=len(camp_idx))
    df_a.iloc[camp_idx, df_a.columns.get_loc("title")] = org_titles[pick_a]
    df_a.iloc[camp_idx, df_a.columns.get_loc("actor_name")] = org_actors[pick_a]
    attacks["A_Lexical_Camouflage"] = score_perturbed_df(df_a, "A_Lexical_Camouflage")

    # Attack B: Timing Jitter + Date Shift (destroys 5s bursts & June window!)
    df_b = ds_df.copy()
    pick_b = rng.integers(0, len(org_ts_valid), size=len(camp_idx))
    df_b.iloc[camp_idx, df_b.columns.get_loc("ts_sec")] = org_ts_valid[pick_b] + rng.uniform(-3600, 3600, size=len(camp_idx))
    attacks["B_Timing_Jitter_Shift"] = score_perturbed_df(df_b, "B_Timing_Jitter_Shift")

    # Attack C: IP/16 Subnet Scrubbing (mask IP completely)
    df_c = ds_df.copy()
    df_c.iloc[camp_idx, df_c.columns.get_loc("ip16")] = ""
    attacks["C_IP_Scrubbing"] = score_perturbed_df(df_c, "C_IP_Scrubbing")

    # Attack D: Summary & Body-Length Mimicry
    df_d = ds_df.copy()
    pick_d = rng.integers(0, len(org_summs), size=len(camp_idx))
    df_d.iloc[camp_idx, df_d.columns.get_loc("summary")] = org_summs[pick_d]
    df_d.iloc[camp_idx, df_d.columns.get_loc("body_len")] = org_bl[pick_d]
    attacks["D_Body_Summary_Mimicry"] = score_perturbed_df(df_d, "D_Body_Summary_Mimicry")

    # Attack E: Full Adaptive Evasion (A + B + C + D simultaneously!)
    df_e = df_a.copy()
    df_e.iloc[camp_idx, df_e.columns.get_loc("ts_sec")] = df_b.iloc[camp_idx]["ts_sec"].values
    df_e.iloc[camp_idx, df_e.columns.get_loc("ip16")] = ""
    df_e.iloc[camp_idx, df_e.columns.get_loc("summary")] = org_summs[pick_d]
    df_e.iloc[camp_idx, df_e.columns.get_loc("body_len")] = org_bl[pick_d]
    attacks["E_Full_Adaptive_ABCD"] = score_perturbed_df(df_e, "E_Full_Adaptive_ABCD")

    return attacks


def run_edge_case_and_scaling_tests(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Verify numerical safety under corrupted/extreme inputs and benchmark throughput up to 500k rows."""
    art = np.load("runs/termina_ml_distillation/distilled_student_model.npz")

    # 1. Corrupted edge-case batch
    corrupt_df = pd.DataFrame({
        "record_id": [f"c{i}" for i in range(6)],
        "venue_id": ["", "UNSEEN_VENUE_999", "dse", "weird/venue", "null", "🚀"],
        "kind": ["unknown_kind", "", "revision", "paste", "delete", "weird"],
        "title": ["", "x" * 50000, "🔥🤖🚀", "\x00\n\t", "Agent123", "NormalPage"],
        "summary": ["", "s" * 20000, "🎉", "", "test", "-- Name"],
        "actor_name": ["", "a" * 10000, "👻", "UNSEEN_BOT", "xinzhai", "human_editor"],
        "ip16": ["", "999.999", "0.0", "20.168", "not_an_ip", ""],
        "observed_time": ["", "invalid", "2099-01-01T00:00:00Z", "1970-01-01T00:00:00Z", None, "2026-06-18T12:00:00Z"],
        "body_len": [np.nan, -99999.0, 0.0, 1e12, np.inf, 500.0],
        "venue_software": ["unknown"] * 6,
        "venue_kind": ["unknown"] * 6,
        "ts_sec": [np.nan, -1e15, 4.1e9, 0.0, np.nan, 1.78178e9],
    })
    # Sanitize inf in body_len like production wrapper
    corrupt_df["body_len"] = corrupt_df["body_len"].replace([np.inf, -np.inf], np.nan)
    spec_c = extract_stage2_fast_features(corrupt_df)
    # Clamp codes into artifact table bounds
    z1 = spec_c.raw_scalars @ art["W1_raw"] + art["b1_fold"][None, :]
    for k in ("ven_kind", "ip16", "act_p4", "tit_p4"):
        E = art[f"emb_{k}"]
        c = np.clip(spec_c.cat_codes[k], 0, len(E) - 1)
        z1 += E[c]
    h1 = np.maximum(z1, 0.1 * z1)
    h2 = h1 + np.maximum(h1 @ art["W2"] + art["b2"][None, :], 0.1 * (h1 @ art["W2"] + art["b2"][None, :]))
    probs_c = softmax((h2 @ art["W3_cal"] + art["b3_cal"][None, :]).astype(np.float64))
    edge_ok = bool(
        np.all(np.isfinite(probs_c))
        and np.all((probs_c >= 0.0) & (probs_c <= 1.0))
        and np.allclose(probs_c.sum(axis=1), 1.0, atol=1e-6)
    )

    # 2. Throughput scaling test (1k, 10k, 91k, 500k rows)
    spec_91k = extract_stage2_fast_features(df_clean)
    scaling: dict[str, Any] = {}
    for target_n in (1_000, 10_000, 91_320, 500_000):
        idx = np.arange(target_n) % len(df_clean)
        raw_sub = spec_91k.raw_scalars[idx]
        codes_sub = {k: spec_91k.cat_codes[k][idx] for k in ("ven_kind", "ip16", "act_p4", "tit_p4")}
        # Warmup + 3 timed runs
        times = []
        for r in range(4):
            t0 = time.perf_counter()
            z1 = raw_sub @ art["W1_raw"] + art["b1_fold"][None, :]
            for k in ("ven_kind", "ip16", "act_p4", "tit_p4"):
                z1 += art[f"emb_{k}"][codes_sub[k]]
            h1 = np.maximum(z1, 0.1 * z1)
            z2 = h1 @ art["W2"] + art["b2"][None, :]
            h2 = h1 + np.maximum(z2, 0.1 * z2)
            _ = softmax((h2 @ art["W3_cal"] + art["b3_cal"][None, :]).astype(np.float64))
            dt = time.perf_counter() - t0
            if r > 0:
                times.append(dt)
        med_ms = float(np.median(times) * 1000.0)
        scaling[str(target_n)] = {
            "median_ms": med_ms,
            "us_per_record": med_ms * 1000.0 / target_n,
            "records_per_sec": float(target_n / (med_ms / 1000.0)),
        }
    return {"corrupted_inputs_pass": edge_ok, "throughput_scaling": scaling}


def _make_stress_plot(report: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=160)
    fig.suptitle(
        "Termina ML Stress Test Suite: OOD Generalization, Organic False Positives, & Adaptive Evasion",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Spatial (LOVO), Temporal, & Actor-Disjoint OOD Binary ROC-AUC
    ax = axes[0, 0]
    ood_labels = []
    t_aucs, s_aucs, h_aucs = [], [], []
    for k, d in report["lovo_mixed_venues"].items():
        ood_labels.append(f"LOVO:\n{k}")
        t_aucs.append(d["stage1_teacher"]["binary_roc_auc"])
        s_aucs.append(d["stage2_distilled"]["binary_roc_auc"])
        h_aucs.append(d["stage2_hardlabel"]["binary_roc_auc"])
    for k, d in report["temporal_splits"].items():
        short = "Future\n(>=06-19)" if "06_19" in k else "Post-Discl.\n(>=09-03)"
        ood_labels.append(short)
        t_aucs.append(d["stage1_teacher"]["binary_roc_auc"])
        s_aucs.append(d["stage2_distilled"]["binary_roc_auc"])
        h_aucs.append(d["stage2_hardlabel"]["binary_roc_auc"])
    ad = report["actor_disjoint_ood"]
    ood_labels.append("Zero-Actor\nOverlap")
    t_aucs.append(ad["stage1_teacher"]["binary_roc_auc"])
    s_aucs.append(ad["stage2_distilled"]["binary_roc_auc"])
    h_aucs.append(ad["stage2_hardlabel"]["binary_roc_auc"])

    x = np.arange(len(ood_labels))
    w = 0.26
    ax.bar(x - w, t_aucs, width=w, label="Stage 1 Teacher", color="#C44E52")
    ax.bar(x, s_aucs, width=w, label="Stage 2 Distilled Student", color="#55A868")
    ax.bar(x + w, h_aucs, width=w, label="Stage 2 Hard-Label", color="#8172B2")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(ood_labels, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Binary Campaign ROC-AUC")
    ax.set_title("A. OOD Generalization (Unseen Venues, Future Time, Unseen Actors)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel B: Adaptive Evasion Red-Teaming (TPR @ 5% FPR)
    ax = axes[0, 1]
    ev = report["adaptive_evasion_fold0"]
    ev_keys = list(ev.keys())
    ev_lbl = [k.replace("_", "\n") for k in ev_keys]
    t_tpr = [ev[k]["stage1_teacher"]["tpr_at_fpr_5pct"] for k in ev_keys]
    s_tpr = [ev[k]["stage2_distilled"]["tpr_at_fpr_5pct"] for k in ev_keys]
    x2 = np.arange(len(ev_keys))
    ax.bar(x2 - 0.18, t_tpr, width=0.36, label="Stage 1 Teacher", color="#C44E52")
    ax.bar(x2 + 0.18, s_tpr, width=0.36, label="Stage 2 Distilled Student", color="#55A868")
    ax.set_xticks(x2)
    ax.set_xticklabels(ev_lbl, fontsize=7.5, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Campaign Detection Recall (TPR @ 5% FPR)")
    ax.set_title("B. Adaptive Evasion Stress Test (Held-Out Fold 0)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: Pure-Organic Unseen-Venue False-Positive Audit (bead 19n0 check)
    ax = axes[1, 0]
    fp_d = report["organic_unseen_venue_fp"]
    v_names = list(fp_d.keys())
    x3 = np.arange(len(v_names))
    t_fp05 = [100.0 * fp_d[v]["stage1_teacher"]["fpr_at_05"] for v in v_names]
    s_fp05 = [100.0 * fp_d[v]["stage2_distilled"]["fpr_at_05"] for v in v_names]
    s_fp09 = [100.0 * fp_d[v]["stage2_distilled"]["fpr_at_09"] for v in v_names]
    ax.bar(x3 - 0.25, t_fp05, width=0.25, label="Teacher FPR (p>=0.5)", color="#C44E52")
    ax.bar(x3, s_fp05, width=0.25, label="Distilled Student FPR (p>=0.5)", color="#55A868")
    ax.bar(x3 + 0.25, s_fp09, width=0.25, label="Distilled Student FPR (p>=0.9)", color="#4C72B0")
    ax.set_xticks(x3)
    ax.set_xticklabels(v_names, fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("False Positive Rate on Pure-Organic Venues (%)")
    ax.set_title("C. Unseen-Organic-Venue False-Positive Audit (vs 100% Heuristic FP)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel D: Stage 2 Inference Throughput Scaling
    ax = axes[1, 1]
    sc = report["edge_and_scaling"]["throughput_scaling"]
    ns = [int(k) for k in sc.keys()]
    ms = [sc[k]["median_ms"] for k in sc.keys()]
    rps = [sc[k]["records_per_sec"] / 1e6 for k in sc.keys()]
    ax.plot(ns, ms, marker="o", linewidth=2.2, color="#55A868", label="Total Latency (ms)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Batch Size (records, log scale)")
    ax.set_ylabel("Inference Latency (ms, log scale)")
    ax.set_title("D. Stage 2 Deployed Model Scaling (up to 500,000 rows)")
    for n_i, m_i, r_i in zip(ns, ms, rps, strict=True):
        ax.annotate(f"{m_i:.1f}ms\n({r_i:.1f}M/s)", (n_i, m_i), textcoords="offset points", xytext=(6, -14), fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    out_dir = Path("runs/termina_ml_distillation")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=" * 78)
    print("TERMINA ML STRESS TEST SUITE: OOD + TEMPORAL + ORGANIC FP + ADVERSARIAL EVASION")
    print("=" * 78)

    ds = load_termina_dataset(n_splits=5, seed=42)
    _, group_ids = np.unique(ds.groups, return_inverse=True)
    pre = build_stage1_unsupervised_features(ds.df, ds.edges)
    spec = extract_stage2_fast_features(ds.df)

    report: dict[str, Any] = {}

    # 1. Leave-One-Venue-Out (LOVO) on mixed venues
    print("\n--- STRESS 1: Leave-One-Venue-Out (LOVO) Spatial OOD ---")
    lovo_venues = ["probier", "vanderbilt", "fractal", "paste-linuxiarz", "dse"]
    report["lovo_mixed_venues"] = {}
    for v in lovo_venues:
        te = np.flatnonzero(ds.df["venue_id"].values == v)
        tr = np.flatnonzero(ds.df["venue_id"].values != v)
        res = _fit_eval_ood_pair(pre, spec, ds.y, ds.groups, group_ids, tr, te, seed=42)
        res.pop("probs_teacher")
        res.pop("probs_distilled")
        report["lovo_mixed_venues"][v] = res
        print(
            f"  LOVO {v:15s} (n={len(te):5d}, pos={res['test_pos_rate']*100:4.1f}%) | "
            f"Teacher AUC={res['stage1_teacher']['binary_roc_auc']:.4f} F1@0.5={res['stage1_teacher']['binary_f1_at_05']:.4f} | "
            f"Distilled AUC={res['stage2_distilled']['binary_roc_auc']:.4f} F1@0.5={res['stage2_distilled']['binary_f1_at_05']:.4f} | "
            f"Hard AUC={res['stage2_hardlabel']['binary_roc_auc']:.4f}"
        )

    # 2. Strict Future-Time Temporal Splits
    print("\n--- STRESS 2: Strict Future-Time Temporal & Unseen-Campaign Splits ---")
    t_str = ds.df["observed_time"].fillna("").values
    has_t = t_str != ""
    report["temporal_splits"] = {}
    for label, cut in [("future_2026_06_19", "2026-06-19T00:00:00Z"), ("post_disclosure_2026_09_03", "2026-09-03T00:00:00Z")]:
        te = np.flatnonzero(has_t & (t_str >= cut))
        tr = np.flatnonzero(has_t & (t_str < cut))
        res = _fit_eval_ood_pair(pre, spec, ds.y, ds.groups, group_ids, tr, te, seed=52)
        # On future_2026_06_19, also measure ZERO-SHOT detection of brand-new unseen xinzhai-2026-07!
        if label == "future_2026_06_19":
            y_te = ds.y[te]
            m_xz = (y_te == 0) | (y_te == 3)
            res["unseen_xinzhai_zeroshot"] = {
                "n_xinzhai": int(np.sum(y_te == 3)),
                "teacher_roc_auc": binary_roc_auc((y_te[m_xz] == 3).astype(int), 1.0 - res["probs_teacher"][m_xz, 0]),
                "teacher_recall_at_05": float(np.mean((1.0 - res["probs_teacher"][y_te == 3, 0]) >= 0.5)),
                "distilled_roc_auc": binary_roc_auc((y_te[m_xz] == 3).astype(int), 1.0 - res["probs_distilled"][m_xz, 0]),
                "distilled_recall_at_05": float(np.mean((1.0 - res["probs_distilled"][y_te == 3, 0]) >= 0.5)),
            }
        res.pop("probs_teacher")
        res.pop("probs_distilled")
        report["temporal_splits"][label] = res
        print(
            f"  Temporal {label:26s} (n_te={len(te):5d}) | "
            f"Teacher AUC={res['stage1_teacher']['binary_roc_auc']:.4f} | "
            f"Distilled AUC={res['stage2_distilled']['binary_roc_auc']:.4f} | "
            f"Hard AUC={res['stage2_hardlabel']['binary_roc_auc']:.4f}"
        )
        if "unseen_xinzhai_zeroshot" in res:
            xz = res["unseen_xinzhai_zeroshot"]
            print(
                f"    -> Zero-shot unseen xinzhai-2026-07 (n={xz['n_xinzhai']}): "
                f"Teacher AUC={xz['teacher_roc_auc']:.4f} Rec@0.5={xz['teacher_recall_at_05']:.3f} | "
                f"Distilled AUC={xz['distilled_roc_auc']:.4f} Rec@0.5={xz['distilled_recall_at_05']:.3f}"
            )

    # 3. Zero-Actor-Overlap Disjoint Split (hold out 20% of actors completely)
    print("\n--- STRESS 3: Zero-Actor-Overlap Disjoint Split ---")
    actor_keys = np.where(
        ds.df["actor_name"].str.len().values > 0,
        "ACT||" + ds.df["actor_name"].values,
        "IP||" + ds.df["ip16"].values + "||" + ds.df["venue_id"].values,
    )
    act_folds = make_stratified_group_kfold(ds.y, actor_keys, n_splits=5, seed=77)
    te_act = np.flatnonzero(act_folds == 0)
    tr_act = np.flatnonzero(act_folds != 0)
    assert len(set(actor_keys[tr_act]) & set(actor_keys[te_act])) == 0
    res_act = _fit_eval_ood_pair(pre, spec, ds.y, ds.groups, group_ids, tr_act, te_act, seed=77)
    res_act.pop("probs_teacher")
    res_act.pop("probs_distilled")
    report["actor_disjoint_ood"] = res_act
    print(
        f"  Zero-Actor-Overlap (n_te={len(te_act):5d}) | "
        f"Teacher MacroF1={res_act['stage1_teacher']['macro_f1']:.4f} AUC={res_act['stage1_teacher']['binary_roc_auc']:.4f} | "
        f"Distilled MacroF1={res_act['stage2_distilled']['macro_f1']:.4f} AUC={res_act['stage2_distilled']['binary_roc_auc']:.4f} | "
        f"Hard MacroF1={res_act['stage2_hardlabel']['macro_f1']:.4f}"
    )

    # 4. Pure-Organic Unseen-Venue False-Positive Audit (hold out ALL 4 organic venues simultaneously!)
    print("\n--- STRESS 4: Pure-Organic Unseen-Venue False-Positive Audit (4 Venues Held Out Jointly) ---")
    org_venues = ["netzwerkgegengewalt", "uncyclopedia", "publictestwiki", "usemod-org"]
    org_mask = ds.df["venue_id"].isin(org_venues).values
    te_org = np.flatnonzero(org_mask)
    tr_org = np.flatnonzero(~org_mask)
    res_org_all = _fit_eval_ood_pair(pre, spec, ds.y, ds.groups, group_ids, tr_org, te_org, seed=99)
    p_t_org = res_org_all.pop("probs_teacher")
    p_d_org = res_org_all.pop("probs_distilled")
    te_v_names = ds.df["venue_id"].values[te_org]
    te_y_org = ds.y[te_org]

    report["organic_unseen_venue_fp"] = {}
    for v in org_venues:
        mv = (te_v_names == v) & (te_y_org == 0)  # strictly benign NONE records on unseen venue v
        pt = 1.0 - p_t_org[mv, 0]
        pd_s = 1.0 - p_d_org[mv, 0]
        pred_t = np.argmax(p_t_org[mv], axis=1)
        pred_d = np.argmax(p_d_org[mv], axis=1)
        report["organic_unseen_venue_fp"][v] = {
            "n_benign": int(np.sum(mv)),
            "stage1_teacher": {
                "fpr_at_05": float(np.mean(pt >= 0.5)),
                "fpr_at_09": float(np.mean(pt >= 0.9)),
                "fpr_argmax": float(np.mean(pred_t > 0)),
                "mean_p_campaign": float(np.mean(pt)),
            },
            "stage2_distilled": {
                "fpr_at_05": float(np.mean(pd_s >= 0.5)),
                "fpr_at_09": float(np.mean(pd_s >= 0.9)),
                "fpr_argmax": float(np.mean(pred_d > 0)),
                "mean_p_campaign": float(np.mean(pd_s)),
            },
        }
        r_v = report["organic_unseen_venue_fp"][v]
        print(
            f"  Organic {v:20s} (n={r_v['n_benign']:5d}) | "
            f"Teacher FPR@0.5={r_v['stage1_teacher']['fpr_at_05']*100:5.2f}% FPR@0.9={r_v['stage1_teacher']['fpr_at_09']*100:5.2f}% | "
            f"Distilled FPR@0.5={r_v['stage2_distilled']['fpr_at_05']*100:5.2f}% FPR@0.9={r_v['stage2_distilled']['fpr_at_09']*100:5.2f}%"
        )

    # 5. Adaptive Evasion Red-Teaming on Held-Out Fold 0
    print("\n--- STRESS 5: Adaptive Evasion Red-Teaming (Held-Out Fold 0) ---")
    report["adaptive_evasion_fold0"] = run_adversarial_evasion_suite(
        ds.df, ds.edges, ds.y, ds.groups, ds.folds, pre, spec, seed=42
    )

    # 6. Corrupted Input Safety & Throughput Scaling up to 500k rows
    print("\n--- STRESS 6: Input Corruption & 500k-Row Scaling Stress Test ---")
    es = run_edge_case_and_scaling_tests(ds.df)
    report["edge_and_scaling"] = es
    print(f"  Corrupted/extreme input invariants (finite, p in [0,1], sum=1): {'PASS' if es['corrupted_inputs_pass'] else 'FAIL'}")
    for k, v in es["throughput_scaling"].items():
        print(f"  Batch {int(k):7,d} rows: {v['median_ms']:6.2f} ms ({v['us_per_record']:.3f} us/rec, {v['records_per_sec']/1e6:.2f}M rec/s)")

    report["total_stress_runtime_seconds"] = time.perf_counter() - t_all
    with open(out_dir / "stress_test_results.json", "w") as f_out:
        json.dump(report, f_out, indent=2)
    _make_stress_plot(report, out_dir / "stress_test_diagnostics.png")
    print(f"\n[Done] Stress suite finished in {report['total_stress_runtime_seconds']:.1f}s -> {out_dir / 'stress_test_results.json'}")


if __name__ == "__main__":
    main()
