"""End-to-End Stage 1 (Unconstrained 5-Family Stacked Ensemble) -> Stage 2 (>=100x Distilled Student).

Runs strictly leak-free 5-fold Stratified GroupKFold on all 91,320 real-world records
from runs/data/termina/incidents.sqlite, saves full reproducible benchmark JSON,
compact Student artifact (.npz), and a 4-panel Pareto & diagnostic figure.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_and_cv import (
    CLASS_NAMES,
    NUM_CLASSES,
    evaluate_predictions,
    load_termina_dataset,
    paired_bootstrap_ci,
)
from stage1_features import build_fold_features, build_stage1_unsupervised_features
from stage1_models import (
    ExtraTreesBagged,
    HistGBDT,
    NystromMultiKernel,
    ResidualMLP,
    SparseTFIDFLogistic,
    run_level2_stacker,
)
from stage2_student import run_stage2_students


def main() -> None:
    stage2_only = "--stage2-only" in sys.argv
    out_dir = Path("runs/termina_ml_distillation")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("TERMINA MULTI-AGENT SWARM ATTRIBUTION: STAGE 1 CEILING -> STAGE 2 100x STUDENT")
    print("=" * 78)

    t_load = time.perf_counter()
    ds = load_termina_dataset(n_splits=5, seed=42)
    n = len(ds.y)
    print(f"[Data] Loaded {n:,} records, {len(ds.edges):,} edges, {len(np.unique(ds.groups)):,} unique groups in {time.perf_counter() - t_load:.2f}s")
    for c, cname in enumerate(CLASS_NAMES):
        cnt = int(np.sum(ds.y == c))
        print(f"       Class {c} ({cname:16s}): {cnt:6d} ({100.0 * cnt / n:5.2f}%)")

    if stage2_only and (out_dir / "stage1_teacher_oof.npz").exists() and (out_dir / "benchmark_results.json").exists():
        print("\n[Reuse] Loading saved Stage 1 Teacher OOF and exact Stage 1 benchmark stats...")
        prev = json.load(open(out_dir / "benchmark_results.json"))
        s1_prev = prev["stage1"]
        oof_npz = np.load(out_dir / "stage1_teacher_oof.npz")
        stack_res = {
            "oof_logits": oof_npz["oof_logits"].astype(np.float64),
            "oof_probs": oof_npz["oof_probs"].astype(np.float64),
            "oof_preds_tuned": oof_npz["oof_preds_tuned"].astype(np.int32),
        }
        stage1_model_evals = s1_prev["base_models"]
        ev_stack_raw = s1_prev["stacker_argmax"]
        ev_stack_tuned = s1_prev["stacker_tuned"]
        n_dense_final = s1_prev["n_dense_features"]
        n_sparse_final = s1_prev["n_sparse_features"]
        stage1_total_params = s1_prev["total_params_avg_fold"]
        unsupervised_feat_sec = s1_prev["unsupervised_feat_seconds"]
        fold_feat_total_sec = s1_prev["fold_feat_seconds_5fold"]
        stage1_total_train_sec = s1_prev["train_seconds_5fold"]
        stage1_end_to_end_sec = s1_prev["end_to_end_seconds"]
        stage1_model_infer_sec = s1_prev["model_infer_seconds_all_rows"]
        stage1_full_infer_sec = s1_prev["full_infer_seconds_all_rows"]
    else:
        # =========================================================================
        # STAGE 1: HEAVYWEIGHT MULTI-MODAL FEATURE ENGINEERING
        # =========================================================================
        print("\n--- STAGE 1A: Multi-Modal Unsupervised Feature Engineering ---")
        pre = build_stage1_unsupervised_features(ds.df, ds.edges)
        unsupervised_feat_sec = pre.extract_seconds
        print(
            f"[Stage1 Feats] Unsupervised built in {pre.extract_seconds:.2f}s | "
            f"base_dense={pre.X_base_dense.shape[1]}, "
            f"sparse_tfidf={pre.X_tfidf_title.shape[1] + pre.X_tfidf_actor.shape[1] + pre.X_tfidf_summary.shape[1]}, "
            f"cat_onehot={pre.X_cat_onehot.shape[1]}"
        )

        model_names = [
            "M1_SparseTFIDF_Logistic",
            "M2_HistGBDT_Newton",
            "M3_ExtraTrees_Bagged",
            "M4_ResidualMLP_Deep",
            "M5_Nystrom_MultiKernel",
        ]
        oof_probs: dict[str, np.ndarray] = {m: np.zeros((n, NUM_CLASSES), dtype=np.float64) for m in model_names}
        train_sec: dict[str, float] = dict.fromkeys(model_names, 0.0)
        infer_sec: dict[str, float] = dict.fromkeys(model_names, 0.0)
        params_sum: dict[str, int] = dict.fromkeys(model_names, 0)
        fold_feat_total_sec = 0.0
        n_dense_final = 0
        n_sparse_final = 0

        print("\n--- STAGE 1B: 5-Fold Training of 5 Diverse Model Families ---")
        for f in range(5):
            tr = np.flatnonzero(ds.folds != f)
            va = np.flatnonzero(ds.folds == f)
            y_tr = ds.y[tr]

            ff = build_fold_features(pre, ds.y, ds.groups, tr, va, seed=42 + f * 17)
            fold_feat_total_sec += ff["fold_feat_seconds"]
            n_dense_final = ff["X_tr_dense"].shape[1]
            n_sparse_final = ff["X_tr_sparse"].shape[1]
            print(f"\n[Fold {f}] Fold feats: {ff['fold_feat_seconds']:.2f}s (dense={n_dense_final}, sparse={n_sparse_final})")

            # Model 1: Sparse TF-IDF + Dense Multinomial Logistic
            t0 = time.perf_counter()
            m1 = SparseTFIDFLogistic(reg_lambda=8e-5, maxiter=110).fit(ff["X_tr_sparse"], y_tr)
            train_sec["M1_SparseTFIDF_Logistic"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            oof_probs["M1_SparseTFIDF_Logistic"][va] = m1.predict_proba(ff["X_va_sparse"])
            infer_sec["M1_SparseTFIDF_Logistic"] += time.perf_counter() - t0
            params_sum["M1_SparseTFIDF_Logistic"] += m1.n_params
            ev1 = evaluate_predictions(ds.y[va], oof_probs["M1_SparseTFIDF_Logistic"][va])
            print(f"  M1 SparseTFIDF : MacroF1={ev1['macro_f1']:.4f} LogLoss={ev1['log_loss']:.4f} AUC={ev1['binary_roc_auc']:.5f} ({train_sec['M1_SparseTFIDF_Logistic']:.1f}s cum)")

            # Model 2: 2nd-Order Newton-Raphson Histogram GBDT
            t0 = time.perf_counter()
            m2 = HistGBDT(
                n_rounds=85,
                max_depth=6,
                lr=0.10,
                n_bins=64,
                reg_lambda=2.0,
                min_child_weight=5.0,
                colsample=0.45,
                subsample=0.80,
                seed=100 + f,
            ).fit(ff["X_tr_dense"], y=y_tr)
            train_sec["M2_HistGBDT_Newton"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            oof_probs["M2_HistGBDT_Newton"][va] = m2.predict_proba(ff["X_va_dense"])
            infer_sec["M2_HistGBDT_Newton"] += time.perf_counter() - t0
            params_sum["M2_HistGBDT_Newton"] += m2.n_params
            ev2 = evaluate_predictions(ds.y[va], oof_probs["M2_HistGBDT_Newton"][va])
            print(f"  M2 HistGBDT    : MacroF1={ev2['macro_f1']:.4f} LogLoss={ev2['log_loss']:.4f} AUC={ev2['binary_roc_auc']:.5f} ({train_sec['M2_HistGBDT_Newton']:.1f}s cum)")

            # Model 3: Bagged Extra-Trees Forest
            t0 = time.perf_counter()
            m3 = ExtraTreesBagged(
                n_trees=70,
                max_depth=12,
                max_features=24,
                min_samples_leaf=10,
                subsample=0.70,
                seed=200 + f,
            ).fit(ff["X_tr_dense"], y_tr)
            train_sec["M3_ExtraTrees_Bagged"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            oof_probs["M3_ExtraTrees_Bagged"][va] = m3.predict_proba(ff["X_va_dense"])
            infer_sec["M3_ExtraTrees_Bagged"] += time.perf_counter() - t0
            params_sum["M3_ExtraTrees_Bagged"] += m3.n_params
            ev3 = evaluate_predictions(ds.y[va], oof_probs["M3_ExtraTrees_Bagged"][va])
            print(f"  M3 ExtraTrees  : MacroF1={ev3['macro_f1']:.4f} LogLoss={ev3['log_loss']:.4f} AUC={ev3['binary_roc_auc']:.5f} ({train_sec['M3_ExtraTrees_Bagged']:.1f}s cum)")

            # Model 4: Deep 3-Block Residual MLP
            t0 = time.perf_counter()
            m4 = ResidualMLP(
                hidden_dim=256,
                n_blocks=3,
                epochs=20,
                batch_size=512,
                lr=2.5e-3,
                weight_decay=1e-3,
                dropout=0.15,
                label_smoothing=0.015,
                seed=300 + f,
            ).fit(ff["X_tr_std"], y_tr)
            train_sec["M4_ResidualMLP_Deep"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            oof_probs["M4_ResidualMLP_Deep"][va] = m4.predict_proba(ff["X_va_std"])
            infer_sec["M4_ResidualMLP_Deep"] += time.perf_counter() - t0
            params_sum["M4_ResidualMLP_Deep"] += m4.n_params
            ev4 = evaluate_predictions(ds.y[va], oof_probs["M4_ResidualMLP_Deep"][va])
            print(f"  M4 ResidualMLP : MacroF1={ev4['macro_f1']:.4f} LogLoss={ev4['log_loss']:.4f} AUC={ev4['binary_roc_auc']:.5f} ({train_sec['M4_ResidualMLP_Deep']:.1f}s cum)")

            # Model 5: Multi-Scale Nyström RBF Kernel Logistic
            t0 = time.perf_counter()
            m5 = NystromMultiKernel(
                n_landmarks=400,
                scales=(0.4, 1.0, 2.5),
                reg_lambda=3e-4,
                maxiter=110,
                seed=400 + f,
            ).fit(ff["X_tr_std"], y_tr)
            train_sec["M5_Nystrom_MultiKernel"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            oof_probs["M5_Nystrom_MultiKernel"][va] = m5.predict_proba(ff["X_va_std"])
            infer_sec["M5_Nystrom_MultiKernel"] += time.perf_counter() - t0
            params_sum["M5_Nystrom_MultiKernel"] += m5.n_params
            ev5 = evaluate_predictions(ds.y[va], oof_probs["M5_Nystrom_MultiKernel"][va])
            print(f"  M5 NystromRBF  : MacroF1={ev5['macro_f1']:.4f} LogLoss={ev5['log_loss']:.4f} AUC={ev5['binary_roc_auc']:.5f} ({train_sec['M5_Nystrom_MultiKernel']:.1f}s cum)")

        # =========================================================================
        # STAGE 1C: LEVEL-2 STACKING + TEMPERATURE SCALING + NESTED THRESHOLDS
        # =========================================================================
        print("\n--- STAGE 1C: Level-2 Stacking Meta-Learner + Calibration + Nested Thresholds ---")
        idx_has_time = pre.base_feature_names.index("has_time")
        idx_has_bl = pre.base_feature_names.index("has_body_len")
        idx_has_ip = pre.base_feature_names.index("has_ip16")
        idx_t_empty = pre.base_feature_names.index("title_empty")
        regime_ctx = pre.X_base_dense[:, [idx_has_time, idx_has_bl, idx_has_ip, idx_t_empty]]

        stack_res = run_level2_stacker(
            [oof_probs[m] for m in model_names],
            regime_ctx,
            ds.y,
            ds.folds,
            seed=42,
        )

        stage1_model_evals: dict[str, Any] = {}
        for m in model_names:
            ev = evaluate_predictions(ds.y, oof_probs[m])
            stage1_model_evals[m] = {
                "metrics": ev,
                "train_seconds_5fold": train_sec[m],
                "infer_seconds_all_rows": infer_sec[m],
                "n_params_avg_fold": params_sum[m] // 5,
            }
            print(
                f"[OOF] {m:25s} | MacroF1={ev['macro_f1']:.4f} | W-F1={ev['weighted_f1']:.4f} | "
                f"LogLoss={ev['log_loss']:.4f} | BinAUC={ev['binary_roc_auc']:.5f} | "
                f"Params={params_sum[m]//5:,}"
            )

        ev_stack_raw = evaluate_predictions(ds.y, stack_res["oof_probs"])
        ev_stack_tuned = evaluate_predictions(ds.y, stack_res["oof_probs"], preds=stack_res["oof_preds_tuned"])

        stage1_total_params = sum(params_sum[m] // 5 for m in model_names) + stack_res["n_params_avg_fold"]
        stage1_total_feat_sec = unsupervised_feat_sec + fold_feat_total_sec
        stage1_total_train_sec = sum(train_sec.values()) + stack_res["train_seconds"]
        stage1_end_to_end_sec = stage1_total_feat_sec + stage1_total_train_sec
        stage1_model_infer_sec = sum(infer_sec.values()) + stack_res["infer_seconds"]
        stage1_full_infer_sec = unsupervised_feat_sec + (fold_feat_total_sec / 5.0) + stage1_model_infer_sec

        np.savez_compressed(
            out_dir / "stage1_teacher_oof.npz",
            oof_logits=stack_res["oof_logits"].astype(np.float32),
            oof_probs=stack_res["oof_probs"].astype(np.float32),
            oof_preds_tuned=stack_res["oof_preds_tuned"].astype(np.int32),
        )

    print("\n" + "=" * 78)
    print(
        f"[STAGE 1 CHAMPION STACKER (argmax)] MacroF1={ev_stack_raw['macro_f1']:.4f} | "
        f"LogLoss={ev_stack_raw['log_loss']:.4f} | BinAUC={ev_stack_raw['binary_roc_auc']:.5f} | PR-AUC={ev_stack_raw['binary_pr_auc']:.5f}"
    )
    print(
        f"[STAGE 1 CHAMPION STACKER (tuned) ] MacroF1={ev_stack_tuned['macro_f1']:.4f} | "
        f"W-F1={ev_stack_tuned['weighted_f1']:.4f} | Acc={ev_stack_tuned['accuracy']:.4f} | "
        f"Per-Class F1={ {k: round(v, 4) for k, v in ev_stack_tuned['per_class_f1'].items()} }"
    )
    print(
        f"[STAGE 1 COST] Params={stage1_total_params:,} | End-to-End(Feat+5F Train)={stage1_end_to_end_sec:.2f}s | "
        f"Model-Only Infer(91k)={stage1_model_infer_sec:.2f}s | Full-Pipeline Infer(91k)={stage1_full_infer_sec:.2f}s"
    )
    print("=" * 78)

    # =========================================================================
    # STAGE 2: >=100x COMPLEXITY & RUNTIME COMPRESSION VIA KNOWLEDGE DISTILLATION
    # =========================================================================
    print("\n--- STAGE 2: >=100x Compression via Teacher Knowledge Distillation ---")
    s2 = run_stage2_students(ds.df, ds.y, ds.groups, ds.folds, stack_res["oof_logits"], seed=42)
    print(
        f"[Stage2 Feats] Built {s2['n_raw_scalars']} O(1) scalars + {s2['n_lookup_groups']} bounded lookup tables "
        f"in {s2['feature_extract_seconds']*1000:.1f} ms ({unsupervised_feat_sec / s2['feature_extract_seconds']:.1f}x faster featurization!)"
    )

    stage2_evals: dict[str, Any] = {}
    for vname, vdata in s2["variants"].items():
        ev_arg = evaluate_predictions(ds.y, vdata["oof_probs"])
        ev_tun = evaluate_predictions(ds.y, vdata["oof_probs"], preds=vdata["oof_preds_tuned"])
        e2e_sec = s2["feature_extract_seconds"] + vdata["train_seconds_5fold"]
        full_inf_sec = s2["feature_extract_seconds"] + vdata["infer_seconds_all_rows"]
        model_inf_sec = vdata["infer_seconds_all_rows"]
        n_par = vdata["n_params_avg_fold"]

        speedup_e2e = stage1_end_to_end_sec / max(e2e_sec, 1e-6)
        speedup_full_inf = stage1_full_infer_sec / max(full_inf_sec, 1e-6)
        speedup_model_inf = stage1_model_infer_sec / max(model_inf_sec, 1e-6)
        param_ratio = stage1_total_params / max(n_par, 1)

        stage2_evals[vname] = {
            "metrics_argmax": ev_arg,
            "metrics_tuned": ev_tun,
            "feature_extract_seconds": s2["feature_extract_seconds"],
            "train_seconds_5fold": vdata["train_seconds_5fold"],
            "end_to_end_seconds": e2e_sec,
            "model_infer_seconds_all_rows": model_inf_sec,
            "full_infer_seconds_all_rows": full_inf_sec,
            "n_params_avg_fold": n_par,
            "speedup_end_to_end": speedup_e2e,
            "speedup_full_infer": speedup_full_inf,
            "speedup_model_infer": speedup_model_inf,
            "param_compression_ratio": param_ratio,
            "retention_macro_f1_pct": 100.0 * ev_tun["macro_f1"] / ev_stack_tuned["macro_f1"],
            "retention_weighted_f1_pct": 100.0 * ev_tun["weighted_f1"] / ev_stack_tuned["weighted_f1"],
            "retention_roc_auc_pct": 100.0 * ev_arg["binary_roc_auc"] / ev_stack_raw["binary_roc_auc"],
        }
        print(
            f"[Stage2] {vname:31s} | MacroF1={ev_tun['macro_f1']:.4f} ({100*ev_tun['macro_f1']/ev_stack_tuned['macro_f1']:5.2f}%) | "
            f"LogLoss={ev_arg['log_loss']:.4f} | AUC={ev_arg['binary_roc_auc']:.5f} | "
            f"Params={n_par:5,} ({param_ratio:6.1f}x) | E2E={e2e_sec:.2f}s ({speedup_e2e:5.1f}x) | "
            f"ModelInf={model_inf_sec*1000:4.1f}ms ({speedup_model_inf:5.1f}x) | FullInf={full_inf_sec*1000:5.1f}ms ({speedup_full_inf:5.1f}x)"
        )

    champ_student_name = "StudentB_DistilledMicroResNet32"
    hard_baseline_name = "HardLabel_MicroResNet_NoDistill"
    art = s2["variants"][champ_student_name]["artifact"]
    if art:
        np.savez_compressed(out_dir / "distilled_student_model.npz", **art)
        art_kb = (out_dir / "distilled_student_model.npz").stat().st_size / 1024.0
        print(f"\n[Artifact] Saved standalone distilled student to {out_dir / 'distilled_student_model.npz'} ({art_kb:.1f} KB)")

    ci_distill = paired_bootstrap_ci(
        ds.y,
        s2["variants"][hard_baseline_name]["oof_probs"],
        s2["variants"][hard_baseline_name]["oof_preds_tuned"],
        s2["variants"][champ_student_name]["oof_probs"],
        s2["variants"][champ_student_name]["oof_preds_tuned"],
        n_boot=200,
        seed=42,
    )
    ci_vs_teacher = paired_bootstrap_ci(
        ds.y,
        stack_res["oof_probs"],
        stack_res["oof_preds_tuned"],
        s2["variants"][champ_student_name]["oof_probs"],
        s2["variants"][champ_student_name]["oof_preds_tuned"],
        n_boot=200,
        seed=43,
    )
    print(f"[Bootstrap] Distillation lift (Distilled - HardLabel): dMacroF1={ci_distill['delta_macro_f1_mean']:+.4f} CI95={ci_distill['delta_macro_f1_ci95']} | dLogLoss={ci_distill['delta_log_loss_mean']:+.4f} CI95={ci_distill['delta_log_loss_ci95']}")
    print(f"[Bootstrap] Compression gap (Student - Teacher):       dMacroF1={ci_vs_teacher['delta_macro_f1_mean']:+.4f} CI95={ci_vs_teacher['delta_macro_f1_ci95']} | dLogLoss={ci_vs_teacher['delta_log_loss_mean']:+.4f} CI95={ci_vs_teacher['delta_log_loss_ci95']}")

    summary = {
        "dataset": {
            "source": "runs/data/termina/incidents.sqlite",
            "n_records": n,
            "n_edges": len(ds.edges),
            "n_unique_groups": int(len(np.unique(ds.groups))),
            "cv_scheme": "5-fold Stratified GroupKFold by (venue_id, title) / (venue_id, date_day)",
            "class_counts": {cname: int(np.sum(ds.y == c)) for c, cname in enumerate(CLASS_NAMES)},
        },
        "stage1": {
            "base_models": stage1_model_evals,
            "stacker_argmax": ev_stack_raw,
            "stacker_tuned": ev_stack_tuned,
            "n_dense_features": n_dense_final,
            "n_sparse_features": n_sparse_final,
            "total_params_avg_fold": stage1_total_params,
            "unsupervised_feat_seconds": unsupervised_feat_sec,
            "fold_feat_seconds_5fold": fold_feat_total_sec,
            "train_seconds_5fold": stage1_total_train_sec,
            "end_to_end_seconds": stage1_end_to_end_sec,
            "model_infer_seconds_all_rows": stage1_model_infer_sec,
            "full_infer_seconds_all_rows": stage1_full_infer_sec,
        },
        "stage2": {
            "n_raw_scalars": s2["n_raw_scalars"],
            "n_lookup_groups": s2["n_lookup_groups"],
            "n_total_student_features": s2["n_total_student_features"],
            "champion_name": champ_student_name,
            "variants": stage2_evals,
        },
        "bootstrap_ci": {
            "distilled_minus_hardlabel": ci_distill,
            "student_minus_teacher": ci_vs_teacher,
        },
    }
    with open(out_dir / "benchmark_results.json", "w") as f_out:
        json.dump(summary, f_out, indent=2)

    _make_diagnostic_plot(summary, out_dir / "pareto_and_diagnostics.png")
    print(f"[Done] Wrote {out_dir / 'benchmark_results.json'} and {out_dir / 'pareto_and_diagnostics.png'}")


def _make_diagnostic_plot(summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.suptitle(
        "Termina Swarm Attribution (91,320 Real Records, 5-Fold GroupKFold): Stage 1 Teacher vs Stage 2 100x Distilled Student",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    s1 = summary["stage1"]
    s2v = summary["stage2"]["variants"]

    # Panel 1: Pareto — Macro-F1 vs End-to-End Runtime (log scale)
    ax = axes[0, 0]
    pts = []
    for m, d in s1["base_models"].items():
        pts.append((m.replace("_", "\n"), d["train_seconds_5fold"] + s1["unsupervised_feat_seconds"], d["metrics"]["macro_f1"], "#4C72B0", "o"))
    pts.append(("Stage 1\nStacker", s1["end_to_end_seconds"], s1["stacker_tuned"]["macro_f1"], "#C44E52", "*"))
    for v, d in s2v.items():
        col = "#55A868" if "Distilled" in v else "#8172B2"
        pts.append((v.replace("Student", "S").replace("_", "\n"), d["end_to_end_seconds"], d["metrics_tuned"]["macro_f1"], col, "D"))

    for label, x, y_v, col, mk in pts:
        sz = 180 if mk == "*" else 85
        ax.scatter(x, y_v, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        offset_xy = (-42, -16) if "M4" in label else ((5, -12) if "M1" in label else (5, 4))
        ax.annotate(label, (x, y_v), textcoords="offset points", xytext=offset_xy, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(2.5, s1["end_to_end_seconds"] * 1.9)
    ax.set_ylim(0.822, 0.922)
    ax.set_xlabel("End-to-End Runtime: Featurize + 5-Fold Train (seconds, log scale)")
    ax.set_ylabel("5-Fold GroupKFold Macro-F1")
    ax.set_title("A. Accuracy–Speed Pareto Frontier")
    ax.grid(True, which="both", alpha=0.3)

    # Panel 2: Log-Loss vs Model Parameter Count (log scale)
    ax = axes[0, 1]
    pts2 = []
    for m, d in s1["base_models"].items():
        pts2.append((m.split("_")[0], d["n_params_avg_fold"], d["metrics"]["log_loss"], "#4C72B0", "o"))
    pts2.append(("Stage 1 Stacker", s1["total_params_avg_fold"], s1["stacker_argmax"]["log_loss"], "#C44E52", "*"))
    for v, d in s2v.items():
        col = "#55A868" if "Distilled" in v else "#8172B2"
        pts2.append((v.split("_")[0], d["n_params_avg_fold"], d["metrics_argmax"]["log_loss"], col, "D"))
    for label, x, y_v, col, mk in pts2:
        sz = 180 if mk == "*" else 85
        ax.scatter(x, y_v, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        ax.annotate(label, (x, y_v), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("Total Learnable Parameters per Fold (log scale)")
    ax.set_ylabel("5-Fold GroupKFold Multi-Class Log-Loss (lower is better)")
    ax.set_title("B. Calibration (Log-Loss) vs Parameter Complexity")
    ax.grid(True, which="both", alpha=0.3)

    # Panel 3: Per-Class F1 Breakdown (Teacher vs Distilled Student vs Hard-Label Baseline)
    ax = axes[1, 0]
    x_pos = np.arange(NUM_CLASSES)
    w = 0.25
    champ_key = summary["stage2"].get("champion_name", "StudentB_DistilledMicroResNet48")
    t_f1 = [s1["stacker_tuned"]["per_class_f1"][c] for c in CLASS_NAMES]
    st_f1 = [s2v[champ_key]["metrics_tuned"]["per_class_f1"][c] for c in CLASS_NAMES]
    hl_f1 = [s2v["HardLabel_MicroResNet_NoDistill"]["metrics_tuned"]["per_class_f1"][c] for c in CLASS_NAMES]
    ax.bar(x_pos - w, t_f1, width=w, label="Stage 1 Teacher Stacker", color="#C44E52")
    ax.bar(x_pos, st_f1, width=w, label="Stage 2 Distilled MicroResNet", color="#55A868")
    ax.bar(x_pos + w, hl_f1, width=w, label="Stage 2 Hard-Label MicroResNet", color="#8172B2")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(CLASS_NAMES, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("F1 Score")
    ax.set_title("C. Per-Class F1: Teacher vs Distilled vs Hard-Label Student")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: Compression & Speedup Ratios (vs 100x Target Line)
    ax = axes[1, 1]
    champ = s2v[champ_key]
    bars_lbl = [
        "Parameter\nCompression",
        "End-to-End\n(Feat+Train)",
        "Model-Only\nInference",
        "Full-Pipeline\nInference",
    ]
    bars_val = [
        champ["param_compression_ratio"],
        champ["speedup_end_to_end"],
        champ["speedup_model_infer"],
        champ["speedup_full_infer"],
    ]
    b_cols = ["#55A868" if v >= 100.0 else "#DD8452" for v in bars_val]
    ax.bar(bars_lbl, bars_val, color=b_cols, edgecolor="black", linewidth=0.7)
    ax.axhline(100.0, color="#C44E52", linestyle="--", linewidth=1.8, label="100x Target")
    ax.set_yscale("log")
    ax.set_ylim(75.0, max(bars_val) * 1.55)
    ax.set_ylabel("Reduction / Speedup Factor (x, log scale)")
    ax.set_title("D. Stage 2 Champion Reduction Factors vs Stage 1")
    for idx_b, val in enumerate(bars_val):
        ax.text(idx_b, val * 1.07, f"{val:.0f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y", which="both", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
