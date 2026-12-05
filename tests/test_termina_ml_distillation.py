"""Unit and contract tests for experiments/termina_ml_distillation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

MODULE_DIR = Path(__file__).resolve().parents[1] / "experiments" / "termina_ml_distillation"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from data_and_cv import (  # noqa: E402
    NUM_CLASSES,
    binary_pr_auc,
    binary_roc_auc,
    evaluate_predictions,
    make_stratified_group_kfold,
    multiclass_log_loss,
)
from stage1_models import (  # noqa: E402
    ExtraTreesBagged,
    HistGBDT,
    NystromMultiKernel,
    ResidualMLP,
    SparseTFIDFLogistic,
    softmax,
)
from stage2_student import (  # noqa: E402
    DistilledMicroResNet,
    GroupSafeLookupEncoder,
    extract_stage2_fast_features,
    make_distillation_targets,
)


def _make_synthetic_df(n: int = 300, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, NUM_CLASSES, size=n, dtype=np.int32)
    venues = [f"v{c}" if rng.random() < 0.7 else f"v{rng.integers(0, 6)}" for c in y]
    kinds = ["revision", "paste", "rc-row", "save", "shortlink"]
    kind_col = [kinds[c] if rng.random() < 0.7 else kinds[rng.integers(0, 5)] for c in y]
    titles = [f"Page{c}_{rng.integers(0, 12)}" if c != 3 else "" for c in y]
    actors = [f"Act{c}_{rng.integers(0, 10)}" for c in y]
    summs = ["coord update" if c == 2 else ("" if c == 3 else "edit") for c in y]
    ip16s = [f"20.{100 + c}" if c in (1, 2) else "" for c in y]
    base_ts = 1.78e9 + y * 50000.0 + rng.normal(0.0, 2000.0, size=n)
    body_lens = np.where(y == 3, 500.0, np.maximum(10.0, 100.0 * (y + 1) + rng.normal(0, 20, size=n)))

    df = pd.DataFrame(
        {
            "record_id": [f"r{i}" for i in range(n)],
            "venue_id": venues,
            "kind": kind_col,
            "title": titles,
            "summary": summs,
            "actor_name": actors,
            "ip16": ip16s,
            "observed_time": ["2026-06-18T12:00:00Z"] * n,
            "body_len": body_lens,
            "venue_software": ["wiki"] * n,
            "venue_kind": ["wiki"] * n,
            "ts_sec": base_ts,
        }
    )
    groups = np.array(
        [f"{v}||{t or i // 10}" for i, (v, t) in enumerate(zip(venues, titles, strict=True))]
    )
    return df, y, groups


class TestTerminaMLDistillation(unittest.TestCase):
    def test_stratified_group_kfold_zero_leakage_and_balance(self) -> None:
        _, y, groups = _make_synthetic_df(n=400, seed=7)
        folds = make_stratified_group_kfold(y, groups, n_splits=5, seed=42)
        self.assertEqual(len(folds), len(y))
        for f in range(5):
            g_val = set(groups[folds == f])
            g_tr = set(groups[folds != f])
            self.assertEqual(len(g_val & g_tr), 0)
            # Every fold should contain all 5 classes
            counts = np.bincount(y[folds == f], minlength=NUM_CLASSES)
            self.assertTrue(np.all(counts > 0))

    def test_metrics_exactness(self) -> None:
        y_bin = np.array([0, 0, 1, 1], dtype=np.int32)
        scores = np.array([0.1, 0.4, 0.6, 0.9], dtype=np.float64)
        self.assertAlmostEqual(binary_roc_auc(y_bin, scores), 1.0, places=6)
        self.assertAlmostEqual(binary_pr_auc(y_bin, scores), 1.0, places=6)

        y_mc = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        probs = np.eye(NUM_CLASSES, dtype=np.float64) * 0.9 + 0.02
        ev = evaluate_predictions(y_mc, probs)
        self.assertAlmostEqual(ev["macro_f1"], 1.0, places=6)
        self.assertAlmostEqual(ev["accuracy"], 1.0, places=6)
        self.assertLess(multiclass_log_loss(y_mc, probs), 0.15)

    def test_stage1_base_models_synthetic_invariants(self) -> None:
        rng = np.random.default_rng(12)
        n, d = 250, 16
        y = rng.integers(0, NUM_CLASSES, size=n, dtype=np.int32)
        centers = rng.standard_normal((NUM_CLASSES, d)).astype(np.float32) * 2.0
        X = centers[y] + rng.standard_normal((n, d)).astype(np.float32) * 0.6
        X_tr, y_tr = X[:180], y[:180]
        X_va, y_va = X[180:], y[180:]

        models = [
            SparseTFIDFLogistic(reg_lambda=1e-3, maxiter=40).fit(sparse.csr_matrix(X_tr), y_tr),
            HistGBDT(n_rounds=12, max_depth=3, lr=0.15, n_bins=16, min_child_weight=1.0, seed=1).fit(X_tr, y=y_tr),
            ExtraTreesBagged(n_trees=12, max_depth=6, max_features=8, min_samples_leaf=3, seed=2).fit(X_tr, y_tr),
            ResidualMLP(hidden_dim=24, n_blocks=1, epochs=12, batch_size=64, lr=1e-2, seed=3).fit(X_tr, y_tr),
            NystromMultiKernel(n_landmarks=40, scales=(0.5, 1.0), reg_lambda=1e-3, maxiter=40, seed=4).fit(X_tr, y_tr),
        ]
        for idx, m in enumerate(models):
            probs = m.predict_proba(sparse.csr_matrix(X_va) if idx == 0 else X_va)
            self.assertEqual(probs.shape, (len(y_va), NUM_CLASSES))
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
            self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))
            acc = float(np.mean(np.argmax(probs, axis=1) == y_va))
            self.assertGreater(acc, 0.70, f"Model {type(m).__name__} underperformed on separable data")

    def test_stage2_algebraic_weight_folding_equivalence(self) -> None:
        df, y, groups = _make_synthetic_df(n=300, seed=19)
        _, group_ids = np.unique(groups, return_inverse=True)
        spec = extract_stage2_fast_features(df)
        d_raw = spec.raw_scalars.shape[1]
        tr = np.arange(0, 220)
        va = np.arange(220, 300)

        rng = np.random.default_rng(19)
        fake_teacher_logits = rng.standard_normal((len(tr), NUM_CLASSES))
        soft_tr = make_distillation_targets(fake_teacher_logits, y[tr], alpha=0.85, temperature=1.25)

        enc = GroupSafeLookupEncoder(smoothing=10.0, n_inner=3)
        X_tr = enc.fit_transform(spec, tr, group_ids, soft_tr)
        mlp = DistilledMicroResNet(hidden_dim=16, epochs=8, batch_size=64, seed=42).fit(X_tr, soft_tr)

        T_opt = 1.37
        mlp.compile_folded(enc, d_raw, T_opt)
        probs_folded = mlp.predict_proba_folded(spec, va)

        # Unfolded reference computation
        blocks = [spec.raw_scalars[va]]
        for name in enc.cat_order:
            blocks.append(enc.tables[name][spec.cat_codes[name][va]])
        X_va_unfolded = (np.hstack(blocks).astype(np.float32) - enc.mu) / enc.sd
        probs_unfolded = softmax(mlp.predict_logits_train(X_va_unfolded) / T_opt)

        max_diff = float(np.max(np.abs(probs_folded - probs_unfolded)))
        self.assertLess(max_diff, 1e-4, f"Folded vs unfolded mismatch: {max_diff}")
        self.assertTrue(np.all((probs_folded >= 0.0) & (probs_folded <= 1.0)))
        self.assertTrue(np.allclose(probs_folded.sum(axis=1), 1.0, atol=1e-6))

    def test_stage2_corrupted_inputs_invariants(self) -> None:
        df, y, groups = _make_synthetic_df(n=200, seed=31)
        _, group_ids = np.unique(groups, return_inverse=True)
        spec = extract_stage2_fast_features(df)
        y_oh = np.eye(NUM_CLASSES, dtype=np.float64)[y]
        enc = GroupSafeLookupEncoder(smoothing=10.0, n_inner=3)
        X_tr = enc.fit_transform(spec, np.arange(len(y)), group_ids, y_oh)
        mlp = DistilledMicroResNet(hidden_dim=12, epochs=5, batch_size=64, seed=31).fit(X_tr, y_oh)
        mlp.compile_folded(enc, spec.raw_scalars.shape[1], 1.0)

        corrupt = pd.DataFrame(
            {
                "record_id": ["c0", "c1", "c2", "c3"],
                "venue_id": ["", "UNSEEN", "v0", "🚀"],
                "kind": ["", "weird", "revision", "paste"],
                "title": ["", "x" * 5000, "\x00\n\t", "🔥"],
                "summary": ["", "s" * 2000, "", "test"],
                "actor_name": ["", "a" * 1000, "UNSEEN", "👻"],
                "ip16": ["", "999.999", "not_ip", "20.101"],
                "observed_time": ["", "bad", None, "2026-06-18T00:00:00Z"],
                "body_len": [np.nan, -500.0, 0.0, 1e9],
                "venue_software": ["unknown"] * 4,
                "venue_kind": ["unknown"] * 4,
                "ts_sec": [np.nan, -1e12, 0.0, 1.78e9],
            }
        )
        spec_c = extract_stage2_fast_features(corrupt)
        # Clamp codes into trained table dimensions as in production wrapper
        for k, E in mlp.emb_tables.items():
            spec_c.cat_codes[k] = np.clip(spec_c.cat_codes[k], 0, len(E) - 1)
        probs = mlp.predict_proba_folded(spec_c, np.arange(len(corrupt)))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
