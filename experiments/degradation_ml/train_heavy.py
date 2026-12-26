"""Train the heavy degradation detector.

One row per (agent, epoch >= MIN_EPOCH) with 94 causal features; target is
"this agent has started degrading by now". Model: mean of 3 LightGBM
configurations, ExtraTrees and an MLP.

    python -m experiments.degradation_ml.train_heavy [--populations 800]
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path
from typing import List, Tuple

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.degradation_ml import data
from experiments.degradation_ml.features import featurize, names

MODEL_PATH = Path(__file__).resolve().parents[2] / "runs" / "degradation_ml" / "heavy_model.pkl"


def rows_for(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    pop = data.random_population(seed)
    xs, ys = [], []
    for t in range(data.MIN_EPOCH, pop.p.shape[1]):
        xs.append(featurize(pop.p, t))
        ys.append(((pop.label == 1) & (pop.onset <= t)).astype(float))
    return np.vstack(xs), np.concatenate(ys)


class Ensemble:
    def __init__(self, seed: int = 0) -> None:
        self.members: List = [
            LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=63, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.6, random_state=seed,
                           verbose=-1, n_jobs=4),
            LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.7,
                           subsample_freq=1, colsample_bytree=0.4, min_child_samples=60,
                           random_state=seed + 1, verbose=-1, n_jobs=4),
            LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=127,
                           colsample_bytree=0.8, reg_lambda=5.0, random_state=seed + 2,
                           verbose=-1, n_jobs=4),
            make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0),
                          ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5,
                                               max_features=0.4, random_state=seed, n_jobs=4)),
            make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler(),
                          MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60,
                                        early_stopping=True, random_state=seed)),
        ]

    def fit(self, x: np.ndarray, y: np.ndarray, max_slow: int = 250_000) -> "Ensemble":
        sub = (np.random.default_rng(0).choice(len(x), max_slow, replace=False)
               if len(x) > max_slow else slice(None))
        for k, m in enumerate(self.members):
            m.fit(*((x, y) if k < 3 else (x[sub], y[sub])))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.mean([m.predict_proba(x)[:, 1] for m in self.members], axis=0)

    @property
    def n_params(self) -> int:
        n = 0
        for m in self.members:
            last = m[-1] if hasattr(m, "steps") else m
            if hasattr(last, "booster_"):
                n += sum(t["num_leaves"] for t in last.booster_.dump_model()["tree_info"])
            elif hasattr(last, "estimators_"):
                n += sum(e.tree_.node_count for e in last.estimators_)
            else:
                n += sum(w.size for w in last.coefs_) + sum(b.size for b in last.intercepts_)
        return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--populations", type=int, default=800)
    args = ap.parse_args()
    t0 = time.time()
    with Pool(4) as pool:
        tr = pool.map(rows_for, [data.TRAIN_SEED_BASE + i for i in range(args.populations)],
                      chunksize=8)
        va = pool.map(rows_for, [data.VALID_SEED_BASE + i for i in range(100)], chunksize=8)
    x, y = np.vstack([a for a, _ in tr]), np.concatenate([b for _, b in tr])
    xv, yv = np.vstack([a for a, _ in va]), np.concatenate([b for _, b in va])
    print(f"[{time.time() - t0:5.0f}s] rows {x.shape}, positives {y.mean():.3f}", flush=True)
    model = Ensemble().fit(x, y)
    pv = model.predict(xv)
    info = {
        "populations": args.populations, "rows": len(x), "n_features": len(names()),
        "valid_row_auc": float(roc_auc_score(yv, pv)),
        "valid_member_auc": [float(roc_auc_score(yv, m.predict_proba(xv)[:, 1]))
                             for m in model.members],
        "n_params": model.n_params, "train_seconds": round(time.time() - t0, 1),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as fh:
        pickle.dump({"model": model, "info": info}, fh)
    (MODEL_PATH.parent / "heavy_train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
