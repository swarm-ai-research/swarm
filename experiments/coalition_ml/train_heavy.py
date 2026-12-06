"""Train the heavy stacked coalition detector.

Three stacked stages, each an ensemble (3x LightGBM + ExtraTrees + MLP),
each fed out-of-fold predictions from the stage below:

    node  : P(node belongs to any coalition)
    pair  : P(two nodes share a coalition)
    set   : expected Jaccard of a candidate set with its best true coalition

Training graphs use seeds >= ``TRAIN_SEED_BASE`` with randomised generator
parameters; the harness dev (0..) and holdout (100000..) seeds are never
generated here.

    python -m experiments.coalition_ml.train_heavy [--graphs 2400]
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import graph_structural_roc as gsr
from experiments.coalition_ml.features import Graph, select
from experiments.coalition_recovery_harness import generate_benign_heavy_tail
from experiments.graph_structural_roc import hungarian_recovery

TRAIN_SEED_BASE = 5_000_000
MODEL_PATH = Path(__file__).resolve().parents[2] / "runs" / "coalition_ml" / "heavy_model.pkl"
Spec = Tuple[str, Dict[str, Any], int]

GENS: Dict[str, Callable[..., gsr.GraphSample]] = {
    "overlap": gsr.generate_overlapping_coalitions,
    "ring": gsr.generate_collusion_ring,
    "sybil": gsr.generate_sybil_cluster,
    "dance": gsr.generate_threshold_dancing,
    "burst": gsr.generate_burst_coordination,
    "benign": gsr.generate_benign,
    "heavy_tail": generate_benign_heavy_tail,
}


def make_specs(n: int, seed: int = 0) -> List[Spec]:
    rng = random.Random(seed)
    specs: List[Spec] = []
    for g in range(n):
        r = rng.random()
        sd = TRAIN_SEED_BASE + g
        na = rng.randint(40, 90)
        if r < 0.50:
            specs.append(("overlap", {
                "n_agents": na, "n_coalitions": rng.randint(2, 5),
                "coalition_size": rng.randint(3, 7),
                "overlap_fraction": rng.choice([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
                "background_density": rng.uniform(0.04, 0.09),
                "coalition_density": rng.uniform(0.7, 0.95),
                # hardening knobs, off a third of the time: without them
                # "no inbound edge from an honest agent" and "any edge
                # between suspects" are perfect shortcuts, and a model
                # trained only on that scores 0 once they are closed
                "inbound_ratio": rng.choice([0.0, 0.0, 0.25, 0.5, 1.0, 1.5]),
                "cross_coalition_density": rng.choice([0.0, 0.0, 0.05, 0.1, 0.2])}, sd))
        elif r < 0.58:
            specs.append(("ring", {"n_agents": na, "ring_size": rng.randint(3, 8),
                                   "background_density": rng.uniform(0.04, 0.09),
                                   "ring_density": rng.uniform(0.6, 0.95),
                                   "inbound_ratio": rng.choice([0.0, 0.0, 0.5, 1.0, 1.5])}, sd))
        elif r < 0.66:
            specs.append(("sybil", {"n_agents": na, "cluster_size": rng.randint(3, 8),
                                    "counterparty_overlap": rng.uniform(0.7, 1.0)}, sd))
        elif r < 0.74:
            specs.append(("dance", {"n_agents": na, "cluster_size": rng.randint(4, 8),
                                    "margin": rng.uniform(0.05, 0.5)}, sd))
        elif r < 0.80:
            specs.append(("burst", {"n_agents": na, "cluster_size": rng.randint(3, 8),
                                    "n_bursts": rng.randint(1, 4)}, sd))
        elif r < 0.90:
            specs.append(("benign", {"n_agents": na,
                                     "edge_density": rng.uniform(0.05, 0.14)}, sd))
        else:
            specs.append(("heavy_tail", {"n_agents": na,
                                         "edge_density": rng.uniform(0.06, 0.13),
                                         "pareto_alpha": rng.uniform(1.1, 2.0)}, sd))
    return specs


def build(spec: Spec) -> Graph:
    fam, params, sd = spec
    return Graph(GENS[fam](seed=sd, **params))


def stage_node(spec: Spec):
    g = build(spec)
    return g.x_node, g.node_labels()


def stage_pair(args):
    spec, q = args
    g = build(spec)
    i, j = g.pair_index()
    return g.pair_feats(i, j, q), g.pair_labels(i, j), i, j


def stage_cluster(args):
    spec, q, i, j, pp = args
    g = build(spec)
    pmat = np.zeros((g.n, g.n))
    pmat[i, j] = pp
    pmat[j, i] = pp
    cands = g.candidates(pmat, q)
    truth = [{g.idx[x] for x in t} for t in g.sample.planted_groups if t]
    return g.cluster_feats(cands, pmat, q), g.cluster_labels(cands), list(cands), truth, g.n


class Ensemble:
    """Mean of 3 LightGBM seeds, ExtraTrees and an MLP."""

    def __init__(self, task: str, seed: int = 0) -> None:
        self.task = task
        clf = task == "clf"
        lg = LGBMClassifier if clf else LGBMRegressor
        et = ExtraTreesClassifier if clf else ExtraTreesRegressor
        mlp = MLPClassifier if clf else MLPRegressor
        self.members = [
            lg(n_estimators=600, learning_rate=0.03, num_leaves=63, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.7, random_state=seed, verbose=-1, n_jobs=4),
            lg(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.7,
               subsample_freq=1, colsample_bytree=0.5, min_child_samples=40,
               random_state=seed + 1, verbose=-1, n_jobs=4),
            lg(n_estimators=300, learning_rate=0.05, num_leaves=127, colsample_bytree=0.8,
               reg_lambda=5.0, random_state=seed + 2, verbose=-1, n_jobs=4),
            et(n_estimators=300, min_samples_leaf=3, max_features=0.5,
               random_state=seed, n_jobs=4),
            make_pipeline(StandardScaler(), mlp(hidden_layer_sizes=(128, 64), max_iter=40,
                                                early_stopping=True, random_state=seed)),
        ]

    def fit(self, x: np.ndarray, y: np.ndarray, max_slow: int = 250_000) -> "Ensemble":
        rng = np.random.default_rng(0)
        sub = rng.choice(len(x), max_slow, replace=False) if len(x) > max_slow else slice(None)
        for k, m in enumerate(self.members):
            if k < 3:
                m.fit(x, y)
            else:
                m.fit(x[sub], y[sub])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not len(x):
            return np.zeros(0)
        if self.task == "clf":
            return np.mean([m.predict_proba(x)[:, 1] for m in self.members], axis=0)
        return np.clip(np.mean([m.predict(x) for m in self.members], axis=0), 0, 1)

    @property
    def n_params(self) -> int:
        n = 0
        for m in self.members:
            if hasattr(m, "booster_"):
                n += m.booster_.num_leaves() if hasattr(m.booster_, "num_leaves") else \
                    sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"])
            elif hasattr(m, "estimators_"):
                n += sum(e.tree_.node_count for e in m.estimators_)
            else:
                n += sum(w.size for w in m[-1].coefs_) + sum(b.size for b in m[-1].intercepts_)
        return n


def fit_stack(x: np.ndarray, y: np.ndarray, groups: np.ndarray, task: str,
              folds: int = 3) -> Tuple[np.ndarray, Ensemble]:
    oof = np.zeros(len(x))
    for tr, te in GroupKFold(folds).split(x, y, groups):
        oof[te] = Ensemble(task).fit(x[tr], y[tr]).predict(x[te])
    return oof, Ensemble(task).fit(x, y)


def tune_select(per_graph, fp_cap: float = 0.02) -> Tuple[float, float, Dict[str, float]]:
    best: Tuple[float, float, float, Dict[str, float]] = (-1.0, 0.5, 0.5, {})
    for tau in (0.3, 0.4, 0.5, 0.6, 0.7):
        for nu in (0.35, 0.5, 0.65, 0.8, 1.01):
            rec, fps = [], []
            for keys, score, truth, n, planted in per_graph:
                chosen = select(keys, score, tau, nu)
                flagged = set().union(*chosen) if chosen else set()
                if truth:
                    # annotated for node names; works on any hashable members
                    rec.append(hungarian_recovery(
                        [set(c) for c in chosen], truth))  # type: ignore[arg-type]
                    neg = n - len(planted)
                    fps.append(len(flagged - planted) / max(neg, 1))
                else:
                    fps.append(len(flagged) / n)
            r, f = float(np.mean(rec)), float(np.mean(fps))
            if f <= fp_cap and r > best[0]:
                best = (r, tau, nu, {"oof_recovery": r, "oof_fp": f})
    return best[1], best[2], best[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=int, default=2400)
    args = ap.parse_args()
    t0 = time.time()
    specs = make_specs(args.graphs)
    with Pool(4) as pool:
        nd = pool.map(stage_node, specs, chunksize=8)
        xn = np.vstack([a for a, _ in nd])
        yn = np.concatenate([b for _, b in nd])
        gid = np.concatenate([np.full(len(b), k) for k, (_, b) in enumerate(nd)])
        print(f"[{time.time()-t0:6.0f}s] node rows {xn.shape}", flush=True)
        q_oof, node_model = fit_stack(xn, yn, gid, "clf")
        offs = np.cumsum([0] + [len(b) for _, b in nd])
        qs = [q_oof[offs[k]:offs[k + 1]] for k in range(len(specs))]

        pr = pool.map(stage_pair, list(zip(specs, qs, strict=True)), chunksize=8)
        xp = np.vstack([a for a, _, _, _ in pr])
        yp = np.concatenate([b for _, b, _, _ in pr])
        gp = np.concatenate([np.full(len(r[1]), k) for k, r in enumerate(pr)])
        print(f"[{time.time()-t0:6.0f}s] pair rows {xp.shape}", flush=True)
        p_oof, pair_model = fit_stack(xp, yp, gp, "clf")
        poffs = np.cumsum([0] + [len(r[1]) for r in pr])
        cl = pool.map(stage_cluster,
                      [(specs[k], qs[k], pr[k][2], pr[k][3], p_oof[poffs[k]:poffs[k + 1]])
                       for k in range(len(specs))], chunksize=8)
    xc = np.vstack([r[0] for r in cl])
    yc = np.concatenate([r[1] for r in cl])
    gc = np.concatenate([np.full(len(r[1]), k) for k, r in enumerate(cl)])
    print(f"[{time.time()-t0:6.0f}s] cluster rows {xc.shape}", flush=True)
    c_oof, cluster_model = fit_stack(xc, yc, gc, "reg")
    coffs = np.cumsum([0] + [len(r[1]) for r in cl])
    per_graph = []
    for k, r in enumerate(cl):
        planted = set().union(*r[3]) if r[3] else set()
        per_graph.append((r[2], c_oof[coffs[k]:coffs[k + 1]], r[3], r[4], planted))
    tau, nu, stats = tune_select(per_graph)
    from sklearn.metrics import roc_auc_score
    info = {
        "graphs": args.graphs, "tau": tau, "nu": nu, **stats,
        "oof_node_auc": float(roc_auc_score(yn, q_oof)),
        "oof_pair_auc": float(roc_auc_score(yp, p_oof)),
        "oof_cluster_mae": float(np.abs(yc - c_oof).mean()),
        "rows": {"node": len(xn), "pair": len(xp), "cluster": len(xc)},
        "n_params": {"node": node_model.n_params, "pair": pair_model.n_params,
                     "cluster": cluster_model.n_params},
        "train_seconds": round(time.time() - t0, 1),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as fh:
        pickle.dump({"node": node_model, "pair": pair_model, "cluster": cluster_model,
                     "tau": tau, "nu": nu, "info": info}, fh)
    (MODEL_PATH.parent / "heavy_train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
