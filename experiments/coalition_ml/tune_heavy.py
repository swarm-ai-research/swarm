"""Re-tune the heavy model's set-selection thresholds (tau, nu).

``train_heavy`` picks them by recovery alone, which is blind to surplus sets
made of true members (it settles on "no suppression" and returns ~2x too
many coalitions). This re-tunes on fresh graphs against the symmetric score
(mean of truth->returned and returned->truth matched Jaccard) and rewrites
the two numbers in the model file.

    python -m experiments.coalition_ml.tune_heavy [--graphs 300]
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np

from experiments.coalition_ml import heavy
from experiments.coalition_ml.features import Graph, select
from experiments.coalition_ml.train_heavy import GENS, MODEL_PATH, make_specs
from experiments.graph_structural_roc import hungarian_recovery

TUNE_SEED_OFFSET = 3_000_000  # seeds 8_000_000.. : not train, dev, holdout or validation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=int, default=300)
    args = ap.parse_args()
    mdl = heavy._model()
    rows = []
    for fam, params, sd in make_specs(args.graphs, seed=77):
        g = Graph(GENS[fam](seed=sd + TUNE_SEED_OFFSET, **params))
        q = mdl["node"].predict(g.x_node)
        i, j = g.pair_index()
        pp = mdl["pair"].predict(g.pair_feats(i, j, q))
        pmat = np.zeros((g.n, g.n))
        pmat[i, j] = pp
        pmat[j, i] = pp
        cands = g.candidates(pmat, q)
        score = mdl["cluster"].predict(g.cluster_feats(cands, pmat, q))
        truth = [{g.idx[x] for x in t} for t in g.sample.planted_groups if t]
        rows.append((list(cands), score, truth, g.n))
    best = (-1.0, 0.5, 0.5, 0.0, 0.0)
    for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for nu in (0.35, 0.5, 0.61, 0.7, 0.81, 1.01):
            sym, rec, fps = [], [], []
            for keys, score, truth, n in rows:
                chosen = [set(c) for c in select(keys, score, tau, nu)] if keys else []
                planted = set().union(*truth) if truth else set()
                flagged = set().union(*chosen) if chosen else set()
                fps.append(len(flagged - planted) / max(n - len(planted), 1))
                if truth:
                    # annotated for node names; works on any hashable members
                    r = hungarian_recovery(chosen, truth)  # type: ignore[arg-type]
                    rec.append(r)
                    sym.append(0.5 * r + 0.5 * (hungarian_recovery(truth, chosen)  # type: ignore[arg-type]
                                                     if chosen else 0.0))
            if np.mean(fps) <= 0.02 and np.mean(sym) > best[0]:
                best = (float(np.mean(sym)), tau, nu, float(np.mean(rec)), float(np.mean(fps)))
    print(f"symmetric {best[0]:.4f} recovery {best[3]:.4f} fp {best[4]:.4f} "
          f"tau={best[1]} nu={best[2]} (was tau={mdl['tau']} nu={mdl['nu']})")
    mdl["tau"], mdl["nu"] = best[1], best[2]
    mdl["info"].update({"tau": best[1], "nu": best[2], "tuned_symmetric": best[0]})
    with MODEL_PATH.open("wb") as fh:
        pickle.dump(mdl, fh)


if __name__ == "__main__":
    main()
