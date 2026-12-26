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
from experiments.coalition_ml.features import Graph
from experiments.coalition_ml.train_heavy import MODEL_PATH
from experiments.coalition_ml.training import GENS, make_specs, tune_symmetric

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
    best = tune_symmetric(rows)  # raises, leaving the model file as it was
    print(f"symmetric {best[0]:.4f} recovery {best[3]:.4f} fp {best[4]:.4f} "
          f"tau={best[1]} nu={best[2]} (was tau={mdl['tau']} nu={mdl['nu']})")
    mdl["tau"], mdl["nu"] = best[1], best[2]
    mdl["info"].update({"tau": best[1], "nu": best[2], "tuned_symmetric": best[0]})
    with MODEL_PATH.open("wb") as fh:
        pickle.dump(mdl, fh)


if __name__ == "__main__":
    main()
