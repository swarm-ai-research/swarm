"""Heavy stacked-ensemble coalition detector (harness candidate).

    python -m experiments.coalition_ml.train_heavy          # once, ~minutes
    python -m experiments.coalition_recovery_harness \\
        --candidate experiments/coalition_ml/heavy.py:detect \\
        --baseline experiments/coalition_peel_split.py:detect

See ``train_heavy`` for the model and ``features`` for the information diet.
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, Optional

import numpy as np

from experiments.coalition_ml import (
    train_heavy as _th,  # noqa: F401 — unpickling needs Ensemble
)
from experiments.coalition_ml.features import Graph, select
from experiments.graph_structural_roc import DetectorOutput, GraphSample

_MODEL: Optional[Dict[str, Any]] = None


def _model() -> Dict[str, Any]:
    global _MODEL
    if _MODEL is None:
        if not _th.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{_th.MODEL_PATH} missing — run `python -m experiments.coalition_ml.train_heavy`")
        with _th.MODEL_PATH.open("rb") as fh:
            _MODEL = _Unpickler(fh).load()
    return _MODEL


class _Unpickler(pickle.Unpickler):
    # the model is pickled from `python -m ...train_heavy`, i.e. as __main__.Ensemble
    def find_class(self, module: str, name: str) -> Any:
        if name == "Ensemble":
            return _th.Ensemble
        return super().find_class(module, name)


def detect(s: GraphSample) -> DetectorOutput:
    mdl = _model()
    g = Graph(s)
    q = mdl["node"].predict(g.x_node)
    i, j = g.pair_index()
    pp = mdl["pair"].predict(g.pair_feats(i, j, q))
    pmat = np.zeros((g.n, g.n))
    pmat[i, j] = pp
    pmat[j, i] = pp
    cands = g.candidates(pmat, q)
    keys = list(cands)
    score = mdl["cluster"].predict(g.cluster_feats(cands, pmat, q))
    chosen = select(keys, score, mdl["tau"], mdl["nu"]) if keys else []
    clusters = [{g.nodes[x] for x in c} for c in chosen]
    flagged = set().union(*clusters) if clusters else set()
    return DetectorOutput(
        scores={nm: float(q[k]) for k, nm in enumerate(g.nodes)},
        native_flags={nm: nm in flagged for nm in s.nodes},
        clusters=clusters,
    )
