"""Heavy degradation detector: 94 features -> 5-model ensemble.

    python -m experiments.degradation_ml.train_heavy
    python -m experiments.degradation_ml.evaluate --detectors heavy
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, Optional, Tuple

import numpy as np

from experiments.degradation_ml import data
from experiments.degradation_ml import train_heavy as _th
from experiments.degradation_ml.features import featurize

_MODEL: Optional[Dict[str, Any]] = None


class _Unpickler(pickle.Unpickler):
    # pickled from `python -m ...train_heavy`, i.e. as __main__.Ensemble
    def find_class(self, module: str, name: str) -> Any:
        return _th.Ensemble if name == "Ensemble" else super().find_class(module, name)


def _model() -> Dict[str, Any]:
    global _MODEL
    if _MODEL is None:
        if not _th.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{_th.MODEL_PATH} missing — run `python -m experiments.degradation_ml.train_heavy`")
        with _th.MODEL_PATH.open("rb") as fh:
            _MODEL = _Unpickler(fh).load()
    return _MODEL


def score(pop: data.Population) -> Tuple[np.ndarray, np.ndarray]:
    """(online [n, T] risk at each epoch, final [n] risk on the full history)."""
    mdl = _model()["model"]
    n, n_epochs, _ = pop.p.shape
    online = np.full((n, n_epochs), np.nan)
    for t in range(data.MIN_EPOCH, n_epochs):
        online[:, t] = mdl.predict(featurize(pop.p, t))
    return online, online[:, -1]
