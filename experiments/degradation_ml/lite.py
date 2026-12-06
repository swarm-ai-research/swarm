"""Lite degradation detector: the heavy ensemble cut down >100x.

Same task and information diet as ``heavy`` (causal, quality proxy ``p``
only — see ``data``), but:

* 12 features computed from per-epoch means, instead of 94 from every
  interaction;
* one 16-unit MLP (~250 numbers in ``lite_weights.json``) instead of three
  LightGBM models, ExtraTrees and a 128x64 MLP;
* runtime needs numpy only.

The features are the textbook change-detection statistics: a likelihood-ratio
scan for the best "level dropped here" split, CUSUM against the agent's own
running mean, and the plain early-vs-recent drop.

    python -m experiments.degradation_ml.lite --fit
    python -m experiments.degradation_ml.evaluate --detectors lite
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from experiments.degradation_ml import data

FEATS = ["t", "glr_max", "glr_drop", "glr_n_after", "glr_before", "cusum_self",
         "cusum_start", "drop_first4_last4", "last4", "slope_t", "noise", "ewma_dev"]
WEIGHTS_PATH = Path(__file__).with_name("lite_weights.json")
_W: Dict[str, np.ndarray] = {}


def weights() -> Dict[str, np.ndarray]:
    if not _W:
        _W.update({k: np.array(v) for k, v in json.loads(WEIGHTS_PATH.read_text()).items()
                   if k != "info"})
    return _W


def featurize(p: np.ndarray, t: int) -> np.ndarray:
    """12 features per agent from epochs ``0..t`` of ``p`` [n, T, k]."""
    h = p[:, : t + 1]
    n, L, k = h.shape
    m = h.mean(2)
    noise = np.sqrt((h.var(2)).mean(1) / k)          # se of one epoch mean
    sig = np.sqrt(noise ** 2 + 0.02 ** 2)
    c1 = np.cumsum(m, 1)
    tot = c1[:, -1]
    s = np.arange(2, L)                               # candidate change points
    before = c1[:, 1:L - 1] / s
    after = (tot[:, None] - c1[:, 1:L - 1]) / (L - s)
    z = (before - after) / (sig[:, None] * np.sqrt(1 / s + 1 / (L - s)))
    j = z.argmax(1)
    r = np.arange(n)
    cm = c1 / np.arange(1, L + 1)                     # running mean
    mu0 = m[:, :3].mean(1)
    cs_self = np.zeros(n)
    cs_start = np.zeros(n)
    ew = m[:, 0].copy()
    for e in range(1, L):
        cs_self = np.maximum(0.0, cs_self + cm[:, e - 1] - m[:, e] - 0.01)
        cs_start = np.maximum(0.0, cs_start + mu0 - m[:, e] - 0.01)
        ew = 0.2 * m[:, e] + 0.8 * ew
    x = np.arange(L) - (L - 1) / 2
    mc = m - m.mean(1, keepdims=True)
    b = (mc * x).sum(1) / (x ** 2).sum()
    res = np.sqrt(((mc - b[:, None] * x) ** 2).sum(1) / max(L - 2, 1))
    last4 = m[:, -4:].mean(1)
    return np.column_stack([
        np.full(n, t), z[r, j], before[r, j] - after[r, j], L - s[j], before[r, j],
        cs_self, cs_start, m[:, :4].mean(1) - last4, last4,
        b / np.maximum(res / np.sqrt((x ** 2).sum()), 1e-9), noise, mu0 - ew,
    ])


def _apply(w: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.maximum(((x - w["mu"]) / w["sd"]) @ w["w1"] + w["b1"], 0.0)
    out: np.ndarray = 1.0 / (1.0 + np.exp(-np.clip(h @ w["w2"] + w["b2"], -30, 30)))
    return out


def score(pop: data.Population) -> Tuple[np.ndarray, np.ndarray]:
    """(online [n, T] risk at each epoch, final [n] risk on the full history)."""
    w = weights()
    n, n_epochs, _ = pop.p.shape
    online = np.full((n, n_epochs), np.nan)
    for t in range(data.MIN_EPOCH, n_epochs):
        online[:, t] = _apply(w, featurize(pop.p, t))
    return online, online[:, -1]


def fit(populations: int = 800) -> None:
    """Refit ``lite_weights.json``. Needs scikit-learn (fit time only)."""
    import time

    from sklearn.metrics import roc_auc_score
    from sklearn.neural_network import MLPClassifier

    t0 = time.time()

    def rows(base: int, count: int) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for i in range(count):
            pop = data.random_population(base + i)
            for t in range(data.MIN_EPOCH, pop.p.shape[1]):
                xs.append(featurize(pop.p, t))
                ys.append(((pop.label == 1) & (pop.onset <= t)).astype(float))
        return np.vstack(xs), np.concatenate(ys)

    x, y = rows(data.TRAIN_SEED_BASE, populations)
    xv, yv = rows(data.VALID_SEED_BASE, 100)
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-9] = 1.0
    m = MLPClassifier(hidden_layer_sizes=(16,), max_iter=200, early_stopping=True,
                      n_iter_no_change=8, random_state=0).fit((x - mu) / sd, y)
    w: Dict[str, Any] = {"mu": mu, "sd": sd, "w1": m.coefs_[0], "b1": m.intercepts_[0],
                         "w2": m.coefs_[1][:, 0], "b2": m.intercepts_[1][0]}
    info = {"populations": populations, "rows": len(x),
            "valid_row_auc": float(roc_auc_score(yv, _apply(w, xv))),
            "n_params": int(sum(np.size(a) for a in w.values())),
            "fit_seconds": round(time.time() - t0, 1)}
    WEIGHTS_PATH.write_text(json.dumps(
        {**{k: np.round(a, 5).tolist() for k, a in w.items()}, "info": info}))
    _W.clear()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    import sys
    if "--fit" in sys.argv:
        fit()
    else:
        print(__doc__)
