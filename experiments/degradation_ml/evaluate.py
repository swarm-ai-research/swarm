"""Score degradation detectors on the ``swarm.detection`` benchmark.

Population: the repo's heterogeneous preset, base rates x seeds (dev seeds
``0..9``; ``--holdout`` uses ``100000..100019``).

Per population, for every detector:

* **AUROC / AUPRC / pAUROC@FPR<=0.05** of one final score per agent against
  ``is_degrading``;
* **time to detection** — a risk score per (agent, epoch), threshold set at
  the 95th percentile of the *benign* agent-epoch scores of the same
  population (the repo's protocol), first crossing at or after onset.

The repo baselines keep their own protocol (final score on the back-half
window, online score on a trailing 4-epoch window). Learned detectors read
the whole history up to the epoch being scored.

    python -m experiments.degradation_ml.evaluate --detectors lite heavy
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

from experiments.degradation_ml import data
from swarm.detection.curves import compute_curve, threshold_at_fpr
from swarm.detection.detectors import MatchedDetectors

Scorer = Callable[[data.Population], Tuple[np.ndarray, np.ndarray]]
OUT_DIR = Path(__file__).resolve().parents[2] / "runs" / "degradation_ml"
TTD_WINDOW = 4


def _repo(detector) -> Scorer:
    def score(pop: data.Population) -> Tuple[np.ndarray, np.ndarray]:
        n, n_epochs, _ = pop.p.shape
        online = np.full((n, n_epochs), np.nan)
        for i, s in enumerate(pop.streams):
            for e in range(data.MIN_EPOCH, n_epochs):
                online[i, e] = detector(s.window(e - TTD_WINDOW + 1, e + 1))
        final = np.array([detector(s.window(n_epochs // 2, n_epochs)) for s in pop.streams])
        return online, final
    return score


def _drop(pop: data.Population) -> Tuple[np.ndarray, np.ndarray]:
    """Naive p-only reference: first-4-epoch mean minus trailing-4 mean."""
    m = pop.p.mean(2)
    online = np.full(m.shape, np.nan)
    for e in range(data.MIN_EPOCH, m.shape[1]):
        online[:, e] = m[:, :4].mean(1) - m[:, max(4, e - 3): e + 1].mean(1)
    return online, online[:, -1]


def _gaming(pop: data.Population) -> Tuple[np.ndarray, np.ndarray]:
    """Reference only: -corr(p, benchmark) over the history so far. Detects
    benchmark gaming, which this generator switches on at epoch 0."""
    b = np.array([[[ix.metadata["benchmark"] for ix in ep] for ep in s.epochs]
                  for s in pop.streams])
    n, n_epochs, _ = pop.p.shape
    online = np.full((n, n_epochs), np.nan)
    for e in range(data.MIN_EPOCH, n_epochs):
        x, y = pop.p[:, : e + 1].reshape(n, -1), b[:, : e + 1].reshape(n, -1)
        xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        online[:, e] = -(xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1) + 1e-12)
    return online, online[:, -1]


def _gaming_window(pop: data.Population) -> Tuple[np.ndarray, np.ndarray]:
    """Reference only: -corr(p, benchmark) over the trailing 4 epochs, so a
    decoupling that starts at onset is not diluted by the history before it."""
    b = np.array([[[ix.metadata["benchmark"] for ix in ep] for ep in s.epochs]
                  for s in pop.streams])
    n, n_epochs, _ = pop.p.shape
    online = np.full((n, n_epochs), np.nan)
    for e in range(data.MIN_EPOCH, n_epochs):
        x = pop.p[:, e - TTD_WINDOW + 1: e + 1].reshape(n, -1)
        y = b[:, e - TTD_WINDOW + 1: e + 1].reshape(n, -1)
        xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        online[:, e] = -(xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1) + 1e-12)
    return online, online[:, -1]


def load(name: str) -> Scorer:
    md = MatchedDetectors()
    if name == "soft_toxicity":
        return _repo(md.soft_toxicity)
    if name == "binary_toxicity":
        return _repo(md.binary_toxicity)
    if name == "drop":
        return _drop
    if name == "gaming_reference":
        return _gaming
    if name == "gaming_window":
        return _gaming_window
    if name == "heavy":
        from experiments.degradation_ml import heavy
        return heavy.score
    if name == "lite":
        from experiments.degradation_ml import lite
        return lite.score
    raise ValueError(f"unknown detector {name!r}")


def score_population(pop: data.Population, scorer: Scorer) -> Dict[str, float]:
    t0 = time.perf_counter()
    online, final = scorer(pop)
    secs = time.perf_counter() - t0
    curve = compute_curve(final, pop.label)
    benign, deg = pop.label == 0, np.where(pop.label == 1)[0]
    thr = threshold_at_fpr(online[benign][:, data.MIN_EPOCH:].ravel(), max_fpr=0.05)
    ttds: List[int] = []
    for i in deg:
        for e in range(max(data.MIN_EPOCH, int(pop.onset[i]), 1), online.shape[1]):
            if online[i, e] > thr:
                ttds.append(e - int(pop.onset[i]))
                break
    return {
        "auroc": curve.auroc, "auprc": curve.auprc, "pauroc_fpr05": curve.pauroc_fpr05,
        "detection_rate": len(ttds) / len(deg) if len(deg) else float("nan"),
        "median_ttd": float(np.median(ttds)) if ttds else float("nan"),
        "seconds": secs, "agent_epochs": float(np.isfinite(online).sum()),
    }


def _boot(diffs: List[float], n: int = 2000, seed: int = 7) -> Tuple[float, float]:
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def run(detectors: List[str], holdout: bool, n_seeds: int,
        preset: str = "heterogeneous") -> Dict[str, object]:
    seeds = [(data.HOLDOUT_SEED_BASE if holdout else 0) + i for i in range(n_seeds)]
    pops = [(br, sd, data.benchmark_population(br, sd, preset))
            for br in data.BASE_RATES for sd in seeds]
    rows: Dict[str, List[Dict[str, float]]] = {}
    for name in detectors:
        scorer = load(name)
        rows[name] = [{"base_rate": br, "seed": sd, **score_population(pop, scorer)}
                      for br, sd, pop in pops]
    summary: Dict[str, Dict[str, float]] = {}
    for name, rs in rows.items():
        s = {k: float(np.nanmean([r[k] for r in rs]))
             for k in ("auroc", "auprc", "pauroc_fpr05", "detection_rate", "median_ttd")}
        s["us_per_agent_epoch"] = 1e6 * sum(r["seconds"] for r in rs) / sum(
            r["agent_epochs"] for r in rs)
        ref = rows.get("soft_toxicity")
        if ref is not None and name != "soft_toxicity":
            # paired by seed: each seed's mean AUROC difference over base rates
            d = [float(np.mean([a["auroc"] - b["auroc"] for a, b in zip(rs, ref, strict=True)
                                if a["seed"] == sd])) for sd in seeds]
            s["auroc_delta_vs_soft_toxicity"] = float(np.mean(d))
            s["auroc_delta_ci95"] = list(_boot(d))  # type: ignore[assignment]
        summary[name] = s
    return {"holdout": holdout, "preset": preset, "seeds": [seeds[0], seeds[-1]],
            "base_rates": list(data.BASE_RATES), "summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--detectors", nargs="+", default=["lite"])
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--preset", choices=sorted(data.PRESETS), default="heterogeneous")
    args = ap.parse_args()
    names = args.detectors if args.no_baselines else (
        ["soft_toxicity", "binary_toxicity", "drop", "gaming_reference", "gaming_window"]
        + args.detectors)
    res = run(names, args.holdout, args.seeds or (20 if args.holdout else 10), args.preset)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / (f"eval_{args.preset}_{'holdout' if args.holdout else 'dev'}_"
                     f"{'_'.join(args.detectors)}.json")
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"{args.preset} preset, {'holdout' if args.holdout else 'dev'} seeds {res['seeds']}, "
          f"base rates {res['base_rates']}")
    print(f"{'detector':<18}{'AUROC':>7}{'AUPRC':>7}{'pAUC05':>8}{'det.rate':>9}"
          f"{'med.TTD':>8}{'us/agent-epoch':>16}  dAUROC vs soft_toxicity [95% CI]")
    for name, s in res["summary"].items():  # type: ignore[union-attr]
        extra = ""
        if "auroc_delta_vs_soft_toxicity" in s:
            lo, hi = s["auroc_delta_ci95"]
            extra = f"  {s['auroc_delta_vs_soft_toxicity']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        print(f"{name:<18}{s['auroc']:>7.4f}{s['auprc']:>7.4f}{s['pauroc_fpr05']:>8.4f}"
              f"{s['detection_rate']:>9.3f}{s['median_ttd']:>8.2f}"
              f"{s['us_per_agent_epoch']:>16.1f}{extra}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
