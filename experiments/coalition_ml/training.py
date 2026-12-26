"""Training pieces that need no ML library: graph specs and threshold tuning.

Kept apart from ``train_heavy`` so refitting the lite model does not import
LightGBM.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from experiments import graph_structural_roc as gsr
from experiments.coalition_ml.features import select
from experiments.coalition_recovery_harness import generate_benign_heavy_tail
from experiments.graph_structural_roc import hungarian_recovery

TRAIN_SEED_BASE = 5_000_000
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


class NoFeasibleThreshold(ValueError):
    """No threshold pair on the grid met the false-positive cap."""

    def __init__(self, fp_cap: float) -> None:
        super().__init__(
            f"no threshold pair has mean false-positive rate <= {fp_cap} and a "
            "defined recovery score; nothing was saved")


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
    if best[0] < 0:
        raise NoFeasibleThreshold(fp_cap)
    return best[1], best[2], best[3]


def tune_symmetric(rows, fp_cap: float = 0.02) -> Tuple[float, float, float, float, float]:
    """Best (symmetric score, tau, nu, recovery, fp) over the grid.

    ``rows`` holds (candidate sets, scores, true sets, number of nodes) per graph.
    """
    best: Tuple[float, float, float, float, float] = (-1.0, 0.5, 0.5, 0.0, 0.0)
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
            if np.mean(fps) <= fp_cap and np.mean(sym) > best[0]:
                best = (float(np.mean(sym)), tau, nu, float(np.mean(rec)), float(np.mean(fps)))
    if best[0] < 0:
        raise NoFeasibleThreshold(fp_cap)
    return best
