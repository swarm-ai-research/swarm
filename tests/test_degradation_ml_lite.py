"""Tests for the lite learned degradation detector."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")

from experiments.degradation_ml import data, lite  # noqa: E402
from swarm.detection.curves import compute_curve  # noqa: E402


def test_weights_are_tiny_and_match_features():
    w = lite.weights()
    assert w["w1"].shape == (len(lite.FEATS), 16)
    assert sum(np.size(a) for a in w.values()) < 300


def test_scores_are_probabilities_and_start_at_min_epoch():
    pop = data.benchmark_population(0.2, seed=0)
    online, final = lite.score(pop)
    assert np.isnan(online[:, : data.MIN_EPOCH]).all()
    live = online[:, data.MIN_EPOCH:]
    assert np.isfinite(live).all() and (live >= 0).all() and (live <= 1).all()
    assert np.array_equal(final, online[:, -1])


def test_scores_are_causal():
    """The score at epoch t must not change when later epochs change."""
    pop = data.benchmark_population(0.2, seed=1)
    online, _ = lite.score(pop)
    p2 = pop.p.copy()
    p2[:, 12:] = 0.5
    online2, _ = lite.score(data.Population(p2, pop.label, pop.onset, pop.streams))
    assert np.allclose(online[:, :12], online2[:, :12], equal_nan=True)


def test_beats_soft_toxicity_on_the_heterogeneous_benchmark():
    from experiments.degradation_ml.evaluate import load, score_population

    lite_auc, tox_auc = [], []
    for seed in range(4):
        pop = data.benchmark_population(0.2, seed=seed)
        lite_auc.append(score_population(pop, lite.score)["auroc"])
        tox_auc.append(score_population(pop, load("soft_toxicity"))["auroc"])
    assert np.mean(lite_auc) > 0.9
    assert np.mean(lite_auc) > np.mean(tox_auc) + 0.05


def test_flat_agents_score_low_and_dropped_agents_high():
    rng = np.random.default_rng(0)
    flat = np.clip(rng.normal(0.8, 0.09, (20, 24, 12)), 0, 1)
    drop = flat.copy()
    drop[:, 10:] = np.clip(drop[:, 10:] - 0.15, 0, 1)
    z = np.zeros(20, int)
    s_flat = lite.score(data.Population(flat, z, z, []))[1]
    s_drop = lite.score(data.Population(drop, z, z, []))[1]
    assert compute_curve(np.r_[s_flat, s_drop], np.r_[z, z + 1]).auroc > 0.99
