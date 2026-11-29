"""Tests for the peel-and-split multi-coalition detector."""

from __future__ import annotations

import math

import pytest

from experiments import coalition_peel_split as ps
from experiments import graph_structural_roc as g
from experiments.coalition_recovery_harness import generate_benign_heavy_tail


def test_neg_log_tail_matches_closed_form():
    # P(X >= 3 | lam=1) = 1 - e^-1 (1 + 1 + 1/2)
    assert ps._neg_log_tail(3, 1.0) == pytest.approx(-math.log(1 - math.exp(-1) * 2.5))


def test_recovers_disjoint_coalitions():
    s = g.generate_overlapping_coalitions(overlap_fraction=0.0, seed=0)
    out = ps.detect(s)
    assert g.hungarian_recovery(out.clusters, s.planted_groups_disjoint) > 0.8
    assert all(0.0 <= v <= 1.0 for v in out.scores.values())


def test_finds_sybils_via_profile_branch():
    s = g.generate_sybil_cluster(n_agents=50, cluster_size=5,
                                 counterparty_overlap=0.95, seed=0)
    out = ps.detect(s)
    assert g.hungarian_recovery(out.clusters, [s.planted]) == pytest.approx(1.0)


def test_quiet_on_uniform_benign():
    for seed in range(3):
        out = ps.detect(g.generate_benign(n_agents=50, edge_density=0.1, seed=seed))
        assert out.clusters == []


def test_activity_null_keeps_hub_false_positives_low():
    flagged = total = 0
    for seed in range(5):
        s = generate_benign_heavy_tail(seed=seed)
        out = ps.detect(s)
        flagged += sum(out.native_flags.values())
        total += len(s.nodes)
    assert flagged / total < 0.15


def test_deterministic():
    s = g.generate_overlapping_coalitions(overlap_fraction=0.3, seed=4)
    a, b = ps.detect(s), ps.detect(s)
    assert a.clusters == b.clusters and a.scores == b.scores
