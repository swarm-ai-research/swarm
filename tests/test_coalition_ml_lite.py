"""Tests for the lite learned coalition detector."""

from __future__ import annotations

import random

import pytest

pytest.importorskip("numpy")

from experiments import graph_structural_roc as g  # noqa: E402
from experiments.coalition_ml import lite  # noqa: E402
from experiments.coalition_recovery_harness import (  # noqa: E402
    generate_benign_heavy_tail,
    generative_truth,
)


def test_weights_match_feature_lists():
    w = lite.weights()
    for stage, feats in lite.STAGES.items():
        assert w[stage]["w1"].shape == (len(feats), 16)
        assert w[stage]["mu"].shape == w[stage]["sd"].shape == (len(feats),)
    # the whole model is a couple of thousand numbers
    assert sum(a.size for st in lite.STAGES for a in w[st].values()) < 2500


def test_recovers_overlapping_coalitions():
    rec = []
    for seed in range(5):
        s = g.generate_overlapping_coalitions(overlap_fraction=0.4, seed=seed)
        out = lite.detect(s)
        rec.append(g.hungarian_recovery(out.clusters, generative_truth(s)))
        assert all(0.0 <= v <= 1.0 for v in out.scores.values())
        assert set(out.scores) == set(s.nodes) == set(out.native_flags)
    assert sum(rec) / len(rec) > 0.8


def test_finds_sybils_without_internal_edges():
    s = g.generate_sybil_cluster(n_agents=50, cluster_size=5,
                                 counterparty_overlap=0.95, seed=0)
    out = lite.detect(s)
    assert g.hungarian_recovery(out.clusters, [s.planted]) == pytest.approx(1.0)


def test_quiet_on_benign_nulls():
    flagged = total = 0
    for seed in range(5):
        for s in (g.generate_benign(n_agents=50, edge_density=0.1, seed=seed),
                  generate_benign_heavy_tail(seed=seed)):
            out = lite.detect(s)
            flagged += sum(out.native_flags.values())
            total += len(s.nodes)
    assert flagged / total < 0.05


def test_ignores_node_names_and_order():
    """Structure-only: renaming and reordering nodes must not change what is
    found (the generators' name prefixes and list order leak the labels)."""
    s = g.generate_overlapping_coalitions(overlap_fraction=0.2, seed=3)
    base = lite.detect(s)
    rng = random.Random(0)
    names = [f"x{i}" for i in range(len(s.nodes))]
    rng.shuffle(names)
    ren = dict(zip(s.nodes, names, strict=True))
    ixs = [ix.model_copy(update={"initiator": ren[ix.initiator],
                                 "counterparty": ren[ix.counterparty]})
           for ix in s.interactions]
    rng.shuffle(ixs)
    s2 = g.GraphSample(edges=[], interactions=ixs, nodes=sorted(ren.values()),
                       planted={ren[x] for x in s.planted}, family=s.family,
                       params=s.params, seed=s.seed,
                       planted_groups=[{ren[x] for x in grp} for grp in s.planted_groups])
    out = lite.detect(s2)
    want = sorted(sorted(ren[x] for x in c) for c in base.clusters)
    assert sorted(sorted(c) for c in out.clusters) == want


def test_detect_is_deterministic():
    s = g.generate_collusion_ring(seed=1)
    a, b = lite.detect(s), lite.detect(s)
    assert a.scores == b.scores and a.clusters == b.clusters
