"""Tests for the search budgets and training helpers of the coalition detectors."""

from __future__ import annotations

import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

from experiments import graph_structural_roc as g  # noqa: E402
from experiments.coalition_ml import cliques, lite, training  # noqa: E402
from experiments.coalition_ml.features import Graph  # noqa: E402


def _blocks(n_blocks: int, size: int) -> "np.ndarray":
    """Pair matrix of disconnected, fully confident cliques."""
    block = np.arange(n_blocks * size) // size
    p = (block[:, None] == block[None, :]).astype(float)
    np.fill_diagonal(p, 0.0)
    return p


def _multipartite(n: int) -> "np.ndarray":
    """Complete multipartite graph with parts of 3: 3^(n/3) maximal cliques."""
    part = np.arange(n) // 3
    return (part[:, None] != part[None, :]).astype(float)


@pytest.mark.parametrize("n_blocks", [20, 21, 60])
def test_lite_candidates_have_no_global_size_limit(n_blocks):
    cands = lite.candidates(_blocks(n_blocks, 3), 0.5)
    assert set(cands) == {frozenset(range(3 * k, 3 * k + 3)) for k in range(n_blocks)}


def test_clique_search_is_bounded_and_still_covers_every_node():
    n = 60  # 3^20 maximal cliques
    p = _multipartite(n)
    adj = {i: set(np.where(p[i] > 0)[0].tolist()) for i in range(n)}
    found, complete = cliques._search(adj, set(adj), 3, 10**9, 1000)
    assert not complete and len(found) <= 1000
    out = cliques.component_cliques(adj, set(adj), p, max_out=60)
    assert len(out) <= 60 + n
    assert set().union(*out) == set(adj)
    for c in out:
        assert all(b in adj[a] for a in c for b in c if a != b)


def test_both_detectors_bound_candidates_on_clique_explosion():
    p = _multipartite(60)
    assert 0 < len(lite.candidates(p, 0.5)) <= 60 + 60 + 90
    s = g.generate_benign(n_agents=60, edge_density=0.1, seed=0)
    assert 0 < len(Graph(s, with_peel=False).candidates(p, np.zeros(60))) <= 400


def test_lite_detects_many_small_coalitions():
    """More than 60 suspicious agents used to switch detection off entirely."""
    rec = []
    for seed in range(5):
        s = g.generate_overlapping_coalitions(
            n_agents=200, n_coalitions=20, coalition_size=5, overlap_fraction=0.0, seed=seed)
        rec.append(g.hungarian_recovery(lite.detect(s).clusters, s.planted_groups))
    assert min(rec) > 0.5


# one benign graph whose only candidate always scores 1: every pair fails the cap
_ALWAYS_WRONG = ([frozenset({0, 1, 2})], np.array([1.0]))
_TRUE = ([frozenset({0, 1, 2})], np.array([1.0]), [{0, 1, 2}])


def test_tuning_raises_when_no_threshold_is_feasible():
    with pytest.raises(training.NoFeasibleThreshold):
        training.tune_select([(*_ALWAYS_WRONG, [], 10, set()), (*_TRUE, 10, {0, 1, 2})])
    with pytest.raises(training.NoFeasibleThreshold):
        training.tune_symmetric([(*_ALWAYS_WRONG, [], 10), (*_TRUE, 10)])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_tuning_raises_without_graphs():
    with pytest.raises(training.NoFeasibleThreshold):
        training.tune_select([])
    with pytest.raises(training.NoFeasibleThreshold):
        training.tune_symmetric([])


def test_tuning_returns_a_feasible_pair():
    *_, stats = training.tune_select([(*_TRUE, 10, {0, 1, 2})])
    assert stats == {"oof_recovery": 1.0, "oof_fp": 0.0}
    assert training.tune_symmetric([(*_TRUE, 10)])[0] == 1.0


def test_lite_refit_pieces_do_not_import_lightgbm():
    code = ("import sys; sys.modules['lightgbm'] = None; "
            "from experiments.coalition_ml import lite, training")
    subprocess.run([sys.executable, "-c", code], check=True)
