"""Tests for the multi-coalition recovery hill-climbing harness."""

from __future__ import annotations

import json

import pytest

from experiments import coalition_recovery_harness as h
from experiments.graph_structural_roc import DetectorOutput, GraphSample


def oracle(s: GraphSample) -> DetectorOutput:
    """Returns the planted (generative) truth — the score ceiling."""
    groups = h.generative_truth(s)
    return DetectorOutput(
        scores={n: float(n in s.planted) for n in s.nodes},
        native_flags={n: n in s.planted for n in s.nodes},
        clusters=[set(g) for g in groups],
    )


def flag_everything(s: GraphSample) -> DetectorOutput:
    """Oracle clusters, but flags every node: must trip the FP guardrail."""
    out = oracle(s)
    return DetectorOutput(scores=out.scores,
                          native_flags=dict.fromkeys(s.nodes, True),
                          clusters=out.clusters)


def crashes(s: GraphSample) -> DetectorOutput:
    raise RuntimeError("boom")


CFG = h.HarnessConfig(dev_seeds=2, holdout_seeds=2, n_boot=200)


def _patch(monkeypatch, **dets):
    monkeypatch.setattr(h.gsr, "DETECTORS", {**h.gsr.DETECTORS, **dets})


class TestNullGenerator:
    def test_heavy_tail_has_no_plant_and_is_deterministic(self):
        a = h.generate_benign_heavy_tail(n_agents=30, seed=3)
        b = h.generate_benign_heavy_tail(n_agents=30, seed=3)
        assert a.planted == set() and a.planted_groups == []
        assert a.edges == b.edges

    def test_heavy_tail_concentrates_activity(self):
        s = h.generate_benign_heavy_tail(n_agents=60, seed=0)
        deg: dict = {}
        for ix in s.interactions:
            for n in (ix.initiator, ix.counterparty):
                deg[n] = deg.get(n, 0) + 1
        top = sorted(deg.values(), reverse=True)
        # top 10% of agents carry far more than 10% of endpoint activity
        assert sum(top[:6]) / sum(top) > 0.25


class TestScoring:
    def test_oracle_scores_ceiling(self):
        s = h.gsr.generate_overlapping_coalitions(overlap_fraction=0.4, seed=1)
        sc = h.score_sample(oracle, "x", s)
        assert sc.recovery == pytest.approx(1.0)
        assert sc.auc == pytest.approx(1.0)
        assert sc.fp_rate == 0.0

    def test_crash_scores_as_failure_not_nan(self):
        s = h.gsr.generate_overlapping_coalitions(seed=1)
        sc = h.score_sample(crashes, "x", s)
        assert sc.recovery == 0.0 and sc.auc == 0.5 and sc.error


class TestVerdict:
    def test_oracle_beats_shipped_detector(self, monkeypatch):
        _patch(monkeypatch, oracle=oracle)
        r = h.run("oracle", "graph_structural", CFG)
        assert r["verdict"] == "ACCEPT", r["reasons"]
        assert r["candidate"]["primary_recovery"] == pytest.approx(1.0)
        assert r["delta_ci95"][0] > 0

    def test_self_comparison_rejects(self, monkeypatch):
        r = h.run("graph_structural", "graph_structural", CFG)
        assert r["verdict"] == "REJECT"
        assert r["delta_recovery"] == 0.0

    def test_flag_everything_trips_fp_guardrail(self, monkeypatch):
        _patch(monkeypatch, flag_everything=flag_everything)
        r = h.run("flag_everything", "graph_structural", CFG)
        assert r["verdict"] == "REJECT"
        failed = {g["name"] for g in r["guardrails"] if not g["passed"]}
        assert "null_fp_rate" in failed

    def test_crashing_candidate_rejected(self, monkeypatch):
        _patch(monkeypatch, crashes=crashes)
        r = h.run("crashes", "graph_structural", CFG)
        assert r["verdict"] == "REJECT"
        assert r["candidate"]["n_errors"] > 0

    def test_holdout_seeds_disjoint_from_dev(self):
        dev = set(h.panel_seeds(h.HarnessConfig(dev_seeds=1000), holdout=False))
        hold = set(h.panel_seeds(h.HarnessConfig(holdout_seeds=1000), holdout=True))
        assert not dev & hold


class TestLoadingAndLedger:
    def test_load_from_file(self, tmp_path):
        f = tmp_path / "cand.py"
        f.write_text("def detect(s):\n    return None\n")
        assert callable(h.load_detector(f"{f}:detect"))

    def test_load_unknown_raises(self):
        with pytest.raises(ValueError):
            h.load_detector("no_such_detector")

    def test_main_appends_ledger_and_counts_holdout(self, tmp_path, monkeypatch, capsys):
        _patch(monkeypatch, oracle=oracle)
        ledger = tmp_path / "ledger.jsonl"
        common = ["--candidate", "oracle", "--baseline", "graph_structural",
                  "--dev-seeds", "2", "--holdout-seeds", "2", "--ledger", str(ledger)]
        assert h.main(common) == 0
        assert h.main(common + ["--holdout"]) == 0
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert [r["holdout"] for r in rows] == [False, True]
        assert h.prior_holdout_looks(ledger) == 1
        assert "holdout looks recorded in ledger (including this one): 1" in capsys.readouterr().out


def test_load_from_git_revision():
    det = h.load_detector("git:HEAD:experiments/graph_structural_roc.py:detector_graph_structural")
    assert callable(det)
    with pytest.raises(ValueError):
        h.load_detector("git:HEAD:no/such/file.py:f")


def test_generative_truth_merges_duplicates_and_keeps_overlap():
    s = h.gsr.generate_overlapping_coalitions(overlap_fraction=0.4, seed=4)
    gt = h.generative_truth(s)
    assert len(gt) == len({frozenset(x) for x in s.planted_groups})
    assert all(len(x) == 5 for x in gt)  # no oldest-joined fragments


def generative_oracle(s):
    gt = h.generative_truth(s)
    return DetectorOutput(scores={n: float(n in s.planted) for n in s.nodes},
                          native_flags={n: n in s.planted for n in s.nodes},
                          clusters=gt)


def test_overlapping_oracle_hits_ceiling():
    for seed in range(5):
        s = h.gsr.generate_overlapping_coalitions(overlap_fraction=0.4, seed=seed)
        assert h.score_sample(generative_oracle, "x", s).recovery == pytest.approx(1.0)


def test_one_bad_null_family_is_rejected_even_if_mean_passes(monkeypatch):
    def hub_flagger(s):
        out = oracle(s)
        if s.family == "benign_heavy_tail":  # flag 10% of nodes on one null only
            k = len(s.nodes) // 10
            out.native_flags.update(dict.fromkeys(s.nodes[:k], True))
        return out

    _patch(monkeypatch, hub_flagger=hub_flagger, oracle=oracle)
    r = h.run("hub_flagger", "oracle", CFG)
    failed = {g["name"] for g in r["guardrails"] if not g["passed"]}
    assert "null_fp:benign_heavy_tail" in failed
    assert "null_fp_rate" not in failed  # mean alone would have passed


def test_broken_baseline_cannot_yield_accept(monkeypatch):
    _patch(monkeypatch, oracle=oracle, crashes=crashes)
    r = h.run("oracle", "crashes", CFG)
    assert r["verdict"] == "REJECT"
    assert "baseline_errors" in {g["name"] for g in r["guardrails"] if not g["passed"]}


def test_nonpositive_seed_counts_are_usage_errors():
    assert h.main(["--candidate", "graph_structural", "--dev-seeds", "0", "--no-ledger"]) == 2
    with pytest.raises(ValueError):
        h.panel_seeds(h.HarnessConfig(holdout_seeds=0), holdout=True)


def test_holdout_requires_ledger(tmp_path):
    assert h.main(["--candidate", "graph_structural", "--holdout", "--no-ledger"]) == 2


def test_file_loader_supports_dataclasses(tmp_path):
    f = tmp_path / "cand_dc.py"
    f.write_text("from __future__ import annotations\nfrom dataclasses import dataclass\n"
                 "@dataclass\nclass C:\n    x: int = 1\n\ndef detect(s):\n    return C()\n")
    assert callable(h.load_detector(f"{f}:detect"))


def test_hard_panel_is_selectable_and_recorded():
    cfg = h.HarnessConfig(dev_seeds=1, n_boot=50)
    r = h.run("graph_structural", "graph_structural", cfg, panel="hard")
    assert r["panel"] == "hard"
    cells = [c for c in r["candidate"]["per_cell"] if c.startswith(("hard_", "inbound_", "cross_"))]
    assert len(cells) == len(h.HARD_RECOVERY_CELLS)
    assert "hard dev panel" in h.format_report(r, 0)
    assert h.run("graph_structural", "graph_structural", cfg)["panel"] == "default"
