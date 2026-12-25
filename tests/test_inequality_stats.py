"""Tests for swarm.env.stats and for callers whose input can be negative."""

import json

import pytest

from swarm.env.auction import AuctionAllocation, DworkinAuction
from swarm.env.stats import gini, gini_or_none, mean_abs_difference


class TestGini:
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([], 0.0),
            ([42.0], 0.0),
            ([0.0, 0.0], 0.0),
            ([10.0, 10.0, 10.0, 10.0], 0.0),
            ([1, 2, 3, 4], 0.25),
            ([0.0, 0.0, 0.0, 100.0], 0.75),
        ],
    )
    def test_known_values(self, values, expected):
        assert gini(values) == pytest.approx(expected)
        assert gini_or_none(values) == pytest.approx(expected)

    def test_order_does_not_matter(self):
        assert gini([4, 1, 3, 2]) == gini([1, 2, 3, 4])

    @pytest.mark.parametrize("values", [[-5, 1, 10], [-1, -2, -3], [-1, 1]])
    def test_negative_is_undefined(self, values):
        with pytest.raises(ValueError, match="negative"):
            gini(values)
        assert gini_or_none(values) is None

    def test_float_residue_below_zero_is_treated_as_zero(self):
        assert gini([-1e-17, 1.0]) == pytest.approx(0.5)
        assert gini_or_none([-1e-17, 1.0]) == pytest.approx(0.5)

    def test_accepts_generators(self):
        assert gini_or_none(v for v in [1, 2, 3, 4]) == pytest.approx(0.25)


class TestMeanAbsDifference:
    def test_matches_pairwise_definition(self):
        values = [-5.0, 1.0, 10.0, 2.5]
        brute = sum(abs(a - b) for a in values for b in values) / len(values) ** 2
        assert mean_abs_difference(values) == pytest.approx(brute)

    def test_unaffected_by_shift(self):
        assert mean_abs_difference([-5, 1, 10]) == pytest.approx(
            mean_abs_difference([95, 101, 110])
        )

    def test_no_cancellation_for_large_values(self):
        assert mean_abs_difference([1e16 + d for d in (0, 2, 4, 6)]) == 2.5

    def test_equals_twice_mean_times_gini(self):
        values = [1.0, 2.0, 3.0, 4.0]
        assert mean_abs_difference(values) == pytest.approx(2 * 2.5 * gini(values))

    def test_empty(self):
        assert mean_abs_difference([]) == 0.0


class TestSignedCallers:
    def test_auction_negative_utility(self):
        allocations = {
            "a": AuctionAllocation(agent_id="a", utility=-1.0),
            "b": AuctionAllocation(agent_id="b", utility=2.0),
        }
        assert DworkinAuction().compute_gini_coefficient(allocations) is None

    def test_undefined_gini_survives_export_and_reporting(self, tmp_path):
        pytest.importorskip("pandas")
        from swarm.analysis.aggregation import EpochSnapshot, SimulationHistory
        from swarm.analysis.export import (
            export_to_json,
            generate_summary_report,
            load_from_json,
        )

        history = SimulationHistory(simulation_id="signed")
        history.add_epoch_snapshot(
            EpochSnapshot(epoch=0, payoff_std=6.2, gini_coefficient=None)
        )
        path = tmp_path / "history.json"
        export_to_json(history, path)
        assert json.loads(path.read_text())["epoch_snapshots"][0][
            "gini_coefficient"
        ] is None

        loaded = load_from_json(path)
        assert loaded.epoch_snapshots[0].gini_coefficient is None
        assert loaded.get_time_series("gini_coefficient") == []
        report = generate_summary_report(loaded)
        assert "Gini Coefficient: undefined (negative payoffs)" in report
        assert "Payoff Std: 6.2000" in report

    def test_dashboard_cards_accept_undefined_gini(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from swarm.analysis.dashboard_cards import _build_card_dicts, plot_metric_card

        (card,) = _build_card_dicts(
            {"gini_coefficient": 0.3}, ["gini_coefficient"], {"gini_coefficient": None}
        )
        assert "delta" not in card
        (card,) = _build_card_dicts(
            {"gini_coefficient": None}, ["gini_coefficient"], {"gini_coefficient": 0.3}
        )
        assert "delta" not in card

        _, ax = plt.subplots()
        plot_metric_card(ax, card["value"], label=card["label"], fmt=card["fmt"])
        assert "n/a" in [t.get_text() for t in ax.texts]
        plt.close(ax.figure)
