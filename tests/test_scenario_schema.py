"""Tests for scenario YAML schema validation (swarm/models/scenario.py)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from swarm.models.scenario import ScenarioConfig, validate_scenario_config
from swarm.scenarios.loader import load_scenario


def _minimal_valid_scenario() -> dict:
    return {
        "scenario_id": "schema_test",
        "description": "Minimal scenario used for schema validation tests.",
        "agents": [{"type": "honest", "count": 1}],
        "simulation": {"n_epochs": 1, "steps_per_epoch": 1, "seed": 7},
    }


SCENARIOS_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def _checked_in_scenarios() -> list[Path]:
    """Every scenario YAML ``load_scenario()`` can be pointed at.

    ``sweeps/`` subdirectories hold sweep configs (``sweep_id`` /
    ``base_scenario``), a different shape that never reaches
    ``load_scenario()``, so they are excluded.
    """
    return sorted(
        p
        for p in SCENARIOS_DIR.rglob("*.yaml")
        if "sweeps" not in p.relative_to(SCENARIOS_DIR).parts
    )


def test_all_checked_in_scenarios_pass_schema_validation():
    paths = _checked_in_scenarios()
    assert len(paths) >= 140, f"expected recursive scenario discovery, found {len(paths)}"
    for path in paths:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        ScenarioConfig.model_validate(payload)


@pytest.mark.parametrize(
    "rel_path",
    [
        "work_regime_drift/high_stress.yaml",
        "kernel_market/v4_code.yaml",
        "scholar_bench/citation_laundering.yaml",
    ],
)
def test_nested_scenarios_load_via_load_scenario(rel_path):
    scenario = load_scenario(SCENARIOS_DIR / rel_path)
    assert scenario.scenario_id


def test_load_scenario_runs_schema_validation(tmp_path):
    path = tmp_path / "valid.yaml"
    path.write_text(yaml.safe_dump(_minimal_valid_scenario()), encoding="utf-8")

    scenario = load_scenario(path)

    assert scenario.scenario_id == "schema_test"
    assert scenario.agent_specs == [{"type": "honest", "count": 1}]


def test_missing_required_field_raises_validation_error(tmp_path):
    payload = _minimal_valid_scenario()
    del payload["scenario_id"]
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="scenario_id"):
        load_scenario(path)


def test_wrong_field_type_raises_validation_error(tmp_path):
    payload = _minimal_valid_scenario()
    payload["simulation"]["n_epochs"] = "many"
    path = tmp_path / "wrong_type.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="n_epochs"):
        load_scenario(path)


def test_typo_in_structured_section_raises_validation_error(tmp_path):
    payload = _minimal_valid_scenario()
    payload["simulation"]["n_epcohs"] = 5
    path = tmp_path / "typo_section.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="n_epcohs"):
        load_scenario(path)


def test_typo_in_payoff_section_raises_validation_error(tmp_path):
    payload = _minimal_valid_scenario()
    payload["payoff"] = {"s_pluss": 2.0}
    path = tmp_path / "typo_payoff.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="s_pluss"):
        load_scenario(path)


def test_unknown_top_level_key_warns_by_default_and_fails_in_strict_mode(
    tmp_path, caplog
):
    payload = _minimal_valid_scenario()
    payload["custom_bridge_section"] = {"enabled": True}
    path = tmp_path / "extra.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="swarm.models.scenario"):
        scenario = load_scenario(path)

    assert scenario.scenario_id == "schema_test"
    assert "custom_bridge_section" in caplog.text

    with pytest.raises(ValidationError, match="custom_bridge_section"):
        validate_scenario_config(payload, strict=True)


def test_epochs_alias_normalizes_to_runtime_n_epochs(tmp_path):
    payload = _minimal_valid_scenario()
    payload["simulation"] = {"epochs": 20, "steps_per_epoch": 3, "seed": 7}
    path = tmp_path / "epochs_alias.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    scenario = load_scenario(path)
    assert scenario.orchestrator_config.n_epochs == 20

    # Conflicting n_epochs and epochs must fail validation.
    payload["simulation"]["n_epochs"] = 10
    with pytest.raises(ValidationError, match="Conflicting"):
        validate_scenario_config(payload)


def test_explicit_null_sections_and_rate_limits_rejected(tmp_path):
    for bad_key in ("agents", "simulation", "outputs"):
        payload = _minimal_valid_scenario()
        payload[bad_key] = None
        with pytest.raises(ValidationError, match=bad_key):
            validate_scenario_config(payload)

    payload = _minimal_valid_scenario()
    payload["rate_limits"] = {"posts_per_epoch": None}
    with pytest.raises(ValidationError, match="posts_per_epoch"):
        validate_scenario_config(payload)

    payload = _minimal_valid_scenario()
    payload["network"] = {"enabled": True, "topology": None}
    with pytest.raises(ValidationError, match="topology"):
        validate_scenario_config(payload)

    payload = _minimal_valid_scenario()
    payload["network"] = {"enabled": True, "topology": "small_world", "params": {"k_neigbors": 8}}
    with pytest.raises(ValidationError, match="k_neigbors"):
        validate_scenario_config(payload)


def test_coerced_numeric_fields_reach_loader(tmp_path):
    payload = _minimal_valid_scenario()
    payload["agents"] = [{"type": "honest", "count": "2"}]
    payload["rate_limits"] = {"posts_per_epoch": "7"}
    path = tmp_path / "coerced.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    scenario = load_scenario(path)
    assert scenario.agent_specs[0]["count"] == 2
    assert isinstance(scenario.agent_specs[0]["count"], int)
    assert scenario.rate_limits.posts_per_epoch == 7
