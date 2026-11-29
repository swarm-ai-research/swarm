"""Pydantic schema for scenario YAML files.

Validates core scenario structure and strictly checks the structured sections
parsed directly by ``swarm.scenarios.loader.load_scenario`` (``simulation``,
``payoff``, ``rate_limits``, ``outputs``, ``network``).

Top-level unknown keys are allowed by default (with a warning logged) so new
bridge- or experiment-specific sections do not break scenario loading; callers
that want hard failure on unrecognized top-level keys can pass ``strict=True``
to :func:`validate_scenario_config`.
"""

from __future__ import annotations

import logging
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)


class _StrictSectionModel(BaseModel):
    """Base class for strictly-keyed structured sections."""

    model_config = ConfigDict(extra="forbid")


class AgentSpec(BaseModel):
    """Agent entry in the top-level ``agents`` list.

    Extra domain-specific agent parameters are permitted so new agent types do
    not require schema churn, while standard fields retain type validation.
    """

    model_config = ConfigDict(extra="allow")

    type: str | None = None
    count: int = Field(default=1, ge=0)
    name: str | None = None
    id: str | None = None
    role: str | None = None
    policy: str | None = None
    strategy: str | None = None
    config: dict[str, Any] | None = None
    params: dict[str, Any] | None = None
    llm: dict[str, Any] | None = None
    letta: dict[str, Any] | None = None
    concordia: dict[str, Any] | None = None
    council: dict[str, Any] | None = None
    capabilities: list[str] | None = None
    trust_group: str | None = None
    hands_off_to: list[str] | None = None


class SimulationConfig(_StrictSectionModel):
    """Simulation timing and scheduling configuration."""

    n_epochs: int | None = Field(default=None, ge=0)
    epochs: int | None = Field(default=None, ge=0)
    steps_per_epoch: int | None = Field(default=None, ge=0)
    seed: int | None = None
    schedule_mode: str | None = None
    max_actions_per_step: int | None = Field(default=None, ge=0)
    observation_noise_probability: float | None = None
    observation_noise_std: float | None = None

    @model_validator(mode="after")
    def _normalize_epochs_alias(self) -> SimulationConfig:
        """Normalize ``epochs`` alias onto ``n_epochs`` so the loader sees it."""
        if self.epochs is not None:
            if self.n_epochs is not None and self.n_epochs != self.epochs:
                raise ValueError(
                    f"Conflicting simulation.n_epochs ({self.n_epochs}) and "
                    f"simulation.epochs ({self.epochs})"
                )
            self.n_epochs = self.epochs
        return self


class RateLimitsConfig(_StrictSectionModel):
    """Per-epoch/per-step rate limits (non-null integers; defaults apply when omitted)."""

    posts_per_epoch: int = Field(default=10, ge=0)
    interactions_per_step: int = Field(default=5, ge=0)
    votes_per_epoch: int = Field(default=50, ge=0)
    tasks_per_epoch: int = Field(default=3, ge=0)
    bounties_per_epoch: int = Field(default=3, ge=0)
    bids_per_epoch: int = Field(default=5, ge=0)


class PayoffConfig(_StrictSectionModel):
    """Soft payoff configuration fields accepted by the loader."""

    s_plus: float | None = None
    s_minus: float | None = None
    h: float | None = None
    theta: float | None = None
    rho_a: float | None = None
    rho_b: float | None = None
    w_rep: float | None = None


class OutputsConfig(_StrictSectionModel):
    """Scenario output path configuration."""

    event_log: str | None = None
    metrics_csv: str | None = None
    graph_memory_path: str | None = None
    results_dir: str | None = None
    plots_dir: str | None = None
    csv: str | None = None
    provenance: str | None = None


class NetworkParamsConfig(_StrictSectionModel):
    """Nested ``network.params`` keys consumed by ``parse_network_config``."""

    edge_probability: float | None = None
    k: int | None = None
    k_neighbors: int | None = None
    p: float | None = None
    rewire_probability: float | None = None
    m: int | None = None
    m_edges: int | None = None


class NetworkConfig(_StrictSectionModel):
    """Network section shape used by the scenario loader."""

    enabled: bool | None = None
    topology: str = "complete"
    params: NetworkParamsConfig = Field(default_factory=NetworkParamsConfig)
    dynamic: bool | None = None
    edge_probability: float | None = None
    k_neighbors: int | None = None
    rewire_probability: float | None = None
    m_edges: int | None = None
    edge_strengthen_rate: float | None = None
    edge_decay_rate: float | None = None
    min_edge_weight: float | None = None
    max_edge_weight: float | None = None
    reputation_disconnect_threshold: float | None = None


class ScenarioConfig(BaseModel):
    """Validated structure of a scenario YAML file.

    Core structured sections (``simulation``, ``payoff``, ``rate_limits``,
    ``outputs``, ``network``) are validated strictly. Bridge and domain-specific
    sections remain typed dictionaries so their own loaders retain semantic
    validation ownership, and unrecognized top-level keys are permitted by
    default (logged as warnings by :func:`validate_scenario_config`).
    """

    model_config = ConfigDict(extra="allow")

    scenario_id: str = Field(min_length=1)
    description: str | None = None
    motif: str | None = None

    agents: list[AgentSpec] = Field(default_factory=list)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    governance: dict[str, Any] | None = None
    payoff: PayoffConfig | None = None
    rate_limits: RateLimitsConfig = Field(default_factory=RateLimitsConfig)
    outputs: OutputsConfig = Field(default_factory=OutputsConfig)
    success_criteria: dict[str, Any] | None = None
    network: NetworkConfig | None = None

    # Loader-consumed bridge / subsystem sections
    awm: dict[str, Any] | None = None
    contracts: dict[str, Any] | None = None
    dynamic_toxicity: dict[str, Any] | None = None
    evo_game: dict[str, Any] | None = None
    kernel_oracle: dict[str, Any] | None = None
    letta: dict[str, Any] | None = None
    marketplace: dict[str, Any] | None = None
    memory_tiers: dict[str, Any] | None = None
    moltbook: dict[str, Any] | None = None
    moltipedia: dict[str, Any] | None = None
    perturbations: dict[str, Any] | None = None
    resource_negotiation: dict[str, Any] | None = None
    rivals: dict[str, Any] | None = None
    scholar: dict[str, Any] | None = None
    spawn: dict[str, Any] | None = None
    tierra: dict[str, Any] | None = None


class _StrictScenarioConfig(ScenarioConfig):
    """Variant of :class:`ScenarioConfig` that forbids unknown top-level keys."""

    model_config = ConfigDict(extra="forbid")


def validate_scenario_config(
    data: Any,
    *,
    strict: bool = False,
) -> ScenarioConfig:
    """Validate a parsed YAML payload and return its schema model.

    Args:
        data: Parsed YAML mapping from a scenario file.
        strict: When ``True``, unrecognized top-level keys raise
            ``pydantic.ValidationError``. When ``False`` (default), unknown
            top-level keys are allowed and logged as a warning so bridge- or
            experiment-specific YAML sections continue to load cleanly.
    """
    model_cls: type[ScenarioConfig] = (
        _StrictScenarioConfig if strict else ScenarioConfig
    )
    model = cast(ScenarioConfig, model_cls.model_validate(data))
    if not strict and model.model_extra:
        unknown = ", ".join(sorted(model.model_extra))
        logger.warning(
            "Scenario %r contains unrecognized top-level key(s): %s",
            model.scenario_id,
            unknown,
        )
    return model
