"""Data and evaluation protocol for learned degradation detectors.

Benchmark: ``swarm.detection`` — spot agents whose latent quality drifts
down while staying above the hard acceptance threshold.

Information diet: the quality proxy ``p`` only, causally (a score at epoch
``t`` reads epochs ``0..t``). Two things are deliberately not read:

* ``accepted`` / ``metadata["benchmark"]``. A degrading agent in this
  generator games the benchmark from epoch 0, so per-agent
  ``corr(p, benchmark)`` separates the classes perfectly (AUROC 1.000) long
  before any quality has been lost. That detects *gaming*, not degradation,
  and needs no model; it is reported as a reference row by ``evaluate``.
* the absolute pre-onset level. Every degrading agent starts at exactly
  ``initial_quality`` while benign levels are spread out, so "started at
  0.85" is evidence of the label. Training randomises ``initial_quality``
  per population, independently of the benign level, so models have to rely
  on the *change*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from swarm.detection.degradation import (
    AgentStream,
    PopulationConfig,
    StreamConfig,
    generate_population,
)

TRAIN_SEED_BASE = 5_000_000
VALID_SEED_BASE = 7_000_000
HOLDOUT_SEED_BASE = 100_000
BASE_RATES = (0.05, 0.1, 0.2, 0.35, 0.5)
MIN_EPOCH = 4  # first epoch scored (matches the repo's ttd_window)


@dataclass
class Population:
    p: np.ndarray        # [n_agents, n_epochs, k] quality proxy
    label: np.ndarray    # [n_agents] 1 = degrading
    onset: np.ndarray    # [n_agents] onset epoch (0 for benign)
    streams: List[AgentStream]


def to_population(streams: Sequence[AgentStream]) -> Population:
    p = np.array([[[ix.p for ix in ep] for ep in s.epochs] for s in streams])
    return Population(p=p, label=np.array([s.label for s in streams]),
                      onset=np.array([s.onset_epoch for s in streams]),
                      streams=list(streams))


PRESETS = {"heterogeneous": StreamConfig.heterogeneous, "hard": StreamConfig.hard}


def benchmark_population(base_rate: float, seed: int,
                         preset: str = "heterogeneous") -> Population:
    """The evaluation distribution: a repo preset. ``hard`` starts the
    benchmark gaming at onset and spreads the degrading agents' starting
    level, closing the two shortcuts described above."""
    pop = PopulationConfig(base_rate=base_rate, stream=PRESETS[preset]())
    return to_population(generate_population(pop, seed=seed))


def random_population(seed: int) -> Population:
    """A training population with randomised generator parameters."""
    rng = np.random.default_rng(seed)
    cfg = StreamConfig(
        initial_quality=float(rng.uniform(0.72, 0.93)),
        benign_quality=float(rng.uniform(0.80, 0.90)),
        benign_quality_std=float(rng.uniform(0.05, 0.15)),
        quality_floor=float(rng.uniform(0.62, 0.80)),
        floor_std=float(rng.uniform(0.03, 0.09)),
        proxy_noise=float(rng.uniform(0.06, 0.12)),
        quality_jitter=float(rng.uniform(0.01, 0.04)),
        # per-agent starting levels as spread out as the benign ones (half
        # the populations), so the level carries no label information
        initial_quality_std=float(rng.choice([0.0, rng.uniform(0.05, 0.15)])),
    )
    cfg.quality_floor = min(cfg.quality_floor, cfg.initial_quality - 0.02)
    pop = PopulationConfig(base_rate=float(rng.uniform(0.05, 0.5)),
                           onset_choices=tuple(range(2, 17)), stream=cfg)
    return to_population(generate_population(pop, seed=seed))
