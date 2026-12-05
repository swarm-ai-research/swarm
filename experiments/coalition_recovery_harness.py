"""Hill-climbing harness for multi-coalition recovery.

Scores a candidate coalition detector against a baseline on a fixed panel of
synthetic graphs, applies guardrails, and appends the verdict to an
append-only ledger. It is the evaluation half of a hill-climb: the climber
(a person, an agent, or an optimizer) edits a detector, runs this, and keeps
the change only if the verdict is ACCEPT.

Why this target
---------------
The coalition-detection arc (sk95 / 5cdk / qoro) left multi-coalition
recovery as the known weak spot: on ``generate_overlapping_coalitions`` the
shipped detectors recover ~2-8% (mean Hungarian Jaccard), even at 0% overlap,
because the static densest-subgraph candidate tends to span the whole graph.

What is scored
--------------
**Primary** (``METRIC_VERSION`` 2) — mean ``hungarian_recovery`` (greedy 1:1
Jaccard between planted and returned coalitions) against the *generative*
ground truth — the coalitions as planted, overlapping, with exact duplicates
merged — over the *dev* panel: ``RECOVERY_CELLS`` x ``dev_seeds``. Detectors
may return overlapping clusters, so the ceiling is 1.0.

Metric version 1 scored against the pre-registered oldest-joined *disjoint*
truth (``planted_groups_disjoint``). That target was retired after the first
climb step because it rewards emitting fragments: at 40% overlap the disjoint
truth contains singleton and pair "coalitions" (31/149 groups < 3 members;
53/197 in the k=4 cell), and an oracle returning the real coalitions scores
only 0.725 against it. It is still reported as ``recovery_disjoint`` for
continuity with the sk95/qoro pre-registration. Never compare primary scores
across ledger rows with different ``metric_version``.

**Acceptance** — candidate primary beats baseline primary by at least
``min_improvement`` AND the paired bootstrap 95% CI of the difference
excludes zero (same samples for both detectors, so the comparison is paired).
Seeds are resampled as blocks — each seed's mean difference over the recovery
cells — because cells sharing a seed share its random draws.

**Guardrails** (all relative to the baseline on the same samples; any failure
rejects):

* ``overlap_auc`` — per-node ROC AUC on the recovery panel must not drop by
  more than ``auc_tolerance``. Recovery must not be bought by worse ranking.
* ``single_coalition_recovery`` / ``single_coalition_auc`` — mean recovery
  and AUC over the single-coalition families (ring, sybil, threshold-dancing,
  burst) must not drop by more than the tolerances. A multi-coalition win
  must not be a single-coalition regression.
* ``null_fp_rate`` — fraction of nodes flagged at the native cutoff on the
  null families (uniform benign, and a heavy-tailed-activity benign that
  mirrors the activity null from #645) must stay ``<= max(baseline,
  fp_cap)`` **for each null family separately** (``null_fp:<family>``), plus
  the same bound on the mean. This is what stops "return many small clusters
  and let greedy matching find lucky overlaps". (Metric v2 originally
  bounded only the mean, which let a 0.103 heavy-tail rate hide behind two
  clean nulls; per-family bounds were added when that happened.)
* ``errors`` — a detector that raises on any sample is rejected (errors score
  as recovery 0 / AUC 0.5, never as a skipped NaN).

Holdout discipline
------------------
Dev seeds are ``0 .. dev_seeds-1``. Holdout seeds start at
``HOLDOUT_SEED_BASE`` and are only evaluated with ``--holdout``. Every holdout
look is recorded in the ledger and the running count is printed — each look
spends some of the holdout's independence, so climb on dev and look at
holdout once per claimed result.

Ledger
------
``runs/coalition_recovery/ledger.jsonl`` (append-only, one JSON object per
evaluation): timestamp, git sha + dirty flag, candidate/baseline specs, panel,
all metrics, guardrail outcomes, verdict.

Usage
-----
Detector specs are a built-in name from
``experiments.graph_structural_roc.DETECTORS``, ``package.module:function``,
or ``path/to/file.py:function``. A detector takes a ``GraphSample`` and
returns a ``DetectorOutput`` (see ``graph_structural_roc``)::

    # score the shipped detectors against each other
    python -m experiments.coalition_recovery_harness \\
        --candidate graph_structural_temporal --baseline graph_structural

    # score a work-in-progress detector
    python -m experiments.coalition_recovery_harness \\
        --candidate experiments/my_detector.py:detect

    # climb against the last accepted commit
    python -m experiments.coalition_recovery_harness \\
        --candidate experiments/my_detector.py:detect \\
        --baseline git:HEAD:experiments/my_detector.py:detect

    # once you have a result you intend to claim
    python -m experiments.coalition_recovery_harness \\
        --candidate experiments/my_detector.py:detect --holdout

Exit status: 0 on ACCEPT, 1 on REJECT, 2 on usage error.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
import types
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# Pin `swarm` / `experiments` to THIS checkout (bead hjyp; see
# graph_structural_roc.py for why).
__import__("sys").path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)
_REPO_ROOT = Path(__file__).resolve().parents[1]

from experiments import graph_structural_roc as gsr  # noqa: E402
from experiments.graph_structural_roc import (  # noqa: E402
    DetectorOutput,
    GraphSample,
    bootstrap_ci,
    hungarian_recovery,
    per_coalition_tpr,
    precision_recall_f1,
    roc_auc,
)
from swarm.metrics.graph_structural import edges_from_interactions  # noqa: E402

Detector = Callable[[GraphSample], DetectorOutput]

HOLDOUT_SEED_BASE = 100_000
DEFAULT_LEDGER = _REPO_ROOT / "runs" / "coalition_recovery" / "ledger.jsonl"


# ---------------------------------------------------------------------------
# Null family: heavy-tailed honest activity
# ---------------------------------------------------------------------------


def generate_benign_heavy_tail(
    n_agents: int = 60,
    edge_density: float = 0.1,
    pareto_alpha: float = 1.3,
    seed: int = 0,
) -> GraphSample:
    """Benign graph where honest activity is heavy-tailed (no planted truth).

    Endpoints are drawn proportional to Pareto activity weights, so a few
    hubs interact with each other far more often than chance under a uniform
    null. Dense, reciprocal hub-to-hub traffic is exactly what a naive
    coalition detector mistakes for collusion — the graph analogue of the
    activity null that #645 calibrated ``CollusionDetector`` against.
    """
    gsr._reset_ts(seed)
    rng = random.Random(seed)
    nodes = [f"a{i}" for i in range(n_agents)]
    weights = [rng.paretovariate(pareto_alpha) for _ in nodes]
    n_edges = int(edge_density * n_agents * (n_agents - 1))
    interactions = []
    for _ in range(n_edges):
        u = rng.choices(nodes, weights=weights)[0]
        v = u
        while v == u:
            v = rng.choices(nodes, weights=weights)[0]
        interactions.append(gsr._ix(u, v, p=rng.uniform(0.3, 0.9),
                                    accepted=rng.random() < 0.7))
    edges = edges_from_interactions(interactions, weight="count")
    return GraphSample(
        edges=edges, interactions=interactions, nodes=nodes, planted=set(),
        family="benign_heavy_tail",
        params={"n_agents": n_agents, "edge_density": edge_density,
                "pareto_alpha": pareto_alpha},
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

Cell = Tuple[str, Callable[..., GraphSample], Dict[str, float]]

# Primary target. Varies overlap and coalition count/size so a climb cannot
# overfit "exactly three coalitions of five".
RECOVERY_CELLS: List[Cell] = [
    ("overlap_k3_s5_ov00", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.0}),
    ("overlap_k3_s5_ov20", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.2}),
    ("overlap_k3_s5_ov40", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.4}),
    ("overlap_k4_s4_ov30", gsr.generate_overlapping_coalitions,
     {"n_agents": 70, "n_coalitions": 4, "coalition_size": 4,
      "overlap_fraction": 0.3}),
]

# Hardened target (``--panel hard``). The default cells leave two structural
# shortcuts open: honest agents never initiate towards a coalition member,
# and two planted agents interact only if they share a coalition. These
# cells close them (symmetric crossing traffic, 15% of non-co-member planted
# pairs interacting) and keep one cell with each knob alone so a loss can be
# attributed. Never compare primary scores across panels.
_HARD = {"inbound_ratio": 1.0, "cross_coalition_density": 0.15}
HARD_RECOVERY_CELLS: List[Cell] = [
    ("hard_k3_s5_ov00", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.0, **_HARD}),
    ("hard_k3_s5_ov20", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.2, **_HARD}),
    ("hard_k3_s5_ov40", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.4, **_HARD}),
    ("hard_k4_s4_ov30", gsr.generate_overlapping_coalitions,
     {"n_agents": 70, "n_coalitions": 4, "coalition_size": 4,
      "overlap_fraction": 0.3, **_HARD}),
    ("inbound_only_k3_s5_ov20", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.2, "inbound_ratio": 1.0}),
    ("cross_only_k3_s5_ov20", gsr.generate_overlapping_coalitions,
     {"n_agents": 60, "n_coalitions": 3, "coalition_size": 5,
      "overlap_fraction": 0.2, "cross_coalition_density": 0.15}),
]
PANELS: Dict[str, List[Cell]] = {"default": RECOVERY_CELLS, "hard": HARD_RECOVERY_CELLS}

# Regression guard: the single-coalition families from the sk95 sweep.
SINGLE_COALITION_CELLS: List[Cell] = [
    ("collusion_ring_size5", gsr.generate_collusion_ring,
     {"n_agents": 50, "ring_size": 5}),
    ("sybil_cluster_overlap95", gsr.generate_sybil_cluster,
     {"n_agents": 50, "cluster_size": 5, "counterparty_overlap": 0.95}),
    ("threshold_dancing_margin10", gsr.generate_threshold_dancing,
     {"n_agents": 50, "cluster_size": 5, "margin": 0.1}),
    ("burst_coordination_3bursts", gsr.generate_burst_coordination,
     {"n_agents": 50, "cluster_size": 5, "n_bursts": 3,
      "burst_duration_minutes": 5, "total_duration_hours": 24}),
]

# False-positive guard: no planted truth, anything flagged is a false positive.
NULL_CELLS: List[Cell] = [
    ("benign_uniform", gsr.generate_benign,
     {"n_agents": 50, "edge_density": 0.1}),
    ("benign_heavy_tail", generate_benign_heavy_tail,
     {"n_agents": 60, "edge_density": 0.1, "pareto_alpha": 1.3}),
    # matches the largest recovery graph (70 agents): spurious-cluster
    # significance grows with the number of node sets searched (v2)
    ("benign_uniform_n70", gsr.generate_benign,
     {"n_agents": 70, "edge_density": 0.08}),
]

METRIC_VERSION = 2


def generative_truth(s: GraphSample) -> List[Set[str]]:
    """Planted coalitions as generated (overlapping), exact duplicates merged."""
    out: List[Set[str]] = []
    for g in s.planted_groups:
        if g and set(g) not in out:
            out.append(set(g))
    return out


@dataclass
class HarnessConfig:
    dev_seeds: int = 10
    holdout_seeds: int = 20
    min_improvement: float = 0.01
    auc_tolerance: float = 0.02
    recovery_tolerance: float = 0.05
    fp_cap: float = 0.05
    n_boot: int = 2000


def panel_seeds(cfg: HarnessConfig, holdout: bool) -> List[int]:
    n = cfg.holdout_seeds if holdout else cfg.dev_seeds
    if n < 1:
        raise ValueError(f"{'holdout' if holdout else 'dev'} seed count must be >= 1, got {n}")
    if holdout:
        return [HOLDOUT_SEED_BASE + i for i in range(cfg.holdout_seeds)]
    return list(range(cfg.dev_seeds))


def build_panel(cells: List[Cell], seeds: List[int]) -> List[Tuple[str, GraphSample]]:
    """Generate every (cell, seed) sample once so both detectors see the
    identical graphs."""
    return [(name, gen(seed=s, **params)) for name, gen, params in cells for s in seeds]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class SampleScore:
    cell: str
    seed: int
    recovery: float
    recovery_disjoint: float
    auc: float
    tpr_min: float
    fp_rate: float
    precision: float
    n_clusters: int
    error: Optional[str] = None


def score_sample(det: Detector, cell: str, s: GraphSample) -> SampleScore:
    """Score one detector on one sample. Exceptions score as failure, not NaN,
    so a crashing candidate cannot drop its hard samples from the average."""
    try:
        out = det(s)
    except Exception as exc:  # noqa: BLE001 — any detector failure is a score
        return SampleScore(cell, s.seed, recovery=0.0, recovery_disjoint=0.0, auc=0.5,
                           tpr_min=0.0 if s.planted else float("nan"),
                           fp_rate=1.0, precision=0.0, n_clusters=0,
                           error=f"{type(exc).__name__}: {exc}")
    gt = generative_truth(s)
    gt_disjoint = s.planted_groups_disjoint
    negatives = [n for n in s.nodes if n not in s.planted]
    fp = sum(1 for n in negatives if out.native_flags.get(n, False))
    prec = precision_recall_f1(out.native_flags, s.planted, s.nodes)[0]
    return SampleScore(
        cell=cell, seed=s.seed,
        recovery=hungarian_recovery(out.clusters, gt) if gt else float("nan"),
        recovery_disjoint=(hungarian_recovery(out.clusters, gt_disjoint)
                           if gt_disjoint else float("nan")),
        auc=roc_auc(out.scores, s.planted, s.nodes),
        tpr_min=per_coalition_tpr(out.clusters, gt)[1] if gt else float("nan"),
        fp_rate=fp / len(negatives) if negatives else 0.0,
        precision=prec,
        n_clusters=len(out.clusters),
    )


def _mean(xs: List[float]) -> float:
    clean = [x for x in xs if not math.isnan(x)]
    return sum(clean) / len(clean) if clean else float("nan")


@dataclass
class PanelScores:
    recovery: List[SampleScore] = field(default_factory=list)
    single: List[SampleScore] = field(default_factory=list)
    null: List[SampleScore] = field(default_factory=list)

    @property
    def errors(self) -> List[str]:
        return [f"{x.cell}/seed{x.seed}: {x.error}"
                for x in self.recovery + self.single + self.null if x.error]

    def summary(self) -> Dict[str, Any]:
        rec = self.recovery
        per_cell: Dict[str, Dict[str, float]] = {}
        for cell in dict.fromkeys(x.cell for x in rec + self.single + self.null):
            xs = [x for x in rec + self.single + self.null if x.cell == cell]
            per_cell[cell] = {
                "recovery": _mean([x.recovery for x in xs]),
                "auc": _mean([x.auc for x in xs]),
                "tpr_min": _mean([x.tpr_min for x in xs]),
                "fp_rate": _mean([x.fp_rate for x in xs]),
                "n_clusters": _mean([float(x.n_clusters) for x in xs]),
            }
        return {
            "primary_recovery": _mean([x.recovery for x in rec]),
            "recovery_disjoint": _mean([x.recovery_disjoint for x in rec]),
            "overlap_auc": _mean([x.auc for x in rec]),
            "overlap_precision": _mean([x.precision for x in rec]),
            "tpr_min_at_ov40": _mean([x.tpr_min for x in rec
                                      if x.cell.endswith("k3_s5_ov40")]),
            "single_coalition_recovery": _mean([x.recovery for x in self.single]),
            "single_coalition_auc": _mean([x.auc for x in self.single]),
            "null_fp_rate": _mean([x.fp_rate for x in self.null]),
            "n_errors": len(self.errors),
            "per_cell": per_cell,
        }


def score_panel(det: Detector, panels: Dict[str, List[Tuple[str, GraphSample]]]) -> PanelScores:
    return PanelScores(
        recovery=[score_sample(det, c, s) for c, s in panels["recovery"]],
        single=[score_sample(det, c, s) for c, s in panels["single"]],
        null=[score_sample(det, c, s) for c, s in panels["null"]],
    )


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------


@dataclass
class Guardrail:
    name: str
    candidate: float
    baseline: float
    limit: float
    passed: bool
    rule: str


def evaluate(cand: PanelScores, base: PanelScores, cfg: HarnessConfig) -> Dict[str, Any]:
    cs, bs = cand.summary(), base.summary()
    # Cells reuse each seed (and its rng draws), so per-sample differences are
    # not independent across cells: resample seeds as blocks, using each
    # seed's mean difference over the recovery cells.
    by_seed: Dict[int, List[float]] = {}
    for c, b in zip(cand.recovery, base.recovery, strict=True):
        by_seed.setdefault(c.seed, []).append(c.recovery - b.recovery)
    diffs = [sum(v) / len(v) for _, v in sorted(by_seed.items())]
    lo, hi = bootstrap_ci(diffs, n=cfg.n_boot, seed=7)
    delta = cs["primary_recovery"] - bs["primary_recovery"]

    def floor(metric: str, tol: float) -> Guardrail:
        limit = bs[metric] - tol
        return Guardrail(metric, cs[metric], bs[metric], limit,
                         cs[metric] >= limit, f">= baseline - {tol}")

    fp_limit = max(bs["null_fp_rate"], cfg.fp_cap)
    per_null = [
        Guardrail(f"null_fp:{cell}", cs["per_cell"][cell]["fp_rate"],
                  bs["per_cell"][cell]["fp_rate"],
                  max(bs["per_cell"][cell]["fp_rate"], cfg.fp_cap),
                  cs["per_cell"][cell]["fp_rate"]
                  <= max(bs["per_cell"][cell]["fp_rate"], cfg.fp_cap),
                  f"<= max(baseline, {cfg.fp_cap})")
        for cell in dict.fromkeys(x.cell for x in cand.null)
    ]
    guards = per_null + [
        floor("overlap_auc", cfg.auc_tolerance),
        floor("single_coalition_recovery", cfg.recovery_tolerance),
        floor("single_coalition_auc", cfg.auc_tolerance),
        Guardrail("null_fp_rate", cs["null_fp_rate"], bs["null_fp_rate"],
                  fp_limit, cs["null_fp_rate"] <= fp_limit,
                  f"<= max(baseline, {cfg.fp_cap})"),
        Guardrail("errors", float(cs["n_errors"]), float(bs["n_errors"]), 0.0,
                  cs["n_errors"] == 0, "== 0"),
        # a crashing baseline scores recovery 0 / FP 1.0, which would make any
        # candidate look like an improvement and loosen the FP limits
        Guardrail("baseline_errors", float(bs["n_errors"]), float(bs["n_errors"]), 0.0,
                  bs["n_errors"] == 0, "== 0"),
    ]
    improved = delta >= cfg.min_improvement and lo > 0.0
    reasons = []
    if delta < cfg.min_improvement:
        reasons.append(f"delta {delta:+.4f} < min_improvement {cfg.min_improvement}")
    if lo <= 0.0:
        reasons.append(f"paired 95% CI [{lo:+.4f}, {hi:+.4f}] includes 0")
    reasons += [f"guardrail {g.name}: {g.candidate:.4f} fails {g.rule} "
                f"(limit {g.limit:.4f})" for g in guards if not g.passed]
    return {
        "verdict": "ACCEPT" if improved and all(g.passed for g in guards) else "REJECT",
        "delta_recovery": delta,
        "delta_ci95": [lo, hi],
        "reasons": reasons,
        "guardrails": [asdict(g) for g in guards],
        "candidate": cs,
        "baseline": bs,
        "candidate_errors": cand.errors[:20],
    }


# ---------------------------------------------------------------------------
# Detector loading, ledger, CLI
# ---------------------------------------------------------------------------


def load_detector(spec: str) -> Detector:
    """Resolve a built-in name, ``module:func``, ``file.py:func``, or
    ``git:<rev>:<file.py>:<func>`` (the file as committed at ``rev`` — use
    this to make the last accepted commit the baseline for the next step)."""
    if spec in gsr.DETECTORS:
        return gsr.DETECTORS[spec]
    if spec.startswith("git:"):
        try:
            _, rev, rel, func = spec.split(":", 3)
        except ValueError:
            raise ValueError(f"{spec!r}: expected git:<rev>:<file.py>:<func>") from None
        proc = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=_REPO_ROOT,
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise ValueError(f"{spec!r}: {proc.stderr.strip()}")
        module = types.ModuleType(f"_git_{rev.replace('~', '_').replace('^', '_')}_{Path(rel).stem}")
        module.__file__ = str(_REPO_ROOT / rel)
        sys.modules[module.__name__] = module  # dataclasses resolve via sys.modules
        exec(compile(proc.stdout, f"{rev}:{rel}", "exec"), module.__dict__)  # noqa: S102
        det = getattr(module, func, None)
        if not callable(det):
            raise ValueError(f"{spec!r}: {func!r} is not a callable at {rev}:{rel}")
        return det  # type: ignore[no-any-return]
    if ":" not in spec:
        raise ValueError(f"unknown detector {spec!r}: use a built-in name "
                         f"({', '.join(gsr.DETECTORS)}), module:func or file.py:func")
    target, func = spec.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target).resolve()
        mod_spec = importlib.util.spec_from_file_location(f"_candidate_{path.stem}", path)
        if mod_spec is None or mod_spec.loader is None:
            raise ValueError(f"cannot import {path}")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_spec.name] = module  # dataclasses resolve via sys.modules
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    det = getattr(module, func, None)
    if not callable(det):
        raise ValueError(f"{spec!r}: {func!r} is not a callable in {target}")
    return det  # type: ignore[no-any-return]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def prior_holdout_looks(ledger: Path) -> int:
    if not ledger.exists():
        return 0
    n = 0
    for line in ledger.read_text().splitlines():
        try:
            n += bool(json.loads(line).get("holdout"))
        except json.JSONDecodeError:
            continue
    return n


def append_ledger(ledger: Path, record: Dict[str, Any]) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def run(candidate: str, baseline: str, cfg: HarnessConfig, *,
        holdout: bool = False, panel: str = "default") -> Dict[str, Any]:
    cand_det, base_det = load_detector(candidate), load_detector(baseline)
    seeds = panel_seeds(cfg, holdout)
    panels = {
        "recovery": build_panel(PANELS[panel], seeds),
        "single": build_panel(SINGLE_COALITION_CELLS, seeds),
        "null": build_panel(NULL_CELLS, seeds),
    }
    t0 = time.time()
    cand = score_panel(cand_det, panels)
    t_cand = time.time() - t0
    base = score_panel(base_det, panels)
    result = evaluate(cand, base, cfg)
    result.update({
        "ts": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "candidate_spec": candidate,
        "baseline_spec": baseline,
        "holdout": holdout,
        "seeds": [seeds[0], seeds[-1]],
        "config": asdict(cfg),
        "metric_version": METRIC_VERSION,
        "panel": panel,
        "candidate_seconds": round(t_cand, 2),
    })
    return result


def format_report(r: Dict[str, Any], holdout_looks: int) -> str:
    c, b = r["candidate"], r["baseline"]
    panel = "HOLDOUT" if r["holdout"] else "dev"
    if r.get("panel", "default") != "default":
        panel = f"{r['panel']} {panel}"
    lines = [
        f"coalition recovery harness — {panel} panel, seeds {r['seeds'][0]}..{r['seeds'][1]}",
        f"candidate: {r['candidate_spec']}   baseline: {r['baseline_spec']}",
        "",
        f"{'metric':<28}{'candidate':>11}{'baseline':>11}",
    ]
    for key in ("primary_recovery", "recovery_disjoint", "tpr_min_at_ov40", "overlap_auc",
                "overlap_precision", "single_coalition_recovery",
                "single_coalition_auc", "null_fp_rate"):
        lines.append(f"{key:<28}{c[key]:>11.4f}{b[key]:>11.4f}")
    lo, hi = r["delta_ci95"]
    lines += ["", f"delta recovery {r['delta_recovery']:+.4f}  paired 95% CI [{lo:+.4f}, {hi:+.4f}]",
              "", "per-cell (candidate):"]
    for cell, m in c["per_cell"].items():
        lines.append(f"  {cell:<28} rec={m['recovery']:.3f} auc={m['auc']:.3f} "
                     f"fp={m['fp_rate']:.3f} clusters={m['n_clusters']:.1f}")
    lines += ["", f"VERDICT: {r['verdict']}"]
    lines += [f"  - {why}" for why in r["reasons"]]
    if r["candidate_errors"]:
        lines += ["", "candidate errors (first 20):"] + [f"  {e}" for e in r["candidate_errors"]]
    if r["holdout"]:
        lines += ["", f"holdout looks recorded in ledger (including this one): {holdout_looks}"]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True, help="detector spec to evaluate")
    ap.add_argument("--baseline", default="graph_structural_temporal",
                    help="detector spec to beat (default: graph_structural_temporal)")
    ap.add_argument("--holdout", action="store_true",
                    help="score the holdout panel instead of dev (recorded in ledger)")
    ap.add_argument("--panel", choices=sorted(PANELS), default="default",
                    help="recovery cells to score: the pre-registered default, or the "
                         "hardened cells (recorded in the ledger; not comparable)")
    ap.add_argument("--dev-seeds", type=int, default=HarnessConfig.dev_seeds)
    ap.add_argument("--holdout-seeds", type=int, default=HarnessConfig.holdout_seeds)
    ap.add_argument("--min-improvement", type=float, default=HarnessConfig.min_improvement)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--no-ledger", action="store_true", help="do not append to the ledger")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)
    if args.holdout and args.no_ledger:
        print("error: --holdout requires the ledger: every holdout look must be "
              "recorded", file=sys.stderr)
        return 2

    cfg = HarnessConfig(dev_seeds=args.dev_seeds, holdout_seeds=args.holdout_seeds,
                        min_improvement=args.min_improvement)
    try:
        panel_seeds(cfg, args.holdout)
        result = run(args.candidate, args.baseline, cfg, holdout=args.holdout,
                     panel=args.panel)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    looks = prior_holdout_looks(args.ledger) + int(args.holdout)
    if not args.no_ledger:
        append_ledger(args.ledger, result)
    print(json.dumps(result, indent=2, default=str) if args.json
          else format_report(result, looks))
    return 0 if result["verdict"] == "ACCEPT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
