"""Peel-and-split multi-coalition detector (hill-climb candidate).

Scored by ``experiments/coalition_recovery_harness.py``.

Idea
----
Per-pair evidence is weak (a coalition pair carries ~1-2 interactions where
~0.2 are expected), but *group* evidence is strong: a 5-member coalition
packs ~17 interactions into pairs where ~2 are expected. So the unit of
evidence is a node set S, scored by the Poisson upper tail of its observed
internal interaction count O(S) against the expectation E(S) under an
activity-preserving (configuration-model) null::

    lambda_uv = d_u * d_v / (2m)        E(S) = sum_{u<v in S} lambda_uv
    sig(S)    = -log P(Poisson(E(S)) >= O(S))

The activity correction is what keeps busy honest hubs from looking like a
coalition: their pairwise traffic is high but so is its expectation.

1. **Grow** — from every node, greedily add the node that most increases
   sig(S) until no addition helps.
2. **Peel** — drop any member whose removal increases sig(S); repeat.
3. **Split** — select candidates in descending sig, skipping any that
   overlap an already-selected one, so two coalitions chained by a shared
   member come out as two clusters instead of one blob.

A cluster is reported if it has >= ``min_size`` members and
sig >= ``threshold``; the threshold absorbs the multiple testing implicit in
searching over node sets.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from experiments.graph_structural_roc import DetectorOutput, GraphSample


def _neg_log_tail(k: int, lam: float) -> float:
    """-ln P(Poisson(lam) >= k) for k > lam, summed in log space (no scipy)."""
    log_term = -lam + k * math.log(lam) - math.lgamma(k + 1)
    total, term, j = 1.0, 1.0, k
    while term > 1e-12 * total:
        j += 1
        term *= lam / j
        total += term
    return -(log_term + math.log(total))


THRESHOLD = 12.0  # -ln p; dev grid R∈{2,3,4} x T∈{6..14}: lowest T with null FP < 0.05
MIN_SIZE = 3
MIN_RATIO = 3.0  # per-member observed/expected floor
NULL_DRAWS = 3  # degree-preserving rewirings used to calibrate the threshold
PROFILE_COS = 0.75  # sybil branch: cosine floor for "same counterparty profile"
PROFILE_SUPPORT = 4  # sybil branch: min distinct counterparties per member


def _pair_counts(pairs: List[Tuple[str, str]]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], float]:
    w: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    deg: Dict[str, float] = defaultdict(float)
    for u, v in pairs:
        if u == v:
            continue
        w[u][v] += 1.0
        w[v][u] += 1.0
        deg[u] += 1.0
        deg[v] += 1.0
    two_m = sum(deg.values())
    return w, deg, two_m


class _Scorer:
    def __init__(self, nodes: List[str], pairs: List[Tuple[str, str]],
                 deg_cap: Optional[float] = None) -> None:
        self.w, self.deg, self.two_m = _pair_counts(pairs)
        self.nodes = [n for n in nodes if self.deg.get(n, 0) > 0]
        if deg_cap is not None:
            # expectation side only: a pair contributes <= deg_cap to each
            # endpoint's activity, so repeated coalition traffic cannot
            # inflate its own members' expected counts
            self.set_background({u: sum(min(x, deg_cap) for x in nb.values())
                                 for u, nb in self.w.items()})

    def set_background(self, deg: Dict[str, float]) -> None:
        self.deg = defaultdict(float, deg)
        self.two_m = sum(self.deg.values())

    @classmethod
    def from_sample(cls, s: GraphSample, deg_cap: Optional[float] = None) -> "_Scorer":
        return cls(s.nodes, [(ix.initiator, ix.counterparty) for ix in s.interactions],
                   deg_cap)

    def set_sig(self, members: FrozenSet[str]) -> float:
        ms = sorted(members)
        o = e = 0.0
        for i, u in enumerate(ms):
            for v in ms[i + 1:]:
                o += self.w.get(u, {}).get(v, 0.0)
                e += self.lam(u, v)
        return self.sig(o, e)

    def max_spurious(self, min_ratio: float, min_size: int,
                     link_frac: float = 0.0) -> float:
        best = 0.0
        for n in self.nodes:
            members, sg = self.grow_peel(n, min_ratio, link_frac)
            if len(members) >= min_size:
                best = max(best, sg)
        return best

    def lam(self, u: str, v: str) -> float:
        return self.deg[u] * self.deg[v] / self.two_m if self.two_m else 0.0

    @staticmethod
    def sig(obs: float, exp: float) -> float:
        if obs <= exp or exp <= 0:
            return 0.0
        return _neg_log_tail(int(round(obs)), exp)

    def contrib(self, v: str, members: Set[str]) -> Tuple[float, float]:
        wv = self.w.get(v, {})
        o = sum(wv.get(u, 0.0) for u in members)
        e = sum(self.lam(u, v) for u in members)
        return o, e

    def ratio(self, v: str, members: Set[str]) -> float:
        o, e = self.contrib(v, members)
        return o / e if e > 0 else 0.0

    def links(self, v: str, members: Set[str]) -> int:
        wv = self.w.get(v, {})
        return sum(1 for u in members if u in wv)

    def grow_peel(self, seed: str, min_ratio: float,
                  link_frac: float = 0.0) -> Tuple[FrozenSet[str], float]:
        members: Set[str] = {seed}
        obs = exp = 0.0
        best = 0.0
        while True:
            frontier = {n for u in members for n in self.w.get(u, {})} - members
            pick, pick_sig, pick_oe = None, best, (0.0, 0.0)
            for v in sorted(frontier):
                o, e = self.contrib(v, members)
                # density rule: a joiner must itself carry >= min_ratio excess
                if e <= 0 or o / e < min_ratio:
                    continue
                # link rule: coalitions are near-cliques, hub stars are not —
                # a joiner must touch >= link_frac of the current members
                if self.links(v, members) < link_frac * len(members):
                    continue
                sg = self.sig(obs + o, exp + e)
                if sg > pick_sig:
                    pick, pick_sig, pick_oe = v, sg, (o, e)
            if pick is None:
                break
            members.add(pick)
            obs += pick_oe[0]
            exp += pick_oe[1]
            best = pick_sig
        # peel: drop the weakest member while it is below the density rule
        # or while dropping it raises significance
        while len(members) > 2:
            weakest = min(sorted(members), key=lambda v: self.ratio(v, members - {v}))
            rest = members - {weakest}
            o, e = self.contrib(weakest, rest)
            sg = self.sig(obs - o, exp - e)
            loose = min(sorted(members), key=lambda v: self.links(v, members - {v}))
            if self.links(loose, members - {loose}) < link_frac * (len(members) - 1):
                weakest, rest = loose, members - {loose}
                o, e = self.contrib(weakest, rest)
                sg = self.sig(obs - o, exp - e)
                members, obs, exp, best = rest, obs - o, exp - e, sg
                continue
            if self.ratio(weakest, rest) < min_ratio or sg > best:
                members, obs, exp, best = rest, obs - o, exp - e, sg
            else:
                break
        return frozenset(members), best


def _profile_clusters(sc: "_Scorer", nodes: List[str], cos_floor: float,
                      support: int) -> Tuple[Dict[str, float], List[Set[str]]]:
    """Sybil branch: groups that share a counterparty profile.

    Sybils need not interact with each other, so the edge-excess search is
    blind to them (it finds their *targets* instead). Here each node's
    profile is its interaction vector with counterparties downweighted by
    sqrt(activity) — sharing a hub is cheap evidence, sharing obscure
    counterparties is not — and a cluster is a near-clique (each member
    similar to >= 75% of the others) of >= 3 nodes, each with >= ``support``
    distinct counterparties so that one shared neighbour cannot produce
    cosine 1.0.

    Returns (per-node score = 2nd-highest cosine to an eligible peer, clusters).
    """
    eligible = [u for u in nodes if len(sc.w.get(u, {})) >= support]
    vec = {u: {v: x / math.sqrt(sc.deg[v]) for v, x in sc.w[u].items()} for u in eligible}
    nrm = {u: math.sqrt(sum(x * x for x in vec[u].values())) or 1.0 for u in eligible}
    sim: Dict[str, Dict[str, float]] = defaultdict(dict)
    for i, u in enumerate(eligible):
        for v in eligible[i + 1:]:
            c = sum(x * vec[v].get(k, 0.0) for k, x in vec[u].items()) / (nrm[u] * nrm[v])
            sim[u][v] = sim[v][u] = c
    score = {}
    for u in eligible:
        top = sorted(sim[u].values(), reverse=True)
        score[u] = top[1] if len(top) > 1 else 0.0
    adj = {u: {v for v, c in sim[u].items() if c >= cos_floor} for u in eligible}
    clusters: List[Set[str]] = []
    seen: Set[str] = set()
    for u in sorted(eligible):
        if u in seen or not adj[u]:
            continue
        comp, stack = set(), [u]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            stack.extend(adj[x] - comp)
        seen |= comp
        while len(comp) >= 3:
            weakest = min(sorted(comp), key=lambda x: len(adj[x] & comp))
            if len(adj[weakest] & comp) >= 0.75 * (len(comp) - 1):
                break
            comp.discard(weakest)
        if len(comp) >= 3:
            clusters.append(comp)
    return score, clusters


def _maximal_cliques(adj: Dict[str, Set[str]], nodes: Set[str]) -> List[Set[str]]:
    """Bron-Kerbosch with pivoting on the subgraph induced by ``nodes``."""
    out: List[Set[str]] = []

    def bk(r: Set[str], p: Set[str], x: Set[str]) -> None:
        if not p and not x:
            out.append(r)
            return
        pivot = max(sorted(p | x), key=lambda u: len(adj[u] & p))
        for v in sorted(p - adj[pivot]):
            bk(r | {v}, p & adj[v], x & adj[v])
            p = p - {v}
            x = x | {v}

    bk(set(), set(nodes), set())
    return out


def clique_split(sc: "_Scorer", cluster: Set[str], min_size: int) -> List[Set[str]]:
    """Split a cluster into its near-clique coalitions (overlap allowed).

    Coalition pairs almost always interact at least once (undirected
    presence ~0.98 at the generators' 0.85 per-direction density) while
    background pairs mostly do not, so coalitions are near-cliques of the
    W >= 1 graph. Maximal cliques inside the cluster are merged while two
    differ by at most one member on the smaller side (a missing edge
    fragments one coalition into overlapping cliques); what remains are
    distinct coalitions, which may share members. The split is used only if
    it yields >= 2 groups that cover >= 90% of the cluster; otherwise the
    cluster is kept whole (e.g. sparse threshold-dancing cores).
    """
    adj = {u: {v for v in sc.w.get(u, {}) if v in cluster} for u in cluster}
    cliques = [c for c in _maximal_cliques(adj, cluster) if len(c) >= min_size]
    merged = True
    while merged:
        merged = False
        cliques.sort(key=lambda c: (-len(c), sorted(c)))
        for i in range(len(cliques)):
            for j in range(i + 1, len(cliques)):
                a, b = cliques[i], cliques[j]
                if len(a & b) >= min(len(a), len(b)) - 1:
                    cliques[i] = a | b
                    del cliques[j]
                    merged = True
                    break
            if merged:
                break
    covered = set().union(*cliques) if cliques else set()
    if len(cliques) >= 2 and len(covered) >= 0.9 * len(cluster):
        return cliques
    return [cluster]


def _loop_free_shuffle(src: List[str], dst: List[str],
                       rng: random.Random) -> List[str]:
    """Shuffle counterparty stubs, then repair self-loops by swapping with
    another position whose swap creates no new loop. Every swap permutes
    ``dst``, so each node keeps exactly its in- and out-activity (dropping
    loops instead would shave activity off hubs, which collide most)."""
    perm = dst[:]
    rng.shuffle(perm)
    n = len(perm)
    for i in range(n):
        tries = 0
        while src[i] == perm[i] and tries < 10 * n:
            j = rng.randrange(n)
            if src[i] != perm[j] and src[j] != perm[i]:
                perm[i], perm[j] = perm[j], perm[i]
            tries += 1
    return perm


def null_threshold(s: GraphSample, min_ratio: float, min_size: int,
                   draws: int, deg_cap: Optional[float] = None,
                   link_frac: float = 0.0) -> float:
    """Best structural significance the search finds on degree-preserving
    rewirings of this graph (counterparty stubs shuffled, so every node keeps
    its in/out activity but coalition structure is destroyed). Searching
    over node sets inflates the maximum, and the inflation grows with graph
    size and activity skew; calibrating on the graph's own rewirings scales
    the threshold with both instead of fixing it from 50-agent graphs."""
    rng = random.Random(s.seed * 7919 + 17)
    src = [ix.initiator for ix in s.interactions if ix.initiator != ix.counterparty]
    dst = [ix.counterparty for ix in s.interactions if ix.initiator != ix.counterparty]
    best = 0.0
    for _ in range(draws):
        pairs = list(zip(src, _loop_free_shuffle(src, dst, rng), strict=True))
        best = max(best, _Scorer(s.nodes, pairs, deg_cap).max_spurious(min_ratio, min_size, link_frac))
    return best


_DEFAULT = object()
# Expectation side: each pair contributes <= DEG_CAP to an endpoint's
# activity. Shared coalition members' repeat traffic otherwise inflates their
# own expected counts (member ratios 2.5-2.9 < MIN_RATIO at 40% overlap).
DEG_CAP: Optional[float] = 1.0
# A member must interact with >= LINK_FRAC of the other members: coalitions
# are near-cliques, while the cap makes hub-centred stars look significant.
LINK_FRAC = 0.5
# With capped degrees, a cluster must also reach this significance under the
# full-activity expectation: groups of moderately active agents that route
# through big hubs look excessive once the hubs' repeat traffic is capped,
# but are explained by activity (heavy-tail null: full sig 4-10.5).
FULL_SIG_FLOOR = 12.0  # dev grid {0,8,10,12}: 10 passes at heavy-tail FP 0.037, 12 gives margin (0.010)


def _search(sc: _Scorer, min_ratio: float, link_frac: float) -> Dict[FrozenSet[str], float]:
    cands: Dict[FrozenSet[str], float] = {}
    for n in sc.nodes:
        members, sg = sc.grow_peel(n, min_ratio, link_frac)
        if len(members) >= 2:
            cands[members] = max(cands.get(members, 0.0), sg)
    return cands


def _select(cands: Dict[FrozenSet[str], float], threshold: float,
            min_size: int) -> List[Set[str]]:
    out: List[Set[str]] = []
    taken: Set[str] = set()
    for members, sg in sorted(cands.items(), key=lambda kv: (-kv[1], sorted(kv[0]))):
        if sg < threshold or len(members) < min_size or len(members - taken) < min_size:
            continue
        out.append(set(members))
        taken |= members
    return out


def detect(s: GraphSample, threshold: float = THRESHOLD,
           min_size: int = MIN_SIZE, min_ratio: Optional[float] = None,
           profile_cos: Optional[float] = None,
           split: bool = True, null_draws: Optional[int] = None,
           deg_cap: object = _DEFAULT,
           link_frac: Optional[float] = None,
           full_sig_floor: Optional[float] = None) -> DetectorOutput:
    if min_ratio is None:
        min_ratio = MIN_RATIO
    if deg_cap is _DEFAULT:
        deg_cap = DEG_CAP
    lf = LINK_FRAC if link_frac is None else link_frac
    sc = _Scorer.from_sample(s, deg_cap)  # type: ignore[arg-type]
    draws = NULL_DRAWS if null_draws is None else null_draws
    if draws > 0:
        threshold = max(threshold, null_threshold(
            s, min_ratio, min_size, draws, deg_cap, lf))  # type: ignore[arg-type]
    cands = _search(sc, min_ratio, lf)

    # node score: best significance of any candidate containing it
    node_sig: Dict[str, float] = dict.fromkeys(s.nodes, 0.0)
    for members, sg in cands.items():
        for u in members:
            node_sig[u] = max(node_sig[u], sg)
    scores = {n: v / (v + threshold) for n, v in node_sig.items()}

    clusters: List[Set[str]] = []
    taken: Set[str] = set()
    # sybil branch first: a shared-profile group explains its members' traffic
    # to their common targets, so the structural pass below must not claim
    # sybil+target bipartite sets ahead of it (profile uses full-activity
    # downweighting regardless of the cap)
    full = sc if deg_cap is None else _Scorer.from_sample(s)
    floor = FULL_SIG_FLOOR if full_sig_floor is None else full_sig_floor
    prof_sc = full
    prof_score, prof_clusters = _profile_clusters(
        prof_sc, prof_sc.nodes, PROFILE_COS if profile_cos is None else profile_cos,
        PROFILE_SUPPORT)
    for u, c in prof_score.items():
        # cosine at the floor maps to 0.5, i.e. the same level as a
        # structural candidate exactly at threshold
        scores[u] = max(scores[u], min(1.0, max(0.0, 0.5 + (c - PROFILE_COS))))
    for comp in prof_clusters:
        if len(comp) < min_size:
            continue
        clusters.append(set(comp))
        taken |= comp
    for members, sg in sorted(cands.items(), key=lambda kv: (-kv[1], sorted(kv[0]))):
        if sg < threshold or len(members) < min_size:
            continue
        # overlap is allowed (shared members are real), but a candidate must
        # bring >= min_size members no selected cluster has, so a middle
        # coalition chained to two found ones is not skipped while
        # re-discoveries of a found cluster still are
        if len(members - taken) < min_size:
            continue
        if floor > 0 and full.set_sig(members) < floor:
            continue
        groups = clique_split(sc, set(members), min_size) if split else [set(members)]
        clusters.extend(groups)
        # only nodes in a returned group count as flagged/selected
        for g_ in groups:
            taken |= g_
    flags = {n: n in taken for n in s.nodes}
    return DetectorOutput(scores=scores, native_flags=flags, clusters=clusters)
