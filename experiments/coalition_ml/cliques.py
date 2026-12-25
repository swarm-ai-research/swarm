"""Budgeted clique candidates, shared by the lite and heavy detectors.

A graph on n nodes can have 3^(n/3) maximal cliques, so the limits have to
apply while searching, not to a finished list. Each connected component gets
its own budget: many small coalitions must not use up each other's.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Set, Tuple

import numpy as np

MAX_STEPS = 5000  # search-tree nodes visited per component


def components(adj: Dict[int, Set[int]]) -> List[Set[int]]:
    out: List[Set[int]] = []
    seen: Set[int] = set()
    for x in sorted(adj):
        if x in seen:
            continue
        comp: Set[int] = set()
        stack = [x]
        while stack:
            z = stack.pop()
            if z not in comp:
                comp.add(z)
                stack.extend(adj[z] - comp)
        seen |= comp
        out.append(comp)
    return out


def _search(adj: Dict[int, Set[int]], nodes: Set[int], min_size: int,
            max_out: int, max_steps: int) -> Tuple[List[Set[int]], bool]:
    """Bron-Kerbosch with pivoting; returns (cliques, search completed)."""
    out: List[Set[int]] = []
    steps = 0

    def bk(r: Set[int], p: Set[int], x: Set[int]) -> Iterator[Set[int]]:
        nonlocal steps
        steps += 1
        if not p and not x:
            if len(r) >= min_size:
                yield r
            return
        pivot = max(sorted(p | x), key=lambda z: len(adj[z] & p))
        for v in sorted(p - adj[pivot]):
            if steps >= max_steps:
                return
            yield from bk(r | {v}, p & adj[v], x & adj[v])
            p = p - {v}
            x = x | {v}

    for c in bk(set(), set(nodes), set()):
        if len(out) >= max_out:
            return out, False
        out.append(c)
    return out, steps < max_steps


def _greedy(adj: Dict[int, Set[int]], pmat: np.ndarray, seed: int) -> Set[int]:
    """Grow one clique from ``seed``, strongest mean link first."""
    c, cand = {seed}, set(adj[seed])
    while cand:
        idx = sorted(c)
        v = max(sorted(cand), key=lambda z: float(pmat[z, idx].mean()))
        c.add(v)
        cand &= adj[v]
    return c


def component_cliques(adj: Dict[int, Set[int]], comp: Set[int], pmat: np.ndarray,
                      max_out: int, min_size: int = 3,
                      max_steps: int = MAX_STEPS) -> List[Set[int]]:
    """Maximal cliques of one component, at most ``max_out`` from the search.

    A search cut short has only seen one corner of the component, so it is
    topped up with one greedy clique per node: every node stays reachable, at
    a cost linear in the number of nodes.
    """
    found, complete = _search(adj, comp, min_size, max_out, max_steps)
    if not complete:
        have = {frozenset(c) for c in found}
        for x in sorted(comp):
            c = _greedy(adj, pmat, x)
            if len(c) >= min_size and frozenset(c) not in have:
                have.add(frozenset(c))
                found.append(c)
    return found
