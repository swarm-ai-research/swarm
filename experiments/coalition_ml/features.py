"""Feature engineering for the learned coalition detectors.

Information diet: **structure only** — who initiated an interaction with
whom, and how often. Node names, list order, ``p``, ``tau``, ``accepted``
and timestamps are never read: in the synthetic generators those carry
artefacts (name prefixes, coalition-only ``tau``, generation-order
timestamps) that a learned model would latch onto instead of the planted
structure. Nodes are randomly permuted before featurisation so positional
information cannot leak either.
"""

from __future__ import annotations

import random
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from experiments import coalition_peel_split as cps
from experiments.graph_structural_roc import GraphSample

NODE_BASE = [
    "out_deg", "in_deg", "out_cnt", "in_cnt", "mut", "rec_in", "rec_out",
    "rep_out", "rep_in", "out_deg_rel", "in_deg_rel", "io_ratio",
    "clust_u", "clust_m", "tri_m", "core_m", "core_u",
    "nb_in_recin", "nb_out_indeg", "nb_in_outdeg", "mut_nb_mut",
    "cos_out_1", "cos_out_2", "cos_out_n75", "cos_in_1", "cos_in_2",
    "in_from_mutual_frac", "excl_in", "eig1", "eig2", "eig3",
    "peel_score", "peel_in_cluster", "prof_score", "full_sig",
]
GRAPH_CTX = ["g_n", "g_density", "g_recip", "g_zero_in", "g_rep", "g_peel_thr"]
NODE_FEATS = (NODE_BASE + [f"mnb_mean_{f}" for f in NODE_BASE[:21]]
              + [f"unb_mean_{f}" for f in NODE_BASE[:21]] + GRAPH_CTX)

PAIR_FEATS = [
    "a_min", "a_max", "mutual", "edge", "cn_m", "cn_u", "jac_u", "jac_m",
    "aa_m", "cos_out", "cos_in", "lam", "excess", "same_peel", "same_prof",
    "cn_m_closed", "q_min", "q_max", "q_prod", "cn_q", "cn_q_frac",
    "deg_min", "deg_max", "recin_min", "recin_max", "clm_min", "clm_max",
    "cos1_min", "cos1_max", "excl_min", "excl_max", "tri_support",
] + GRAPH_CTX

CLUSTER_FEATS = [
    "size", "p_mean", "p_min", "p_med", "p_frac50", "q_mean", "q_min",
    "out_best", "out_n50", "dens_u", "dens_m", "cnt_in", "exp_in", "sig_cap",
    "sig_full", "is_peel", "is_prof", "n_src", "is_clique50", "n_super",
    "n_sub", "cut_ratio", "p_mean_w",
] + GRAPH_CTX


def _core_numbers(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    deg = adj.sum(1).astype(int)
    alive = np.ones(n, bool)
    core = np.zeros(n)
    k = 0
    for _ in range(n):
        idx = np.where(alive)[0]
        if not len(idx):
            break
        i = idx[np.argmin(deg[idx])]
        k = max(k, deg[i])
        core[i] = k
        alive[i] = False
        deg[adj[i] & alive] -= 1
    return core


def _cos(mat: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(mat, axis=1)
    nrm[nrm == 0] = 1.0
    c = (mat @ mat.T) / np.outer(nrm, nrm)
    np.fill_diagonal(c, 0.0)
    out: np.ndarray = c
    return out


class Graph:
    """Dense structural view of one sample plus everything derived from it."""

    def __init__(self, s: GraphSample, with_peel: bool = True) -> None:
        self.sample = s
        order = list(s.nodes)
        random.Random(s.seed * 31 + 5).shuffle(order)
        self.nodes = order
        self.idx = {n: i for i, n in enumerate(order)}
        n = len(order)
        self.n = n
        a = np.zeros((n, n))
        for ix in s.interactions:
            if ix.initiator != ix.counterparty:
                a[self.idx[ix.initiator], self.idx[ix.counterparty]] += 1
        self.a = a
        b = a > 0
        self.b = b
        self.u = b | b.T
        self.m = b & b.T
        self.peel_clusters: List[Set[str]] = []
        self.prof_clusters: List[Set[str]] = []
        self._node_feats(with_peel)

    # -- node level ---------------------------------------------------------
    def _node_feats(self, with_peel: bool) -> None:
        a, b, u, m, n = self.a, self.b, self.u, self.m, self.n
        uf, mf = u.astype(float), m.astype(float)
        out_deg, in_deg = b.sum(1), b.sum(0)
        out_cnt, in_cnt = a.sum(1), a.sum(0)
        mut = m.sum(1)
        sd = lambda x, y: np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)  # noqa: E731
        rec_in, rec_out = sd(mut.astype(float), in_deg), sd(mut.astype(float), out_deg)
        du, dm = u.sum(1), mut
        tri_u = np.einsum("ij,jk,ki->i", uf, uf, uf) / 2
        tri_m = np.einsum("ij,jk,ki->i", mf, mf, mf) / 2
        clust_u = sd(tri_u, du * (du - 1) / 2.0)
        clust_m = sd(tri_m, dm * (dm - 1) / 2.0)
        bf = b.astype(float)
        nb_in_recin = sd(bf.T @ rec_in, in_deg)          # mean rec_in of my in-nbrs
        nb_out_indeg = sd(bf @ in_deg.astype(float), out_deg)
        nb_in_outdeg = sd(bf.T @ out_deg.astype(float), in_deg)
        mut_nb_mut = sd(mf @ mut.astype(float), mut)
        w_in = 1.0 / np.sqrt(np.maximum(in_cnt + out_cnt, 1.0))
        self.cos_out = _cos(a * w_in[None, :])
        self.cos_in = _cos(a.T * w_in[None, :])
        so = np.sort(self.cos_out, axis=1)
        si = np.sort(self.cos_in, axis=1)
        # fraction of in-edges coming from nodes that I also send to
        in_from_mut = sd((a.T * m).sum(1), in_cnt)
        # in-neighbours that send to nobody outside my mutual neighbourhood
        excl = np.zeros(n)
        for i in range(n):
            src = np.where(b[:, i])[0]
            if len(src):
                hood = m[i].copy()
                hood[i] = True
                excl[i] = np.mean([(b[j] & ~hood).sum() == 0 for j in src])
        dn = np.sqrt(np.maximum(du, 1))
        lap = uf / np.outer(dn, dn)
        vals, vecs = np.linalg.eigh(lap)
        eig = np.abs(vecs[:, np.argsort(-np.abs(vals))[1:4]])
        if eig.shape[1] < 3:
            eig = np.pad(eig, ((0, 0), (0, 3 - eig.shape[1])))

        peel_score = np.zeros(n)
        peel_in = np.zeros(n)
        prof_score = np.zeros(n)
        full_sig = np.zeros(n)
        thr = 0.0
        self.scorer_cap: Optional[cps._Scorer] = None
        self.scorer_full: Optional[cps._Scorer] = None
        if with_peel:
            s = self.sample
            out = cps.detect(s)
            self.peel_clusters = [set(c) for c in out.clusters]
            for nme, v in out.scores.items():
                peel_score[self.idx[nme]] = v
            for nme, f in out.native_flags.items():
                peel_in[self.idx[nme]] = float(f)
            self.scorer_cap = cps._Scorer.from_sample(s, cps.DEG_CAP)
            self.scorer_full = cps._Scorer.from_sample(s)
            ps, pc = cps._profile_clusters(self.scorer_full, self.scorer_full.nodes,
                                           cps.PROFILE_COS, cps.PROFILE_SUPPORT)
            self.prof_clusters = [set(c) for c in pc]
            for nme, v in ps.items():
                prof_score[self.idx[nme]] = v
            for nme in self.scorer_full.nodes:
                members, sg = self.scorer_full.grow_peel(nme, cps.MIN_RATIO, cps.LINK_FRAC)
                for x in members:
                    full_sig[self.idx[x]] = max(full_sig[self.idx[x]], sg)
            thr = float(np.max(full_sig)) if n else 0.0

        base = np.column_stack([
            out_deg, in_deg, out_cnt, in_cnt, mut, rec_in, rec_out,
            sd(out_cnt, out_deg.astype(float)), sd(in_cnt, in_deg.astype(float)),
            out_deg / max(out_deg.mean(), 1e-9), in_deg / max(in_deg.mean(), 1e-9),
            (out_deg + 1.0) / (in_deg + 1.0),
            clust_u, clust_m, tri_m, _core_numbers(m), _core_numbers(u),
            nb_in_recin, nb_out_indeg, nb_in_outdeg, mut_nb_mut,
            so[:, -1], so[:, -2] if n > 1 else so[:, -1], (self.cos_out > 0.75).sum(1),
            si[:, -1], si[:, -2] if n > 1 else si[:, -1],
            in_from_mut, excl, eig[:, 0], eig[:, 1], eig[:, 2],
            peel_score, peel_in, prof_score, full_sig,
        ])
        agg = base[:, :21]
        mnb = sd(mf @ agg, np.maximum(mut, 0)[:, None].astype(float) * np.ones((1, 21)))
        unb = sd(uf @ agg, du[:, None].astype(float) * np.ones((1, 21)))
        tot = float(a.sum())
        n_dir = max(float(b.sum()), 1.0)
        self.ctx = np.array([
            n, float(b.sum()) / max(n * (n - 1), 1), float(m.sum()) / n_dir,
            float((in_deg == 0).mean()), tot / n_dir, thr,
        ])
        self.x_node = np.column_stack([base, mnb, unb, np.tile(self.ctx, (n, 1))])
        self.rec_in, self.clust_m, self.excl, self.du = rec_in, clust_m, excl, du

    def node_labels(self) -> np.ndarray:
        return np.array([float(nm in self.sample.planted) for nm in self.nodes])

    # -- pair level ---------------------------------------------------------
    def pair_index(self) -> Tuple[np.ndarray, np.ndarray]:
        """Candidate pairs: any structural hint that two nodes are related."""
        mf = self.m.astype(float)
        cand = self.u | (self.cos_out > 0.3) | ((mf @ mf) > 0)
        iu = np.triu_indices(self.n, 1)
        keep = cand[iu]
        return iu[0][keep], iu[1][keep]

    def pair_feats(self, i: np.ndarray, j: np.ndarray, q: np.ndarray) -> np.ndarray:
        a, u, m = self.a, self.u, self.m
        uf, mf = u.astype(float), m.astype(float)
        aij, aji = a[i, j], a[j, i]
        cn_m_mat, cn_u_mat = mf @ mf, uf @ uf
        du, dm = u.sum(1), m.sum(1)
        cn_m, cn_u = cn_m_mat[i, j], cn_u_mat[i, j]
        jac_u = cn_u / np.maximum(du[i] + du[j] - cn_u, 1)
        jac_m = cn_m / np.maximum(dm[i] + dm[j] - cn_m, 1)
        aa = (mf * (1.0 / np.log(np.maximum(dm, 2) + 1.0))[None, :]) @ mf
        deg = a.sum(1) + a.sum(0)
        lam = deg[i] * deg[j] / max(deg.sum(), 1.0)
        # common mutual neighbours that are themselves mutually linked
        tri_m = np.einsum("ij,jk,ki->i", mf, mf, mf) / 2
        closed = (mf * tri_m[None, :]) @ mf
        cn_q = (uf * q[None, :]) @ uf
        same_peel = np.zeros(len(i))
        same_prof = np.zeros(len(i))
        for clusters, arr in ((self.peel_clusters, same_peel), (self.prof_clusters, same_prof)):
            if clusters:
                memb = np.zeros((len(clusters), self.n), bool)
                for c, cl in enumerate(clusters):
                    memb[c, [self.idx[x] for x in cl]] = True
                arr[:] = (memb[:, i] & memb[:, j]).any(0)
        mm = lambda v: (np.minimum(v[i], v[j]), np.maximum(v[i], v[j]))  # noqa: E731
        cos1 = np.max(self.cos_out, axis=1)
        cols = [
            np.minimum(aij, aji), np.maximum(aij, aji), m[i, j], u[i, j],
            cn_m, cn_u, jac_u, jac_m, aa[i, j], self.cos_out[i, j],
            self.cos_in[i, j], lam, (aij + aji) / np.maximum(lam, 1e-9),
            same_peel, same_prof, closed[i, j],
            *mm(q), q[i] * q[j], cn_q[i, j], cn_q[i, j] / np.maximum(cn_u, 1),
            *mm(du.astype(float)), *mm(self.rec_in), *mm(self.clust_m),
            *mm(cos1), *mm(self.excl), cn_m * m[i, j],
        ]
        return np.column_stack(cols + [np.tile(self.ctx, (len(i), 1))])

    def pair_labels(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        groups = [g for g in self.sample.planted_groups if g]
        y = np.zeros(len(i))
        for g in groups:
            mem = np.zeros(self.n, bool)
            mem[[self.idx[x] for x in g]] = True
            y = np.maximum(y, mem[i] & mem[j])
        return y

    # -- cluster level ------------------------------------------------------
    def candidates(self, pmat: np.ndarray, q: np.ndarray,
                   max_cands: int = 400) -> Dict[FrozenSet[int], Set[str]]:
        """Candidate coalitions from several decoders, tagged by source."""
        cands: Dict[FrozenSet[int], Set[str]] = {}

        def add(members: Set[int], src: str) -> None:
            if len(members) >= 3:
                cands.setdefault(frozenset(members), set()).add(src)

        for t in (0.3, 0.5, 0.7):
            g = pmat > t
            active = set(np.where(g.any(1))[0].tolist())
            if not active or len(active) > 60:
                continue
            adj = {x: set(np.where(g[x])[0].tolist()) for x in active}
            # _maximal_cliques is annotated for node names but only needs hashables
            cliques: List[Set[int]] = [
                c for c in cps._maximal_cliques(adj, active)  # type: ignore[arg-type, misc]
                if len(c) >= 3]
            for c in cliques[:150]:
                add(set(c), f"clique{int(t * 10)}")
            # near-clique merge (a missing edge fragments one coalition)
            merged = [set(c) for c in cliques[:80]]
            changed = True
            while changed:
                changed = False
                merged.sort(key=lambda c: (-len(c), sorted(c)))
                for x in range(len(merged)):
                    for y in range(x + 1, len(merged)):
                        if len(merged[x] & merged[y]) >= min(len(merged[x]), len(merged[y])) - 1:
                            merged[x] = merged[x] | merged[y]
                            del merged[y]
                            changed = True
                            break
                    if changed:
                        break
            for c in merged:
                add(c, f"merge{int(t * 10)}")
            # connected components
            seen: Set[int] = set()
            for x in sorted(active):
                if x in seen:
                    continue
                comp, stack = set(), [x]
                while stack:
                    z = stack.pop()
                    if z not in comp:
                        comp.add(z)
                        stack.extend(adj[z] - comp)
                seen |= comp
                if len(comp) <= 12:
                    add(comp, f"comp{int(t * 10)}")
        # greedy expansion from each likely member: add nodes whose mean
        # pair-probability to the set stays high
        for x in np.where(q > 0.3)[0].tolist():
            for t in (0.4, 0.6):
                members = {int(x)}
                while len(members) < 12:
                    idx = sorted(members)
                    mean_p = pmat[:, idx].mean(1)
                    mean_p[idx] = -1
                    y = int(np.argmax(mean_p))
                    if mean_p[y] < t:
                        break
                    members.add(y)
                add(members, f"grow{int(t * 10)}")
        for cl in self.peel_clusters:
            add({self.idx[x] for x in cl}, "peel")
        for cl in self.prof_clusters:
            add({self.idx[x] for x in cl}, "prof")
        if len(cands) > max_cands:
            keys = sorted(cands, key=lambda c: -pmat[np.ix_(sorted(c), sorted(c))].mean())[:max_cands]
            cands = {k: cands[k] for k in keys}
        return cands

    def cluster_feats(self, cands: Dict[FrozenSet[int], Set[str]],
                      pmat: np.ndarray, q: np.ndarray) -> np.ndarray:
        keys = list(cands)
        rows = []
        clique50 = pmat > 0.5
        deg = self.a.sum(1) + self.a.sum(0)
        two_m = max(deg.sum(), 1.0)
        for c in keys:
            idx = sorted(c)
            k = len(idx)
            sub = pmat[np.ix_(idx, idx)]
            off = sub[np.triu_indices(k, 1)]
            mask = np.ones(self.n, bool)
            mask[idx] = False
            attach = pmat[np.ix_(np.where(mask)[0], idx)].mean(1) if mask.any() else np.zeros(1)
            npairs = k * (k - 1) / 2
            cnt_in = (self.a[np.ix_(idx, idx)]).sum()
            exp_in = (np.outer(deg[idx], deg[idx])[np.triu_indices(k, 1)]).sum() / two_m
            names = frozenset(self.nodes[x] for x in idx)
            sig_cap = self.scorer_cap.set_sig(names) if self.scorer_cap else 0.0
            sig_full = self.scorer_full.set_sig(names) if self.scorer_full else 0.0
            cut = self.a[idx][:, mask].sum() + self.a[mask][:, idx].sum()
            src = cands[c]
            w = np.outer(q[idx], q[idx])[np.triu_indices(k, 1)]
            rows.append([
                k, off.mean(), off.min(), np.median(off), (off > 0.5).mean(),
                q[idx].mean(), q[idx].min(), attach.max(), (attach > 0.5).sum(),
                self.u[np.ix_(idx, idx)].sum() / 2 / npairs,
                self.m[np.ix_(idx, idx)].sum() / 2 / npairs,
                cnt_in, exp_in, sig_cap, sig_full,
                float("peel" in src), float("prof" in src), len(src),
                float((clique50[np.ix_(idx, idx)].sum() == k * (k - 1))),
                sum(1 for o in keys if c < o), sum(1 for o in keys if o < c),
                cnt_in / max(cnt_in + cut, 1.0),
                float((off * w).sum() / max(w.sum(), 1e-9)),
            ])
        x = np.array(rows) if rows else np.zeros((0, len(CLUSTER_FEATS) - len(GRAPH_CTX)))
        return np.column_stack([x, np.tile(self.ctx, (len(keys), 1))]) if rows else np.zeros((0, len(CLUSTER_FEATS)))

    def cluster_labels(self, cands: Dict[FrozenSet[int], Set[str]]) -> np.ndarray:
        truth = [{self.idx[x] for x in g} for g in self.sample.planted_groups if g]
        out = []
        for c in cands:
            out.append(max((len(c & t) / len(c | t) for t in truth), default=0.0))
        return np.array(out)


def select(keys: List[FrozenSet[int]], score: np.ndarray, tau: float,
           nu: float) -> List[FrozenSet[int]]:
    """Greedy pick by predicted Jaccard with overlap-based suppression."""
    chosen: List[FrozenSet[int]] = []
    for k in np.argsort(-score):
        if score[k] < tau:
            break
        c = keys[k]
        if all(len(c & o) / len(c | o) < nu for o in chosen):
            chosen.append(c)
    return chosen
