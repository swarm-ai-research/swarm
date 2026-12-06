"""Lite coalition detector: the heavy stacked ensemble cut down >100x.

Same stages as ``heavy`` (node -> pair -> set) and the same structure-only
information diet, but:

* ~45 matrix features instead of ~150, none needing the peel-and-split
  search or its null rewirings (the bulk of heavy's feature time);
* each stage is one 16-unit MLP (~2k weights in total, stored as plain
  numbers in ``lite_weights.json``) instead of a 5-model ensemble (1.35M
  tree nodes / weights, 108 MB pickle);
* node and pair stages each run twice, the second pass reading the first
  pass's predictions over the neighbourhood (one round of message passing)
  — this replaces heavy's hand-built neighbour aggregates and stacking;
* runtime needs numpy only.

    python -m experiments.coalition_ml.lite --fit     # refit lite_weights.json
    python -m experiments.coalition_recovery_harness \\
        --candidate experiments/coalition_ml/lite.py:detect \\
        --baseline experiments/coalition_peel_split.py:detect
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from experiments.graph_structural_roc import DetectorOutput, GraphSample

NODE_F = ["rec_in", "rec_out", "clust_m", "clust_u", "cos2", "in_from_mut",
          "rep_out", "zero_in", "log_mut", "act_rel", "log_nonrec_in",
          "log_in", "rec_in_x_mut"]
# second node pass: the same features plus one round of message passing
NODE2_F = NODE_F + ["in_low", "in_high", "out_high", "mut_q", "cos_q", "q1"]
PAIR_F = ["mutual", "edge", "cn_m", "cn_q", "log_lam", "cos_out", "log_cnt",
          "q_min", "q_max", "edge_x_q", "mutual_x_q", "cos_x_q", "cos_noedge",
          "cn_q_frac", "excl_q_min", "excl_q_max", "common_mult", "recip0"]
# second pair pass: do the two nodes' likely partners coincide?
PAIR2_F = PAIR_F + ["p1", "support", "excl_min", "excl_max", "support_frac",
                    "mult_common"]
SET_F = ["size", "miss", "recip", "mult", "ext_max", "ext_half", "q_mean",
         "q_min", "p_mean", "p_min", "is_merge", "miss_x_size", "recip0",
         "mult_x_merge"]
STAGES = {"node": NODE_F, "node2": NODE2_F, "pair": PAIR_F, "pair2": PAIR2_F,
          "set": SET_F}

WEIGHTS_PATH = Path(__file__).with_name("lite_weights.json")
_W: Dict[str, Any] = {}


def weights() -> Dict[str, Any]:
    if not _W:
        raw = json.loads(WEIGHTS_PATH.read_text())
        _W.update({k: ({n: np.array(a) for n, a in v.items()} if isinstance(v, dict) else v)
                   for k, v in raw.items()})
    return _W


def _apply(st: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Standardise -> 16 ReLU units -> sigmoid."""
    h = np.maximum(((x - st["mu"]) / st["sd"]) @ st["w1"] + st["b1"], 0.0)
    return _sig(h @ st["w2"] + st["b2"])


MIN_SIZE = 3


def _sig(z: np.ndarray) -> np.ndarray:
    out: np.ndarray = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    return out


def _div(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)
    return out


class View:
    def __init__(self, s: GraphSample) -> None:
        order = list(s.nodes)
        random.Random(s.seed * 31 + 5).shuffle(order)  # no positional leak
        self.nodes = order
        idx = {n: i for i, n in enumerate(order)}
        n = self.n = len(order)
        a = np.zeros((n, n))
        for ix in s.interactions:
            if ix.initiator != ix.counterparty:
                a[idx[ix.initiator], idx[ix.counterparty]] += 1
        self.idx = idx
        b = a > 0
        self.a, self.u, self.m = a, (b | b.T).astype(float), (b & b.T).astype(float)
        u, m = self.u, self.m
        out_deg, in_deg, mut, du = b.sum(1) * 1.0, b.sum(0) * 1.0, m.sum(1), u.sum(1)
        tri_m = ((m @ m) * m).sum(1) / 2
        tri_u = ((u @ u) * u).sum(1) / 2
        act = a.sum(1) + a.sum(0)
        self.act = act
        prof = a / np.sqrt(np.maximum(act, 1.0))[None, :]
        nrm = np.linalg.norm(prof, axis=1)
        nrm[nrm == 0] = 1.0
        cos = (prof @ prof.T) / np.outer(nrm, nrm)
        np.fill_diagonal(cos, 0.0)
        self.cos = cos
        cos2 = np.sort(cos, axis=1)[:, -2] if n > 1 else np.zeros(n)
        self.x_node = np.column_stack([
            _div(mut, in_deg), _div(mut, out_deg),
            _div(tri_m, mut * (mut - 1) / 2), _div(tri_u, du * (du - 1) / 2),
            cos2, _div((a.T * m).sum(1), a.sum(0)), _div(a.sum(1), out_deg),
            (in_deg == 0) * 1.0, np.log1p(mut), act / max(act.mean(), 1e-9),
            np.log1p(in_deg - mut), np.log1p(in_deg),
            _div(mut, in_deg) * np.log1p(mut),
        ])
        self.b, self.in_deg, self.out_deg, self.mut = b * 1.0, in_deg, out_deg, mut

    def x_node2(self, q1: np.ndarray) -> np.ndarray:
        b, m = self.b, self.m
        return np.column_stack([
            self.x_node, np.log1p(b.T @ (1 - q1)), _div(b.T @ q1, self.in_deg),
            _div(b @ q1, self.out_deg), _div(m @ q1, self.mut),
            (self.cos * q1[None, :]).max(1), q1,
        ])

    def pairs(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sus = q > 0.1
        cand = (self.u > 0) | (self.cos > 0.3) | np.outer(sus, sus)
        i, j = np.triu_indices(self.n, 1)
        keep = cand[i, j]
        return i[keep], j[keep]

    def x_pair(self, i: np.ndarray, j: np.ndarray, q: np.ndarray) -> np.ndarray:
        lam = self.act[i] * self.act[j] / max(self.act.sum(), 1.0)
        qm = np.minimum(q[i], q[j])
        e, mu, co = self.u[i, j], self.m[i, j], self.cos[i, j]
        uq = self.u * q[None, :]
        cn_q = (uq @ self.u)[i, j]
        # suspicious partners one endpoint has and the other lacks: ~0 for two
        # members of one coalition, large for members of two overlapping ones
        dq = uq.sum(1)
        xi, xj = dq[i] - cn_q - e * q[j], dq[j] - cn_q - e * q[i]
        # interaction multiplicity among the shared partners: an overlap
        # region is driven by two coalitions, so its pairs interact twice over
        com = uq[i] * self.u[j]
        cnt = self.a + self.a.T
        cm = ((com @ cnt) * com).sum(1) / np.maximum(((com @ self.u) * com).sum(1), 1e-9)
        hi = q > 0.5
        conn0 = self.u[np.ix_(hi, hi)].sum()
        recip0 = self.m[np.ix_(hi, hi)].sum() / conn0 if conn0 else 0.0
        return np.column_stack([
            mu, e, (self.m @ self.m)[i, j], cn_q, np.log(np.maximum(lam, 1e-3)),
            co, np.log1p(self.a[i, j] + self.a[j, i]), qm, np.maximum(q[i], q[j]),
            e * qm, mu * qm, co * qm, co * (1 - e),
            cn_q / np.maximum((self.u @ self.u)[i, j], 1.0),
            np.minimum(xi, xj), np.maximum(xi, xj), cm, np.full(len(i), recip0),
        ])

    def x_pair2(self, x1: np.ndarray, i: np.ndarray, j: np.ndarray,
                p1: np.ndarray) -> np.ndarray:
        pm = np.zeros((self.n, self.n))
        pm[i, j] = p1
        pm[j, i] = p1
        sup = (pm @ pm)[i, j]
        tot = pm.sum(1)
        ei, ej = tot[i] - sup - p1, tot[j] - sup - p1
        cnt = self.a + self.a.T
        common_cnt = ((pm * cnt) @ pm + pm @ (pm * cnt))[i, j]
        return np.column_stack([
            x1, p1, sup, np.minimum(ei, ej), np.maximum(ei, ej),
            sup / (sup + np.minimum(ei, ej) + 1e-9),
            common_cnt / np.maximum(2 * sup, 1e-9),
        ])


def _cliques(adj: Dict[int, Set[int]]) -> List[Set[int]]:
    out: List[Set[int]] = []

    def bk(r: Set[int], p: Set[int], x: Set[int]) -> None:
        if not p and not x:
            if len(r) >= MIN_SIZE:
                out.append(r)
            return
        pivot = max(p | x, key=lambda z: len(adj[z] & p))
        for v in list(p - adj[pivot]):
            bk(r | {v}, p & adj[v], x & adj[v])
            p = p - {v}
            x = x | {v}

    bk(set(), set(adj), set())
    return out


SET_F = ["size", "miss", "recip", "mult", "ext_max", "ext_half", "q_mean",
         "q_min", "p_mean", "p_min", "is_merge", "miss_x_size", "recip0",
         "mult_x_merge"]


def candidates(pmat: np.ndarray, pair_t: float) -> Dict[frozenset, bool]:
    """Candidate coalitions: maximal cliques of the pair graph, plus unions
    of cliques that differ by one member (one missing edge — or two real
    coalitions sharing most members; the set stage decides which)."""
    g = pmat > pair_t
    active = np.where(g.any(1))[0]
    if not len(active) or len(active) > 60:
        return {}
    adj = {int(x): set(np.where(g[x])[0].tolist()) for x in active}
    cl = _cliques(adj)[:60]
    out: Dict[frozenset, bool] = {frozenset(c): False for c in cl}
    frontier = cl
    for _ in range(2):
        nxt = []
        for x in range(len(frontier)):
            for y in range(len(cl)):
                a, b = frontier[x], cl[y]
                if a != b and len(a & b) >= min(len(a), len(b)) - 1:
                    un = frozenset(a | b)
                    if un not in out and len(out) < 150:
                        out[un] = True
                        nxt.append(set(un))
        frontier = nxt
    return out


def x_set(v: "View", cands: Dict[frozenset, bool], q: np.ndarray,
          pmat: np.ndarray) -> np.ndarray:
    hi = q > 0.5
    conn0 = v.u[np.ix_(hi, hi)].sum()
    recip0 = v.m[np.ix_(hi, hi)].sum() / conn0 if conn0 else 0.0
    rows = []
    for c, is_merge in cands.items():
        idx = sorted(c)
        k = len(idx)
        sub = np.ix_(idx, idx)
        npair = k * (k - 1) / 2
        conn = v.u[sub].sum() / 2
        cnt = v.a[sub].sum()
        ndir = (v.a[sub] > 0).sum()
        ext = v.u[:, idx].sum(1) / k
        ext[idx] = 0
        off = pmat[sub][np.triu_indices(k, 1)]
        miss = 1 - conn / npair
        mult = float(cnt) / max(float(ndir), 1.0)
        rows.append([k, miss, v.m[sub].sum() / 2 / max(conn, 1), mult, ext.max(),
                     (ext >= 0.5).sum(), q[idx].mean(), q[idx].min(), off.mean(),
                     off.min(), float(is_merge), miss * k, recip0, mult * is_merge])
    return np.array(rows).reshape(len(rows), len(SET_F))


def select(keys: List[frozenset], score: np.ndarray, set_t: float,
           nu: float) -> List[frozenset]:
    chosen: List[frozenset] = []
    for k in np.argsort(-score):
        if score[k] < set_t:
            break
        if all(len(keys[k] & o) / len(keys[k] | o) < nu for o in chosen):
            chosen.append(keys[k])
    return chosen


def decode(v: "View", pmat: np.ndarray, q: np.ndarray, w: Dict[str, Any]) -> List[frozenset]:
    cands = candidates(pmat, w["pair_t"])
    if not cands:
        return []
    score = _apply(w["set"], x_set(v, cands, q, pmat))
    return select(list(cands), score, w["set_t"], w["nu"])


def node_probs(v: View, w: Dict[str, Any]) -> np.ndarray:
    return _apply(w["node2"], v.x_node2(_apply(w["node"], v.x_node)))


def predict(v: View, w: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    q = node_probs(v, w)
    i, j = v.pairs(q)
    x1 = v.x_pair(i, j, q)
    pp = _apply(w["pair2"], v.x_pair2(x1, i, j, _apply(w["pair"], x1)))
    pmat = np.zeros((v.n, v.n))
    pmat[i, j] = pp
    pmat[j, i] = pp
    return q, pmat


def detect(s: GraphSample) -> DetectorOutput:
    w = weights()
    v = View(s)
    q, pmat = predict(v, w)
    clusters = [{v.nodes[x] for x in c} for c in decode(v, pmat, q, w)]
    flagged = set().union(*clusters) if clusters else set()
    return DetectorOutput(
        scores={nm: float(q[k]) for k, nm in enumerate(v.nodes)},
        native_flags={nm: nm in flagged for nm in s.nodes},
        clusters=clusters,
    )


def _fit_stage(x: np.ndarray, y: np.ndarray, soft: bool = False,
               max_rows: int = 400_000) -> Dict[str, np.ndarray]:
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    if len(x) > max_rows:
        sub = np.random.default_rng(0).choice(len(x), max_rows, replace=False)
        x, y = x[sub], y[sub]
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-9] = 1.0
    z = (x - mu) / sd
    kw = {"hidden_layer_sizes": (16,), "max_iter": 200, "early_stopping": True,
          "n_iter_no_change": 8, "random_state": 0}
    if soft:  # regress the logit-free target, read it back through a sigmoid
        m = MLPRegressor(**kw).fit(z, np.log((y + 0.02) / (1.02 - y)))
    else:
        m = MLPClassifier(**kw).fit(z, y)
    return {"mu": mu, "sd": sd, "w1": m.coefs_[0], "b1": m.intercepts_[0],
            "w2": m.coefs_[1][:, 0], "b2": m.intercepts_[1][0]}


def fit(n_graphs: int = 2400) -> None:
    """Refit ``lite_weights.json``. Needs scikit-learn (fit time only)."""
    import time

    from experiments.coalition_ml.train_heavy import GENS, make_specs
    from experiments.graph_structural_roc import hungarian_recovery

    t0 = time.time()
    views, samples = [], []
    for fam, params, sd in make_specs(n_graphs):
        s = GENS[fam](seed=sd, **params)
        samples.append(s)
        views.append(View(s))
    w: Dict[str, Any] = {}
    yn = np.concatenate([[float(nm in s.planted) for nm in v.nodes]
                         for v, s in zip(views, samples, strict=True)])
    w["node"] = _fit_stage(np.vstack([v.x_node for v in views]), yn)
    w["node2"] = _fit_stage(
        np.vstack([v.x_node2(_apply(w["node"], v.x_node)) for v in views]), yn)
    qs, ij, x1s, ys = [], [], [], []
    for v, s in zip(views, samples, strict=True):
        q = node_probs(v, w)
        i, j = v.pairs(q)
        y = np.zeros(len(i))
        for grp in s.planted_groups:
            mem = np.zeros(v.n, bool)
            mem[[v.idx[x] for x in grp]] = True
            y = np.maximum(y, mem[i] & mem[j])
        qs.append(q)
        ij.append((i, j))
        x1s.append(v.x_pair(i, j, q))
        ys.append(y)
    yp = np.concatenate(ys)
    w["pair"] = _fit_stage(np.vstack(x1s), yp)
    w["pair2"] = _fit_stage(np.vstack([
        v.x_pair2(x1, i, j, _apply(w["pair"], x1))
        for v, x1, (i, j) in zip(views, x1s, ij, strict=True)]), yp)
    preds = [predict(v, w) for v in views]
    truths = [[frozenset(v.idx[x] for x in g) for g in s.planted_groups if g]
              for v, s in zip(views, samples, strict=True)]
    best: Tuple[Any, ...] = (-1.0,)
    for pt in (0.3, 0.5, 0.7):
        xs, yj, per = [], [], []
        for v, (q, pmat), truth in zip(views, preds, truths, strict=True):
            cands = candidates(pmat, pt)
            xs.append(x_set(v, cands, q, pmat))
            yj.append(np.array([max((len(c & g) / len(c | g) for g in truth), default=0.0)
                                for c in cands]))
            per.append(list(cands))
        st_w = _fit_stage(np.vstack(xs), np.concatenate(yj), soft=True)
        scores = [_apply(st_w, x) if len(x) else np.zeros(0) for x in xs]
        for st in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            for nu in (0.5, 0.61, 0.7, 0.81, 1.01):
                sym, rec, fps = [], [], []
                for v, s, keys, sc, truth in zip(views, samples, per, scores, truths, strict=True):
                    sets = select(keys, sc, st, nu) if keys else []
                    flagged = {v.nodes[x] for c in sets for x in c}
                    fps.append(len(flagged - s.planted) / max(v.n - len(s.planted), 1))
                    if truth:
                        # symmetric: recovery alone is blind to surplus sets
                        # made of true members, so also score returned->truth
                        ret, tr = [set(c) for c in sets], [set(g) for g in truth]
                        # annotated for node names; works on any hashable members
                        r = hungarian_recovery(ret, tr)  # type: ignore[arg-type]
                        rec.append(r)
                        sym.append(0.5 * r + 0.5 * (hungarian_recovery(tr, ret)  # type: ignore[arg-type]
                                                     if ret else 0.0))
                if np.mean(fps) <= 0.02 and np.mean(sym) > best[0]:
                    best = (float(np.mean(sym)), pt, st, nu, float(np.mean(rec)),
                            float(np.mean(fps)), st_w)
    w.update({"set": best[6], "pair_t": best[1], "set_t": best[2], "nu": best[3]})
    n_params = sum(a.size for k in STAGES for a in w[k].values())
    w["info"] = {"graphs": n_graphs, "train_symmetric": best[0], "train_recovery": best[4],
                 "train_fp": best[5], "n_params": int(n_params),
                 "fit_seconds": round(time.time() - t0, 1)}
    WEIGHTS_PATH.write_text(json.dumps(
        {k: ({n: np.round(a, 5).tolist() for n, a in v.items()} if k in STAGES else v)
         for k, v in w.items()}))
    _W.clear()
    print(json.dumps({k: w[k] for k in ("pair_t", "set_t", "nu", "info")}, indent=2))


if __name__ == "__main__":
    import sys
    if "--fit" in sys.argv:
        fit()
    else:
        print(__doc__)
