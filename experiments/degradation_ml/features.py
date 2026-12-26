"""Heavy feature set: 94 causal time-series features per (agent, epoch)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

LAGS = 12
CUSUM_K = (0.0, 0.01, 0.02, 0.04)
EWMA_A = (0.1, 0.2, 0.35, 0.5)


def _slope(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row OLS slope, slope t-stat and residual sd of y[:, :L] on time."""
    n = y.shape[1]
    x = np.arange(n) - (n - 1) / 2
    sxx = (x ** 2).sum()
    yc = y - y.mean(1, keepdims=True)
    b = (yc * x).sum(1) / sxx
    res = yc - b[:, None] * x
    s = np.sqrt((res ** 2).sum(1) / max(n - 2, 1))
    return b, b / np.maximum(s / np.sqrt(sxx), 1e-9), s


def names() -> List[str]:
    out = ["t", "mean_all", "sd_epoch", "mu0_2", "mu0_3", "mu0_4"]
    out += [f"last{k}" for k in (1, 2, 4, 8)]
    out += [f"drop0_{k}" for k in (1, 2, 4, 8)] + [f"dropall_{k}" for k in (1, 2, 4)]
    out += ["min_epoch", "max_epoch", "range", "drop_from_runmax", "argmax_rel"]
    out += [f"q{q}_last4" for q in (10, 25, 50, 75, 90)]
    out += [f"frac_lt{int(c * 100)}_{w}" for w in ("last4", "all") for c in (0.5, 0.6, 0.7, 0.8)]
    out += [f"slope_{w}" for w in ("all", "l6", "l12")]
    out += [f"slope_t_{w}" for w in ("all", "l6", "l12")]
    out += ["resid_sd"]
    out += ["glr_max", "glr_arg_rel", "glr_before", "glr_after", "glr_drop", "glr_n_after",
            "glr2_max", "glr_ix_max", "glr_up_max"]
    out += [f"cusum_{int(k * 100)}" for k in CUSUM_K] + [f"cusum_max_{int(k * 100)}" for k in CUSUM_K]
    out += [f"cusum_self_{int(k * 100)}" for k in CUSUM_K]
    out += [f"ewma_{int(a * 100)}" for a in EWMA_A]
    out += ["ph", "frac_below_mu0_l6", "run_below", "kendall", "sd_within_last4",
            "sd_within_first4", "sd_ratio", "half_diff", "third_diff", "curv",
            "noise_est", "drop0_4_z", "last4_z", "sd_last6", "sd_first6"]
    out += [f"lag{j}" for j in range(LAGS)]
    return out


def featurize(p: np.ndarray, t: int) -> np.ndarray:
    """Features for every agent from epochs ``0..t`` of ``p`` [n, T, k]."""
    h = p[:, : t + 1]
    n, L, k = h.shape
    m = h.mean(2)
    flat = h.reshape(n, -1)
    within = h.std(2)
    noise = np.sqrt((within ** 2).mean(1) / k)  # se of an epoch mean
    mu0 = {j: m[:, :j].mean(1) for j in (2, 3, 4)}
    last = {j: m[:, -j:].mean(1) for j in (1, 2, 4, 8)}
    cols = [np.full(n, t), m.mean(1), m.std(1), mu0[2], mu0[3], mu0[4]]
    cols += [last[j] for j in (1, 2, 4, 8)]
    cols += [mu0[4] - last[j] for j in (1, 2, 4, 8)] + [m.mean(1) - last[j] for j in (1, 2, 4)]
    cm = np.cumsum(m, 1) / np.arange(1, L + 1)
    cols += [m.min(1), m.max(1), m.max(1) - m.min(1), cm.max(1) - last[2],
             m.argmax(1) / L]
    l4 = h[:, -4:].reshape(n, -1)
    cols += [np.percentile(l4, q, axis=1) for q in (10, 25, 50, 75, 90)]
    cols += [(arr < c).mean(1) for arr in (l4, flat) for c in (0.5, 0.6, 0.7, 0.8)]
    sl = [_slope(m), _slope(m[:, -6:]), _slope(m[:, -12:])]
    cols += [s[0] for s in sl] + [s[1] for s in sl] + [sl[0][2]]
    # generalised likelihood ratio for a downward level shift at each split
    sig = np.maximum(np.sqrt(noise ** 2 + 0.02 ** 2), 1e-6)
    c1 = np.cumsum(m, 1)
    tot = c1[:, -1]
    best = np.full(n, -np.inf)
    best2 = np.full(n, -np.inf)
    up = np.full(n, -np.inf)
    arg = np.zeros(n)
    bef = mu0[2].copy()
    aft = last[1].copy()
    for s in range(2, L):
        a, b = c1[:, s - 1] / s, (tot - c1[:, s - 1]) / (L - s)
        z = (a - b) / (sig * np.sqrt(1 / s + 1 / (L - s)))
        better = z > best
        best2 = np.where(better, best, np.maximum(best2, z))
        best = np.where(better, z, best)
        arg = np.where(better, s / L, arg)
        bef = np.where(better, a, bef)
        aft = np.where(better, b, aft)
        up = np.maximum(up, -z)
    # same scan at interaction granularity over the most recent 96 draws
    f = flat[:, -96:]
    cf = np.cumsum(f, 1)
    nf = f.shape[1]
    sdf = np.maximum(f.std(1), 1e-6)
    gix = np.full(n, -np.inf)
    for s in range(12, nf - 6, 6):
        a, b = cf[:, s - 1] / s, (cf[:, -1] - cf[:, s - 1]) / (nf - s)
        gix = np.maximum(gix, (a - b) / (sdf * np.sqrt(1 / s + 1 / (nf - s))))
    cols += [best, arg, bef, aft, bef - aft, (1 - arg) * L, best2, gix, up]
    for ref in (mu0[3][:, None], None):
        for kk in CUSUM_K:
            s_ = np.zeros(n)
            smax = np.zeros(n)
            for e in range(1 if ref is None else 0, L):
                r = cm[:, e - 1] if ref is None else ref[:, 0]
                s_ = np.maximum(0.0, s_ + (r - m[:, e] - kk))
                smax = np.maximum(smax, s_)
            cols.append(s_)
            if ref is not None:
                cols.append(smax)
    # reorder: cusum_k..., cusum_max_k..., cusum_self_k...
    cus = cols[-12:]
    cols = cols[:-12] + cus[0:8:2] + cus[1:8:2] + cus[8:]
    for a_ in EWMA_A:
        ew = m[:, 0].copy()
        for e in range(1, L):
            ew = a_ * m[:, e] + (1 - a_) * ew
        cols.append(mu0[3] - ew)
    dev = cm - m - 0.01
    ph = np.cumsum(dev, 1)
    cols.append(ph[:, -1] - ph.min(1))
    cols.append((m[:, -6:] < mu0[3][:, None]).mean(1))
    below = m < cm
    run = np.zeros(n)
    for e in range(L):
        run = np.where(below[:, e], run + 1, 0)
    cols.append(run)
    sgn = np.sign(m[:, :, None] - m[:, None, :])
    cols.append(np.triu(np.ones((L, L)), 1)[None].__mul__(sgn).sum((1, 2)) / max(L * (L - 1) / 2, 1))
    wl, wf = within[:, -4:].mean(1), within[:, :4].mean(1)
    half, third = L // 2, max(L // 3, 1)
    cols += [wl, wf, wl / np.maximum(wf, 1e-6),
             m[:, :half].mean(1) - m[:, half:].mean(1),
             m[:, :third].mean(1) - m[:, -third:].mean(1),
             m[:, :third].mean(1) + m[:, -third:].mean(1) - 2 * m[:, third:L - third or None].mean(1)
             if L - 2 * third > 0 else np.zeros(n),
             noise, (mu0[4] - last[4]) / (sig * np.sqrt(0.5)), (m.mean(1) - last[4]) / sig,
             m[:, -6:].std(1), m[:, :6].std(1)]
    lag = np.full((n, LAGS), np.nan)
    take = min(LAGS, L)
    lag[:, :take] = (m[:, ::-1][:, :take] - mu0[3][:, None])
    return np.column_stack(cols + [lag])
