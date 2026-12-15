"""KPI sufficient statistics (alpha-free, peer-free), their release and post-processing (15.3.7)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from ..sharing import mechanisms as mech
from .accounting import FRACTIONS, KPI_SENS
from .energy_release import GRID


def kpi_stats(eta_ext, y, in_den, hosp, H) -> dict:
    """Per hospital sums over patients in the KPI denominator: X = sum(y - p), E = sum p, V = sum p(1-p), W = sum p(1-p)(1-2p)."""
    m = np.asarray(in_den, bool)
    p = expit(np.asarray(eta_ext, float)[m]); yy = np.asarray(y, float)[m]; h = np.asarray(hosp)[m]
    bc = lambda w: np.bincount(h, weights=w, minlength=H)
    return dict(X=bc(yy - p), E=bc(p), V=bc(p * (1 - p)), W=bc(p * (1 - p) * (1 - 2 * p)))


def _grid_noise(v, scale, rng, grid=GRID):
    """Discrete Laplace on the fixed-point grid; scale in value units."""
    if scale == 0.0:
        return np.asarray(v, float).copy()
    z = mech.discrete_laplace(np.round(np.asarray(v, float) / grid), 1.0, scale / grid, rng)
    return z * grid


def release_kpi(stats: dict, scales: dict, rng) -> dict:
    """scales: per component Laplace scale b_c (0 = no noise). Independent noise per hospital and component."""
    return {c: _grid_noise(stats[c], scales[c], rng) for c in ("X", "E", "V", "W")}


def release_sr(n_hs, o_hs, scale: float, rng):
    """Noisy G6-stratum table (n, O): integer discrete Laplace with sensitivity 4 spread as scale b_SR = 4/(0.2 eps_K)."""
    if scale == 0.0:
        return np.asarray(n_hs, float).copy(), np.asarray(o_hs, float).copy()
    nn = mech.discrete_laplace(np.asarray(n_hs, np.int64), 1.0, scale, rng)
    oo = mech.discrete_laplace(np.asarray(o_hs, np.int64), 1.0, scale, rng)
    return nn.astype(float), oo.astype(float)


def alpha_taylor(X, V, W, peers):
    """alpha_h solves sum_P [X - V a - W a^2 / 2] = 0, root nearest the Newton step X/V, clamped to [-1, 1]. peers[h] excludes h
    (None = every other hospital)."""
    H = len(X)
    a = np.zeros(H)
    for h in range(H):
        P = [g for g in range(H) if g != h] if peers is None else list(peers[h])
        if not P:
            continue
        sX, sV, sW = X[P].sum(), V[P].sum(), W[P].sum()
        a1 = sX / sV if sV != 0 else 0.0
        if abs(sW) < 1e-12:
            r = a1
        else:
            disc = sV * sV + 2.0 * sW * sX
            if disc < 0:
                r = a1
            else:
                roots = np.array([(-sV + np.sqrt(disc)) / sW, (-sV - np.sqrt(disc)) / sW])
                r = roots[np.argmin(np.abs(roots - a1))]
        a[h] = np.clip(r, -1.0, 1.0)
    return a


def alpha_taylor_batch(X, V, W, Pm):
    """Vectorised over leading sim axis. X,V,W: (..., H); Pm: (H, H) 0/1 peer matrix (row h = peers of h)."""
    sX, sV, sW = X @ Pm.T, V @ Pm.T, W @ Pm.T
    a1 = np.divide(sX, sV, out=np.zeros_like(sX), where=sV != 0)
    disc = sV * sV + 2.0 * sW * sX
    ok = (np.abs(sW) >= 1e-12) & (disc >= 0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    safe = np.where(np.abs(sW) >= 1e-12, sW, 1.0)
    r1, r2 = (-sV + sq) / safe, (-sV - sq) / safe
    r = np.where(np.abs(r1 - a1) <= np.abs(r2 - a1), r1, r2)
    r = np.where(ok, r, a1)
    return np.clip(r, -1.0, 1.0)


def peer_matrix(peers, H) -> np.ndarray:
    Pm = np.zeros((H, H))
    for h in range(H):
        P = [g for g in range(H) if g != h] if peers is None else list(peers[h])
        Pm[h, P] = 1.0
    return Pm


def oe_taylor(X, E, V, W, alpha):
    """O/E = (X + E) / E_h(alpha); s = sqrt(V_h(alpha)) / E_h(alpha) with E_h(a) = E + V a + W a^2/2, V_h(a) = V + W a."""
    Ea = E + V * alpha + W * alpha ** 2 / 2.0
    Va = np.maximum(V + W * alpha, 1e-12)
    return (X + E) / Ea, np.sqrt(Va) / Ea, Ea, Va


def sr_from_release(n_hs, o_hs, sr_idx):
    """Standardised rate from a (possibly noisy) stratum table: clamp n >= 1, 0 <= O <= n; weights from sum_h n."""
    n = np.maximum(np.asarray(n_hs, float)[:, sr_idx], 1.0)
    o = np.clip(np.asarray(o_hs, float)[:, sr_idx], 0.0, n)
    w = n.sum(axis=0) / n.sum()
    return (o / n) @ w


def release_kpi_hospital(stats_h: dict, scales: dict, rng) -> dict:
    """One hospital adds its own noise to its own statistics locally (PK-STAT); identical in distribution to the central model (15.2)."""
    return {c: _grid_noise(np.atleast_1d(stats_h[c]), scales[c], rng)[0] for c in ("X", "E", "V", "W")}


def release_kpi_central(stats: dict, scales: dict, seed) -> dict:
    """Central model with per-hospital random streams spawned from `seed`: same seeds give the same arrays as the local release."""
    H = len(stats["X"])
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(H)]
    rows = [release_kpi_hospital({c: stats[c][h] for c in stats}, scales, streams[h]) for h in range(H)]
    return {c: np.array([r[c] for r in rows]) for c in ("X", "E", "V", "W")}
