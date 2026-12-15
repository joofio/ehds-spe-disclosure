"""Differentially private summaries for peer construction (methods_spec Section 7)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

AGE_EDGES = [19, 24, 29, 34, 39]          # <=19, 20-24, 25-29, 30-34, 35-39, >=40
GA_EDGES = [33, 36, 38, 40]               # <=33, 34-36, 37-38, 39-40, >=41
AGE_REP = [17.5, 22, 27, 32, 37, 42]
GA_REP = [32, 35, 37.5, 39.5, 41]
GRAV_REP = [1, 2, 3.5]
PAR_REP = [0, 1, 2.5]
PCS_REP = [0, 1]


def laplace_hist(counts, eps, sens, rng):
    if np.isinf(eps):
        return np.asarray(counts, float).copy()
    return np.asarray(counts, float) + rng.laplace(0.0, sens / eps, size=np.shape(counts))


def postprocess_hist(noisy, n):
    """Clip at 0 and rescale to total n (rows are hospitals when 2-D)."""
    x = np.maximum(np.asarray(noisy, float), 0.0)
    if x.ndim == 1:
        s = x.sum()
        return x * (n / s) if s > 0 else np.full_like(x, n / len(x))
    s = x.sum(axis=1, keepdims=True)
    nn = np.asarray(n, float).reshape(-1, 1)
    return np.where(s > 0, x * nn / np.where(s > 0, s, 1), nn / x.shape[1])


def dp_means(X, bounds, eps, rng, n=None, cat_cols=()):
    """Noisy means (numeric clipped to [a_j,b_j]) and category proportions. Returns the noisy vector.
    L1 sensitivity (replace-one): sum_num (b_j - a_j)/n + sum_cat 2/n; Laplace(Delta/eps) per coordinate."""
    X = np.asarray(X, float)
    n = len(X) if n is None else n
    vals, delta = [], 0.0
    for j in range(X.shape[1]):
        if j in cat_cols:
            vals.append(X[:, j].mean()); delta += 2.0 / n
        else:
            a, b = bounds[j]
            vals.append(np.clip(X[:, j], a, b).mean()); delta += (b - a) / n
    v = np.array(vals)
    if np.isinf(eps):
        return v
    v = v + rng.laplace(0.0, delta / eps, size=len(v))
    for j in cat_cols:
        v[j] = np.clip(v[j], 0, 1)
    return v


def _bw_delta(sigma, eps, sens):
    a = sens / (2 * sigma); b = eps * sigma / sens
    return norm.cdf(a - b) - np.exp(eps) * norm.cdf(-a - b)


def analytic_gaussian_sigma(eps, delta, l2_sens, tol=1e-12):
    """Smallest sigma such that the Gaussian mechanism is (eps, delta)-DP (Balle & Wang 2018, Thm 8 condition)."""
    lo, hi = 1e-8 * l2_sens, l2_sens
    while _bw_delta(hi, eps, l2_sens) > delta:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _bw_delta(mid, eps, l2_sens) > delta:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * hi:
            break
    return hi


def classical_gaussian_sigma(eps, delta, l2_sens):
    return l2_sens * np.sqrt(2 * np.log(1.25 / delta)) / eps


def dp_rff_embedding(Phi, eps, delta, rng, n=None):
    """Mean embedding of unit-norm RFF with the analytic Gaussian mechanism (L2 sensitivity 2/n).
    Returns (noisy mean, sigma). MMD^2 correction D*(sigma_h^2+sigma_g^2)/D... see dp_mmd2."""
    n = len(Phi) if n is None else n
    mu = Phi.mean(axis=0)
    if np.isinf(eps):
        return mu, 0.0
    sig = analytic_gaussian_sigma(eps, delta, 2.0 / n)
    return mu + rng.normal(0.0, sig, size=mu.shape), sig


def dp_mmd2(mu_h, sig_h, mu_g, sig_g):
    """Bias-corrected squared difference of noisy mean embeddings, clipped at 0."""
    D = len(mu_h)
    return max(float(np.sum((mu_h - mu_g) ** 2) - D * (sig_h ** 2 + sig_g ** 2)), 0.0)


# ---- coarsened lattice --------------------------------------------------------------------------------------
def coarse_cells():
    """Enumerate valid cells of the coarsened lattice (structural zeros removed). Returns DataFrame of representative values."""
    rows = []
    for ai, a in enumerate(AGE_REP):
        for gi, g in enumerate(GA_REP):
            for vi, grav in enumerate(GRAV_REP):
                for pi, par in enumerate(PAR_REP):
                    for ci, pc in enumerate(PCS_REP):
                        for pres in (0, 1, 2):
                            gmin = {0: 1, 1: 2, 2: 3}[pi]                # smallest gravidity compatible with parity class
                            gmax = {0: 1, 1: 2, 2: 99}[vi]
                            if gmax < {0: 0, 1: 1, 2: 2}[pi] + 1 and vi < 2:
                                continue                                  # gravidity < parity + 1
                            if pc > {0: 0, 1: 1, 2: 2}[pi]:
                                continue                                  # prevCS > parity
                            rows.append(dict(age=a, ga=g, gravidity=grav, parity=par, prevcs=pc, presentation=pres,
                                             ai=ai, gi=gi, vi=vi, pi=pi, ci=ci))
    return pd.DataFrame(rows)


def cell_index(X: pd.DataFrame, cells: pd.DataFrame) -> np.ndarray:
    ai = np.searchsorted(AGE_EDGES, X["age"].to_numpy(float), side="left")
    gi = np.searchsorted(GA_EDGES, X["ga"].to_numpy(float), side="left")
    vi = np.clip(X["gravidity"].to_numpy(int) - 1, 0, 2)
    pi = np.clip(X["parity"].to_numpy(int), 0, 2)
    ci = np.clip(X["prevcs"].to_numpy(int), 0, 1)
    pr = X["presentation"].to_numpy(int)
    key = (((((ai * 5 + gi) * 3 + vi) * 3 + pi) * 2 + ci) * 3 + pr)
    ck = (((((cells.ai.to_numpy() * 5 + cells.gi.to_numpy()) * 3 + cells.vi.to_numpy()) * 3 + cells.pi.to_numpy()) * 2
           + cells.ci.to_numpy()) * 3 + cells.presentation.to_numpy())
    order = np.argsort(ck)
    pos = np.searchsorted(ck[order], key)
    pos = np.clip(pos, 0, len(ck) - 1)
    ok = ck[order][pos] == key
    return np.where(ok, order[pos], -1)
