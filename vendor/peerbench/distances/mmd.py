"""MMD with a Gaussian kernel on e(x) (methods_spec Section 2.3)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist

from ._sums import KernelSums


def median_bandwidth(Z: np.ndarray, n_sub: int, rng: np.random.Generator) -> float:
    Z = np.asarray(Z)
    if len(Z) > n_sub:
        Z = Z[rng.choice(len(Z), n_sub, replace=False)]
    d = pdist(Z)
    s = float(np.median(d))
    if s <= 0:
        s = float(d.mean())
    return s


def mmd_from_sums(S, n):
    n = np.asarray(n, dtype=float)
    dg = np.diag(S)
    t = (dg - n) / (n * (n - 1.0))
    M = t[:, None] + t[None, :] - 2.0 * S / np.outer(n, n)
    M = (M + M.T) / 2
    D = np.sqrt(np.maximum(M, 0.0))
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(M, 0.0)
    return D, M


def mmd_matrix(U, C, sigma: float, chunk: int = 2048, cache_max: int = 12000, ks: KernelSums | None = None):
    ks = ks or KernelSums(U, "gauss", sigma=sigma, chunk=chunk, cache_max=cache_max)
    return mmd_from_sums(ks.sums(C), np.asarray(C).sum(axis=1))


def rff_features(Z: np.ndarray, D: int, sigma: float, rng: np.random.Generator, params=None):
    """Random Fourier features, ||phi(x)||_2 = 1; returns (phi(Z), params)."""
    q = Z.shape[1]
    if params is None:
        W = rng.normal(0, 1.0 / sigma, size=(q, D))
        b = rng.uniform(0, 2 * np.pi, size=D)
        params = (W, b)
    W, b = params
    return np.sqrt(2.0 / D) * np.cos(Z @ W + b), params


def mmd_overlap_matrix(U, C, sigma: float, lam: float, cat_mask, chunk: int = 2048, cache_max: int = 12000):
    """E5d (c): product of a Gaussian kernel on numeric coordinates and an overlap kernel lam**mismatch on the
    categorical coordinates. U must be the Gower-scaled embedding (mismatch = squared distance)."""
    ks = KernelSums(U, "overlap", sigma=sigma, chunk=chunk, cache_max=cache_max,
                    extra=(~np.asarray(cat_mask, dtype=bool), float(lam)))
    return mmd_from_sums(ks.sums(C), np.asarray(C).sum(axis=1))
