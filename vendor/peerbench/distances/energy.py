"""Energy distance with the unbiased U-statistic (methods_spec Section 2.3). V-statistic is forbidden."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from ._sums import KernelSums


def energy_from_sums(S: np.ndarray, n: np.ndarray):
    n = np.asarray(n, dtype=float)
    dg = np.diag(S)
    E = 2.0 * S / np.outer(n, n) - (dg / (n * (n - 1.0)))[:, None] - (dg / (n * (n - 1.0)))[None, :]
    E = (E + E.T) / 2.0
    D = np.sqrt(np.maximum(E, 0.0))
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(E, 0.0)
    return D, E


def energy_matrix(U, C, chunk: int = 2048, cache_max: int = 12000, ks: KernelSums | None = None, dtype=np.float32):
    """Return (D, E): D = sqrt(max(E,0)), E = U-statistic energy distance, H x H."""
    ks = ks or KernelSums(U, "energy", chunk=chunk, cache_max=cache_max, dtype=dtype)
    return energy_from_sums(ks.sums(C), np.asarray(C).sum(axis=1))


def energy_pair_samples(Za, Zb) -> float:
    """Brute-force U-statistic energy distance between two raw samples (tests, subsampling)."""
    na, nb = len(Za), len(Zb)
    Sab = cdist(Za, Zb).sum()
    Saa = cdist(Za, Za).sum()
    Sbb = cdist(Zb, Zb).sum()
    return 2 * Sab / (na * nb) - Saa / (na * (na - 1)) - Sbb / (nb * (nb - 1))


def energy_v_statistic(Za, Zb) -> float:
    na, nb = len(Za), len(Zb)
    return 2 * cdist(Za, Zb).sum() / (na * nb) - cdist(Za, Za).sum() / na ** 2 - cdist(Zb, Zb).sum() / nb ** 2


def energy_permutation_test(Za, Zb, n_perm: int, rng: np.random.Generator, batch: int = 250):
    """Exact-in-the-limit permutation test with the U-statistic; returns (E_obs, p)."""
    Z = np.vstack([Za, Zb])
    na, nb = len(Za), len(Zb)
    N = na + nb
    Dm = cdist(Z, Z)

    def e_stat(ind):  # ind: N x m indicator of group a
        a = ind
        b = 1.0 - ind
        Da = Dm @ a
        Db = Dm @ b
        Saa = (a * Da).sum(axis=0)
        Sbb = (b * Db).sum(axis=0)
        Sab = (b * Da).sum(axis=0)
        return 2 * Sab / (na * nb) - Saa / (na * (na - 1)) - Sbb / (nb * (nb - 1))

    ind0 = np.zeros((N, 1))
    ind0[:na] = 1.0
    e_obs = float(e_stat(ind0)[0])
    count = 0
    done = 0
    while done < n_perm:
        m = min(batch, n_perm - done)
        ind = np.zeros((N, m))
        for j in range(m):
            ind[rng.permutation(N)[:na], j] = 1.0
        count += int((e_stat(ind) >= e_obs - 1e-12).sum())
        done += m
    return e_obs, (1 + count) / (1 + n_perm)
