"""Energy distance as secure inner products and its clipped, noisy release (15.3.1-15.3.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .distributed_noise import distributed_dlap

GRID = 2.0 ** -20


def lattice_diameter(cb) -> float:
    """Max pairwise embedding distance over the public lattice corners: numeric min/max x every categorical level (never observed atoms)."""
    dom = cb.domain
    cols = []
    for f in dom.feats:
        lv = np.asarray(dom.levels[f.name], float)
        cols.append([lv.min(), lv.max()] if f.kind == "num" else list(lv))
    grid = np.array(np.meshgrid(*cols, indexing="ij")).reshape(len(cols), -1).T
    X = pd.DataFrame(grid, columns=dom.names)
    U = cb.emb.transform(X)
    return float(cdist(U, U).max())


def delta_matrix(U: np.ndarray) -> np.ndarray:
    return cdist(U, U)


def cross_sums(C: np.ndarray, Delta: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """S = C Delta C^T in float64."""
    C = np.asarray(C, float)
    CD = np.zeros((C.shape[0], Delta.shape[0]))
    for i0 in range(0, Delta.shape[0], chunk):
        CD += C[:, i0:i0 + chunk] @ Delta[i0:i0 + chunk]
    return CD @ C.T


def energy_V(S: np.ndarray, n) -> np.ndarray:
    n = np.asarray(n, float)
    dg = np.diag(S)
    E = 2.0 * S / np.outer(n, n) - (dg / n ** 2)[:, None] - (dg / n ** 2)[None, :]
    E = (E + E.T) / 2.0
    np.fill_diagonal(E, 0.0)
    return E


def u_corr(S: np.ndarray, n) -> np.ndarray:
    n = np.asarray(n, float)
    return np.diag(S) / (n ** 2 * (n - 1.0))


def energy_U(S, n) -> np.ndarray:
    E = energy_V(S, n) - u_corr(S, n)[:, None] - u_corr(S, n)[None, :]
    np.fill_diagonal(E, 0.0)
    return E


def clipped_T(S, n, D_cap: float) -> np.ndarray:
    """T_hg = min(E_V, D_cap^2) - u_h - u_g (zero diagonal)."""
    u = u_corr(S, n)
    T = np.minimum(energy_V(S, n), D_cap ** 2) - u[:, None] - u[None, :]
    np.fill_diagonal(T, 0.0)
    return T


def sens_T(n, diam: float, D_cap: float):
    n = np.asarray(n, float)
    return 2.0 * np.sqrt(2.0) * D_cap * np.sqrt(diam) / n + 2.0 * diam / n ** 2


def sens_E_unclipped(n, diam: float):
    return 4.0 * diam / np.asarray(n, float)


def pair_scales(n, diam, D_cap, eps_peer, sens=None):
    """b_hg = (H-1) max(s_h, s_g) / eps_peer."""
    s = sens_T(n, diam, D_cap) if sens is None else sens
    H = len(s)
    return (H - 1) * np.maximum.outer(s, s) / eps_peer


def release_T(T, n, eps_peer, diam, D_cap, rng, inflation: float = 1.5, grid: float = GRID, sens=None, S: int = 3, t: int = 1):
    """Noisy clipped matrix on a fixed-point grid. inflation 1.5 = C-MAIN (distributed noise: sum of S shares, S=3, t=1);
    1.0 = C-TEE (single discrete Laplace). eps_peer = inf returns T unchanged."""
    if np.isinf(eps_peer):
        return np.array(T, float)
    H = T.shape[0]
    B = pair_scales(n, diam, D_cap, eps_peer, sens)
    iu = np.triu_indices(H, 1)
    b = B[iu] / grid                                   # scale in grid units
    if inflation > 1.0:
        z = distributed_dlap(b, S, t, b.shape, rng)
    else:
        a = np.exp(-1.0 / b)
        z = (rng.geometric(1 - a) - 1) - (rng.geometric(1 - a) - 1)
    v = np.round(T[iu] / grid).astype(np.int64) + z
    out = np.zeros((H, H))
    out[iu] = v * grid
    return out + out.T


def D_from_T(T) -> np.ndarray:
    D = np.sqrt(np.maximum(T, 0.0))
    np.fill_diagonal(D, 0.0)
    return D


def peers_from_T(T_noisy, ks, cfg, min_size=2):
    """D~ = sqrt(max(T~,0)); then the existing exact constrained PAM / kNN (sharing.coordinator.peer_definitions)."""
    from ..sharing.coordinator import peer_definitions
    D = D_from_T(T_noisy)
    return (D,) + tuple(peer_definitions(D, ks, cfg, min_size))
