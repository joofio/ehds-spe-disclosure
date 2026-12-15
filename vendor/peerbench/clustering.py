"""Peer-group construction (methods_spec Section 3.1-3.3)."""
from __future__ import annotations

from itertools import combinations
from functools import lru_cache

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


@lru_cache(maxsize=64)
def _combos(H: int, k: int) -> np.ndarray:
    return np.array(list(combinations(range(H), k)), dtype=int)


def exact_kmedoids(D: np.ndarray, k: int, min_size: int = 2):
    """Global optimum of the PAM objective subject to every cluster having >= min_size members.
    Ties in assignment go to the lower medoid index. Returns (labels, cost, medoids) or (None, inf, None)."""
    H = D.shape[0]
    combos = _combos(H, k)                       # nC x k, ascending
    dm = D[:, combos]                            # H x nC x k
    lab = dm.argmin(axis=2)                      # first minimum = lowest medoid index
    cost = np.take_along_axis(dm, lab[:, :, None], axis=2)[:, :, 0].sum(axis=0)
    counts = (lab[:, :, None] == np.arange(k)[None, None, :]).sum(axis=0)   # nC x k
    ok = (counts >= min_size).all(axis=1)
    if not ok.any():
        return None, np.inf, None
    c = np.where(ok, cost, np.inf)
    best = int(np.argmin(c))                     # first minimum: deterministic
    return lab[:, best].copy(), float(c[best]), combos[best]


def pam(D: np.ndarray, k: int, seed: int = 0):
    import kmedoids
    r = kmedoids.pam(np.asarray(D, dtype=float), k, random_state=seed)
    return np.asarray(r.labels).astype(int), float(r.loss), np.asarray(r.medoids)


def average_linkage(D: np.ndarray, k: int) -> np.ndarray:
    Z = linkage(squareform(D, checks=False), "average")
    return fcluster(Z, k, "maxclust") - 1


def silhouettes(D: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    ks = np.unique(labels)
    n = len(labels)
    s = np.zeros(n)
    if len(ks) < 2:
        return s
    M = np.stack([(labels == c) for c in ks]).astype(float)            # K x n
    sums = D @ M.T                                                     # n x K
    sizes = M.sum(axis=1)
    own = np.searchsorted(ks, labels)
    a = sums[np.arange(n), own] / np.maximum(sizes[own] - 1, 1)
    mean_other = sums / sizes[None, :]
    mean_other[np.arange(n), own] = np.inf
    b = mean_other.min(axis=1)
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-300)
    s[sizes[own] == 1] = 0.0
    return s


def cluster(D, k, method="pam", min_size=2, seed=0):
    if method == "pam":
        H = D.shape[0]
        if H <= 12:
            return exact_kmedoids(D, k, min_size)[0]
        return pam(D, k, seed)[0]
    if method == "average":
        return average_linkage(D, k)
    raise ValueError(method)


def select_k(D, ks, method="pam", min_size=2, seed=0):
    """Maximise mean silhouette among feasible partitions; ties go to the smaller k. Returns (k, table)."""
    rows = []
    for k in ks:
        lab = cluster(D, k, method, min_size, seed)
        if lab is None or len(np.unique(lab)) < 2:
            rows.append(dict(k=k, silhouette=np.nan, feasible=False)); continue
        rows.append(dict(k=k, silhouette=float(silhouettes(D, lab).mean()), feasible=True,
                         n_singletons=int((np.bincount(lab) == 1).sum())))
    feas = [r for r in rows if r["feasible"]]
    if not feas:
        return None, rows
    best = max(r["silhouette"] for r in feas)
    k = min(r["k"] for r in feas if r["silhouette"] >= best - 1e-12)
    return k, rows


def knn_peers(D: np.ndarray, m: int) -> dict:
    H = D.shape[0]
    out = {}
    for h in range(H):
        order = sorted((g for g in range(H) if g != h), key=lambda g: (D[h, g], g))
        out[h] = order[:m]
    return out


def peers_from_labels(labels) -> dict:
    labels = np.asarray(labels)
    return {h: [g for g in range(len(labels)) if g != h and labels[g] == labels[h]] for h in range(len(labels))}
