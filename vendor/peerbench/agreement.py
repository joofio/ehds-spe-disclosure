"""Agreement between peer definitions (methods_spec Section 3.5)."""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score


def ari(a, b) -> float:
    return float(adjusted_rand_score(a, b))


def contingency(a, b):
    ua, ub = np.unique(a), np.unique(b)
    return np.array([[np.sum((np.asarray(a) == i) & (np.asarray(b) == j)) for j in ub] for i in ua])


def upper(D):
    iu = np.triu_indices(D.shape[0], 1)
    return D[iu]


def spearman_upper(D1, D2) -> float:
    x, y = rankdata(upper(D1)), rankdata(upper(D2))
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


@lru_cache(maxsize=4)
def _all_perms(H):
    return np.array(list(permutations(range(H))), dtype=np.int16)


def mantel_exact(D1, D2, max_h: int = 9):
    """Spearman correlation of upper triangles and one-sided exact permutation p (all H! hospital permutations)."""
    H = D1.shape[0]
    if H > max_h:
        raise ValueError("exact Mantel only for H <= 9")
    iu = np.triu_indices(H, 1)
    x = rankdata(D1[iu]); x = (x - x.mean()) / (np.linalg.norm(x - x.mean()))
    R2 = np.zeros((H, H)); r2 = rankdata(D2[iu]); R2[iu] = r2; R2 = R2 + R2.T
    r_obs = float(x @ ((r2 - r2.mean()) / np.linalg.norm(r2 - r2.mean())))
    P = _all_perms(H)
    a, b = P[:, iu[0]], P[:, iu[1]]
    V = R2[a, b]                                                         # nperm x npairs
    V = V - V.mean(axis=1, keepdims=True)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    r = V @ x
    return r_obs, float(np.mean(r >= r_obs - 1e-9))


def jaccard_peers(PA: dict, PB: dict):
    import pandas as pd
    out = {}
    for h in PA:
        a, b = set(PA[h]), set(PB[h])
        u = a | b
        out[h] = 1.0 if not u else len(a & b) / len(u)
    return pd.Series(out)


def pac(M: np.ndarray, lo: float = 0.1, hi: float = 0.9) -> float:
    iu = np.triu_indices(M.shape[0], 1)
    v = M[iu]
    return float(np.mean((v > lo) & (v < hi)))


def same_partition(a, b) -> bool:
    return ari(a, b) > 1 - 1e-12 if len(np.unique(a)) > 1 or len(np.unique(b)) > 1 else True
