"""C-EXP: exponential mechanism over all partitions into k blocks of size >= min_size (15.3.4); Gumbel-max implementation."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def enumerate_partitions(H: int, k: int, min_size: int = 2):
    """All set partitions of range(H) into exactly k unordered blocks, each of size >= min_size (tuple of label arrays)."""
    out = []

    def rec(i, blocks):
        if i == H:
            if len(blocks) == k and all(len(b) >= min_size for b in blocks):
                out.append(tuple(tuple(b) for b in blocks))
            return
        rest = H - i
        need = sum(max(min_size - len(b), 0) for b in blocks) + max(k - len(blocks), 0) * min_size
        if need > rest:
            return
        for b in blocks:
            b.append(i); rec(i + 1, blocks); b.pop()
        if len(blocks) < k:
            blocks.append([i]); rec(i + 1, blocks); blocks.pop()

    rec(0, [])
    labs = []
    for p in out:
        lab = np.zeros(H, int)
        for j, b in enumerate(p):
            lab[list(b)] = j
        labs.append(lab)
    return tuple(labs)


def block_cost(T: np.ndarray, lab: np.ndarray) -> float:
    c = 0.0
    for j in np.unique(lab):
        idx = np.flatnonzero(lab == j)
        sub = T[np.ix_(idx, idx)]
        c += sub.sum(axis=1).min()
    return float(c)


def exp_mech_partition(T, sens_max: float, eps: float, rng, k: int = 3, min_size: int = 2):
    """u(P) = -sum_blocks min_m sum_{h in block} T(h,m); a patient moves <= 4 entries, so Delta u = 4 s_max; selection ~ exp(eps u / (2 Delta u))."""
    cands = enumerate_partitions(T.shape[0], k, min_size)
    u = -np.array([block_cost(T, l) for l in cands])
    if np.isinf(eps):
        return cands[int(np.argmax(u))].copy()
    g = rng.gumbel(size=len(cands))
    return cands[int(np.argmax(eps * u / (2.0 * 4.0 * sens_max) + g))].copy()
