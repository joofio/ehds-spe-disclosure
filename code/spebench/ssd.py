"""S2: structurally safe design (spec 2.3): windows, R4 coarsening with merge tree, count-free release; S2c cell-key perturbation."""
from __future__ import annotations
import numpy as np

R4_GROUPS = [(0,), (1,), (2,), (3, 4, 5, 6)]
R4_NAMES = ["1+2", "3+4", "5", "6+7+9+10"]
MERGE_PARENT = {3: 2, 1: 0}                       # {6+7+9+10} -> {5};  {3+4} -> {1+2}
WINDOWS = {"W1": (2014, 2015, 2016, 2017), "W2": (2018, 2019, 2020, 2021), "Wall": tuple(range(2014, 2022))}


def r4_merge(n, O, thr=10):
    """n, O: arrays of length 4 (R4 groups). Returns (released, merged_flags): released = list of tuples of member group indices, or
    [] if only the hospital-level line can be released."""
    n = np.asarray(n, float); O = np.asarray(O, float)
    members = {g: (g,) for g in range(4)}
    bad = lambda ms: (n[list(ms)].sum() < thr) or (O[list(ms)].sum() < thr) or ((n - O)[list(ms)].sum() < thr)
    for child, parent in ((3, 2), (1, 0)):
        if bad(members[child]):
            members[parent] = tuple(sorted(members[parent] + members[child])); del members[child]
    rel = list(members.values())
    if any(bad(m) for m in rel):
        return [], False
    return rel, any(len(m) > 1 for m in rel)


# ---- cell-key perturbation (S2c) -----------------------------------------------------------------------------
PT_D = np.array([-2, -1, 0, 1, 2])
PT_P_SPEC = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
PT_COUNTS = np.array([26, 51, 102, 51, 26])        # 8-bit cell key discretisation of the spec table: round(256 * cumulative)
PT_P = PT_COUNTS / 256.0
PT_EDGES = np.cumsum(PT_COUNTS)


def ckm_d(key):
    """d for cell key(s) in 0..255 (deterministic: same key, same noise)."""
    return PT_D[np.searchsorted(PT_EDGES, np.asarray(key), side="right")]


def ckm_count(true, key):
    return np.maximum(np.asarray(true) + ckm_d(key), 0)


def ptable_logprob(d):
    """log P(d) under the discretised table; -inf outside the support."""
    d = np.asarray(d)
    out = np.full(d.shape, -np.inf)
    for dv, p in zip(PT_D, PT_P):
        out = np.where(d == dv, np.log(p), out)
    return out
