"""Reference conclusion set C (spec 1.6) and the reproduction function applied to a release."""
from __future__ import annotations
import numpy as np
from .grid import KPIS

TYPES = ("c1", "c2", "c3", "c4", "c5", "c6")


def conclusion_set(g0):
    """dict {(type, kpi, h): value}; c4 key ('c4', None, None). Hospitals present as in spec 1.6."""
    C = {}
    for k in KPIS:
        w = g0["per"][(k, "Wall")]
        sr = g0["sr"][(k, "Wall")]
        for h in w["act"]:
            if not np.isnan(w["flag"][h]):
                C[("c1", k, int(h))] = int(w["flag"][h])
            if not np.isnan(sr["flag"][h]):
                C[("c2", k, int(h))] = int(sr["flag"][h])
            if not np.isnan(w["tert"][h]):
                C[("c3", k, int(h))] = int(w["tert"][h])
            if g0["c6"][k][h] >= 0:
                C[("c6", k, int(h))] = int(g0["c6"][k][h])
        w1, w2 = g0["per"][(k, "W1")], g0["per"][(k, "W2")]
        for h in range(len(w1["oe"])):
            if not (np.isnan(w1["oe"][h]) or np.isnan(w2["oe"][h])):
                C[("c5", k, h)] = direction(w2["oe"][h] - w1["oe"][h])
    C[("c4", None, None)] = tuple(g0["labels"])
    return C


def direction(d, eps=0.01):
    return 0 if abs(d) < eps else (1 if d > 0 else -1)


def same_labels(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :]))


def score(C, derived):
    """derived: {key: value or None (not derivable)}. Returns recall, error, by type/kpi counts."""
    rep = wrong = 0; by = {}
    for key, v in C.items():
        d = derived.get(key)
        t = key[0]
        r = by.setdefault((t, key[1]), [0, 0, 0])
        r[2] += 1
        if d is None:
            continue
        ok = same_labels(d, v) if t == "c4" else (d == v)
        if ok:
            rep += 1; r[0] += 1
        else:
            wrong += 1; r[1] += 1
    n = len(C)
    return dict(recall=rep / n, error=wrong / n, n=n, reproduced=rep, wrong=wrong, by=by)


def derive_from_s0(C, g0):
    """Release carrying everything (S0): the analyst reads the conclusions directly."""
    return dict(C)
