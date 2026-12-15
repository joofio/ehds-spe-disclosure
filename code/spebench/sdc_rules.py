"""S1: rules-based SDC as practised in TREs (spec 2.3). Cells are dicts; tables are lists of cells.
cell keys: tab ('A'|'B'|'C'|'D'|'G'), h (hospital idx or -1), hs (tuple), ts (tuple of years), ss (tuple|None), kpi, n, O, grp (row id), col (column id)."""
from __future__ import annotations
import numpy as np

THRESH = 10


def r1_threshold(cells, thr=THRESH):
    """Primary suppression: n, O and n-O must all be >= thr (zeros are disclosive)."""
    for c in cells:
        c["supp"] = bool(c["n"] < thr or c["O"] < thr or c["n"] - c["O"] < thr)
        c["why"] = "R1" if c["supp"] else ""
    return cells


def dominance_nk(contribs, n=2, k=0.90):
    """nk-rule: True (disclosive) if the n largest contributions exceed k of the total."""
    v = np.sort(np.asarray(contribs, float))[::-1]
    return bool(v.sum() > 0 and v[:n].sum() > k * v.sum())


def dominance_p(contribs, p=0.10):
    """p%-rule: True if the total less the two largest contributions is below p times the largest contribution
    (second-largest contributor can estimate the largest within p%)."""
    v = np.sort(np.asarray(contribs, float))[::-1]
    if len(v) < 2:
        return True
    return bool(v[2:].sum() < p * v[0])


def r3_secondary(cells, margin_rows=True, margin_cols=True):
    """Iterate to fixpoint: in each row (grp) / column (col) with exactly one suppressed cell, suppress the unsuppressed cell with smallest n.
    A row/column is checked only if its margin is released (cell['row_margin'], cell['col_margin'] True)."""
    changed = True
    while changed:
        changed = False
        for axis, ok in (("grp", margin_rows), ("col", margin_cols)):
            if not ok:
                continue
            groups = {}
            for c in cells:
                if c.get(axis) is not None and c.get(axis + "_margin", True):
                    groups.setdefault(c[axis], []).append(c)
            for g in groups.values():
                s = [c for c in g if c["supp"]]
                if len(s) == 1 and len(g) > 1:
                    cand = [c for c in g if not c["supp"]]
                    if cand:
                        m = min(cand, key=lambda c: (c["n"], c["O"]))
                        m["supp"] = True; m["why"] = "R3"; changed = True
    return cells


def round_release(rate=None, ratio=None, E=None):
    """R4: counts >= 10 are exact; rates 1 dp %, ratios 2 dp, E 1 dp."""
    return dict(rate=None if rate is None else round(rate, 1), ratio=None if ratio is None else round(ratio, 2),
                E=None if E is None else round(E, 1))


def contains(outer, inner):
    return set(inner) <= set(outer)


def r5_pairs(new_cells, index, relations):
    """Pairwise differencing. For each new released cell c and each related released cell d (found via `relations(c)` -> list of keys
    resolved through `index`), returns the new cells whose difference in n, O or n-O falls in 1..9 (to suppress)."""
    out = []
    for c in new_cells:
        if c["supp"]:
            continue
        for key, nested_in in relations(c):
            d = index.get(key)
            if d is None or d["supp"]:
                continue
            outer, inner = (d, c) if nested_in else (c, d)
            dn, do = outer["n"] - inner["n"], outer["O"] - inner["O"]
            if any(1 <= v <= 9 for v in (dn, do, dn - do)):
                # suppress the new cell responsible; if both are new choose the one with smaller n
                resp = c
                if not d.get("old", True) and d["n"] < c["n"]:
                    resp = d
                out.append(resp)
    return out
