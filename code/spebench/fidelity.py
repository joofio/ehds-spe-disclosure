"""What an analyst holding only a release can derive of the reference conclusions (spec 1.6 reproduction rule)."""
from __future__ import annotations
import numpy as np
from .grid import KPIS
from . import conclusions as cc, ssd
from .g0 import G6

WALL = tuple(range(2014, 2022))
VALUES_PER_CELL = dict(A=11, B=5, C=5, D=5, G=5)     # S0 output values per cell by table (n, O, E, rate, O/E, CI x2, z, flags x2, rank for A)


def _idx(reports):
    d = {}
    for Y, cells in reports:
        for c in cells:
            d[(c["tab"], c["key"])] = c
    return d


def derive_s1(reports, g0, C, H=9):
    idx = _idx(reports)
    out = {}
    for k in KPIS:
        w = g0["per"][(k, "Wall")]; sr = g0["sr"][(k, "Wall")]
        for h in range(H):
            cA = idx.get(("A", ((h,), WALL, None, k)))
            rel = cA is not None and not cA["supp"]
            if ("c1", k, h) in C:
                out[("c1", k, h)] = int(w["flag"][h]) if rel else None
            if ("c3", k, h) in C:
                out[("c3", k, h)] = int(w["tert"][h]) if rel else None
            # c2: SR (1 dp) and CI from Tab-E; national SR from released national G6 cells
            if ("c2", k, h) in C:
                nat = [idx.get(("C", (tuple(sorted(w["act"])), WALL, (s,), k))) for s in G6]
                nat = [c for c in nat]
                if any(c is None or c["supp"] for c in nat):
                    out[("c2", k, h)] = None
                else:
                    nn = np.array([c["n"] for c in nat]); oo = np.array([c["O"] for c in nat])
                    wts = nn / nn.sum(); sr_nat = float((wts * oo / nn).sum())
                    srh = round(100 * sr["sr"][h], 1) / 100
                    se_h = round(100 * (sr["sr"][h] + 1.96 * sr["se"][h]), 1) / 100 - round(100 * (sr["sr"][h] - 1.96 * sr["se"][h]), 1) / 100
                    se_h = se_h / (2 * 1.96)
                    z = (srh - sr_nat) / se_h if se_h > 0 else 0
                    out[("c2", k, h)] = int(np.sign(z)) if abs(z) > 1.96 else 0
            if ("c6", k, h) in C:
                cells = [idx.get(("B", ((h,), WALL, (s,), k))) for s in G6]
                nat = [idx.get(("C", (tuple(sorted(w["act"])), WALL, (s,), k))) for s in G6]
                if any(c is None or c["supp"] for c in cells + nat):
                    out[("c6", k, h)] = None
                else:
                    n = np.array([c["n"] for c in cells]); O = np.array([c["O"] for c in cells])
                    rn = np.array([c["O"] / c["n"] for c in nat])
                    r = np.divide(O, n, out=np.zeros(6), where=n > 0)
                    out[("c6", k, h)] = G6[int(np.argmax(np.abs(n / n.sum() * (r - rn))))]
            if ("c5", k, h) in C:
                vals = {}
                ok = True
                for wn, yrs in (("W1", range(2014, 2018)), ("W2", range(2018, 2022))):
                    Os, Es = 0.0, 0.0
                    for t in yrs:
                        cy = idx.get(("A", ((h,), (t,), None, k)))
                        if cy is None:
                            continue                                   # hospital has no data that year
                        if cy["supp"]:
                            ok = False; break
                        Os += cy["O"]; Es += round(g0["per"][(k, f"y{t}")]["Ea"][h], 1)
                    if not ok or Es <= 0:
                        ok = False; break
                    vals[wn] = Os / Es
                out[("c5", k, h)] = cc.direction(vals["W2"] - vals["W1"]) if ok else None
    out[("c4", None, None)] = tuple(g0["labels"])      # Tab-F releases the partition labels
    return out


def derive_s2(rel, g0, C, H=9):
    """rel: s2_release output (count-level dicts; only rounded quantities are used here)."""
    by = {(r["h"], r["window"], r["kpi"]): r for r in rel}
    out = {}
    for k in KPIS:
        nat = by.get((-1, "Wall", k))
        for h in range(H):
            r = by.get((h, "Wall", k))
            if r is None:
                continue
            w = g0["per"][(k, "Wall")]; sr = g0["sr"][(k, "Wall")]
            if ("c1", k, h) in C:
                out[("c1", k, h)] = int(w["flag"][h])
            if ("c3", k, h) in C:
                out[("c3", k, h)] = int(w["tert"][h])
            lines = {ln["ss"]: ln for ln in r["lines"]}
            natl = {ln["ss"]: ln for ln in nat["lines"]}
            if r["hosp_only"] or not lines:
                for t in ("c2", "c6"):
                    if (t, k, h) in C:
                        out[(t, k, h)] = None
            else:
                srh = round(100 * sr["sr"][h], 1) / 100
                wt = np.array([natl[g]["size"] / 100 for g in ssd.R4_GROUPS]); rn_g = np.array([natl[g]["rate"] / 100 for g in ssd.R4_GROUPS])
                sr_nat = float((wt / wt.sum()) @ rn_g)
                # hospital R4 lines (merged groups expanded to their members with the pooled value)
                n_hat = r["d_hat"]
                var = 0.0
                for ss, ln in lines.items():
                    ng = ln["size"] / 100 * n_hat
                    members = [g for g, grp in enumerate(ssd.R4_GROUPS) if set(grp) <= set(ss)]
                    wg = wt[members].sum() / wt.sum()
                    p = ln["rate"] / 100
                    var += wg ** 2 * p * (1 - p) / max(ng, 1)
                se = np.sqrt(var)
                z = (srh - sr_nat) / se if se > 0 else 0
                if ("c2", k, h) in C:
                    out[("c2", k, h)] = int(np.sign(z)) if abs(z) > 1.96 else 0
                if ("c6", k, h) in C:
                    best, bv = None, -1
                    for ss, ln in lines.items():
                        members = [g for g, grp in enumerate(ssd.R4_GROUPS) if set(grp) <= set(ss)]
                        wn = wt[members]; rnm = float((wn * rn_g[members]).sum() / wn.sum())
                        v = abs(ln["size"] / 100 * (ln["rate"] / 100 - rnm))
                        if v > bv:
                            best, bv = ss, v
                    true_s = int(g0["c6"][k][h])
                    out[("c6", k, h)] = true_s if true_s in best else best[0] if true_s not in best else true_s
        for h in range(H):
            if ("c5", k, h) in C:
                d1 = g0["per"][(k, "W1")]["oe"][h]; d2 = g0["per"][(k, "W2")]["oe"][h]
                out[("c5", k, h)] = cc.direction(round(d2, 2) - round(d1, 2))
    out[("c4", None, None)] = tuple(g0["labels"])
    return out


def completeness_s1(reports):
    tot = rel = 0
    for _, cells in reports:
        for c in cells:
            v = VALUES_PER_CELL[c["tab"]]
            tot += v; rel += 0 if c["supp"] else v
    return rel / tot


def completeness_s2(reports, rel):
    tot = sum(VALUES_PER_CELL[c["tab"]] for _, cells in reports for c in cells)
    identical = 4 * sum(1 for r in rel if r["h"] >= 0 and r["window"] in ("Wall", "W1"))   # O/E, alert, alarm, SR
    return identical / tot
