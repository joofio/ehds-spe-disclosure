"""Report construction: S0 cells, S1 (rules-based SDC with R1-R5), S2 (structurally safe design), and their ILP constraints.
Dense truth array X5[h, t, s, m, o]; cells are dicts (see sdc_rules)."""
from __future__ import annotations
import numpy as np
from . import sdc_rules as sdc, ssd
from .grid import Grid, NM, NO, NS, KPIS, M_SV, M_IV, M_CS

YEARS = list(range(2014, 2022))
DEN = {"K1": np.ones((NM, NO), bool), "K2": np.repeat([[True], [True], [False]], NO, axis=1),
       "K3": np.repeat([[True, True, True, False]], NM, axis=0), "K4": np.repeat([[True, True, True, False]], NM, axis=0)}
NUM = {"K1": np.repeat([[False], [False], [True]], NO, axis=1), "K2": np.repeat([[False], [True], [False]], NO, axis=1),
       "K3": np.repeat([[False, True, False, False]], NM, axis=0)}
NUM["K4"] = np.zeros((NM, NO), bool); NUM["K4"][M_CS, 2] = True


class Cohort:
    """True counts as a dense array, the public coverage, and the Grid."""

    def __init__(self, X5):
        self.X5 = np.asarray(X5, float)
        self.H = X5.shape[0]
        n_ht = X5.sum(axis=(2, 3, 4))
        self.grid = Grid(n_ht, YEARS)
        self.x = np.array([X5[h, YEARS.index(t), s, m, o] for h, t, s, m, o in zip(self.grid.h, self.grid.t, self.grid.s, self.grid.m, self.grid.o)])

    def val(self, hs, ts, ss, k):
        ti = [YEARS.index(t) for t in ts]
        sub = self.X5[np.ix_(list(hs), ti, list(range(NS)) if ss is None else list(ss))]
        return float((sub * DEN[k]).sum()), float((sub * NUM[k]).sum())


def periods(Y):
    """(label, years, type) of the tables of report R_Y (spec 2.2)."""
    yrs = [2014, 2015, 2016] if Y == 2016 else [Y]
    return [(f"y{t}", (t,), "Y") for t in yrs] + [(f"c{Y}", tuple(range(2014, Y + 1)), "C")]


def _cell(coh, tab, hs, ts, ss, k, rep, ptype, h=-1, **kw):
    n, O = coh.val(hs, ts, ss, k)
    d = dict(tab=tab, h=h, hs=tuple(hs), ts=tuple(ts), ss=None if ss is None else tuple(ss), kpi=k, n=n, O=O, rep=rep, ptype=ptype, grp=None, col=None,
             supp=False, why="", old=False, key=(tuple(hs), tuple(ts), None if ss is None else tuple(ss), k))
    d.update(kw)
    return d


def s0_report(coh, peers, Y, kpis=KPIS):
    """All cells of report R_Y. peers[k] = {h: [peer hospitals]} restricted to hospitals active in KPI k."""
    cells = []
    allh = list(range(coh.H))
    for lab, ts, pt in periods(Y):
        for k in kpis:
            act = [h for h in allh if coh.val((h,), ts, None, k)[0] > 0]
            if not act:
                continue
            for h in act:
                cells.append(_cell(coh, "A", (h,), ts, None, k, Y, pt, h=h))
                for s in range(NS):
                    cells.append(_cell(coh, "B", (h,), ts, (s,), k, Y, pt, h=h, grp=("B", h, lab, k), col=("B", s, lab, k)))
            for s in range(NS):
                cells.append(_cell(coh, "C", tuple(act), ts, (s,), k, Y, pt, grp=("C", lab, k), col=None))
                for h in act:
                    P = [g for g in peers[k].get(h, []) if g in act]
                    if P:
                        cells.append(_cell(coh, "D", tuple(P), ts, (s,), k, Y, pt, h=h, grp=("D", h, lab, k, "P"), col=None))
                    G = [g for g in act if g != h]
                    if G:
                        cells.append(_cell(coh, "G", tuple(G), ts, (s,), k, Y, pt, h=h, grp=("D", h, lab, k, "G"), col=None))
    # unique by key within tables: Tab-C national cells with the same hospital set duplicate hospital cells only when one hospital is active
    return cells


def _relations_factory(index, all_periods, natmap):
    def rel(c):
        hs, ts, ss, k = c["key"]
        out = []
        for ts2 in all_periods:
            if ts2 != ts:
                if set(ts2) > set(ts):
                    out.append(((hs, ts2, ss, k), True))
                elif set(ts2) < set(ts):
                    out.append(((hs, ts2, ss, k), False))
        if c["tab"] == "B" or c["tab"] == "A":
            nh = natmap.get((ts, ss, k))
            if nh is not None and nh != hs:
                out.append(((nh, ts, ss, k), True))
        if k in ("K3", "K4"):
            out.append(((hs, ts, ss, "K1"), True))
        return out
    return rel


def s1_release(coh, peers, years=(2016, 2017, 2018, 2019, 2020, 2021), r5=True, extra_supp=None):
    """Apply R1, R3, R5 report by report. Returns list of (Y, cells). `extra_supp`: set of cell keys (with rep) to suppress additionally (S1-audit)."""
    index, out = {}, []
    all_periods = [tuple([t]) for t in YEARS] + [tuple(range(2014, Y + 1)) for Y in YEARS if Y >= 2014]
    natmap = {}
    rel = _relations_factory(index, all_periods, natmap)
    for Y in years:
        cells = s0_report(coh, peers, Y)
        for c in cells:
            if c["tab"] == "C":
                natmap[(c["ts"], c["ss"], c["kpi"])] = c["hs"]
        sdc.r1_threshold(cells)
        if extra_supp:
            for c in cells:
                if (Y, c["tab"], c["key"]) in extra_supp:
                    c["supp"], c["why"] = True, "audit"
        _r3_all(cells)
        if r5:
            for _ in range(20):
                hits = []
                for c in cells:
                    index.setdefault(c["key"], c)
                # new released cells: check pairwise differencing against all released cells (old reports + this one)
                new = [c for c in cells if not c["supp"]]
                for c in sdc.r5_pairs(new, index, rel):
                    if not c["supp"]:
                        c["supp"], c["why"] = True, "R5"; hits.append(c)
                if not hits:
                    break
                _r3_all(cells)
        for c in cells:
            c["old"] = True
            if c["supp"]:
                index.pop(c["key"], None) if index.get(c["key"]) is c else None
        out.append((Y, cells))
    return out


def _r3_all(cells):
    """R3 per table with the margins the report contains: Tab-B rows (hospital total, Tab-A) and columns (national, Tab-C);
    Tab-C and Tab-D rows (national or pooled-reference totals are public/derivable)."""
    byk = {}
    act = {}
    for c in cells:
        byk[(c["tab"], c["key"])] = c
        if c["tab"] == "A":
            act.setdefault((c["ts"], c["kpi"]), []).append(c["h"])
    for _ in range(50):
        before = sum(c["supp"] for c in cells)
        for tab in ("C", "D", "G", "B"):
            sub = [c for c in cells if c["tab"] == tab]
            for c in sub:
                if tab == "B":
                    a = byk.get(("A", ((c["h"],), c["ts"], None, c["kpi"])))
                    nat = byk.get(("C", (tuple(act.get((c["ts"], c["kpi"]), [])), c["ts"], c["ss"], c["kpi"])))
                    c["grp_margin"] = a is not None and not a["supp"]
                    c["col_margin"] = nat is not None and not nat["supp"]
                else:
                    c["grp_margin"] = True
                    c["col_margin"] = False
            sdc.r3_secondary(sub)
        if sum(c["supp"] for c in cells) == before:
            break
    return cells


# ---- ILP constraints ----------------------------------------------------------------------------------------------
def add_s1_constraints(B, grid, released_cells, tag_extra=""):
    """exact n and O of every released cell (dedupe by key); tags mark the attack channels (ch1 refs, ch2 nested KPIs, ch4 years/windows)."""
    seen = {}
    for c in released_cells:
        if c["supp"]:
            continue
        tags = []
        if c["tab"] in ("D", "G"):
            tags.append("ch1")
        if c["kpi"] != "K1":
            tags.append("ch2")
        if c["ptype"] == "Y" or c["rep"] < 2021:
            tags.append("ch4")
        tg = "|".join(tags) or "base"
        key = c["key"]
        nm = grid.n_mask(c["hs"], c["ts"], c["ss"], c["kpi"]); om = grid.o_mask(c["hs"], c["ts"], c["ss"], c["kpi"])
        if key in seen:
            # same form already constrained: keep the weakest tags (a row survives channel removal if any source survives)
            seen[key][0].append(tg); continue
        seen[key] = ([tg], nm, om, c["n"], c["O"])
    for key, (tgs, nm, om, n, O) in seen.items():
        tg = tgs[0]
        B.add_eq(nm, n, tg + tag_extra); B.add_eq(om, O, tg + tag_extra)


def add_public(B, grid):
    A, rhs = grid.public_rows()
    B.add_matrix(A, rhs, rhs, "ch6")


def s2_release(coh, windows=ssd.WINDOWS):
    """Count-level content of S2: dict per (h|'nat', window, kpi) with d_hat, merged groups, and group lines (size %, rate %)."""
    rel = []
    for wname, ts in windows.items():
        for k in KPIS:
            act = [h for h in range(coh.H) if coh.val((h,), ts, None, k)[0] > 0]
            if not act:
                continue
            for h in act:
                d, _ = coh.val((h,), ts, None, k)
                nvec = np.array([coh.val((h,), ts, g, k)[0] for g in ssd.R4_GROUPS]); ovec = np.array([coh.val((h,), ts, g, k)[1] for g in ssd.R4_GROUPS])
                groups, merged = ssd.r4_merge(nvec, ovec)
                lines = []
                for ms in groups:
                    sset = tuple(s for g in ms for s in ssd.R4_GROUPS[g])
                    ng_, og_ = coh.val((h,), ts, sset, k)
                    lines.append(dict(ss=sset, size=round(100 * ng_ / d, 1), rate=round(100 * og_ / ng_, 1), n=ng_, O=og_))
                rel.append(dict(h=h, window=wname, ts=ts, kpi=k, d=d, d_hat=int(round(d / 10.0)) * 10, lines=lines, merged=merged,
                                hosp_only=(len(groups) == 0), rep=2017 if wname == "W1" else 2021))
            d, _ = coh.val(tuple(act), ts, None, k)
            lines = []
            for g in ssd.R4_GROUPS:
                ng_, og_ = coh.val(tuple(act), ts, g, k)
                if ng_ > 0:
                    lines.append(dict(ss=tuple(g), size=round(100 * ng_ / d, 1), rate=round(100 * og_ / ng_, 1), n=ng_, O=og_))
            rel.append(dict(h=-1, window=wname, ts=ts, kpi=k, d=d, d_hat=None, lines=lines, merged=False, hosp_only=False, rep=2017 if wname == "W1" else 2021,
                            act=tuple(act)))
    return rel


def add_s2_constraints(B, grid, rel, reps=(2017, 2021)):
    for r in rel:
        if r["rep"] not in reps:
            continue
        hs = (r["h"],) if r["h"] >= 0 else r["act"]
        dm = grid.n_mask(hs, r["ts"], None, r["kpi"])
        if r["h"] >= 0:
            B.add(dm, r["d_hat"] - 5, r["d_hat"] + 5, "S2")
        for ln in r["lines"]:
            nm = grid.n_mask(hs, r["ts"], ln["ss"], r["kpi"]); om = grid.o_mask(hs, r["ts"], ln["ss"], r["kpi"])
            B.add_ratio(nm, dm, ln["size"] / 100.0, 0.0005, "S2")
            B.add_ratio(om, nm, ln["rate"] / 100.0, 0.0005, "S2")


def s2_public_view(rel):
    """What S2 actually publishes: rounded n (hospital lines), sizes and rates in % (1 dp); never a count."""
    out = []
    for r in rel:
        out.append(dict(h=r["h"], window=r["window"], kpi=r["kpi"], n_rounded=r["d_hat"], merged=r["merged"], hosp_only=r["hosp_only"],
                        lines=[dict(ss=ln["ss"], size_pct=ln["size"], rate_pct=ln["rate"]) for ln in r["lines"]]))
    return out


def s2_universe_cells(coh):
    """Hospital x window x R4-group (unmerged) and national x window x R4-group cells of S2 (key format as S0 cells)."""
    cells = []
    for wname, ts in ssd.WINDOWS.items():
        for k in KPIS:
            act = [h for h in range(coh.H) if coh.val((h,), ts, None, k)[0] > 0]
            if not act:
                continue
            for hs in [(h,) for h in act] + [tuple(act)]:
                for g in ssd.R4_GROUPS:
                    cells.append(_cell(coh, "S2", hs, ts, g, k, 2021, "C"))
    return cells
