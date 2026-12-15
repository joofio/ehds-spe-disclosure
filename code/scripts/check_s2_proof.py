"""Post hoc (methods/s2_proof.md): constructive exchange-move certificate for the S2 release.

For every sensitive quantity q of the S2 audit universe (true value in 1-9) it builds, by explicit unit moves on the fine-cell vector x,
two integer points x_dec, x_inc with q(x_inc) - q(x_dec) >= 3 and verifies each against ALL released S2 constraints (A3 = W1 + W2 + Wall
releases, which contain the A0 constraints) plus the public coverage n_ht. No solver is used.

  Moves of type Y (Lemma 1, year relabelling inside a window): preserve the whole S2 release, not only the audited constraints.
  Moves of type S (Lemma 2, stratum relabelling inside an R4 group): preserve the audited (linear) constraint system only.

Recipient variants (A0h/A3h): moves never touch the recipient's hospital (its fine cells stay fixed, as in the audit).

Output (aggregates only): results/supplementary/t1_s2_proof_check.csv and t1_s2_proof_classes.csv (exact in-memory classification of every
uncertified quantity: F1 window-level whole-R4 touching a merged line, F2 public-coverage-determined (width <= 2 under public rows only),
F3 value on non-recipient hospitals <= 2, F4 anything else; counts 1-9 shown as "<10", 0 shown as 0; proof_consistent = (F4 == 0)).
Patient-level data stay in memory.
usage:
  check_s2_proof.py --synthetic     # self-test on a synthetic cohort (no ObsCare access); prints the table, writes nothing
  check_s2_proof.py                 # inside the SPE on ObsCare (requires the G0 cache, as run_t1.py)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import spebench  # noqa: F401  (sets sys.path for peerbench)
from spebench import reports as R, attacks as A, ilp as I, ssd
from spebench.grid import NM, NO, NS, KPIS

import os
DEBUG = bool(os.environ.get("S2P_DEBUG"))
YEARS = R.YEARS
WIN_OF = {t: ("W1" if t <= 2017 else "W2") for t in YEARS}       # the two disjoint windows; Wall = W1 + W2
R4_OF = np.zeros(NS, int)
for gi, grp in enumerate(ssd.R4_GROUPS):
    for s in grp:
        R4_OF[s] = gi


def dense(g, v):
    """Variable vector -> array (H, 8, NS, NM, NO); cells outside public coverage are -1 (no variable)."""
    D = np.full((g.H, len(YEARS), NS, NM, NO), -1.0)
    D[g.h, np.asarray(g.t) - YEARS[0], g.s, g.m, g.o] = v
    return D


def to_vec(g, D):
    return D[g.h, np.asarray(g.t) - YEARS[0], g.s, g.m, g.o]


def best_year_move(X, F, hs, sgn):
    """Best unit Y-move in direction sgn (-1 decrease, +1 increase). Returns (delta, (h, ti, tj, a, b)) or (0, None).
    Move: a record of type a goes t_i -> t_j, a record of type b goes t_j -> t_i (same hospital, same window)."""
    best = (0, None)
    for h in hs:
        act = [ti for ti in range(len(YEARS)) if (X[h, ti] >= 0).all() and X[h, ti].sum() > 0]
        for ti in act:
            for tj in act:
                if tj == ti or WIN_OF[YEARS[ti]] != WIN_OF[YEARS[tj]]:
                    continue
                Fi, Fj = F[h, ti].ravel(), F[h, tj].ravel()
                xa, xb = X[h, ti].ravel(), X[h, tj].ravel()
                ga = np.where(xa >= 1, Fj - Fi, np.nan)          # effect of moving type a from ti to tj
                kb = np.where(xb >= 1, Fi - Fj, np.nan)          # effect of moving type b from tj to ti
                if np.isnan(ga).all() or np.isnan(kb).all():
                    continue
                a = int(np.nanargmin(sgn * -ga)) if sgn > 0 else int(np.nanargmin(ga))
                b = int(np.nanargmin(sgn * -kb)) if sgn > 0 else int(np.nanargmin(kb))
                d = ga[a] + kb[b]
                if sgn * d > sgn * best[0]:
                    best = (d, (h, ti, tj, a, b))
    return best


def apply_year(X, mv):
    h, ti, tj, a, b = mv
    sh = (NS, NM, NO)
    ia, ib = np.unravel_index(a, sh), np.unravel_index(b, sh)
    X[(h, ti) + ia] -= 1; X[(h, tj) + ia] += 1
    X[(h, tj) + ib] -= 1; X[(h, ti) + ib] += 1


def best_strat_move(X, F, hs, sgn):
    """Best unit S-move: one record (h, t, s, m, o) -> (h, t, s', m, o) with R4(s) = R4(s')."""
    best = (0, None)
    for h in hs:
        for ti in range(len(YEARS)):
            if (X[h, ti] < 0).any():
                continue
            for s in range(NS):
                for s2 in range(NS):
                    if s2 == s or R4_OF[s] != R4_OF[s2]:
                        continue
                    d = np.where(X[h, ti, s] >= 1, F[h, ti, s2] - F[h, ti, s], np.nan)
                    if np.isnan(d).all():
                        continue
                    k = int(np.nanargmax(sgn * d))
                    if sgn * d.ravel()[k] > sgn * best[0]:
                        best = (d.ravel()[k], (h, ti, s, s2, k))
    return best


def apply_strat(X, mv):
    h, ti, s, s2, k = mv
    m, o = np.unravel_index(k, (NM, NO))
    X[h, ti, s, m, o] -= 1; X[h, ti, s2, m, o] += 1


def push(X0, F, hs, sgn, kinds, target=3):
    """Greedy unit moves in direction sgn until |change| >= target or no improving move. Returns (achieved change, witness array)."""
    X = X0.copy(); ch = 0
    while sgn * ch < target:
        cand = []
        if "Y" in kinds:
            cand.append(("Y",) + best_year_move(X, F, hs, sgn))
        if "S" in kinds:
            cand.append(("S",) + best_strat_move(X, F, hs, sgn))
        cand = [c for c in cand if c[2] is not None and sgn * c[1] > 0]
        if not cand:
            break
        kind, d, mv = max(cand, key=lambda c: sgn * c[1])
        (apply_year if kind == "Y" else apply_strat)(X, mv)
        ch += d
    return ch, X


def verify(g, A_, lb, ub, xw, x, fixed_idx):
    ok = (xw >= -1e-9).all() and np.allclose(xw, np.rint(xw))
    ax = A_ @ xw
    ok = ok and (ax >= lb - 1e-7).all() and (ax <= ub + 1e-7).all()
    if fixed_idx is not None:
        ok = ok and np.array_equal(xw[fixed_idx], x[fixed_idx])
    return bool(ok)


def classify(c):
    ts = tuple(c["ts"])
    if ts in (ssd.WINDOWS["W1"], ssd.WINDOWS["W2"], ssd.WINDOWS["Wall"]):
        per = "window_union"
    elif len(ts) == 1:
        per = "year"
    else:
        per = "cum_not_window"
    ss = c["ss"]
    if ss is None:
        st = "all_strata"
    else:
        groups = {R4_OF[s] for s in ss}
        whole = all(set(ssd.R4_GROUPS[gi]) <= set(ss) for gi in groups)
        st = "R4_union" if whole else "sub_R4"
    return per, st


def merged_lines(rel):
    """{(h, window years, kpi): [member stratum tuples of merged unions]} from the S2 release."""
    out = {}
    for r_ in rel:
        if r_["h"] >= 0 and r_["hosp_only"]:
            out[(r_["h"], tuple(r_["ts"]), r_["kpi"])] = [tuple(range(NS))]           # no group line released: the whole hospital line is the union
        elif r_["h"] >= 0 and r_["merged"]:
            out[(r_["h"], tuple(r_["ts"]), r_["kpi"])] = [ln["ss"] for ln in r_["lines"] if len({R4_OF[s] for s in ln["ss"]}) > 1]
    return out


def effective_window(c, hs_ok, cov):
    """For every non-recipient hospital, the period restricted to its coverage is a union of windows restricted to its coverage."""
    T = set(c["ts"])
    for h in hs_ok:
        ch = T & cov[h]
        for W in (set(ssd.WINDOWS["W1"]), set(ssd.WINDOWS["W2"])):
            if (ch & W) and (ch & W) != (W & cov[h]):
                return False
    return True


def is_f1(c, hs_ok, merged, cov):
    """Window-level on coverage, R4-closed (or all-strata) quantity whose strata cut a merged (or hospital-only) line of a non-recipient
    hospital in a window inside its period (on that hospital's coverage)."""
    if not effective_window(c, hs_ok, cov):
        return False
    ss = set(range(NS)) if c["ss"] is None else set(c["ss"])
    for h in hs_ok:
        for (hh, wts, k), unions in merged.items():
            if hh == h and k == c["kpi"] and (set(wts) & cov[h]) and (set(wts) & cov[h]) <= set(c["ts"]):
                for u in unions:
                    if (ss & set(u)) and not set(u) <= ss:
                        return True
    return False


def run(coh, peers, recipients, log=print, classes_out=None):
    g = coh.grid
    s0 = [(Y, R.s0_report(coh, peers, Y)) for Y in (2016, 2017, 2018, 2019, 2020, 2021)]
    rel = R.s2_release(coh)
    cells = A.collect_universe(s0) + R.s2_universe_cells(coh)
    forms, meta, cm = A.quantity_forms(g, cells)
    cls = {}; cell_of = {}
    for c, ids in zip(cells, cm):
        for i in ids:
            cls.setdefault(i, (classify(c), c["hs"])); cell_of.setdefault(i, c)
    merged = merged_lines(rel)
    cov = {h: {t for ti, t in enumerate(YEARS) if g.n_ht[h, ti] > 0} for h in range(g.H)}
    Bp = I.Builder(g.nv); R.add_public(Bp, g); Ap, lbp, ubp = Bp.build()
    crow = []
    B = I.Builder(g.nv); R.add_public(B, g); R.add_s2_constraints(B, g, rel, reps=(2017, 2021))
    A_, lb, ub = B.build()
    x = coh.x
    assert (A_ @ x >= lb - 1e-9).all() and (A_ @ x <= ub + 1e-9).all()
    X0 = dense(g, x)
    sens = [i for i, m in enumerate(meta) if 1 <= m["true"] <= 9]
    rows = []
    for adv, r in [("A3", None)] + [("A3h", rr) for rr in recipients]:
        fixed_idx = None if r is None else np.flatnonzero(g.h == r)
        fixed = None if r is None else (fixed_idx, x[fixed_idx])
        ncl = dict(F1=0, F2=0, F3=0, F4=0)
        for i in sens:
            (per, st), hs = cls[i]
            if r is not None and tuple(hs) == (r,):
                continue                                   # quantity entirely inside the recipient's own hospital: not a disclosure
            hs_ok = [h for h in hs if h != r]
            F = dense(g, forms[i].astype(float)); F[F < 0] = 0
            res = {}
            for kinds in ("Y", "YS"):
                dd, Xd = push(X0, F, hs_ok, -1, kinds)
                du, Xu = push(X0, F, hs_ok, +1, kinds)
                ok = verify(g, A_, lb, ub, to_vec(g, Xd), x, fixed_idx) and verify(g, A_, lb, ub, to_vec(g, Xu), x, fixed_idx)
                fd, fu = float(forms[i] @ to_vec(g, Xd)), float(forms[i] @ to_vec(g, Xu))
                res[kinds] = ok and (fu - fd >= 3)
            if not res["YS"]:
                lo_, hi_, st_ = I.audit_form(forms[i].astype(float), Ap, lbp, ubp, g.nv, fixed=fixed, time_limit=60.0, ilp=True)
                own = np.zeros(g.nv, bool) if r is None else (g.h == r)
                q_ok = float(forms[i][~own] @ x[~own])
                if st_ != "timeout" and hi_ - lo_ <= 2:
                    ncl["F2"] += 1
                elif st in ("R4_union", "all_strata") and is_f1(cell_of[i], hs_ok, merged, cov):
                    ncl["F1"] += 1
                elif q_ok <= 2:
                    ncl["F3"] += 1
                else:
                    ncl["F4"] += 1
                    if DEBUG: print("F4 structure:", per, st, "hs", cell_of[i]["hs"], "years", cell_of[i]["ts"][0], cell_of[i]["ts"][-1], "strata", cell_of[i]["ss"], cell_of[i]["kpi"], meta[i]["kind"], "effwin", effective_window(cell_of[i], hs_ok, cov), "lp_width_public", hi_ - lo_, "recipient", r)
            rows.append(dict(adversary=adv, recipient="" if r is None else f"H{r + 1}", period=per, strata=st, kind=meta[i]["kind"],
                             value_band="1-2" if meta[i]["true"] <= 2 else "3-9", cert_Y=res["Y"], cert_YS=res["YS"]))
        crow.append(dict(adversary=adv, recipient="" if r is None else f"H{r + 1}", uncertified=sum(ncl.values()), **ncl, proof_consistent=ncl["F4"] == 0))
        log(f"{adv} {'' if r is None else r}: done {ncl}")
    df = pd.DataFrame(rows)
    out = (df.groupby(["adversary", "recipient", "period", "strata", "value_band"], dropna=False)
             .agg(sensitive=("cert_Y", "size"), certified_full_release=("cert_Y", "sum"), certified_audited_model=("cert_YS", "sum")).reset_index())
    out["uncertified"] = out["sensitive"] - out["certified_audited_model"]
    tot = (df.groupby(["adversary", "recipient"]).agg(sensitive=("cert_Y", "size"), certified_full_release=("cert_Y", "sum"),
                                                     certified_audited_model=("cert_YS", "sum")).reset_index())
    tot["uncertified"] = tot["sensitive"] - tot["certified_audited_model"]
    tot["period"] = "ALL"; tot["strata"] = "ALL"; tot["value_band"] = "ALL"
    if classes_out is not None:
        classes_out.extend(crow)
    return pd.concat([tot, out], ignore_index=True)


def suppress_keep_zero(df, cols):
    """Counts 1-9 -> "<10"; 0 stays 0 (so zero is distinguishable)."""
    df = df.copy()
    for c_ in cols:
        df[c_] = [("<10" if 1 <= v <= 9 else int(v)) for v in df[c_]]
    return df


def synthetic_cohort(seed=0):
    """Synthetic cohort with the public coverage pattern of the study (no ObsCare-derived values)."""
    cov = {0: (2018, 2020), 1: (2019, 2020), 2: (2014, 2020), 3: (2016, 2020), 4: (2015, 2020), 5: (2014, 2021), 6: (2015, 2020), 7: (2016, 2020), 8: (2015, 2020)}
    rng = np.random.default_rng(seed)
    X5 = np.zeros((9, 8, NS, NM, NO))
    for h, (a, b) in cov.items():
        for t in range(a, b + 1):
            n = int(rng.integers(300, 2500))
            p = rng.dirichlet([40, 25, 12, 3, 2, 0.08, 4])
            s = rng.choice(NS, n, p=p); m = rng.choice(NM, n, p=[.55, .17, .28])
            o = rng.choice(NO, n, p=[.6, .3, .1, 0.0]) if h != 5 else np.full(n, 3)
            np.add.at(X5[h, t - 2014], (s, m, o), 1)
    return R.Cohort(X5)


if __name__ == "__main__":
    if "--synthetic" in sys.argv:
        coh = synthetic_cohort()
        lab = [0, 0, 1, 0, 2, 2, 1, 1, 2]
        pl = {h: [g for g in range(9) if lab[g] == lab[h] and g != h] for h in range(9)}
        cl = []
        out = run(coh, {k: pl for k in KPIS}, recipients=[1, 8, 2], classes_out=cl)
        pd.set_option("display.width", 200)
        print(out[out.period == "ALL"].to_string(index=False))
        print(out[(out.period != "ALL") & (out.adversary == "A3")].to_string(index=False))
        print(suppress_keep_zero(pd.DataFrame(cl), ["uncertified", "F1", "F2", "F3", "F4"]).to_string(index=False))
    else:
        from spebench import run_common as rc
        from spebench.session import SPESession
        from peerbench.clustering import peers_from_labels
        log = rc.start("s2proof")
        s = SPESession()
        labels = rc.load_pickle("g0_real.pkl")["labels"]
        pl = peers_from_labels(labels)
        cl = []
        if DEBUG:      # structural diagnosis of F4 only (A3 + recipients H3, H9; prints no counts or values); writes nothing
            run(s.coh, {k: pl for k in KPIS}, recipients=[2, 8], log=log.info, classes_out=cl)
            sys.exit(0)
        out = run(s.coh, {k: pl for k in KPIS}, recipients=list(range(s.H)), log=log.info, classes_out=cl)
        rc.save_agg(out, "t1_s2_proof_check", sub="supplementary",
                    count_cols=["sensitive", "certified_full_release", "certified_audited_model", "uncertified"])
        from spebench import guard
        guard.safe_write(suppress_keep_zero(pd.DataFrame(cl), ["uncertified", "F1", "F2", "F3", "F4"]),
                         rc.RESULTS / "supplementary" / "t1_s2_proof_classes.csv")
        log.info("done")
