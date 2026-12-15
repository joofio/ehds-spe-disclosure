"""A1 (knows all but one record): determinacy of the KPI outcome by count-based releases, and the S2c likelihood-ratio attack (spec 2.5)."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata
from . import ssd
from .grid import KPIS, M_CS, M_IV
from . import reports as R


def fine_outcome(grid, k):
    """Per fine variable: in denominator of k (bool) and outcome y_k (0/1)."""
    return grid._den[k], grid._num[k].astype(int)


def determinacy_s1(grid, x, cells, k):
    """Share of K-denominator patients whose fine cell lies in the denominator support of some released cell of KPI k (a flip changes O there)."""
    den, _ = fine_outcome(grid, k)
    cov = np.zeros(grid.nv, bool)
    seen = set()
    for c in cells:
        if c["supp"] or c["kpi"] != k or c["key"] in seen:
            continue
        seen.add(c["key"]); cov |= grid.n_mask(c["hs"], c["ts"], c["ss"], k)
    return float(x[cov & den].sum() / x[den].sum())


def determinacy_s2(coh, rel, g0, k):
    """Share determined for S2: flip changes a released group rate (1 dp) or a window O/E (2 dp). Computed per fine cell."""
    g = coh.grid
    den, y = fine_outcome(g, k)
    det = np.zeros(g.nv, bool)
    by = {(r["h"], r["window"]): r for r in rel if r["kpi"] == k}
    for i in np.flatnonzero(den & (coh.x > 0)):
        h, t, s, yy = g.h[i], g.t[i], g.s[i], y[i]
        wsub = "W1" if t <= 2017 else "W2"
        for w in (wsub, "Wall"):
            r = by.get((h, w))
            if r is None:
                continue
            st = g0["per"][(k, w)]
            if not np.isnan(st["oe"][h]) and st["Ea"][h] > 0:
                d = (-1.0 if yy else 1.0) / st["Ea"][h]       # flipping removes / adds one event
                if round(st["oe"][h] + d, 2) != round(st["oe"][h], 2):
                    det[i] = True
            for ln in r["lines"]:
                if s in ln["ss"]:
                    n_, o_ = ln["n"], ln["O"]
                    o2 = o_ - 1 if yy else o_ + 1
                    if round(100 * o2 / n_, 1) != round(100 * o_ / n_, 1):
                        det[i] = True
        if det[i]:
            continue
    return float(coh.x[det & den].sum() / coh.x[den].sum())


# ---- S2c likelihood ratio --------------------------------------------------------------------------------------------
def s2c_llr(P, k, rng, hosp_arr=None):
    """Exact LR attack on cell-key perturbed counts (K=k). P: Prepared dataset (patient-level, memory only). Returns AUC and TPR at FPR=0.01."""
    y, den = P.y_den(k)
    idx = np.flatnonzero(den)
    h, t, s, yy = P.h[idx], P.year[idx], P.r7[idx], y[idx]
    grp = np.zeros(7, int)
    for gi, gm in enumerate(ssd.R4_GROUPS):
        grp[list(gm)] = gi
    g = grp[s]
    rk = rng.integers(0, 256, len(idx))
    wsub = np.where(t <= 2017, 1, 2)
    score = np.zeros(len(idx))
    for w, mask in (("sub", np.ones(len(idx), bool)), ("all", np.ones(len(idx), bool))):
        wid = wsub if w == "sub" else np.zeros(len(idx), int)
        for level in ("hosp", "group"):
            key = h * 100 + wid * 10 + (g if level == "group" else 9)
            u, inv = np.unique(key, return_inverse=True)
            O = np.bincount(inv, weights=yy)
            ck = np.bincount(inv, weights=rk).astype(np.int64) % 256 if False else (np.bincount(inv, weights=rk).astype(np.int64) % 256)
            ot = np.maximum(O + ssd.ckm_d(ck), 0)          # perturbed counts observed by the attacker
            o_tot = O[inv]; ot_p = ot[inv]
            o1 = np.where(yy == 1, o_tot, o_tot + 1)        # counts under y = 1 for this patient
            o0 = np.where(yy == 1, o_tot - 1, o_tot)        # counts under y = 0
            lp1 = ssd.ptable_logprob(ot_p - o1); lp0 = ssd.ptable_logprob(ot_p - o0)
            lp1 = np.where(np.isinf(lp1), -30.0, lp1); lp0 = np.where(np.isinf(lp0), -30.0, lp0)
            score += lp1 - lp0
    pos, neg = score[yy == 1], score[yy == 0]
    r = rankdata(np.concatenate([pos, neg]))
    auc = (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    thr = np.quantile(neg, 0.99)
    tpr = float((pos > thr).mean())
    return dict(auc=float(auc), tpr_at_fpr_001=tpr)
