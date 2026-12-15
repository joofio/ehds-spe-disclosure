"""Linear/integer feasibility audit of a release (spec 2.5). LP first, ILP only when the LP interval is not a point.
Every constraint is a row lb <= a.x <= ub over the fine-cell variables x >= 0, x integer."""
from __future__ import annotations
import math
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from joblib import Parallel, delayed


class Builder:
    def __init__(self, nv):
        self.nv = nv
        self.rows, self.lb, self.ub, self.tag = [], [], [], []

    def add(self, form, lo, hi, tag=""):
        """form: 1-D bool/float array or csr row. lo/hi may be +-inf."""
        r = form if sp.issparse(form) else sp.csr_matrix(np.asarray(form, float)[None, :])
        self.rows.append(r); self.lb.append(lo); self.ub.append(hi); self.tag.append(tag)

    def add_eq(self, form, value, tag=""):
        self.add(form, value, value, tag)

    def add_ratio(self, num, den, r, hw, tag=""):
        """(r-hw) den <= num <= (r+hw) den: a rounded rate/share released for num/den (both linear forms)."""
        num = np.asarray(num, float); den = np.asarray(den, float)
        self.add(num - (r - hw) * den, 0.0, np.inf, tag)
        self.add(num - (r + hw) * den, -np.inf, 0.0, tag)

    def add_matrix(self, A, lo, hi, tag=""):
        A = sp.csr_matrix(A)
        self.rows.append(A)
        self.lb += list(np.broadcast_to(lo, A.shape[0])); self.ub += list(np.broadcast_to(hi, A.shape[0]))
        self.tag += [tag] * A.shape[0]

    def build(self, exclude_tags=()):
        ex = set(exclude_tags)
        keep = np.array([not (set(t.split('|')) & ex) for t in self.tag])
        if not self.rows:
            return sp.csr_matrix((0, self.nv)), np.zeros(0), np.zeros(0)
        A = sp.vstack(self.rows, format="csr")
        return A[keep], np.array(self.lb)[keep], np.array(self.ub)[keep]


def _solve(c, A, lb, ub, nv, integer, fixed=None, time_limit=60.0):
    lo = np.zeros(nv); hi = np.full(nv, np.inf)
    if fixed is not None:
        idx, val = fixed
        lo[idx] = val; hi[idx] = val
    cons = LinearConstraint(A, lb, ub) if A.shape[0] else None
    r = milp(c, constraints=cons, integrality=np.ones(nv) if integer else np.zeros(nv), bounds=Bounds(lo, hi),
             options=dict(time_limit=time_limit, presolve=True))
    return r


def audit_form(form, A, lb, ub, nv, fixed=None, time_limit=60.0, ilp=True):
    """Returns (min, max, status) with status in {'lp','ilp','timeout','infeasible'}. Timeouts keep the LP interval (conservative)."""
    c = np.asarray(form.todense(), float).ravel() if sp.issparse(form) else np.asarray(form, float)
    lo = _solve(c, A, lb, ub, nv, False, fixed, time_limit)
    if lo.status == 2:
        return (np.nan, np.nan, "infeasible")
    hi = _solve(-c, A, lb, ub, nv, False, fixed, time_limit)
    if lo.status != 0 or hi.status != 0:
        return (-np.inf, np.inf, "timeout")
    lmin, lmax = lo.fun, -hi.fun
    amin, amax = math.ceil(lmin - 1e-6), math.floor(lmax + 1e-6)
    if amin >= amax or not ilp:
        return (amin, amax, "lp")
    st = "ilp"
    ri = _solve(c, A, lb, ub, nv, True, fixed, time_limit)
    ra = _solve(-c, A, lb, ub, nv, True, fixed, time_limit)
    if ri.status == 0:
        amin = round(ri.fun)
    else:
        st = "timeout"
    if ra.status == 0:
        amax = round(-ra.fun)
    else:
        st = "timeout"
    return (amin, amax, st)


def _chunk(forms, A, lb, ub, nv, fixed, tl, ilp):
    return [audit_form(f, A, lb, ub, nv, fixed, tl, ilp) for f in forms]


def audit(forms, A, lb, ub, nv, fixed=None, time_limit=60.0, ilp=True, n_jobs=1):
    """forms: list of dense/sparse rows. Returns list of (min, max, status)."""
    if n_jobs == 1 or len(forms) < 4:
        return _chunk(forms, A, lb, ub, nv, fixed, time_limit, ilp)
    chunks = np.array_split(np.arange(len(forms)), min(n_jobs * 4, len(forms)))
    res = Parallel(n_jobs=n_jobs)(delayed(_chunk)([forms[i] for i in ch], A, lb, ub, nv, fixed, time_limit, ilp) for ch in chunks)
    return [r for rr in res for r in rr]


# ---- inversion of rounded derived statistics (channel 3) ------------------------------------------------------
def rate_interval(n, rate_pct, dp=1):
    """Integers O in [0, n] whose rate 100 O / n rounds to rate_pct at dp decimals."""
    return [o for o in range(n + 1) if round(100.0 * o / n + 1e-9, dp) == round(rate_pct, dp)] if n > 0 else []


def byar_interval(E, lo_rounded, hi_rounded, dp=2, o_max=None, e_slack=0.0):
    """Integers O whose Byar 95% CI for O/E rounds to (lo, hi) at dp decimals. E may be a range (E_lo, E_hi) (rounded E): consistency
    is tested on an 11-point E grid."""
    from peerbench.benchmark import byar
    Es = np.linspace(E[0], E[1], 11) if isinstance(E, tuple) else [E]
    o_max = o_max if o_max is not None else int(5 * max(Es) + 50)
    ok = []
    for o in range(o_max + 1):
        for e in Es:
            lo, hi = byar(o, e)
            if round(lo, dp) == round(lo_rounded, dp) and round(hi, dp) == round(hi_rounded, dp):
                ok.append(o); break
    return ok
