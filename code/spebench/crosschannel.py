"""T3: cross-channel attack (spec 4). Three attackers with point estimates for the target cells."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds


def ipf_prior(A, rhs, nv, sweeps=30):
    """Iterative scaling of a flat prior to the released linear equalities (rows of A with 0/1 entries, rhs)."""
    x = np.ones(nv)
    A = sp.csr_matrix(A)
    rows = [(A.indices[A.indptr[i]:A.indptr[i + 1]], rhs[i]) for i in range(A.shape[0])]
    for _ in range(sweeps):
        for idx, r in rows:
            s = x[idx].sum()
            if s > 0:
                x[idx] *= r / s
    return x


def equality_rows(B):
    """Equality rows (lb == ub) of a Builder as (csr, rhs)."""
    A, lb, ub = B.build()
    eq = np.isclose(lb, ub)
    return A[eq], lb[eq]


def l1_solve(A, lb, ub, prior, nv, time_limit=60.0):
    """min sum |x - prior| s.t. lb <= A x <= ub, x integer >= 0, via t >= |x - prior|. Returns x (incumbent) or None."""
    I = sp.identity(nv, format="csr")
    Z = sp.csr_matrix((A.shape[0], nv))
    cons = [LinearConstraint(sp.hstack([A, Z]).tocsr(), lb, ub),
            LinearConstraint(sp.hstack([I, -I]).tocsr(), -np.inf, prior),       # x - t <= prior
            LinearConstraint(sp.hstack([-I, -I]).tocsr(), -np.inf, -prior)]     # -x - t <= -prior
    c = np.concatenate([np.zeros(nv), np.ones(nv)])
    integ = np.concatenate([np.ones(nv), np.zeros(nv)])
    r = milp(c, constraints=cons, integrality=integ, bounds=Bounds(np.zeros(2 * nv), np.full(2 * nv, np.inf)),
             options=dict(time_limit=time_limit, presolve=True))
    if r.x is None:       # no integer incumbent within the time limit: fall back to the LP relaxation (rounded) -- deviation D-19
        r = milp(c, constraints=cons, integrality=np.zeros(2 * nv), bounds=Bounds(np.zeros(2 * nv), np.full(2 * nv, np.inf)), options=dict(time_limit=time_limit, presolve=True))
    return None if r.x is None else np.rint(r.x[:nv])


def estimates(x, forms):
    """forms: list of (n_mask, o_mask) -> arrays (n_hat, o_hat)."""
    nh = np.array([float(x[n > 0].sum()) for n, _ in forms]); oh = np.array([float(x[o > 0].sum()) for _, o in forms])
    return nh, oh


def c1_fine_prior(x_syn, grid, n_ht):
    """Synthetic fine counts scaled by n_ht / n_syn_ht (cell-level estimates are sums of these scaled values)."""
    out = x_syn.astype(float).copy()
    key = {}
    for i, (h, t) in enumerate(zip(grid.h, grid.t)):
        key.setdefault((h, t), []).append(i)
    for (h, t), idx in key.items():
        s = out[idx].sum()
        out[idx] = out[idx] * (n_ht[h, grid.years.index(t)] / s) if s > 0 else out[idx]
    return out


def combine_prior(prior_c1, prior_c2):
    """C1 + C2 prior: the C1 estimate; with no C1 information (all zero) it reduces to the non-informative C2 prior."""
    return prior_c2 if prior_c1.sum() == 0 else prior_c1


def metrics(truth_n, truth_o, nh, oh):
    en = np.rint(nh); eo = np.rint(oh)
    rho_o = float((eo == truth_o).mean()); rho_n = float((en == truth_n).mean())
    mae = float(np.abs(oh - truth_o).mean())
    claim0 = eo == 0; claimn = (eo == en) & (en > 0)
    claims = claim0 | claimn
    prec = float((((claim0 & (truth_o == 0)) | (claimn & (truth_o == truth_n)))[claims]).mean()) if claims.any() else np.nan
    return dict(rho_O=rho_o, rho_n=rho_n, mae=mae, claim_precision=prec, n_claims=int(claims.sum()))
