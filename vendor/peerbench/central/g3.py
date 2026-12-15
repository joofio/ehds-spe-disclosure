"""G3: disclosure of what is actually released (15.6.3, Amendment A). MIA with the exact Laplace LLR and the G3-P2 partition-radius search."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from ..riskmodel import linpred
from ..sharing import disclosure as dis
from . import accounting as acc, energy_release as er
from .lattice import lattice_corners
from .mia_central import auc_bound, laplace_llr
from .partition_radius import analytic_radius_bound, exact_partition, pam_margin, radius_search

N_TRIALS = 1000
FPRS = (0.01, 0.001)


def record_contrib(p, y):
    """(X, E, V, W) contribution of one record."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    return np.stack([y - p, p, p * (1 - p), p * (1 - p) * (1 - 2 * p)], axis=-1)


class Attack:
    """Per-dataset attack context: observed patients, corner records, T helpers. Everything in memory."""

    def __init__(self, ctx, seed=0):
        self.ctx = ctx
        self.rng = np.random.default_rng([20261209, 15, 3, seed])
        P, cb = ctx.P, ctx.cb
        self.Xc = lattice_corners(cb)
        if "preterm" in P.K.columns:
            self.Xc["preterm"] = (self.Xc["ga"] < 37).astype(int) if "ga" in self.Xc else 0
        self.Uc = cb.emb.transform(self.Xc[ctx.dom.names])
        self.S_strata = len(ctx.dom.strata_names)
        self.sc = ctx.dom.stratum_fn(self.Xc)
        self.p_obs, self.stratum_obs = {}, ctx.dom.stratum_fn(P.K)
        for k in ctx.kpis:
            self.p_obs[k] = expit(ctx.eta[k])
        self.p_corner = {}
        Mc = ctx.dom.design_fn(self.Xc)
        for k in ctx.kpis:
            self.p_corner[k] = expit(linpred(ctx.models[k], Mc))
        # atom index of every observed patient (for the T row)
        self.at = ctx.at

    def kpi_vec(self, k, rec):                                           # observed record index -> (contribution vector, stratum, in denominator)
        den = bool(self.ctx.den[k][rec])
        if not den:
            return np.zeros(4), -1, 0.0, 0.0
        p, y = self.p_obs[k][rec], self.ctx.y[k][rec]
        return record_contrib(p, y), int(self.stratum_obs[rec]), 1.0, float(y)

    def shifts_kpi(self, k, in_spec, out_spec):
        """Shift vector of the KPI release (X,E,V,W, then n and O per stratum) for replacing record out_spec by in_spec."""
        S = self.S_strata
        v = np.zeros(4 + 2 * S)
        for (c, s, d, y), sgn in ((in_spec, 1.0), (out_spec, -1.0)):
            v[:4] += sgn * c
            if s >= 0:
                v[4 + s] += sgn * d; v[4 + S + s] += sgn * y
        return v

    def scales_kpi(self, bud, k):
        sc = bud["scale"][k]
        return np.array([sc["X"], sc["E"], sc["V"], sc["W"]] + [sc["SR"]] * (2 * self.S_strata))


def size_classes(n, names, active):
    order = np.argsort(n)
    return {"smallest": int(order[0]), "median": int(order[len(order) // 2]), "largest": int(order[-1])}


def row_T_shift(at, ctx, h, r_atom, u_in, u_out, D_cap, rng=None):
    """Clipped-T row of h under (c_h - e_r + e_in) and (c_h - e_r + e_out): both returned as (H-1,) arrays aligned on the other hospitals."""
    C, U, n = at.C, at.U, ctx.n
    H = C.shape[0]
    others = np.array([g for g in range(H) if g != h])
    Dl = ctx.Delta
    d_r = Dl[r_atom]                                              # distances of the removed atom to all observed atoms
    from scipy.spatial.distance import cdist
    d_in = cdist(u_in[None], U)[0]; d_out = cdist(u_out[None], U)[0]
    Cg = C
    Sh = ctx.S[h]; Shh = Sh[h]
    out = []
    for d_new, u_new in ((d_in, u_in), (d_out, u_out)):
        Sbb = Shh - 2.0 * (C[h] @ d_r)                           # (c_h - e_r)' Delta (c_h - e_r) with Delta_rr = 0
        # exact: (c_h - e_r) . d_new = c_h . d_new - Delta(r, new); Delta(r, new) = |U[r]-u_new|
        d_rn = float(np.linalg.norm(U[r_atom] - u_new))
        cb_d = float(C[h] @ d_new) - d_rn
        Shh_new = Sbb + 2.0 * cb_d
        Shg_base = Sh[others] - (Cg[others] @ d_r)
        Shg_new = Shg_base + Cg[others] @ d_new
        Sgg = np.diag(ctx.S)[others]
        nh, ng = n[h], n[others]
        EV = 2.0 * Shg_new / (nh * ng) - Shh_new / nh ** 2 - Sgg / ng ** 2
        T = np.minimum(EV, D_cap ** 2) - Shh_new / (nh ** 2 * (nh - 1.0)) - Sgg / (ng ** 2 * (ng - 1.0))
        out.append(T)
    return out[0], out[1]


def mia_setting(att: Attack, h: int, eps: float, target: str, variant: str, rng, n_trials=N_TRIALS):
    """Returns dict component -> (s_in, s_out). variant in {'C-MPC', 'C-MAIN-full', 'C-MAIN-partition'}."""
    ctx = att.ctx
    H = ctx.H
    peer_mode = "mpc" if variant == "C-MPC" else "dp"
    bud = acc.budget_central(eps, ctx.kpis, peer_mode)
    hospital_idx = np.flatnonzero(ctx.P.hosp == h)
    other_idx = np.flatnonzero(ctx.P.hosp != h)
    comps = {}                                        # component name -> (shift matrix, scale vector)
    kshift = {k: [] for k in ctx.kpis}
    tshift = []
    tin_rows, tout_rows = [], []
    for t in range(n_trials):
        r = int(rng.choice(hospital_idx))
        if target == "random":
            x_in = int(rng.choice(hospital_idx))
            x_out = int(rng.choice(other_idx))
            u_in = att.at.U[att_atom(att, x_in)]; u_out = att.at.U[att_atom(att, x_out)]
            specs_in = {k: att.kpi_vec(k, x_in) for k in ctx.kpis}
            specs_out = {k: att.kpi_vec(k, x_out) for k in ctx.kpis}
        else:                                         # worst case: farthest lattice corner from h's mean embedding, outcome opposite to predicted risk
            mu = (att.at.C[h] @ att.at.U) / att.at.C[h].sum()
            c = int(np.argmax(np.linalg.norm(att.Uc - mu[None, :], axis=1)))
            u_in = att.Uc[c]
            cand = rng.choice(other_idx, size=min(300, len(other_idx)), replace=False)
            far = cand[np.argmax(np.linalg.norm(att.at.U[[att_atom(att, i) for i in cand]] - u_in[None, :], axis=1))]
            x_out = int(far); u_out = att.at.U[att_atom(att, x_out)]
            specs_in = {}
            for k in ctx.kpis:
                p = att.p_corner[k][c]; y = 0.0 if p >= 0.5 else 1.0
                specs_in[k] = (record_contrib(p, y), int(att.sc[c]), 1.0, y)
            specs_out = {k: att.kpi_vec(k, x_out) for k in ctx.kpis}
        for k in ctx.kpis:
            kshift[k].append(att.shifts_kpi(k, specs_in[k], specs_out[k]))
        if variant != "C-MPC":
            Tin, Tout = row_T_shift(att.at, ctx, h, att_atom(att, r), u_in, u_out, ctx.D_cap)
            tin_rows.append(Tin); tout_rows.append(Tout)
    res = {}
    allS, allB = [], []
    for k in ctx.kpis:
        Sm = np.array(kshift[k]); b = att.scales_kpi(bud, k)
        res[k] = (Sm, b); allS.append(Sm); allB.append(b)
    if variant != "C-MPC":
        eps_peer = bud["eps_peer"]
        sens = ctx.sens
        others = np.array([g for g in range(H) if g != h])
        bT = (H - 1) * np.maximum(sens[h], sens[others]) / eps_peer
        Tin, Tout = np.array(tin_rows), np.array(tout_rows)
        res["Trow"] = (Tin - Tout, bT)
        if variant == "C-MAIN-full":
            allS.append(Tin - Tout); allB.append(bT)
    out = {}
    for name, (Sm, b) in res.items():
        if name == "Trow" and variant == "C-MAIN-partition":
            continue
        out[name] = score(Sm, b, rng)
    if variant == "C-MPC" or variant == "C-MAIN-full":
        out["all"] = score(np.hstack(allS), np.concatenate(allB), rng)
    if variant == "C-MAIN-partition":
        out["partition+KPI"] = score_partition(att, h, eps, res, bud, rng, Tin, Tout, np.hstack(allS), np.concatenate(allB))
    return out


def att_atom(att, i):
    return int(att.at.atom_id[i])


def score(Sm, b, rng):
    """LLR scores: in = shift + Laplace, out = Laplace (the attacker knows both means and the noise scale)."""
    ok = b > 0
    n = Sm.shape[0]
    z_in = rng.laplace(0.0, np.where(ok, b, 1.0), size=Sm.shape) * ok
    z_out = rng.laplace(0.0, np.where(ok, b, 1.0), size=Sm.shape) * ok
    s_in = laplace_llr(Sm + z_in, Sm, 0.0 * Sm, b)           # obs under D_in: mean_in = Sm (shift), mean_out = 0
    s_out = laplace_llr(z_out, Sm, 0.0 * Sm, b)
    # laplace_llr = (|obs - mean_out| - |obs - mean_in|)/b: positive favours "in"
    return s_in, s_out


def score_partition(att, h, eps, res, bud, rng, Tin, Tout, Sk, bk):
    """Partition-only release: 1[P^ = P(T_in)] - 1[P^ = P(T_out)] plus the exact LLR of the KPI components."""
    ctx = att.ctx
    H = ctx.H
    s_k_in, s_k_out = score(Sk, bk, rng)
    T0 = ctx.T_clip.copy()
    iu = np.triu_indices(H, 1)
    eps_peer = bud["eps_peer"]
    B = er.pair_scales(ctx.n, ctx.diam, ctx.D_cap, eps_peer, ctx.sens)
    n_t = Tin.shape[0]
    others = np.array([g for g in range(H) if g != h])
    def part(Tm):
        D = er.D_from_T(Tm)
        return exact_partition(D, 3, ctx.ds.min_size)
    def same(a, c):
        return float(a is not None and c is not None and np.array_equal(a[:, None] == a[None, :], c[:, None] == c[None, :]))
    s_in = np.zeros(n_t); s_out = np.zeros(n_t)
    for i in range(n_t):
        Pin, Pout = part(_with_row(T0, h, others, Tin[i])), part(_with_row(T0, h, others, Tout[i]))
        for Trow, store in ((Tin[i], s_in), (Tout[i], s_out)):
            Ph = part(_with_row(T0, h, others, Trow) + _lap_sym(B, H, rng))
            store[i] = same(Ph, Pin) - same(Ph, Pout)
    return s_in + s_k_in, s_out + s_k_out


def _with_row(T0, h, others, row):
    Tm = T0.copy(); Tm[h, others] = row; Tm[others, h] = row
    return Tm


def _lap_sym(B, H, rng):
    iu = np.triu_indices(H, 1)
    z = np.zeros((H, H)); z[iu] = rng.laplace(0.0, B[iu])
    return z + z.T


def summarize(s_in, s_out, eps, seed=0):
    m = dis.attack_metrics(s_in, s_out, FPRS, 0.05, seed)
    m["auc_bound"] = auc_bound(eps) if np.isfinite(eps) else 1.0
    return m


def radius_table(ctx, cap=50, n_remove=200, k=3):
    """G3-P2: per hospital the greedy empirical radius (an upper bound on the true radius) and the analytic lower bound."""
    names = ctx.ds.info.get("pseudo") or [f"H{h + 1}" for h in range(ctx.H)]
    Xc = lattice_corners(ctx.cb)
    if "preterm" in ctx.P.K.columns:
        pass
    Uc = ctx.cb.emb.transform(Xc[ctx.dom.names])
    C = ctx.at.C
    D0 = er.D_from_T(ctx.E_U)
    P0 = exact_partition(D0, k, ctx.ds.min_size)
    gap = float(pam_margin(D0[None], P0, k, ctx.ds.min_size)[0])
    rows = []
    for h in range(ctx.H):
        path = radius_search(C, ctx.at.U, h, Uc, k=k, min_size=ctx.ds.min_size, cap=cap, n_remove=n_remove, return_path=True)
        rb = analytic_radius_bound(D0, ctx.n, h, gap, ctx.diam, ctx.D_cap)
        rows.append(dict(hospital=names[h], n=int(ctx.n[h]), k=k, r_h_empirical=int(path["r"]), r_h_bound=float(rb), first_margin=float(path["margins"][0]) if path["margins"] else np.nan,
                         pam_gap=gap, capped=bool(path["r"] >= cap)))
    return pd.DataFrame(rows)
