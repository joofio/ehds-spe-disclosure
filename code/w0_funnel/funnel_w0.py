"""W0 (post hoc relative to the frozen Section 15): funnel variants and tau^2 estimators for the non-DP RE funnel diagnosis.

The frozen pipeline (peerbench.central.g2, nonDP_RE) computes, per hospital h with leave-one-out peers P(h):
    z_h = (O/E_h^P - 1) / sqrt(s_h^2 + tau2_OE),   s_h = sqrt(V_h(a)) / E_h(a),
tau2_OE = winsorised Spiegelhalter estimate on the Global O/E (8 other hospitals as reference).

Linearising O/E_h^P at alpha ~ 0 with X_g = V_g u_g + e_g (e_g binomial, Var V_g):
    O/E_h^P - 1 ~ (V_h/E_h) (u_h - ubar_P) + (e_h - V_h sum_P e_g / V_P) / E_h
    Var = s_h^2 + c_h^2 tau2 (1 + q_h) + c_h^2 / V_P,   c_h = V_h/E_h, V_P = sum_P V_g, q_h = sum_P V_g^2 / V_P^2.
The frozen denominator keeps only s_h^2 + tau2_OE (tau2_OE ~ c^2 tau2): the reference terms c^2 tau2 q_h and c^2 / V_P are missing.
`z_contrast` below is the proposed fix (full contrast variance, tau2 on the logit/u scale by DerSimonian-Laird).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from peerbench.central import kpi_release as kr

Z1, Z2 = 1.959964, 3.09


# ---------------------------------------------------------------------------------------------------------------- tau^2
def tau2_spiegelhalter(oe, s, winsor: bool = True) -> float:
    """O/E scale. winsor=True reproduces benchmark.overdispersion_tau2 (k = 1 value clipped at each end for H = 9)."""
    z = (np.asarray(oe) - 1.0) / s
    H = len(z)
    if winsor:
        k = max(1, int(np.ceil(0.10 * H)))
        srt = np.sort(z)
        z = np.clip(z, srt[k], srt[-k - 1])
    phi = np.mean(z ** 2)
    if phi <= 1:
        return 0.0
    w = 1.0 / s ** 2
    return float((H * phi - (H - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))


def tau2_dl(y, v) -> float:
    """DerSimonian-Laird on y (estimates) with within variances v; centred on the weighted mean (H - 1 df)."""
    w = 1.0 / v
    mu = (w * y).sum() / w.sum()
    Q = (w * (y - mu) ** 2).sum()
    return float(max(0.0, (Q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())))


def tau2_reml(y, v, it=100) -> float:
    t = tau2_dl(y, v)
    for _ in range(it):
        w = 1.0 / (v + t)
        mu = (w * y).sum() / w.sum()
        t_new = max(0.0, ((w ** 2) * ((y - mu) ** 2 - v)).sum() / (w ** 2).sum() + 1.0 / w.sum())
        if abs(t_new - t) < 1e-12:
            break
        t = t_new
    return float(t)


def u_hat(X, V):
    """Per-hospital logit-scale excess relative to the external model: u_h ~ X_h / V_h, Var ~ 1 / V_h."""
    return X / V, 1.0 / V


# ---------------------------------------------------------------------------------------------------------------- O/E
def oe_ref(X, E, V, W, peers):
    """O/E, s, c = V_h(a)/E_h(a) and reference quantities for a peers dict (lists may include h; None = all others)."""
    al = kr.alpha_taylor(X, V, W, peers)
    oe, s, Ea, Va = kr.oe_taylor(X, E, V, W, al)
    H = len(X)
    Pm = kr.peer_matrix(peers, H)
    VP = Pm @ V
    q = (Pm @ (V ** 2)) / VP ** 2
    return dict(oe=oe, s=s, c=Va / Ea, VP=VP, q=q, alpha=al)


def ref_var(r, tau2_u, ref_tau=True, ref_samp=True):
    """Variance added to s^2: c^2 tau2 (1 + q) + c^2/V_P (switchable components for the decomposition)."""
    c2 = r["c"] ** 2
    return c2 * tau2_u * (1.0 + (r["q"] if ref_tau else 0.0)) + (c2 / r["VP"] if ref_samp else 0.0)


def z_contrast(X, E, V, W, peers):
    """PROPOSED FIX (post hoc). Peer-referenced O/E z with the full contrast variance:
        z_h = (O/E_h^P - 1) / sqrt(s_h^2 + c_h^2 tau2_DL (1 + q_h) + c_h^2 / V_P(h)),
    tau2_DL = DerSimonian-Laird on u_h = X_h / V_h (logit scale, all H hospitals, weighted-mean centred).
    Uses only the alpha-free sums X, E, V, W already released in 15.3.7, so it is post-processing (no extra privacy cost)."""
    r = oe_ref(X, E, V, W, peers)
    y, v = u_hat(X, V)
    t2 = tau2_dl(y, v)
    return (r["oe"] - 1.0) / np.sqrt(r["s"] ** 2 + ref_var(r, t2)), t2


def z_contrast_batch(X, E, V, W, Pm):
    """Vectorised z_contrast over a leading axis (X: (B, H); Pm = kr.peer_matrix(peers, H)). Returns (z, tau2_DL)."""
    al = kr.alpha_taylor_batch(X, V[None], W[None], Pm)
    Ea = E + V * al + W * al ** 2 / 2.0
    Va = np.maximum(V + W * al, 1e-12)
    oe, s2, c = (X + E) / Ea, Va / Ea ** 2, Va / Ea
    VP = Pm @ V
    q = (Pm @ V ** 2) / VP ** 2
    y = X / V
    mu = (V * y).sum(1, keepdims=True) / V.sum()
    Q = (V * (y - mu) ** 2).sum(1)
    t2 = np.maximum(0.0, (Q - (X.shape[1] - 1)) / (V.sum() - (V ** 2).sum() / V.sum()))
    return (oe - 1) / np.sqrt(s2 + c ** 2 * t2[:, None] * (1 + q) + c ** 2 / VP), t2


def flags_contrast_boot(X, E, V, W, peers, rng, B=500, levels=(0.95, 0.998)):
    """PROPOSED FUNNEL (post hoc). z_contrast with per-hospital thresholds from a parametric bootstrap of the whole pipeline:
    X* = V u* + N(0, V), u* ~ N(0, tau2_DL); alpha, O/E and tau2* are recomputed in every draw. Normal approximation to the
    binomial sums (n_h in the thousands). Returns (z, thresholds (len(levels), H), flags (len(levels), H) bool)."""
    H = len(X)
    Pm = kr.peer_matrix(peers, H)
    z, t2 = z_contrast_batch(np.asarray(X, float)[None], E, V, W, Pm)
    Xs = V * rng.normal(0.0, np.sqrt(t2[0]), (B, H)) + rng.normal(0.0, 1.0, (B, H)) * np.sqrt(V)
    zs, _ = z_contrast_batch(Xs, E, V, W, Pm)
    thr = np.quantile(np.abs(zs), levels, axis=0)
    return z[0], thr, np.abs(z[0])[None, :] > thr


def flag(z):
    a = np.abs(z)
    return (a > Z1).astype(int), (a > Z2).astype(int)


def ffr_expected(var_used, var_true, z=Z1):
    """Analytic FFR for N(0, var_true) tested against sqrt(var_used)."""
    return 2.0 * norm.sf(z * np.sqrt(var_used / var_true))
