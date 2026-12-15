"""Benchmarking within peer groups (methods_spec Section 4.1-4.4). Atom-level engine: O/E needs only
counts per (hospital, atom) because the risk model is a function of the case-mix pattern."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm


def wilson(o, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = o / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(c - h, 0.0), min(c + h, 1.0))


def robson_standardised(y, strata, hospital, weights=None, n_strata=None):
    """Direct standardisation with fixed pooled weights. Returns per-hospital (SR, SE)."""
    y, strata, hospital = map(np.asarray, (y, strata, hospital))
    S = n_strata or int(strata.max()) + 1
    if weights is None:
        weights = np.bincount(strata, minlength=S) / len(strata)
    out = {}
    for h in np.unique(hospital):
        m = hospital == h
        n = np.bincount(strata[m], minlength=S).astype(float)
        o = np.bincount(strata[m], weights=y[m], minlength=S)
        r = np.divide(o, n, out=np.zeros(S), where=n > 0)
        var = np.sum(np.where(n > 0, weights ** 2 * r * (1 - r) / np.maximum(n, 1), 0))
        out[h] = (float(np.sum(weights * r)), float(np.sqrt(var)))
    return out


def solve_alpha(eta, w, target, lo=-5.0, hi=5.0):
    """alpha such that sum_i w_i expit(eta_i + alpha) = target (calibration-in-the-large to the peers)."""
    f = lambda a: float(np.dot(w, expit(eta + a)) - target)
    flo, fhi = f(lo), f(hi)
    if flo > 0:
        return lo
    if fhi < 0:
        return hi
    return brentq(f, lo, hi, xtol=1e-12, rtol=1e-14)


peer_recalibrate = solve_alpha


def byar(o, e, z=1.959964):
    lo = o * (1 - 1 / (9 * o) - z / (3 * np.sqrt(o))) ** 3 / e if o > 0 else 0.0
    o1 = o + 1
    hi = o1 * (1 - 1 / (9 * o1) + z / (3 * np.sqrt(o1))) ** 3 / e
    return lo, hi


def oe_from_counts(eta_atom, C, O, peers: dict | None):
    """eta_atom: H x A (row h = LOHO model^{(-h)} on atoms); C: H x A counts; O: (H,) observed CS counts;
    peers[h] = list of peer hospitals (None = Global: all others). Returns dict of arrays."""
    H = C.shape[0]
    E = np.zeros(H); V = np.zeros(H); alpha = np.zeros(H)
    for h in range(H):
        P = [g for g in range(H) if g != h] if peers is None else list(peers[h])
        if len(P) == 0:
            E[h] = V[h] = np.nan; continue
        w = C[P].sum(axis=0)
        alpha[h] = solve_alpha(eta_atom[h], w, O[P].sum())
        p = expit(eta_atom[h] + alpha[h])
        E[h] = C[h] @ p
        V[h] = C[h] @ (p * (1 - p))
    oe = O / E
    s = np.sqrt(V) / E
    return dict(O=O.astype(float), E=E, V=V, oe=oe, s=s, z=(O - E) / np.sqrt(V), alpha=alpha)


def overdispersion_tau2(z, s, winsor=0.10):
    """Spiegelhalter additive random-effects overdispersion on winsorised z (methods_spec 4.4)."""
    z = np.asarray(z, float); s = np.asarray(s, float)
    H = len(z)
    k = max(1, int(np.ceil(winsor * H)))          # rank-based: with H = 9 the single most extreme value at each end
    srt = np.sort(z)
    zw = np.clip(z, srt[k], srt[-k - 1])
    phi = np.mean(zw ** 2)
    if phi <= 1:
        return 0.0
    w = 1.0 / s ** 2
    return float((H * phi - (H - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))


def flags(z, z1=1.959964, z2=3.09):
    """-2 low alarm, -1 low alert, 0 in control, 1 high alert, 2 high alarm."""
    z = np.asarray(z, float)
    f = np.zeros(len(z), int)
    f[z > z1] = 1; f[z > z2] = 2; f[z < -z1] = -1; f[z < -z2] = -2
    return f


def z_re(oe, s, tau2):
    return (oe - 1.0) / np.sqrt(s ** 2 + tau2)


def funnel_limits(E_grid, pbar, tau2, z=1.959964):
    se = np.sqrt(E_grid * (1 - pbar) / E_grid ** 2 + tau2)
    return 1 - z * se, 1 + z * se


FLAG_LABELS = {-2: "low alarm", -1: "low alert", 0: "in control", 1: "high alert", 2: "high alarm"}


def benchmark_defs(eta_atom, C, O, defs: dict, winsor=0.10, z1=1.959964, z2=3.09):
    """defs: name -> peers dict (or None for Global). tau2 is estimated once on Global and reused."""
    g = oe_from_counts(eta_atom, C, O, None)
    tau2 = overdispersion_tau2(g["z"], g["s"], winsor)
    out = {}
    for name, pe in defs.items():
        r = g if pe is None else oe_from_counts(eta_atom, C, O, pe)
        r = dict(r)
        r["z_re"] = z_re(r["oe"], r["s"], tau2)
        r["flag"] = flags(r["z_re"], z1, z2)
        r["flag_unadj"] = flags(r["z"], z1, z2)
        r["tau2"] = tau2
        out[name] = r
    return out, tau2
