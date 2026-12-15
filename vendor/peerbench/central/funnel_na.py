"""Noise-aware funnel (15.5)."""
from __future__ import annotations

import numpy as np

from .. import benchmark as bm
from .kpi_release import alpha_taylor_batch, oe_taylor, peer_matrix


def dp_variance(rel: dict, alpha, peers, b: dict) -> np.ndarray:
    """Delta-method DP variance of O/E per hospital. rel: noisy X, E, V, W (H,); b: Laplace scales per component (variance 2 b^2)."""
    X, E, V, W = rel["X"], rel["E"], rel["V"], rel["W"]
    H = len(X)
    sX, sE, sV, sW = (2.0 * b[c] ** 2 for c in ("X", "E", "V", "W"))
    Pm = peer_matrix(peers, H)
    num = Pm.sum(axis=1) * (sX + alpha ** 2 * sV + alpha ** 4 * sW / 4.0)
    den = (Pm @ V + (Pm @ W) * alpha) ** 2
    var_a = np.divide(num, den, out=np.zeros(H), where=den > 0)
    Dn = E + V * alpha + W * alpha ** 2 / 2.0
    R = (X + E) / Dn
    return (sX + (1 - R) ** 2 * sE + R ** 2 * alpha ** 2 * sV + R ** 2 * alpha ** 4 * sW / 4.0 + R ** 2 * (V + W * alpha) ** 2 * var_a) / Dn ** 2


def tau2_na(oe, s, sig2, winsor=0.10) -> float:
    """Spiegelhalter additive estimator run with within variance s^2 + sigma_DP^2 (winsorised, global definition)."""
    tot = np.sqrt(np.asarray(s, float) ** 2 + np.asarray(sig2, float))
    z0 = (np.asarray(oe, float) - 1.0) / tot
    return bm.overdispersion_tau2(z0, tot, winsor)


def z_na(oe, s, tau2, sig2):
    return (np.asarray(oe, float) - 1.0) / np.sqrt(np.asarray(s, float) ** 2 + tau2 + np.asarray(sig2, float))


def z_naive(oe, s, winsor=0.10):
    """Existing pipeline on the noisy numbers: tau2 from the noisy z, then z_re."""
    z = (np.asarray(oe, float) - 1.0) / np.asarray(s, float)
    t2 = bm.overdispersion_tau2(z, s, winsor)
    return bm.z_re(np.asarray(oe, float), np.asarray(s, float), t2), t2


def funnel_limits_na(E_grid, pbar, tau2, sigma_X2, var_alpha, z=1.959964):
    """1 +- z sqrt((1-pbar)/E + tau2 + sigma_DP^2(E)); sigma_DP^2(E) = (sigma_X^2 + E^2 pbar^2 (1-pbar)^2 Var(alpha)) / E^2."""
    E_grid = np.asarray(E_grid, float)
    sd = np.sqrt((1 - pbar) / E_grid + tau2 + (sigma_X2 + E_grid ** 2 * pbar ** 2 * (1 - pbar) ** 2 * var_alpha) / E_grid ** 2)
    return 1 - z * sd, 1 + z * sd


def exact_tail_flags(rel, peers, b, grid, tau2, oe, s, rng, n_sim=10_000, q=(0.025, 0.975)):
    """Secondary: parametric null. oe - 1 under the null ~ N(0, s^2 + tau2) + DP noise pushed through the same post-processing
    (fresh Laplace noise added to the released X, E, V, W, difference of the recomputed O/E from the unperturbed one).
    Flag = -1 / +1 when the observed O/E - 1 lies beyond the q quantiles."""
    H = len(rel["X"])
    Pm = peer_matrix(peers, H)
    def noise(shape):
        out = {}
        for c in ("X", "E", "V", "W"):
            bc = b[c]
            if bc == 0.0:
                out[c] = np.zeros(shape)
            else:
                a = np.exp(-grid / bc)
                out[c] = ((rng.geometric(1 - a, size=shape) - 1) - (rng.geometric(1 - a, size=shape) - 1)) * grid
        return out
    nz = noise((n_sim, H))
    pert = {c: rel[c][None, :] + nz[c] for c in nz}
    al0 = alpha_taylor_batch(rel["X"][None, :], rel["V"][None, :], rel["W"][None, :], Pm)[0]
    oe0, _, _, _ = oe_taylor(rel["X"], rel["E"], rel["V"], rel["W"], al0)
    al = alpha_taylor_batch(pert["X"], pert["V"], pert["W"], Pm)
    oe1, _, _, _ = oe_taylor(pert["X"], pert["E"], pert["V"], pert["W"], al)
    dp_part = oe1 - oe0[None, :]
    samp = rng.normal(0.0, np.sqrt(np.asarray(s) ** 2 + tau2), size=(n_sim, H))
    null = samp + dp_part
    lo, hi = np.quantile(null, q[0], axis=0), np.quantile(null, q[1], axis=0)
    d = np.asarray(oe) - 1.0
    return np.where(d < lo, -1, np.where(d > hi, 1, 0))
