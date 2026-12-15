"""DP mechanisms, post-processing and budget accounting for the sharing packages (methods_spec 13.4, 14.1)."""
from __future__ import annotations

import numpy as np

from .. import dp

DELTA = 1e-6
DQ_SHARE = 0.05


def discrete_laplace(counts, eps, sens, rng):
    """Two-sided geometric noise (discrete Laplace), P(Z=z) proportional to exp(-eps |z| / sens). Integer output."""
    c = np.asarray(counts)
    if np.isinf(eps):
        return c.copy()
    a = np.exp(-eps / sens)
    shape = c.shape
    g1 = rng.geometric(1.0 - a, size=shape) - 1          # numpy geometric has support 1,2,...
    g2 = rng.geometric(1.0 - a, size=shape) - 1
    return c.astype(np.int64) + (g1 - g2)


def project_simplex(v, total):
    """Euclidean projection of v onto {x >= 0, sum x = total} (sort-based; Duchi et al. 2008)."""
    v = np.asarray(v, float)
    if total <= 0:
        return np.zeros_like(v)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - total
    ind = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / ind > 0)[0][-1]
    theta = css[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def postprocess_tab(noisy0, noisy1, n):
    """Project the stacked two-layer vector onto {c >= 0, sum = n}; consistency c1 <= n_k holds by construction."""
    k = len(noisy0)
    x = project_simplex(np.concatenate([noisy0, noisy1]).astype(float), float(n))
    return x[:k], x[k:]


def postprocess_layers(noisy, n):
    """Generic: noisy is (cells x layers); project the whole stacked vector onto the scaled simplex."""
    x = project_simplex(np.asarray(noisy, float).ravel(), float(n))
    return x.reshape(np.shape(noisy))


# ------------------------------------------------------------------------------------------------------
# budget
# ------------------------------------------------------------------------------------------------------
def part_names(package: str, kpis) -> list[str]:
    kp = list(kpis)
    rob = [f"rob:{k}" for k in kp]
    if package == "FULL":
        return ["tab"] + [f"rob:{k}" for k in kp if k != "K1"] + ["dq"]
    if package == "MIN":
        return ["mom"] + rob + ["dq"]
    if package == "MARG":
        return ["marg"] + rob + ["dq"]
    if package == "RFF":
        return ["rff"] + rob + ["dq"]
    if package == "RFF_R":
        return ["rff"] + rob + ["risk", "dq"]
    raise ValueError(package)


def budget_split(package: str, eps_total: float, kpis=("K1",), peer_frac=0.5, dq=DQ_SHARE) -> dict:
    """Fractions of eps_total per released part. Section 14.1: after the S_DQ share, the rest is split between the
    peer summary (peer_frac) and the KPI x Robson tables (1 - peer_frac); the KPI part is divided equally over the
    KPI tables shared (and, for RFF_R, equally between the Robson tables and S_RISK). In PK-FULL the K1 outcome
    layer lives in S_TAB, so S_TAB takes the KPI share when only K1 is shared."""
    rest = 1.0 - dq
    ps, ks = rest * peer_frac, rest * (1 - peer_frac)
    parts = part_names(package, kpis)
    out = {"dq": dq}
    kp = list(kpis)
    if package == "FULL":
        others = [k for k in kp if k != "K1"]
        if not others:
            out["tab"] = (ps + ks)
        else:
            out["tab"] = ps
            for k in others:
                out[f"rob:{k}"] = ks / len(others)
    else:
        peer = {"MIN": "mom", "MARG": "marg", "RFF": "rff", "RFF_R": "rff"}[package]
        out[peer] = ps
        if package == "RFF_R":
            out["risk"] = ks / 2
            for k in kp:
                out[f"rob:{k}"] = ks / 2 / len(kp)
        else:
            for k in kp:
                out[f"rob:{k}"] = ks / len(kp)
    assert set(out) == set(parts)
    return {p: out[p] for p in parts}


def account(package: str, fractions: dict, eps_total: float = 1.0) -> tuple[float, float]:
    """Basic sequential composition: eps = sum of the parts' eps, delta = DELTA iff S_RFF is released."""
    eps = float(sum(fractions.values()) * eps_total)
    delta = DELTA if "rff" in fractions else 0.0
    return eps, delta


# ---- single entry points used by local_package AND by the membership-inference audit -------------------------
def release_counts(T, eps, sens, rng):
    return discrete_laplace(T, eps, sens, rng)


def release_laplace_vec(v, eps, l1_sens, rng):
    if np.isinf(eps):
        return np.asarray(v, float).copy()
    return np.asarray(v, float) + rng.laplace(0.0, l1_sens / eps, size=np.shape(v))


def release_rff(mu, n, eps, delta, rng):
    """Analytic Gaussian mechanism (Balle & Wang 2018) with L2 sensitivity 2/n; returns (noisy mean, sigma)."""
    if np.isinf(eps):
        return np.asarray(mu, float).copy(), 0.0
    sig = dp.analytic_gaussian_sigma(eps, delta, 2.0 / n)
    return mu + rng.normal(0.0, sig, size=np.shape(mu)), float(sig)
