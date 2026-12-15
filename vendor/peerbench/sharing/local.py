"""Local (institution-side) summaries and packages (methods_spec 13.3, 13.4, 14.1).

Everything here runs on ONE institution's rows and returns domain-indexed arrays only; a Package never contains an
array indexed by patient (`guard` enforces it)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import dp
from . import mechanisms as mech
from .codebook import RISK_BINS, Codebook

KPI_LAYERS = {"K1": 2}           # K1: denominator = all deliveries -> layers {0, 1}; others {not in denominator, 0, 1}


def n_layers(kpi: str) -> int:
    return KPI_LAYERS.get(kpi, 3)


def kpi_layer(code: np.ndarray, kpi: str) -> np.ndarray:
    """code in {0: not in denominator, 1: KPI = 0, 2: KPI = 1} -> layer index of the shared table."""
    code = np.asarray(code, int)
    return code - 1 if kpi == "K1" else code


@dataclass
class Package:
    institution: int
    codebook_hash: str
    n: int                                   # public n_h
    parts: dict = field(default_factory=dict)
    eps_spent: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)  # encoding, package id, noise scales (public)


# ---- summaries ---------------------------------------------------------------------------------------
def summarise_tab(K: pd.DataFrame, codes: dict, cb: Codebook, coarse: bool, kpis=("K1",)):
    """S_TAB: atom x layer counts for each KPI in `kpis`. Sparse on the full lattice, dense on the coarse lattice."""
    dom = cb.domain
    if coarse:
        cid = dom.coarse_fn(K)
        if (cid < 0).any():
            raise ValueError("records outside the coarse lattice")
        size = dom.n_coarse
        out = {}
        for k in kpis:
            T = np.zeros((size, n_layers(k)), dtype=np.int64)
            np.add.at(T, (cid, kpi_layer(codes[k], k)), 1)
            out[k] = T
        return None, out
    ids = dom.encode(K)
    uniq, inv = np.unique(ids, return_inverse=True)
    out = {}
    for k in kpis:
        T = np.zeros((len(uniq), n_layers(k)), dtype=np.int64)
        np.add.at(T, (inv, kpi_layer(codes[k], k)), 1)
        out[k] = T
    return uniq, out


def summarise_rob(K: pd.DataFrame, codes: dict, cb: Codebook, kpis) -> dict:
    s = cb.domain.stratum_fn(K)
    S = len(cb.domain.strata_names)
    out = {}
    for k in kpis:
        T = np.zeros((S, n_layers(k)), dtype=np.int64)
        np.add.at(T, (s, kpi_layer(codes[k], k)), 1)
        out[k] = T
    return out


def mom_layout(cb: Codebook) -> list:
    lay = []
    for f in cb.domain.feats:
        if f.kind == "num":
            lay += [(f.name, "mean"), (f.name, "m2")]
        elif f.kind == "bin":
            lay.append((f.name, "p1"))
        else:
            lay += [(f.name, f"p{l}") for l in f.levels]
    return lay


def mom_sensitivity(cb: Codebook, n: int) -> float:
    s = 0.0
    for f in cb.domain.feats:
        if f.kind == "num":
            a, b = cb.domain.bounds[f.name]; c = cb.emb.mu[f.name]
            s += (b - a) / n + max(b - c, c - a) ** 2 / n
        elif f.kind == "bin":
            s += 2.0 / n
        else:
            s += 2.0 * len(f.levels) / n
    return s


def summarise_mom(K: pd.DataFrame, cb: Codebook) -> np.ndarray:
    vals = []
    for f in cb.domain.feats:
        v = K[f.name].to_numpy(float)
        if f.kind == "num":
            a, b = cb.domain.bounds[f.name]; c = cb.emb.mu[f.name]
            vc = np.clip(v, a, b)
            vals += [vc.mean(), ((vc - c) ** 2).mean()]
        elif f.kind == "bin":
            vals.append((v == 1).mean())
        else:
            vals += [(v == l).mean() for l in f.levels]
    return np.array(vals)


def post_mom(vec: np.ndarray, cb: Codebook) -> np.ndarray:
    v = vec.copy(); i = 0
    for f in cb.domain.feats:
        if f.kind == "num":
            a, b = cb.domain.bounds[f.name]
            v[i] = np.clip(v[i], a, b); v[i + 1] = max(v[i + 1], 0.0); i += 2
        elif f.kind == "bin":
            v[i] = np.clip(v[i], 0, 1); i += 1
        else:
            L = len(f.levels)
            x = np.clip(v[i:i + L], 0, 1); s = x.sum()
            v[i:i + L] = x / s if s > 0 else 1.0 / L; i += L
    return v


def marg_layout(cb: Codebook, coarse: bool) -> list:
    """[(feature, n_levels)] and level values per feature, for the released per-feature histograms."""
    dom = cb.domain
    if coarse:
        return [(f.name, dom.coarse_levels[f.name][1]) for f in dom.feats]
    return [(f.name, np.asarray(dom.levels[f.name], float)) for f in dom.feats]


def summarise_marg(K: pd.DataFrame, cb: Codebook, coarse: bool) -> np.ndarray:
    dom = cb.domain
    out = []
    if coarse:
        cid = dom.coarse_fn(K)
        cells = dom.coarse_cells
        for f in dom.feats:
            col, reps = dom.coarse_levels[f.name]
            out.append(np.bincount(cells[col].to_numpy()[cid], minlength=len(reps)))
    else:
        for f in dom.feats:
            lv = dom.levels[f.name]
            out.append(np.bincount(np.searchsorted(lv, K[f.name].to_numpy(float)), minlength=len(lv)))
    return np.concatenate(out).astype(np.int64)


def summarise_rff(K: pd.DataFrame, cb: Codebook) -> np.ndarray:
    Z = cb.emb.transform(K[cb.domain.names])
    return cb.phi(Z).mean(axis=0)


def summarise_risk(eta: np.ndarray, codes_k1: np.ndarray, cb: Codebook) -> np.ndarray:
    T = np.zeros((RISK_BINS, 2), dtype=np.int64)
    np.add.at(T, (cb.risk_bin(eta), kpi_layer(codes_k1, "K1")), 1)
    return T


def summarise_dq(dq_values: np.ndarray) -> np.ndarray:
    return np.asarray(dq_values, float)


# ---- package builder -----------------------------------------------------------------------------------
def local_package(K: pd.DataFrame, codes: dict, cb: Codebook, package: str, eps: float, rng, kpis=("K1",),
                  peer_frac: float = 0.5, eta_ext: np.ndarray | None = None, dq_values=None,
                  institution: int = 0, delta: float = mech.DELTA, suppress_k: int | None = None,
                  coarse_nodp: bool = False) -> Package:
    """eps = np.inf -> non-DP package (sparse S_TAB on the full lattice unless coarse_nodp). eps finite -> DP package:
    dense releases on the coarse lattice, noise from `rng`, shares from mechanisms.budget_split."""
    dom = cb.domain
    n = len(K)
    dp_on = np.isfinite(eps)
    coarse = dp_on or coarse_nodp
    frac = mech.budget_split(package, 1.0, kpis, peer_frac)
    e = {p: (f * eps if dp_on else np.inf) for p, f in frac.items()}
    pkg = Package(institution, cb.hash(), n, {}, {}, dict(package=package, dp=dp_on, coarse=coarse, kpis=list(kpis), eps=eps))
    # --- peer / case-mix summary
    if package == "FULL":
        tab_kpis = list(kpis) if not dp_on else ["K1"]
        ids, tabs = summarise_tab(K, codes, cb, coarse, tab_kpis)
        for k, T in tabs.items():
            if dp_on:
                T = mech.release_counts(T, e["tab"], 2.0, rng)
            pkg.parts[f"tab:{k}"] = T
        if ids is not None:
            pkg.parts["tab_ids"] = ids
        if suppress_k:
            from .suppression import suppress_package_tables
            suppress_package_tables(pkg, suppress_k)
        pkg.eps_spent["tab"] = e["tab"]
        pkg.meta["tab_encoding"] = "sparse" if ids is not None else "dense"
    elif package == "MIN":
        v = summarise_mom(K, cb)
        if dp_on:
            v = mech.release_laplace_vec(v, e["mom"], mom_sensitivity(cb, n), rng)
        pkg.parts["mom"] = v; pkg.eps_spent["mom"] = e["mom"]
    elif package == "MARG":
        v = summarise_marg(K, cb, coarse)
        if dp_on:
            v = mech.release_counts(v, e["marg"], 2.0 * len(dom.feats), rng)
        pkg.parts["marg"] = v; pkg.eps_spent["marg"] = e["marg"]; pkg.meta["marg_coarse"] = coarse
    elif package in ("RFF", "RFF_R"):
        mu = summarise_rff(K, cb)
        mu, sig = mech.release_rff(mu, n, e["rff"], delta, rng) if dp_on else (mu, 0.0)
        pkg.meta["rff_sigma"] = float(sig)
        pkg.parts["rff"] = mu; pkg.eps_spent["rff"] = e["rff"]
    # --- KPI x Robson tables
    rob_kpis = [k for k in kpis if not (package == "FULL" and k == "K1")]
    if package == "FULL" and not dp_on:
        rob_kpis = []                        # S_TAB already determines every R7 x KPI table
    for k, T in summarise_rob(K, codes, cb, rob_kpis).items():
        if dp_on:
            T = mech.release_counts(T, e[f"rob:{k}"], 2.0, rng)
        pkg.parts[f"rob:{k}"] = T; pkg.eps_spent[f"rob:{k}"] = e[f"rob:{k}"]
    if package == "RFF_R":
        T = summarise_risk(eta_ext, codes["K1"], cb)
        if dp_on:
            T = mech.release_counts(T, e["risk"], 2.0, rng)
        pkg.parts["risk"] = T; pkg.eps_spent["risk"] = e["risk"]
    if dq_values is not None:
        v = summarise_dq(dq_values)
        if dp_on:
            v = mech.release_laplace_vec(v, e["dq"], 2.0 * len(v) / n, rng)
        pkg.parts["dq"] = v
    pkg.eps_spent["dq"] = e["dq"]
    guard(pkg, cb)
    return pkg


def guard(pkg: Package, cb: Codebook):
    """No part may be indexed by patient: every part's shape must be a codebook domain shape."""
    dom = cb.domain
    S = len(dom.strata_names)
    sizes = {dom.lattice_size(), dom.n_coarse, S, RISK_BINS, cb.rff_D}
    ids = pkg.parts.get("tab_ids")
    if ids is not None:
        if len(ids) and (len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= dom.box_size or len(ids) > dom.lattice_size()):
            raise ValueError("invalid sparse lattice ids")
    for name, arr in pkg.parts.items():
        a = np.asarray(arr)
        if a.ndim > 2:
            raise ValueError(f"part {name}: more than two dimensions")
        if name.startswith("tab:") and ids is None:
            if a.shape[0] != dom.n_coarse:
                raise ValueError(f"part {name}: dense table must cover the coarse lattice ({dom.n_coarse} cells)")
        elif name.startswith("tab:"):
            if a.shape[0] != len(ids):
                raise ValueError(f"part {name}: sparse table length differs from tab_ids")
        elif name.startswith("rob:"):
            if a.shape[0] != S:
                raise ValueError(f"part {name}: Robson table must have {S} strata")
        elif name == "rff":
            if a.shape != (cb.rff_D,):
                raise ValueError("rff part has the wrong length")
        elif name == "risk":
            if a.shape[0] != RISK_BINS:
                raise ValueError("risk part has the wrong length")
        if len(a) == pkg.n and pkg.n not in sizes and name != "dq":
            raise ValueError(f"part {name} has length n_h = {pkg.n}: looks patient-indexed")
