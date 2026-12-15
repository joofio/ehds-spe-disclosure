"""ObsCare analysis engine: distances on atoms, peer definitions, risk model, benchmark, bootstrap."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit

from . import agreement as ag
from . import benchmark as bm
from .atoms import AtomTable
from .clustering import cluster, exact_kmedoids, knn_peers, peers_from_labels, select_k, silhouettes
from .consensus import bootstrap_consensus
from .consequences import compare_definitions
from .distances._sums import KernelSums
from .distances.aggregate import aggregate_matrix, aggregate_vectors
from .distances.categorical import profile_matrix
from .distances.energy import energy_from_sums
from .distances.marginal import build_feature_info, marginal_family, marginal_matrix
from .distances.mmd import median_bandwidth, mmd_from_sums
from .distances.sliced import SlicedW1
from .embedding import Embedder
from .features import CaseMix, feature_names, feature_specs
from .riskmodel import DesignSpec, crossfit_pooled, design_matrix, fit_loho, linear_predictors_loho, calibration_report
from .riskshape import risk_homogeneity, risk_w1_matrix

BOOT_NAMES = ["energy", "energy_std", "mmd", "sliced", "marginal", "ks", "hellinger", "tv", "agg", "agg_smd",
              "meansd", "deciles", "robson"]
POINT_EXTRA = ["mmd_std", "sliced_std", "mmd_bw0.5", "mmd_bw2.0", "mmd_ov0.1", "mmd_ov0.5", "mmd_ov0.9"]
DEFS = {"E-PAM": "energy", "M-PAM": "marginal", "MMD-PAM": "mmd", "SW-PAM": "sliced", "Agg-PAM": "agg",
        "AggSMD-PAM": "agg_smd", "R-PAM": "robson", "Estd-PAM": "energy_std"}
BOOT_DEFS = ["E-PAM", "M-PAM", "MMD-PAM", "Agg-PAM", "R-PAM", "E-kNN", "Global"]


@dataclass
class Ctx:
    cm: CaseMix
    names: list
    X: pd.DataFrame
    emb: Embedder
    emb_std: Embedder
    at: AtomTable
    U_std: np.ndarray
    infos: list
    H: int
    cfg: object
    hosp: np.ndarray
    engines: dict = field(default_factory=dict)
    r7: np.ndarray = None
    timings: dict = field(default_factory=dict)

    def r7_counts(self, idx=None, r7=None):
        r7 = self.r7 if r7 is None else r7
        out = np.zeros((self.H, 7))
        for h in range(self.H):
            rows = self.at.rows_by_h[h] if idx is None else idx[h]
            out[h] = np.bincount(r7[rows], minlength=7)
        return out


def build_ctx(cm: CaseMix, featset_or_names, cfg, X=None, features=None, r7=None) -> Ctx:
    names = feature_names(featset_or_names) if isinstance(featset_or_names, str) else list(featset_or_names)
    X = (cm.X if X is None else X)[names].reset_index(drop=True)
    feats = features if features is not None else feature_specs(names)
    emb = Embedder(feats).fit(X)
    emb_std = emb.with_scaling("std")
    hosp = cm.hosp_idx
    at = AtomTable.from_frame(X, hosp, emb, H=len(cm.silos))
    U_std = emb_std.transform(at.Xa)
    ctx = Ctx(cm, names, X, emb, emb_std, at, U_std, build_feature_info(at.Xa, emb), at.H, cfg, hosp,
              r7=cm.r7 if r7 is None else r7)
    _build_engines(ctx)
    return ctx


def build_generic_ctx(X: pd.DataFrame, hosp: np.ndarray, feats, cfg, H: int, emb: Embedder | None = None) -> Ctx:
    """Context without a CaseMix (UCI, tests): features only. `emb` reuses a fitted (public) embedder."""
    emb = emb or Embedder(feats).fit(X)
    at = AtomTable.from_frame(X, hosp, emb, H=H)
    ctx = Ctx(None, list(X.columns), X, emb, emb.with_scaling("std"), at, emb.with_scaling("std").transform(at.Xa),
              build_feature_info(at.Xa, emb), H, cfg, hosp)
    _build_engines(ctx)
    return ctx


def _build_engines(ctx: Ctx):
    cfg = ctx.cfg
    ec = cfg.distances.energy
    rng = np.random.default_rng(cfg.seed + 11)
    at = ctx.at
    Zp = at.U[at.atom_id]
    Zs = ctx.U_std[at.atom_id]
    t = time.time()
    E = {}
    E["energy"] = KernelSums(at.U, "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms)
    E["energy_std"] = KernelSums(ctx.U_std, "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms)
    sig = median_bandwidth(Zp, cfg.distances.mmd.n_sub, np.random.default_rng(cfg.seed + 12))
    sig_s = median_bandwidth(Zs, cfg.distances.mmd.n_sub, np.random.default_rng(cfg.seed + 12))
    ctx.engines["sigma"], ctx.engines["sigma_std"] = sig, sig_s
    E["mmd"] = KernelSums(at.U, "gauss", sig, ec.chunk, ec.cache_max_atoms)
    ctx.engines["ks"] = E
    npj = cfg.distances.sliced.n_proj
    ctx.engines["sw"] = SlicedW1(at.U, npj, np.random.default_rng(cfg.seed + 13))
    ctx.timings["engines_build_s"] = time.time() - t


def _extra_engine(ctx: Ctx, name: str):
    """Lazily build point-estimate-only kernels."""
    E = ctx.engines["ks"]
    if name in E:
        return E[name]
    ec = ctx.cfg.distances.energy
    at = ctx.at
    if name == "mmd_std":
        E[name] = KernelSums(ctx.U_std, "gauss", ctx.engines["sigma_std"], ec.chunk, ec.cache_max_atoms)
    elif name.startswith("mmd_bw"):
        f = float(name[6:]); E[name] = KernelSums(at.U, "gauss", ctx.engines["sigma"] * f, ec.chunk, ec.cache_max_atoms)
    elif name.startswith("mmd_ov"):
        lam = float(name[6:]); mask = ctx.emb.cat_cols()
        E[name] = KernelSums(at.U, "overlap", ctx.engines["sigma"], ec.chunk, ec.cache_max_atoms,
                             extra=(~mask, lam))
    elif name == "sliced_std":
        E[name] = SlicedW1(ctx.U_std, ctx.cfg.distances.sliced.n_proj, np.random.default_rng(ctx.cfg.seed + 14))
    return E[name]


def compute_distances(ctx: Ctx, C: np.ndarray, R7: np.ndarray, names=None) -> dict:
    names = names or BOOT_NAMES
    n = C.sum(axis=1)
    out = {}
    infos = ctx.infos
    E = ctx.engines["ks"]
    for nm in names:
        if nm == "energy":
            out[nm] = energy_from_sums(E["energy"].sums(C), n)[0]
        elif nm == "energy_std":
            out[nm] = energy_from_sums(E["energy_std"].sums(C), n)[0]
        elif nm == "mmd":
            out[nm] = mmd_from_sums(E["mmd"].sums(C), n)[0]
        elif nm in ("mmd_std",) or nm.startswith("mmd_bw") or nm.startswith("mmd_ov"):
            out[nm] = mmd_from_sums(_extra_engine(ctx, nm).sums(C), n)[0]
        elif nm == "sliced":
            out[nm] = ctx.engines["sw"].matrix(C)
        elif nm == "sliced_std":
            out[nm] = _extra_engine(ctx, nm).matrix(C)
        elif nm == "marginal":
            out[nm] = marginal_matrix(C, infos)
        elif nm in ("ks", "hellinger", "tv"):
            out[nm] = marginal_family(C, infos, nm)
        elif nm == "agg":
            out[nm] = aggregate_matrix(aggregate_vectors(C, infos, "mean")[0])
        elif nm == "agg_smd":
            a, sd, _ = aggregate_vectors(C, infos, "mean"); out[nm] = aggregate_matrix(a, "pooled_sd", sd)
        elif nm in ("meansd", "deciles"):
            out[nm] = aggregate_matrix(aggregate_vectors(C, infos, nm)[0])
        elif nm == "robson":
            out[nm] = profile_matrix(R7 / R7.sum(axis=1, keepdims=True))
        else:
            raise ValueError(nm)
    for D in out.values():
        np.fill_diagonal(D, 0.0)
    return out


# ------------------------------------------------------------------------------------------------------
# peers
# ------------------------------------------------------------------------------------------------------
def partitions_for(D, ks, min_size=2, method="pam"):
    k, table = select_k(D, ks, method, min_size)
    lab = cluster(D, k, method, min_size) if k else None
    return k, table, lab


def peer_defs_from_labels(labels: dict, Ds: dict, knn_m=3) -> dict:
    """labels: distance name -> label array; returns definition name -> peers dict (None = Global)."""
    out = {}
    for d, nm in DEFS.items():
        if nm in labels:
            out[d] = peers_from_labels(labels[nm])
    if "energy" in Ds:
        out["E-kNN"] = knn_peers(Ds["energy"], knn_m)
    out["Global"] = None
    return out


# ------------------------------------------------------------------------------------------------------
# risk model
# ------------------------------------------------------------------------------------------------------
@dataclass
class RiskFit:
    eta_loho: np.ndarray         # n x H
    eta_atom: np.ndarray         # H x A
    p_cf: np.ndarray             # pooled cross-fitted risk
    eta_cf: np.ndarray
    calib: pd.DataFrame
    models: dict


def fit_risk(ctx: Ctx, y=None, spec=None) -> RiskFit:
    cm, cfg = ctx.cm, ctx.cfg
    y = cm.y if y is None else y
    Xc = cm.X
    M, _ = design_matrix(Xc, spec or DesignSpec())
    hosp = ctx.hosp
    rc = cfg.riskmodel
    models = fit_loho(M, y, hosp, rc.tol, rc.max_iter)
    eta = linear_predictors_loho(models, M)
    eta_cf, p_cf = crossfit_pooled(M, y, hosp, rc.crossfit_folds, cfg.seed, rc.tol, rc.max_iter)
    first = ctx.at.first_idx
    eta_atom = eta[first].T.copy() if len(first) == len(ctx.at.U) and _atoms_match_core(ctx) else None
    rows = []
    for h in range(ctx.H):
        m = hosp == h
        r = calibration_report(y[m], expit(eta[m, h]), eta[m, h]); r["hospital_idx"] = h; r["n"] = int(m.sum()); rows.append(r)
    ho = np.concatenate([np.flatnonzero(hosp == h) for h in range(ctx.H)])
    pool_eta = np.concatenate([eta[hosp == h, h] for h in range(ctx.H)])
    rp = calibration_report(y[ho], expit(pool_eta), pool_eta); rp["hospital_idx"] = -1; rp["n"] = len(ho); rows.append(rp)
    rc2 = calibration_report(y, p_cf, eta_cf); rc2["hospital_idx"] = -2; rc2["n"] = len(y); rows.append(rc2)
    return RiskFit(eta, eta_atom, p_cf, eta_cf, pd.DataFrame(rows), models)


def _atoms_match_core(ctx):
    core = {"age", "ga", "gravidity", "parity", "prevcs", "presentation"}
    return core.issubset(set(ctx.names))


# ------------------------------------------------------------------------------------------------------
# point analysis
# ------------------------------------------------------------------------------------------------------
@dataclass
class Point:
    D: dict
    k_hat: dict
    sel_tables: dict
    labels: dict           # at k_hat
    labels_k3: dict
    sil: dict
    peers: dict
    bench: dict
    tau2: float
    risk: RiskFit
    Drisk: np.ndarray
    rh: dict
    O: np.ndarray
    timings: dict


def point_analysis(ctx: Ctx, risk: RiskFit | None = None, names=None, extra_names=(), ks=None, method="pam") -> Point:
    cfg = ctx.cfg
    ks = ks or list(cfg.clustering.ks_obscare)
    t0 = time.time()
    tm = {}
    allnames = list(names or BOOT_NAMES) + list(extra_names)
    D = {}
    for nm in allnames:
        t = time.time()
        D.update(compute_distances(ctx, ctx.at.C, ctx.r7_counts(), [nm]))
        tm[nm] = time.time() - t
    k_hat, tabs, labels, labels_k3, sil = {}, {}, {}, {}, {}
    ms = cfg.clustering.min_size
    for nm, M in D.items():
        k, tab, lab = partitions_for(M, ks, ms, method)
        k_hat[nm], tabs[nm], labels[nm] = k, tab, lab
        l3 = cluster(M, cfg.clustering.common_k, method, ms)
        labels_k3[nm] = l3
        sil[nm] = silhouettes(M, lab) if lab is not None else None
    peers = peer_defs_from_labels(labels, D, cfg.clustering.knn_m)
    risk = risk or fit_risk(ctx)
    O = np.array([ctx.cm.y[ctx.hosp == h].sum() for h in range(ctx.H)], float)
    bench, tau2 = bm.benchmark_defs(risk.eta_atom, ctx.at.C, O, peers, cfg.benchmark.winsor, cfg.benchmark.z_alert, cfg.benchmark.z_alarm)
    Drisk = risk_w1_matrix(risk.p_cf, ctx.hosp)
    rh = {d: (risk_homogeneity(Drisk, p) if p is not None else
              risk_homogeneity(Drisk, {h: [g for g in range(ctx.H) if g != h] for h in range(ctx.H)}))
          for d, p in peers.items()}
    return Point(D, k_hat, tabs, labels, labels_k3, sil, peers, bench, tau2, risk, Drisk, rh, O, tm)


def bench_with_peers(ctx: Ctx, risk: RiskFit, peers: dict):
    O = np.array([ctx.cm.y[ctx.hosp == h].sum() for h in range(ctx.H)], float)
    return bm.benchmark_defs(risk.eta_atom, ctx.at.C, O, peers, ctx.cfg.benchmark.winsor,
                             ctx.cfg.benchmark.z_alert, ctx.cfg.benchmark.z_alarm)


# ------------------------------------------------------------------------------------------------------
# bootstrap
# ------------------------------------------------------------------------------------------------------
def run_bootstrap(ctx: Ctx, pt: Point, B: int, seed: int, names=None):
    cfg = ctx.cfg
    names = names or BOOT_NAMES
    risk, cm, y = pt.risk, ctx.cm, ctx.cm.y
    at = ctx.at
    eta_atom = risk.eta_atom
    H = ctx.H
    ks = list(cfg.clustering.ks_obscare)
    k_hat = {n: pt.k_hat[n] for n in names}

    def dist_fn(idx):
        return compute_distances(ctx, at.counts_from_indices(idx), ctx.r7_counts(idx), names)

    def cb(b, idx, Db, labs):
        Cb = at.counts_from_indices(idx)
        Ob = np.array([y[idx[h]].sum() for h in range(H)], float)
        defs = {}
        for d in BOOT_DEFS:
            if d == "Global":
                defs[d] = None
            elif d == "E-kNN":
                defs[d] = knn_peers(Db["energy"], cfg.clustering.knn_m)
            else:
                defs[d] = peers_from_labels(labs[DEFS[d]])
        bres, tau2 = bm.benchmark_defs(eta_atom, Cb, Ob, defs, cfg.benchmark.winsor, cfg.benchmark.z_alert, cfg.benchmark.z_alarm)
        Dr = risk_w1_matrix(risk.p_cf, ctx.hosp, idx)
        rec = {"flags": {d: bres[d]["flag"] for d in defs}, "oe": {d: bres[d]["oe"] for d in defs},
               "zre": {d: bres[d]["z_re"] for d in defs}, "tau2": tau2,
               "rh": {d: risk_homogeneity(Dr, p if p is not None else {h: [g for g in range(H) if g != h] for h in range(H)})
                      for d, p in defs.items()}}
        DR = Db["robson"]
        rec["rho_R"] = {n: ag.spearman_upper(Db[n], DR) for n in names if n != "robson"}
        rec["ari_R"] = {n: ag.ari(labs[n], labs["robson"]) for n in names if n != "robson"}
        rec["ari_E"] = {n: ag.ari(labs[n], labs["energy"]) for n in names}
        return rec

    res = bootstrap_consensus(at, dist_fn, k_hat, B, seed, ks, cfg.clustering.min_size, cfg.clustering.knn_m, cb, keep_D=True)
    return res
