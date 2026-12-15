"""Coordinator: every benchmarking output computed from published packages only (methods_spec 13.5, 14)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit

from .. import benchmark as bm
from ..clustering import cluster, knn_peers, peers_from_labels, select_k
from ..distances._sums import KernelSums
from ..distances.aggregate import aggregate_matrix
from ..distances.categorical import jsd_matrix
from ..distances.energy import energy_from_sums
from ..distances.marginal import build_feature_info, marginal_matrix, w1_matrix_levels
from ..distances.mmd import mmd_from_sums
from ..distances.sliced import SlicedW1
from ..riskmodel import fit_logit_counts, linpred
from . import mechanisms as mech
from .codebook import Codebook
from .local import Package, marg_layout, mom_layout, n_layers

log = logging.getLogger("peerbench")
KS_DEFAULT = (2, 3, 4)


def validate(pkgs, cb: Codebook):
    h = cb.hash()
    for p in pkgs:
        if p.codebook_hash != h:
            raise ValueError(f"package from institution {p.institution} rejected: codebook hash mismatch")


# =========================================================================================================
# post-processing and unpacking of tables
# =========================================================================================================
@dataclass
class Tables:
    Kf: pd.DataFrame                 # atom key frame (full-lattice atoms present, or the coarse cells)
    C: dict                          # kpi -> (H x A x L) counts (fractional after DP post-processing)
    n: np.ndarray                    # public n_h
    coarse: bool
    other: dict = field(default_factory=dict)


def unpack_tables(pkgs, cb: Codebook, postprocess: bool = True, o_public: dict | None = None) -> Tables:
    """Stack the S_TAB parts of all institutions on a common atom set. Dense (coarse) DP parts are projected onto
    {c >= 0, sum = n_h}; if `o_public` is given (F2-S1) the outcome layer of K1 is projected to the exact O_h."""
    dom = cb.domain
    H = len(pkgs); n = np.array([p.n for p in pkgs], float)
    kp = [k.split(":")[1] for k in pkgs[0].parts if k.startswith("tab:")]
    if pkgs[0].meta["tab_encoding"] == "sparse":
        allids = np.unique(np.concatenate([p.parts["tab_ids"] for p in pkgs]))
        A = len(allids)
        C = {k: np.zeros((H, A, n_layers(k))) for k in kp}
        for h, p in enumerate(pkgs):
            pos = np.searchsorted(allids, p.parts["tab_ids"])
            for k in kp:
                C[k][h, pos] = p.parts[f"tab:{k}"]
        other = {k: np.array([p.parts.get(f"other:{k}", np.zeros(n_layers(k))) for p in pkgs]) for k in kp}
        return Tables(dom.decode(allids), C, n, False, other)
    A = dom.n_coarse
    C = {k: np.zeros((H, A, n_layers(k))) for k in kp}
    for h, p in enumerate(pkgs):
        for k in kp:
            T = p.parts[f"tab:{k}"].astype(float)
            if p.meta["dp"] and postprocess:
                if o_public is not None and k == "K1":
                    O = o_public[h]
                    T = np.column_stack([mech.project_simplex(T[:, 0], n[h] - O), mech.project_simplex(T[:, 1], O)])
                else:
                    T = mech.postprocess_layers(T, n[h])
            C[k][h] = T
    return Tables(dom.coarse_cells, C, n, True)


def rob_tables(pkgs, cb: Codebook, tb: Tables | None, kpis, postprocess=True, o_public: dict | None = None) -> dict:
    """kpi -> (H x S x L) R x KPI tables: from S_ROB where released, otherwise derived from S_TAB (R7 is a function of
    the atom key)."""
    dom = cb.domain; H = len(pkgs); S = len(dom.strata_names)
    out = {}
    s_of_atom = None
    for k in kpis:
        L = n_layers(k)
        T = np.zeros((H, S, L))
        for h, p in enumerate(pkgs):
            if f"rob:{k}" in p.parts:
                x = p.parts[f"rob:{k}"].astype(float)
                if p.meta["dp"] and postprocess:
                    x = mech.postprocess_layers(x, p.n)
                T[h] = x
            else:
                if s_of_atom is None:
                    s_of_atom = dom.stratum_fn(tb.Kf)
                Ck = tb.C[k][h]
                for s in range(S):
                    T[h, s] = Ck[s_of_atom == s].sum(axis=0)
        out[k] = T
    return out


# =========================================================================================================
# distances
# =========================================================================================================
class Engine:
    """Kernel caches for a fixed set of Core atoms (the coarse lattice, or the atoms of one dataset)."""

    def __init__(self, Xa: pd.DataFrame, cb: Codebook, chunk=2048, cache_max=12000):
        self.cb = cb; self.Xa = Xa.reset_index(drop=True)
        self.U = cb.emb.transform(self.Xa[cb.domain.names])
        self.infos = build_feature_info(self.Xa, cb.emb)
        self.chunk, self.cache_max = chunk, cache_max
        self._k = {}
        self._sw = None

    def _ks(self, kind):
        if kind not in self._k:
            self._k[kind] = KernelSums(self.U, "energy" if kind == "energy" else "gauss", None if kind == "energy" else self.cb.sigma,
                                       self.chunk, self.cache_max, dtype=self.cb.kernel_dtype)
        return self._k[kind]

    def D(self, method: str, C: np.ndarray) -> np.ndarray:
        n = C.sum(axis=1)
        if method == "energy":
            return energy_from_sums(self._ks("energy").sums(C), n)[0]
        if method == "mmd":
            return mmd_from_sums(self._ks("gauss").sums(C), n)[0]
        if method == "sliced":
            if self._sw is None:
                self._sw = SlicedW1(self.U, self.cb.n_proj, None, theta=self.cb.theta)
            return self._sw.matrix(C)
        if method == "marginal":
            return marginal_matrix(C, self.infos)
        raise ValueError(method)


def core_counts(tb: Tables, cb: Codebook, kpi="K1"):
    """Sum the preterm bit (and nothing else) out of the atom table: counts over distinct Core feature patterns."""
    names = cb.domain.names
    Kc = tb.Kf[names]
    gid = Kc.groupby(names, sort=True).ngroup().to_numpy()
    first = np.unique(gid, return_index=True)[1]
    Xa = Kc.iloc[first].reset_index(drop=True)
    Cn = tb.C[kpi].sum(axis=2)                                   # H x A (all patients)
    Cc = np.zeros((Cn.shape[0], len(first)))
    for h in range(Cn.shape[0]):
        np.add.at(Cc[h], gid, Cn[h])
    return Xa, Cc


def agg_from_mom(pkgs, cb: Codebook) -> np.ndarray:
    lay = mom_layout(cb)
    keep = [i for i, (_, t) in enumerate(lay) if t != "m2"]
    from .local import post_mom
    A = np.array([post_mom(p.parts["mom"], cb)[keep] for p in pkgs])
    return aggregate_matrix(A)


def marg_from_parts(pkgs, cb: Codebook) -> np.ndarray:
    coarse = pkgs[0].meta.get("marg_coarse", False)
    lay = marg_layout(cb, coarse)
    H = len(pkgs); terms = []
    off = 0
    for f, (name, vals) in zip(cb.domain.feats, lay):
        L = len(vals)
        Hs = np.array([np.asarray(p.parts["marg"][off:off + L], float) for p in pkgs]); off += L
        if pkgs[0].meta["dp"]:
            Hs = np.array([mech.project_simplex(Hs[i], pkgs[i].n) for i in range(H)])
        P = Hs / Hs.sum(axis=1, keepdims=True)
        if f.kind == "num":
            terms.append(w1_matrix_levels(P, np.asarray(vals, float), cb.emb.sd[f.name]))
        else:
            terms.append(np.sqrt(8.0 * jsd_matrix(P)))
    D = np.mean(terms, axis=0)
    D = (D + D.T) / 2; np.fill_diagonal(D, 0.0)
    return D


def rff_mmd2(mu_h, sig_h, n_h, mu_g, sig_g, n_g) -> float:
    """Bias-corrected squared MMD between two released RFF mean embeddings (unit-norm features). The plug-in bias
    (1 - ||mu||^2)/(n - 1) per institution and the DP noise D*sigma^2 are subtracted; clipped at 0."""
    Dm = len(mu_h)
    sq = lambda m, s: max(float(m @ m) - Dm * s * s, 0.0)
    corr_h = (1.0 - min(sq(mu_h, sig_h), 1.0)) / max(n_h - 1.0, 1.0)
    corr_g = (1.0 - min(sq(mu_g, sig_g), 1.0)) / max(n_g - 1.0, 1.0)
    d2 = float(np.sum((mu_h - mu_g) ** 2)) - Dm * (sig_h ** 2 + sig_g ** 2) - corr_h - corr_g
    return max(d2, 0.0)


def rff_matrix(mus, sigs, ns) -> np.ndarray:
    H = len(mus)
    M = np.zeros((H, H))
    for i in range(H):
        for j in range(i + 1, H):
            M[i, j] = M[j, i] = np.sqrt(rff_mmd2(mus[i], sigs[i], ns[i], mus[j], sigs[j], ns[j]))
    return M


def distance_from_packages(pkgs, cb: Codebook, package: str, engine: Engine | None = None, tb: Tables | None = None):
    if package == "FULL":
        tb = tb or unpack_tables(pkgs, cb)
        Xa, Cc = core_counts(tb, cb)
        eng = engine or Engine(Xa, cb)
        return eng.D("energy", Cc), tb
    if package == "MIN":
        return agg_from_mom(pkgs, cb), None
    if package == "MARG":
        return marg_from_parts(pkgs, cb), None
    if package in ("RFF", "RFF_R"):
        mus = [p.parts["rff"] for p in pkgs]; sigs = [p.meta.get("rff_sigma", 0.0) for p in pkgs]
        return rff_matrix(mus, sigs, [p.n for p in pkgs]), None
    raise ValueError(package)


# =========================================================================================================
# O/E engines
# =========================================================================================================
def fit_risk_from_tab(M_atoms: np.ndarray, C1: np.ndarray, C0: np.ndarray, ridge: float = 0.0, active=None):
    """LOHO models from atom tables: model^{(-h)} is fitted on the sum over h' != h of the weighted atom rows. Returns
    eta_atom (H x A) = design @ coefficients of model^{(-h)} on every atom (methods_spec 13.5)."""
    H, A = C1.shape
    active = np.arange(H) if active is None else np.asarray(active)
    eta = np.zeros((H, A))
    tot1, tot0 = C1[active].sum(axis=0), C0[active].sum(axis=0)
    for h in active:
        m = fit_logit_counts(M_atoms, tot1 - C1[h], tot0 - C0[h], ridge)
        if not m.converged_ and ridge > 0:
            m = fit_logit_counts(M_atoms, tot1 - C1[h], tot0 - C0[h], 1e-2)
            log.info("risk fit: refit with ridge 1e-2 (non-convergence)")
        eta[h] = linpred(m, M_atoms)
    return eta


def oe_robson_indirect(n_hs, o_hs, peers, sr_idx):
    """E_h^P = sum_s n_hs r_{P,s} over the SR strata; peers[h] excludes h (None = every other hospital)."""
    n_hs = np.asarray(n_hs, float)[:, sr_idx]; o_hs = np.asarray(o_hs, float)[:, sr_idx]
    H = n_hs.shape[0]
    E = np.zeros(H); V = np.zeros(H); O = np.zeros(H); drop = np.zeros(H)
    for h in range(H):
        P = [g for g in range(H) if g != h] if peers is None else list(peers[h])
        if len(P) == 0:
            E[h] = V[h] = np.nan; continue
        nP, oP = n_hs[P].sum(axis=0), o_hs[P].sum(axis=0)
        ok = nP > 0
        r = np.clip(oP[ok] / nP[ok], 0, 1)
        E[h] = n_hs[h, ok] @ r; V[h] = n_hs[h, ok] @ (r * (1 - r)); O[h] = o_hs[h, ok].sum()
        drop[h] = n_hs[h, ~ok].sum() / max(n_hs[h].sum(), 1e-12)
    V = np.maximum(V, 1e-9)
    return dict(O=O, E=E, V=V, oe=O / E, s=np.sqrt(V) / E, z=(O - E) / np.sqrt(V), alpha=np.zeros(H), dropped=drop)


def standardised_rate(n_hs, o_hs, sr_idx):
    n = np.asarray(n_hs, float)[:, sr_idx]; o = np.asarray(o_hs, float)[:, sr_idx]
    w = n.sum(axis=0) / n.sum()
    r = np.divide(o, n, out=np.zeros_like(n), where=n > 0)
    return r @ w


def bench_generic(oe_fn, defs: dict, cfg):
    """Same logic as benchmark.benchmark_defs: tau^2 estimated once on Global (peers=None), reused for every peer definition."""
    g = oe_fn(None)
    tau2 = bm.overdispersion_tau2(g["z"], g["s"], cfg.benchmark.winsor)
    out = {}
    for name, pe in defs.items():
        r = dict(g if pe is None else oe_fn(pe))
        r["z_re"] = bm.z_re(r["oe"], r["s"], tau2)
        r["flag"] = bm.flags(r["z_re"], cfg.benchmark.z_alert, cfg.benchmark.z_alarm)
        r["tau2"] = tau2
        out[name] = r
    return out


def restrict_peers(peers: dict, act: np.ndarray) -> dict:
    """Peers restricted to active hospitals and re-indexed 0..len(act)-1."""
    pos = {int(h): i for i, h in enumerate(act)}
    return {pos[int(h)]: [pos[g] for g in peers[int(h)] if int(g) in pos] for h in act}


# =========================================================================================================
# Result container
# =========================================================================================================
@dataclass
class KpiOut:
    active: np.ndarray               # bool (H)
    sr: np.ndarray                   # standardised rate (H), nan if inactive
    by_def: dict                     # definition name ("k2", "k3", "k4", "knn", "nn1") -> dict(logoe, z_re, flag) (H arrays, nan inactive)
    method: str = ""


@dataclass
class Out:
    D: np.ndarray
    labels: dict                     # k -> labels or None
    peers: dict                      # definition name -> peers dict
    k_hat: int | None
    kpi: dict                        # kpi -> KpiOut


def peer_definitions(D, ks, cfg, min_size=None, knn_m=3, nn1=False):
    ms = cfg.clustering.min_size if min_size is None else min_size
    labels, peers = {}, {}
    for k in ks:
        lab = cluster(D, k, "pam", ms, cfg.seed)
        labels[k] = lab
        if lab is not None:
            peers[f"k{k}"] = peers_from_labels(lab)
    peers["knn"] = knn_peers(D, knn_m)
    if nn1:
        peers["nn1"] = knn_peers(D, 1)
    k_hat = None
    if len(ks):
        try:
            k_hat = select_k(D, list(ks), "pam", ms, cfg.seed)[0]
        except ValueError:                       # no feasible k (degenerate distances): reported as missing
            k_hat = None
    return labels, peers, k_hat


def kpi_from_oe(oe_fn_factory, n_hs, o_hs, defs, sr_idx, cfg, label=""):
    """Generic: active = hospitals with a denominator; O/E on the active subset only; arrays are padded with NaN."""
    H = n_hs.shape[0]
    active = n_hs[:, sr_idx].sum(axis=1) > 0
    act = np.flatnonzero(active)
    if len(act) < 3:                                     # nothing to benchmark (e.g. every cell suppressed)
        nan = np.full(H, np.nan)
        return KpiOut(active, nan, {name: dict(logoe=nan.copy(), z_re=nan.copy(), flag=nan.copy()) for name in defs}, label)
    sub_defs = {name: (None if pe is None else restrict_peers(pe, act)) for name, pe in defs.items()}
    res = bench_generic(oe_fn_factory(act), sub_defs, cfg)
    sr = np.full(H, np.nan); sr[act] = standardised_rate(n_hs[act], o_hs[act], sr_idx)
    by = {}
    for name, r in res.items():
        d = {}
        for key, val in (("logoe", np.clip(np.log(np.maximum(r["oe"], 1e-300)), -5.0, 5.0)), ("z_re", r["z_re"]), ("flag", r["flag"].astype(float))):
            a = np.full(H, np.nan); a[act] = val; d[key] = a
        by[name] = d
    return KpiOut(active, sr, by, label)


def kpi_n_o(Ttab: np.ndarray, kpi: str):
    """(H x S x L) -> denominators and numerators per stratum."""
    if kpi == "K1":
        return Ttab.sum(axis=2), Ttab[:, :, 1]
    return Ttab[:, :, 1] + Ttab[:, :, 2], Ttab[:, :, 2]


def benchmark_packages(pkgs, cb: Codebook, package: str, kpis, cfg, ks=KS_DEFAULT, engine: Engine | None = None,
                       min_size=None, nn1=False, ridge_dp=1e-4, o_public=None, tb_in: Tables | None = None, D_in=None) -> Out:
    validate(pkgs, cb)
    dp_on = bool(pkgs[0].meta["dp"])
    D, tb = distance_from_packages(pkgs, cb, package, engine, tb_in) if D_in is None else (D_in, tb_in)
    labels, peers, k_hat = peer_definitions(D, ks, cfg, min_size, nn1=nn1)
    dom = cb.domain
    rob = rob_tables(pkgs, cb, tb, kpis, o_public=o_public)
    out = {}
    for k in kpis:
        n_hs, o_hs = kpi_n_o(rob[k], k)
        model_based = (package == "FULL" and (k == "K1" or not dp_on))
        if model_based:
            Ck = tb.C[k]
            C1 = Ck[:, :, -1]; C0 = Ck[:, :, -2] if k == "K1" else Ck[:, :, 1]
            M = dom.design_cells_fn(tb.Kf) if tb.coarse else tb.Kf
            M = dom.design_fn(M)
            Cn = C1 + C0

            def factory(act, C1=C1, C0=C0, Cn=Cn, M=M):
                eta = fit_risk_from_tab(M, C1[act], C0[act], ridge_dp if dp_on else 0.0)
                return lambda pe: bm.oe_from_counts(eta, Cn[act], C1[act].sum(axis=1), pe)
            lab = "model"
        elif package == "RFF_R" and k == "K1":
            eta_b = cb.risk_rep
            T = np.array([p.parts["risk"].astype(float) for p in pkgs])           # H x B x 2
            if dp_on:
                T = np.array([mech.postprocess_layers(T[h], pkgs[h].n) for h in range(len(pkgs))])
                O = o_hs.sum(axis=1)
                for h in range(len(pkgs)):          # ratio rescaling: outcome layer sums to the O_h of S_ROB
                    s1 = T[h, :, 1].sum(); s0 = T[h, :, 0].sum()
                    if s1 > 0:
                        T[h, :, 1] *= O[h] / s1
                    if s0 > 0:
                        T[h, :, 0] *= (pkgs[h].n - O[h]) / s0
            mb = T.sum(axis=2)

            def factory(act, mb=mb, T=T, eta_b=eta_b):
                eta = np.tile(eta_b, (len(act), 1))
                return lambda pe: bm.oe_from_counts(eta, mb[act], T[act, :, 1].sum(axis=1), pe)
            lab = "riskhist"
        else:
            def factory(act, n_hs=n_hs, o_hs=o_hs):
                return lambda pe: oe_robson_indirect(n_hs[act], o_hs[act], pe, dom.sr_idx)
            lab = "robson_indirect"
        out[k] = kpi_from_oe(factory, n_hs, o_hs, peers, dom.sr_idx, cfg, lab)
    return Out(D, labels, peers, k_hat, out)


# =========================================================================================================
# uncertainty under sharing (methods_spec 13.6)
# =========================================================================================================
def bootstrap_tab(cells: np.ndarray, n: int, rng) -> np.ndarray:
    """Exact patient-level bootstrap of one institution from its (cells x layers) table: a multinomial draw over all
    (cell, layer) pairs with probabilities c / n (no information is lost; non-DP S_TAB only)."""
    c = np.asarray(cells, float)
    p = c.ravel() / c.sum()
    return rng.multinomial(int(n), p).reshape(c.shape).astype(float)


def parametric_resample(table: np.ndarray, n: int, eps: float, sens: float, rng) -> np.ndarray:
    """Approximate parametric bootstrap for a DP table: draw sampling noise from the post-processed table, add fresh
    discrete-Laplace noise at the known mechanism scale, post-process again. Labelled 'approximate (noise + sampling,
    plug-in)'."""
    d = bootstrap_tab(table, n, rng)
    noisy = mech.discrete_laplace(np.round(d).astype(np.int64), eps, sens, rng)
    return mech.postprocess_layers(noisy, n)
