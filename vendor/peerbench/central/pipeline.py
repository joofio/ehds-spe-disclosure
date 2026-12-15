"""Section-15 central pipeline: context per dataset, arms, KPI release and metrics vs G0 / G_c."""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from .. import agreement as ag, benchmark as bm
from ..atoms import AtomTable
from ..clustering import cluster, knn_peers, peers_from_labels
from ..riskmodel import fit_logit, linpred
from ..sharing import coordinator as co, gold
from . import accounting as acc, energy_release as er, exp_mech as em, funnel_na as fn, kpi_release as kr, laplacian_kernel as lk
from .kpi_release import alpha_taylor, oe_taylor, release_kpi, release_sr, sr_from_release

log = logging.getLogger("peerbench")
D_CAP = 0.25
EPS_GRID = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)


def sign3(f):
    return np.sign(np.asarray(f, float))


def same_partition(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :]))


class Ctx:
    """Everything that does not change between DP draws, for one dataset (in memory only)."""

    def __init__(self, ds, cfg, with_gold=True, D_cap=D_CAP, seed=15):
        self.ds, self.cfg, self.cb, self.P = ds, cfg, ds.cb, ds.P
        self.H = ds.H; self.kpis = list(ds.kpis); self.D_cap = D_cap
        dom = self.cb.domain
        self.dom = dom
        self.at = AtomTable.from_frame(self.P.K[dom.names], self.P.hosp, self.cb.emb, self.H)
        self.Delta = er.delta_matrix(self.at.U)
        self.n = self.at.C.sum(axis=1)
        self.S = er.cross_sums(self.at.C, self.Delta)
        self.diam = er.lattice_diameter(self.cb)
        self.sens = er.sens_T(self.n, self.diam, D_cap)
        self.uci = ds.name == "uci"
        self.peer_key = "nn1" if self.uci else "k3"
        # external risk models (public coefficients), seeded 50/50 split per KPI stratified by hospital x outcome
        rng = np.random.default_rng([20261209, 15, seed])
        M_all = dom.design_fn(self.P.K)
        self.models = {}
        self.eta, self.y, self.den, self.stats, self.n_hs, self.o_hs, self.active = {}, {}, {}, {}, {}, {}, {}
        rob = gold.strata_tables(self.P, self.cb, self.kpis)
        for k in self.kpis:
            code = self.P.codes[k]; den = code > 0; y = (code == 2).astype(int)
            train = np.zeros(len(y), bool)
            for h in range(self.H):
                for v in (0, 1):
                    idx = np.flatnonzero(den & (self.P.hosp == h) & (y == v))
                    train[rng.permutation(idx)[: len(idx) // 2]] = True
            m = fit_logit(M_all[train], y[train], polish=True)
            self.models[k] = m
            self.eta[k] = linpred(m, M_all)
            self.y[k], self.den[k] = y, den
            self.stats[k] = kr.kpi_stats(self.eta[k], y, den, self.P.hosp, self.H)
            self.n_hs[k], self.o_hs[k] = co.kpi_n_o(rob[k], k)
            self.active[k] = np.flatnonzero(self.n_hs[k][:, dom.sr_idx].sum(axis=1) > 0)
        self.g0 = None
        if with_gold:
            self.g0 = gold.gold_out(self.P, self.cb, "energy", "model", self.kpis, cfg, ds.ks, ds.min_size, ds.nn1)
        self.T_clip = er.clipped_T(self.S, self.n, D_cap)
        self.E_U = er.energy_U(self.S, self.n)

    # ---- peers --------------------------------------------------------------------------------------
    def peers_from_D(self, D):
        """Peer dict for the benchmark: k=3 partition (or nearest neighbour for UCI)."""
        if self.uci:
            return knn_peers(D, 1), None
        lab = cluster(D, 3, "pam", self.ds.min_size, self.cfg.seed)
        if lab is None:
            return None, None
        return peers_from_labels(lab), lab

    def g0_labels(self, k=3):
        return None if self.uci else self.g0.labels[k]

    def g0_peers(self):
        return self.g0.peers[self.peer_key]

    # ---- KPI pipeline from a (noisy) release --------------------------------------------------------
    def kpi_eval(self, k, rel, n_noisy, o_noisy, peers, b, winsor=0.10):
        """Returns per-hospital dict (arrays over all H, NaN for inactive): oe, s, sig2, z_na, flag_na (3-level), z_naive, flag_naive, tau2s, sr."""
        act = self.active[k]; H = self.H
        r = {c: rel[c][act] for c in ("X", "E", "V", "W")}
        pe = None if peers is None else co.restrict_peers(peers, act)
        al = alpha_taylor(r["X"], r["V"], r["W"], pe)
        oe, s, Ea, Va = oe_taylor(r["X"], r["E"], r["V"], r["W"], al)
        anyb = any(v > 0 for v in b.values())
        sig2 = fn.dp_variance(r, al, pe, b) if anyb else np.zeros(len(act))
        # tau^2 is estimated once on the Global definition (all other hospitals as peers), as benchmark.benchmark_defs does
        al_g = alpha_taylor(r["X"], r["V"], r["W"], None)
        oe_g, s_g, _, _ = oe_taylor(r["X"], r["E"], r["V"], r["W"], al_g)
        sig2_g = fn.dp_variance(r, al_g, None, b) if anyb else np.zeros(len(act))
        tau2 = 0.0 if self.uci else fn.tau2_na(oe_g, s_g, sig2_g, winsor)
        zna = fn.z_na(oe, s, tau2, sig2)
        if self.uci:
            zn, tau2_naive = (oe - 1.0) / s, 0.0
        else:
            _, tau2_naive = fn.z_naive(oe_g, s_g, winsor)
            zn = bm.z_re(oe, s, tau2_naive)
        out = {}
        def pad(v):
            a = np.full(H, np.nan); a[act] = v; return a
        out.update(oe=pad(oe), s=pad(s), sig2=pad(sig2), z_na=pad(zna), flag_na=pad(sign3(bm.flags(zna))), z_naive=pad(zn),
                   flag_naive=pad(sign3(bm.flags(zn))), tau2_na=tau2, tau2_naive=tau2_naive, alpha=pad(al))
        out["sr"] = np.full(H, np.nan); out["sr"][act] = sr_from_release(n_noisy[act], o_noisy[act], self.dom.sr_idx)
        return out

    def release_all(self, bud, rng):
        """One noisy release of every KPI's statistics and SR table (per-hospital local noise)."""
        rels = {}
        for k in self.kpis:
            sc = bud["scale"][k]
            rel = release_kpi(self.stats[k], sc, rng)
            nn, oo = release_sr(self.n_hs[k], self.o_hs[k], sc["SR"], rng)
            rels[k] = (rel, nn, oo)
        return rels

    def eval_release(self, rels, peers, bud):
        return {k: self.kpi_eval(k, *rels[k], peers, bud["scale"][k]) for k in self.kpis}

    def exact_eval(self, peers):
        """Non-DP central pipeline (exact statistics, zero DP variance): used for G_c and as the 'non-DP RE' funnel."""
        bud = acc.budget_central(np.inf, self.kpis, "mpc")
        rels = {k: (self.stats[k], self.n_hs[k], self.o_hs[k]) for k in self.kpis}
        return self.eval_release(rels, peers, bud)


def ref_kpi_arrays(out_kpi, k, key):
    return out_kpi[k].by_def[key]


def kpi_metrics_vs(ctx, ev: dict, ref_kpi, ref_key: str, k: str, flag_key="flag_na") -> dict:
    """Metrics of one evaluated KPI release vs a reference KpiOut (G0-style by_def arrays) on the active hospitals."""
    act = ctx.active[k]
    ra = ref_kpi[k].by_def[ref_key]
    f = ev[k][flag_key][act]; fr = sign3(ra["flag"][act])
    lo = np.clip(np.log(np.maximum(ev[k]["oe"][act], 1e-300)), -5, 5)
    d = np.abs(lo - ra["logoe"][act])
    z = ev[k]["z_na" if flag_key == "flag_na" else "z_naive"][act]
    zr = ra["z_re"][act]
    rho = float(spearmanr(z, zr)[0]) if len(act) > 2 and np.ptp(z) > 0 and np.ptp(zr) > 0 else np.nan
    if np.allclose(z, zr, atol=1e-9):
        rho = 1.0
    sr = np.abs(ev[k]["sr"][act] - ref_kpi[k].sr[act]) * 100
    return dict(flag_diff=int((f != fr).sum()), logoe_max=float(d.max()), logoe_mean=float(d.mean()), sr_max_pp=float(sr.max()), rank_rho=rho,
                n_active=len(act)), d
