"""G1: utility of the central-DP outputs (15.6.1, Amendment A)."""
from __future__ import annotations

import copy
import logging
import time

import numpy as np
import pandas as pd

from .. import agreement as ag
from ..clustering import cluster, peers_from_labels
from ..sharing import coordinator as co
from . import accounting as acc, energy_release as er, exp_mech as em, laplacian_kernel as lk
from .pipeline import Ctx, EPS_GRID, kpi_metrics_vs, same_partition, sign3

log = logging.getLogger("peerbench")
ARMS_ALL = ["C-MPC", "C-MPC-half", "C-MAIN", "C-TEE", "C-EXP", "C-LAP"]


class RefKpi:
    """Reference with the by_def / sr layout expected by kpi_metrics_vs (built from the non-DP central pipeline)."""

    def __init__(self, ctx, ev, key):
        self.kpi = {}
        for k in ctx.kpis:
            e = ev[k]
            class _K: pass
            o = _K()
            o.by_def = {key: dict(flag=e["flag_na"], logoe=np.clip(np.log(np.maximum(e["oe"], 1e-300)), -5, 5), z_re=e["z_na"])}
            o.sr = e["sr"]
            self.kpi[k] = o


class LapCtx:
    """C-LAP: bounded negative-type transform; own T^L, sensitivity and non-DP reference peers G_L."""

    def __init__(self, ctx: Ctx, D_cap_L: float):
        self.ctx = ctx; self.D_cap_L = D_cap_L
        self.sigma = lk.sigma_L_public(ctx.cb)
        self.DeltaL = lk.delta_L(ctx.Delta, self.sigma)
        self.S = er.cross_sums(ctx.at.C, self.DeltaL)
        self.EU = er.energy_U(self.S, ctx.n)
        self.T = er.clipped_T(self.S, ctx.n, D_cap_L)
        self.sens = lk.sens_T_L(ctx.n, D_cap_L)
        D = er.D_from_T(self.EU)
        self.peers_L, self.lab_L = ctx.peers_from_D(D)
        self.D_L = D


def peer_release(ctx: Ctx, arm: str, eps: float, rng, lap: LapCtx | None = None):
    """Returns (labels dict, peers dict for the KPI step or None, failed flag)."""
    ks = ctx.ds.ks
    if arm in ("C-MPC", "C-MPC-half"):
        labs = {k: ctx.g0.labels[k] for k in ks} if not ctx.uci else {}
        return labs, ctx.g0_peers(), False
    eps_peer = eps / 2.0
    if arm in ("C-MAIN", "C-TEE"):
        Tn = er.release_T(ctx.T_clip, ctx.n, eps_peer, ctx.diam, ctx.D_cap, rng, 1.5 if arm == "C-MAIN" else 1.0, sens=ctx.sens)
        D = er.D_from_T(Tn)
        peers, lab3 = ctx.peers_from_D(D)
        labs = {k: cluster(D, k, "pam", ctx.ds.min_size, ctx.cfg.seed) for k in ks}
        return labs, peers, peers is None
    if arm == "C-EXP":
        lab = em.exp_mech_partition(ctx.T_clip, float(ctx.sens.max()), eps_peer / 3.0, rng, k=3, min_size=ctx.ds.min_size)
        return {3: lab}, peers_from_labels(lab), False
    if arm == "C-LAP":
        Tn = er.release_T(lap.T, ctx.n, eps_peer, 1.0, lap.D_cap_L, rng, 1.5, sens=lap.sens)
        D = er.D_from_T(Tn)
        peers, lab3 = ctx.peers_from_D(D)
        labs = {k: cluster(D, k, "pam", ctx.ds.min_size, ctx.cfg.seed) for k in ks}
        return labs, peers, peers is None
    raise ValueError(arm)


def budget_for(ctx, arm, eps):
    if arm == "C-MPC":
        return acc.budget_central(eps, ctx.kpis, "mpc", 1.0)
    if arm == "C-MPC-half":
        return acc.budget_central(eps, ctx.kpis, "mpc", 0.5)
    return acc.budget_central(eps, ctx.kpis, "dp")


def peer_metrics(ctx: Ctx, labs, peers, ref_labs, ref_peers) -> dict:
    m = {}
    if ctx.uci:
        if peers is None:
            return dict(nn1_agree=np.nan)
        m["nn1_agree"] = float(np.mean([peers[h] == ref_peers[h] for h in peers]))
        return m
    for k in (2, 3, 4):
        la, lb = labs.get(k), ref_labs.get(k)
        m[f"ari{k}"] = ag.ari(la, lb) if la is not None and lb is not None else np.nan
    m["exact3"] = float(same_partition(labs[3], ref_labs[3])) if labs.get(3) is not None else 0.0
    return m


def run_draws(ctx: Ctx, arms, eps_list, draws: int, seed_block: int = 1, cell_offset: int = 0, dataset_id: int = 0, lap: LapCtx | None = None,
              refs: dict | None = None):
    """refs: dict name -> RefKpi (G0 is ctx.g0). Returns (rows, hospital-error table)."""
    rows, herr = [], {}
    refs = refs or {}
    nrefs = {"G0": ctx.g0, **refs}
    for ai, arm in enumerate(arms):
        for ei, eps in enumerate(eps_list):
            t0 = time.time()
            for d in range(draws):
                rng = np.random.default_rng(np.random.SeedSequence([20261209, 15, seed_block, cell_offset + 100 * ai + ei, dataset_id, d]))
                labs, peers, failed = peer_release(ctx, arm, eps, rng, lap)
                bud = budget_for(ctx, arm, eps)
                rels = ctx.release_all(bud, rng)
                ev = ctx.eval_release(rels, peers, bud)
                pm = peer_metrics(ctx, labs, peers, {k: ctx.g0.labels[k] for k in ctx.ds.ks} if not ctx.uci else {}, ctx.g0_peers())
                if arm == "C-LAP":
                    pmL = peer_metrics(ctx, labs, peers, {3: lap.lab_L} if lap.lab_L is not None else {}, lap.peers_L)
                for k in ctx.kpis:
                    for rname, ref in nrefs.items():
                        if rname == "G_L" and arm != "C-LAP":
                            continue
                        m, dh = kpi_metrics_vs(ctx, ev, ref.kpi if hasattr(ref, "kpi") else ref, ctx.peer_key, k)
                        row = dict(dataset=ctx.ds.name, arm=arm, eps=float(eps), draw=d, kpi=k, reference=rname, failed_partition=bool(failed), **pm, **m)
                        if arm == "C-LAP" and rname == "G_L":
                            row.update({f"{a}_L": v for a, v in pmL.items()})
                        rows.append(row)
                        if rname == "G0":
                            herr.setdefault((arm, float(eps), k), []).append(dh)
            log.info("G1 %s %s eps=%g done (%.1fs)", ctx.ds.name, arm, eps, time.time() - t0)
    names = ctx.ds.info.get("pseudo") or [f"H{h + 1}" for h in range(ctx.H)]
    nh = ctx.n
    hr = []
    for (arm, eps, k), v in herr.items():
        v = np.array(v)
        for j, h in enumerate(ctx.active[k]):
            hr.append(dict(dataset=ctx.ds.name, arm=arm, eps=eps, kpi=k, hospital=names[h], n=int(nh[h]), abs_dlog_oe_mean=float(v[:, j].mean()),
                           abs_dlog_oe_p95=float(np.percentile(v[:, j], 95))))
    return pd.DataFrame(rows), pd.DataFrame(hr)


def nondp_stage(ctx: Ctx) -> pd.DataFrame:
    """G_c (non-DP central pipelines) vs G0: peers (clipped T, unclipped C-MPC, a-priori-SD robustness) and KPI estimand gap."""
    rows = []
    D_un = er.D_from_T(ctx.E_U)
    D_cl = er.D_from_T(ctx.T_clip)
    emb_alt = copy.deepcopy(ctx.cb.emb)
    for f in ctx.dom.feats:
        if f.kind == "num":
            lv = np.asarray(ctx.dom.levels[f.name], float)
            emb_alt.sd[f.name] = float((lv.max() - lv.min()) / 4.0)
    U_alt = emb_alt.transform(ctx.at.Xa)
    D_alt_E = er.energy_U(er.cross_sums(ctx.at.C, er.delta_matrix(U_alt)), ctx.n)
    variants = {"C-MPC (unclipped)": D_un, "clipped T (G_c peers)": D_cl, "a-priori-SD embedding (robustness)": er.D_from_T(D_alt_E)}
    ks = ctx.ds.ks
    for name, D in variants.items():
        peers, lab3 = ctx.peers_from_D(D)
        labs = {k: cluster(D, k, "pam", ctx.ds.min_size, ctx.cfg.seed) for k in ks}
        pm = peer_metrics(ctx, labs, peers, {k: ctx.g0.labels[k] for k in ks} if not ctx.uci else {}, ctx.g0_peers())
        ev = ctx.exact_eval(peers)
        for k in ctx.kpis:
            m, _ = kpi_metrics_vs(ctx, ev, ctx.g0.kpi, ctx.peer_key, k)
            rows.append(dict(dataset=ctx.ds.name, variant=name, kpi=k, spearman_D=ag.spearman_upper(D, ctx.g0.D), reference="G0", **pm, **m))
    return pd.DataFrame(rows)


def G_c_ref(ctx: Ctx, kind="mpc") -> RefKpi:
    D = er.D_from_T(ctx.E_U if kind == "mpc" else ctx.T_clip)
    peers, _ = ctx.peers_from_D(D)
    return RefKpi(ctx, ctx.exact_eval(peers), ctx.peer_key)
