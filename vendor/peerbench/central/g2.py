"""G2: noise-aware funnel calibration and power on plasmode outcomes (15.6.2). Outcomes live in memory only; only aggregates are returned."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .. import benchmark as bm
from ..clustering import cluster, peers_from_labels
from ..sharing import coordinator as co
from . import accounting as acc, energy_release as er, funnel_na as fn, kpi_release as kr
from .plasmode import simulate_plasmode

TAU0_2 = 0.0039           # E1 estimate (15.6.2)
Z1, Z2 = 1.959964, 3.09


@dataclass
class G2Data:
    hosp: np.ndarray        # hospital index of patients in the KPI denominator
    eta: np.ndarray
    strat: np.ndarray       # stratum index of those patients
    H: int
    act: np.ndarray
    peers: dict             # fixed peers (full-H keys)
    n_hs: np.ndarray        # H x S denominators per stratum (fixed)
    stats: dict             # exact E, V, W (and X0 placeholder) per hospital
    sr_idx: list
    S: int
    tercile: np.ndarray     # per hospital 0/1/2 by size among active
    kpi: str
    uci: bool = False
    groups: np.ndarray | None = None
    gamma_max: float = 0.0
    T_clip: np.ndarray | None = None
    n: np.ndarray | None = None
    sens: np.ndarray | None = None
    diam: float = 0.0
    D_cap: float = 0.25
    min_size: int = 2
    seed_cfg: int = 0
    n_kpis: int = 4


def make_data(ctx, k: str, peers=None, groups=None, gamma_max=0.0) -> G2Data:
    den = ctx.den[k]
    act = ctx.active[k]
    order = np.argsort(ctx.n[act]); ter = np.zeros(ctx.H, int)
    for j, h in enumerate(act[order]):
        ter[h] = min(2, int(j * 3 / len(act)))
    s = ctx.dom.stratum_fn(ctx.P.K)
    return G2Data(ctx.P.hosp[den], ctx.eta[k][den], s[den], ctx.H, act, ctx.g0_peers() if peers is None else peers, ctx.n_hs[k].astype(float),
                  dict(E=ctx.stats[k]["E"], V=ctx.stats[k]["V"], W=ctx.stats[k]["W"]), ctx.dom.sr_idx, len(ctx.dom.strata_names), ter, k, ctx.uci,
                  groups, gamma_max, ctx.T_clip, ctx.n, ctx.sens, ctx.diam, ctx.D_cap, ctx.ds.min_size, ctx.cfg.seed, len(ctx.kpis))


def _flags(z):
    z = np.asarray(z, float)
    return np.where(z > Z2, 2, np.where(z > Z1, 1, np.where(z < -Z2, -2, np.where(z < -Z1, -1, 0))))


def one_replicate(d: G2Data, eps_list, seed, planted: dict, OR: float, mode: str, with_exact_tail=True, with_cmain_peers=True):
    """One replicate: new outcomes and (per eps) new DP noise. Returns list of per-hospital rows for every funnel."""
    rng = np.random.default_rng(seed)
    H, act = d.H, d.act
    if d.groups is not None:
        from .. import semisynth as ss
        gam = d.gamma_max if mode == "power" else 0.0
        orr = OR if mode == "power" else 1.0
        # hospital-level assignment on the denominator patients (K1 generator: every patient)
        y, status = ss.simulate_outcome(d.eta, d.hosp, d.groups, gam, orr, rng)
        pl = {h: int(status[h]) for h in range(H) if status[h] != 0} if mode == "power" else {}
    else:
        y = simulate_plasmode(d.eta, d.hosp, TAU0_2, planted, OR, rng, H)
        pl = dict(planted or {})
    O = np.bincount(d.hosp, weights=y, minlength=H)
    X = O - d.stats["E"]
    o_hs = np.zeros((H, d.S)); np.add.at(o_hs, (d.hosp, d.strat), y)
    stats = dict(X=X, E=d.stats["E"], V=d.stats["V"], W=d.stats["W"])
    rows = []
    for eps in eps_list:
        bud = acc.budget_central(eps, tuple(f"K{i}" for i in range(1, d.n_kpis + 1)), "mpc")
        b = bud["scale"][d.kpi]
        for tag, peers, bb, kind in (("fixed", d.peers, b, "mpc"),) + ((("cmain", None, None, "dp"),) if with_cmain_peers and not np.isinf(eps) and d.T_clip is not None and d.groups is None else ()):
            if kind == "dp":
                budd = acc.budget_central(eps, tuple(f"K{i}" for i in range(1, d.n_kpis + 1)), "dp")
                bb = budd["scale"][d.kpi]
                Tn = er.release_T(d.T_clip, d.n, eps / 2.0, d.diam, d.D_cap, rng, 1.5, sens=d.sens)
                lab = cluster(er.D_from_T(Tn), 3, "pam", d.min_size, d.seed_cfg)
                peers = peers_from_labels(lab) if lab is not None else None
            rel = kr.release_kpi(stats, bb, rng) if not np.isinf(eps) else stats
            nn, oo = (kr.release_sr(d.n_hs, o_hs, bb["SR"], rng) if not np.isinf(eps) else (d.n_hs, o_hs))
            r = {c: rel[c][act] for c in ("X", "E", "V", "W")}
            pe = co.restrict_peers(peers, act) if peers is not None else None
            al = kr.alpha_taylor(r["X"], r["V"], r["W"], pe)
            oe, s, _, _ = kr.oe_taylor(r["X"], r["E"], r["V"], r["W"], al)
            anyb = any(v > 0 for v in bb.values())
            sig2 = fn.dp_variance(r, al, pe, bb) if anyb else np.zeros(len(act))
            al_g = kr.alpha_taylor(r["X"], r["V"], r["W"], None)
            oe_g, s_g, _, _ = kr.oe_taylor(r["X"], r["E"], r["V"], r["W"], al_g)
            sig2_g = fn.dp_variance(r, al_g, None, bb) if anyb else np.zeros(len(act))
            tau2 = 0.0 if d.uci else fn.tau2_na(oe_g, s_g, sig2_g)
            fls = {"NoiseAware" if tag == "fixed" else "NoiseAware_cmainpeers": _flags(fn.z_na(oe, s, tau2, sig2))}
            if tag == "fixed":
                _, t2n = fn.z_naive(oe_g, s_g)
                fls["naive"] = _flags(bm.z_re(oe, s, t2n))
                if with_exact_tail and not np.isinf(eps):
                    f1 = fn.exact_tail_flags(r, pe, bb, 2.0 ** -20, tau2, oe, s, rng)
                    f2 = fn.exact_tail_flags(r, pe, bb, 2.0 ** -20, tau2, oe, s, rng, q=(0.001, 0.999))
                    fls["exact_tail"] = np.where(f2 != 0, 2 * f2, f1)
            for fname, f in fls.items():
                for j, h in enumerate(act):
                    rows.append((eps, fname, h, d.tercile[h], pl.get(h, 0), int(abs(f[j]) >= 1), int(abs(f[j]) >= 2), int(np.sign(f[j]) == pl.get(h, 0) and f[j] != 0)))
        # non-DP RE funnel (exact statistics) once per replicate (eps-independent), recorded at every eps for easy joins
        if True:
            bz = {c: 0.0 for c in ("X", "E", "V", "W")}
            r = {c: stats[c][act] for c in ("X", "E", "V", "W")}
            pe = co.restrict_peers(d.peers, act)
            al = kr.alpha_taylor(r["X"], r["V"], r["W"], pe)
            oe, s, _, _ = kr.oe_taylor(r["X"], r["E"], r["V"], r["W"], al)
            al_g = kr.alpha_taylor(r["X"], r["V"], r["W"], None)
            oe_g, s_g, _, _ = kr.oe_taylor(r["X"], r["E"], r["V"], r["W"], al_g)
            tau2 = 0.0 if d.uci else fn.tau2_na(oe_g, s_g, np.zeros(len(act)))
            f = _flags(fn.z_na(oe, s, tau2, np.zeros(len(act))))
            for j, h in enumerate(act):
                rows.append((eps, "nonDP_RE", h, d.tercile[h], pl.get(h, 0), int(abs(f[j]) >= 1), int(abs(f[j]) >= 2), int(np.sign(f[j]) == pl.get(h, 0) and f[j] != 0)))
    return rows


COLS = ["eps", "funnel", "hospital", "tercile", "planted", "f196", "f309", "correct"]


def run_block(d: G2Data, eps_list, reps: int, mode: str, OR: float, block_seed: int, n_jobs: int = 1, planted_rot: bool = True, chunk: int = 50,
              with_exact_tail=True, with_cmain_peers=True) -> pd.DataFrame:
    """Replicates of one setting. Returns a per-hospital frame with a 'rep' column (aggregated by the caller, never written to disk)."""
    ss = np.random.SeedSequence([20261209, 15, 2, block_seed]).spawn(reps)
    act = d.act
    def job(r0, r1):
        out = []
        for r in range(r0, r1):
            if d.groups is None and mode == "power":
                h = int(act[r % len(act)]); sg = 1 if np.random.default_rng(ss[r]).random() < 0.5 else -1
                planted = {h: sg}
            else:
                planted = {}
            rows = one_replicate(d, eps_list, ss[r], planted, OR, mode, with_exact_tail, with_cmain_peers)
            out += [(r,) + x for x in rows]
        return out
    bounds = [(i, min(i + chunk, reps)) for i in range(0, reps, chunk)]
    res = Parallel(n_jobs=n_jobs)(delayed(job)(a, b) for a, b in bounds) if n_jobs != 1 else [job(a, b) for a, b in bounds]
    return pd.DataFrame([x for r in res for x in r], columns=["rep"] + COLS)


def aggregate_calibration(df: pd.DataFrame, n_boot=1000, seed=0) -> pd.DataFrame:
    """FFR (alert 1.96 and alarm 3.09) over in-control hospitals, overall and by n-tercile, with a cluster bootstrap over replicates."""
    rng = np.random.default_rng(seed)
    out = []
    ctl = df[df.planted == 0]
    for (eps, fun), g in ctl.groupby(["eps", "funnel"]):
        reps = np.sort(g.rep.unique())
        for ter in ("all", 0, 1, 2):
            gg = g if ter == "all" else g[g.tercile == ter]
            piv = gg.groupby("rep").agg(f1=("f196", "sum"), f2=("f309", "sum"), n=("f196", "size")).reindex(reps).fillna(0)
            a1, a2, nn = piv.f1.to_numpy(), piv.f2.to_numpy(), piv.n.to_numpy()
            idx = rng.integers(0, len(reps), size=(n_boot, len(reps)))
            b1 = a1[idx].sum(1) / np.maximum(nn[idx].sum(1), 1); b2 = a2[idx].sum(1) / np.maximum(nn[idx].sum(1), 1)
            out.append(dict(eps=eps, funnel=fun, tercile=ter, n_tests=int(nn.sum()), ffr_196=a1.sum() / max(nn.sum(), 1),
                            ffr_196_lo=np.percentile(b1, 2.5), ffr_196_hi=np.percentile(b1, 97.5), ffr_309=a2.sum() / max(nn.sum(), 1),
                            ffr_309_lo=np.percentile(b2, 2.5), ffr_309_hi=np.percentile(b2, 97.5), n_reps=len(reps)))
    return pd.DataFrame(out)


def aggregate_power(df: pd.DataFrame, n_boot=1000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    pl = df[df.planted != 0]
    for (eps, fun), g in pl.groupby(["eps", "funnel"]):
        reps = np.sort(g.rep.unique())
        piv = g.groupby("rep").agg(c=("correct", "sum"), n=("correct", "size")).reindex(reps).fillna(0)
        c, n = piv.c.to_numpy(), piv.n.to_numpy()
        idx = rng.integers(0, len(reps), size=(n_boot, len(reps)))
        b = c[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        out.append(dict(eps=eps, funnel=fun, n_planted=int(n.sum()), power=c.sum() / max(n.sum(), 1), power_lo=np.percentile(b, 2.5), power_hi=np.percentile(b, 97.5)))
    return pd.DataFrame(out)
