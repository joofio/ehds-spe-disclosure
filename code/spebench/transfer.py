"""T2 decisions transfer: generators, per-dataset decision runs (isolated mode), bootstrap ceiling, agreement."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import run_common as rc, decisions as D, g0 as G, conclusions as cc
from .grid import KPIS
from .synth import schema as sc
from .synth.im import IM
from .synth.cart import SeqCART
from .synth import mst as M

_CTX = {}


def ctx():
    """Per-process real-data context (loaded once per worker)."""
    if "real" not in _CTX:
        _CTX["real"] = rc.Real()
        _CTX["cache"] = rc.load_pickle("g0_real.pkl")
        _CTX["conf"] = rc.config()
    return _CTX["real"], _CTX["cache"], _CTX["conf"]


GENS = ("IM", "CART", "MST", "MSTinf")
COLS = sc.VISIT


def fit_sample_frame(gen, df: pd.DataFrame, n, rng, rho=None):
    """df: coded frame of ONE hospital (columns sc.VISIT). Returns a synthetic coded frame of n rows."""
    d = df[COLS].reset_index(drop=True)
    if gen == "IM":
        return IM().fit(d).sample(n, rng)[COLS]
    if gen == "CART":
        return SeqCART(COLS, numeric=sc.NUMERIC).fit(d, rng).sample(n, rng)
    if gen in ("MST", "MSTinf"):
        X = sc.to_mst_codes(d)
        mdl = M.MST(sc.mst_sizes(None), rho if rho is not None else M.rho_for_eps(1.0, 1e-6), root="mode")
        mdl.fit(X, rng, noise=(gen == "MST"))
        return sc.from_mst_codes(mdl.sample(n, rng), rng)[COLS]
    raise ValueError(gen)


def synthesize(gen, c1: pd.DataFrame, rng):
    parts = []
    for h in sorted(c1["h"].unique()):
        sub = c1[c1["h"] == h]
        s = fit_sample_frame(gen, sub, len(sub), rng)
        s["h"] = h
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def prepared_from_c1(c1: pd.DataFrame, real):
    cfg = real.cfg
    raw = sc.decode(c1, real.silo_by_idx)
    return D.prepare(raw, cfg, real.smap)


def decisions_for(P, c1, real, cache, seed):
    """All decisions of spec 3.2 for one dataset, isolated mode. Needs the real spec/partition only for D5s."""
    cfg = real.cfg
    dec_real = cache["dec"]
    d1 = D.d1_tiers(c1, cfg)
    choice, losses, etas = D.d3_choose(P, seed=seed)
    Dm = real.dist.D(P)
    labels = D.d2_partition(Dm, 3, 2)
    pat, cov = D.d4_pattern(P, P.H)
    # D5s in isolated mode: real spec and real partition on this dataset
    tau = []
    from peerbench.clustering import peers_from_labels
    pl = peers_from_labels(np.asarray(dec_real["d2"]))
    for ki, k in enumerate(KPIS):
        y, den = P.y_den(k)
        st = G.period_stats(P, y, den, etas[(k, dec_real["d3"][k])], G.PERIODS["Wall"], ki, "Wall", pl, None, B=50)
        tau.append(bool(st["tau2"] > 0))
    return dict(d1=d1, d3=choice, d2=tuple(int(v) for v in labels), d2s=D.d2s_k(Dm), pat=pat, cov=cov, d4s=D.d4s_merges(P), d5s=tuple(tau),
                losses=losses, etas_real={k: etas[(k, dec_real['d3'][k])] for k in KPIS})


def agree(dec, dec_real):
    """Per-decision agreement indicators vs the real decisions (booleans) and the D4 kappa/false pass/fail."""
    kap, fp, fn = D.d4_agreement(dec["pat"], dec_real["d4_pattern"], dec_real["d4_cov"])
    return dict(D1=(dec["d1"]["tiers"] == dec_real["d1"]["tiers"]) and (dec["d1"]["method"] == dec_real["d1"]["method"]),
                D2=D.same_partition(dec["d2"], dec_real["d2"]), D3=(dec["d3"] == dec_real["d3"]),
                D4=bool(kap >= 0.80), D2s=(dec["d2s"] == dec_real["d2s"]), D4s=(dec["d4s"] == dec_real["d4s"]), D5s=(dec["d5s"] == dec_real["d5s"]),
                kappa=kap, d4_false_pass=fp, d4_false_fail=fn)


def run_synth(gen, rep):
    real, cache, conf = ctx()
    rng = rc.rng_for(2, GENS.index(gen), rep)
    syn = synthesize(gen, real.c1, rng)
    P = prepared_from_c1(syn, real)
    dec = decisions_for(P, syn, real, cache, seed=rep)
    out = agree(dec, cache["dec"])
    out.update(gen=gen, rep=rep, d3=str(dec["d3"]))
    out.update({"fid_" + k: v for k, v in fidelity_metrics(P, dec, cache).items()})
    return out


def run_boot(rep):
    real, cache, conf = ctx()
    rng = rc.rng_for(5, 0, rep)
    idx = []
    h = real.c1["h"].to_numpy()
    for hh in range(real.P.H):
        rows = np.flatnonzero(h == hh)
        idx.append(rows[rng.integers(0, len(rows), len(rows))])
    idx = np.concatenate(idx)
    c1 = real.c1.iloc[idx].reset_index(drop=True)
    raw = real.raw_kept.iloc[idx].reset_index(drop=True)
    P = D.prepare(raw, real.cfg, real.smap)
    dec = decisions_for(P, c1, real, cache, seed=rep)
    out = agree(dec, cache["dec"])
    out.update(gen="BOOT", rep=rep, d3=str(dec["d3"]))
    return out


def fidelity_metrics(P, dec, cache):
    """Secondary (3.4): G0 with the real decisions on a synthetic dataset; recall/error of C, |dlog O/E|, rank rho, dSR."""
    from scipy.stats import spearmanr
    real_dec = cache["dec"]
    g0s = G.run_g0(P, real_dec["d3"], dec["etas_real"], np.asarray(real_dec["d2"]), B=2000)
    Cs = cc.conclusion_set(g0s)
    sc_ = cc.score(cache["C"], {k: Cs.get(k) for k in cache["C"]})
    g0r = cache["g0"]
    dl, rho, dsr = [], [], []
    for k in KPIS:
        a, b = g0s["per"][(k, "Wall")], g0r["per"][(k, "Wall")]
        act = np.intersect1d(a["act"], b["act"])
        dl.append(np.nanmax(np.abs(np.log(a["oe"][act]) - np.log(b["oe"][act]))))
        ok = ~np.isnan(a["z"]) & ~np.isnan(b["z"])
        rho.append(spearmanr(a["z"][ok], b["z"][ok])[0] if ok.sum() > 2 else np.nan)
        dsr.append(np.nanmax(np.abs(g0s["sr"][(k, "Wall")]["sr"] - g0r["sr"][(k, "Wall")]["sr"])) * 100)
    nflag = int(sum(np.nansum(np.abs(g0s["per"][(k, "Wall")]["flag"])) for k in KPIS))
    return dict(recall=sc_["recall"], error=sc_["error"], max_dlog_oe=float(np.max(dl)), mean_rank_rho=float(np.nanmean(rho)), max_dsr_pp=float(np.max(dsr)), n_alert=nflag)
