"""G0: the benchmarking pipeline with every decision fixed (spec 1). Funnel from w0_funnel.funnel_w0 (imported, not copied)."""
from __future__ import annotations
import numpy as np
from . import MASTER_SEED
from .grid import KPIS
from .ssd import WINDOWS

G6 = [0, 1, 2, 3, 4, 6]                      # R7 without group 9 (peerbench dom.sr_idx)
PERIODS = {"Wall": WINDOWS["Wall"], "W1": WINDOWS["W1"], "W2": WINDOWS["W2"], **{f"y{t}": (t,) for t in range(2014, 2022)}}
FLAG_PERIODS = ("Wall", "W1", "W2")
PIDX = {p: i for i, p in enumerate(PERIODS)}


def crn_rng(kpi_idx, period_idx):
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 9, kpi_idx, period_idx]))


def _flag3(z, thr):
    return np.where(np.abs(z) > thr, np.sign(z), 0).astype(int)


def period_stats(P, y, den, eta, yrs, k_idx, p_name, peers_full, labels, B=2000, flags=True):
    """Per-hospital X, E, V, W, O/E, funnel z and flags for one KPI and period."""
    from peerbench.central import kpi_release as kr
    from peerbench.sharing import coordinator as co
    import funnel_w0 as fw
    H = P.H
    m = den & np.isin(P.year, yrs)
    st = kr.kpi_stats(eta, y, m, P.h, H)
    n = np.bincount(P.h[m], minlength=H)
    act = np.flatnonzero(n > 0)
    out = dict(n=n, act=act, X=st["X"], E=st["E"], V=st["V"], W=st["W"], oe=np.full(H, np.nan), Ea=np.full(H, np.nan),
               z=np.full(H, np.nan), flag=np.full(H, np.nan), alarm=np.full(H, np.nan), rank=np.full(H, np.nan), tert=np.full(H, np.nan),
               tau2=np.nan, thr=None)
    if len(act) == 0:
        return out
    pe = co.restrict_peers(peers_full, act)
    Xa, Ea, Va, Wa = (st[c][act] for c in ("X", "E", "V", "W"))
    al = kr.alpha_taylor(Xa, Va, Wa, pe)
    oe, s, Ea_adj, _ = kr.oe_taylor(Xa, Ea, Va, Wa, al)
    out["oe"][act] = oe; out["Ea"][act] = Ea_adj
    if not flags:
        return out
    ok = np.array([len(pe[i]) > 0 for i in range(len(act))])
    if ok.sum() < 3:
        return out
    sub = np.flatnonzero(ok)
    pe2 = {j: [list(sub).index(g) for g in pe[i]] for j, i in enumerate(sub)}
    z, thr, fl = fw.flags_contrast_boot(Xa[sub], Ea[sub], Va[sub], Wa[sub], pe2, crn_rng(k_idx, PIDX[p_name]), B=B)
    _, t2 = fw.z_contrast(Xa[sub], Ea[sub], Va[sub], Wa[sub], pe2)
    ia = act[sub]
    out["z"][ia] = z
    out["flag"][ia] = _flag3(z, thr[0]); out["alarm"][ia] = _flag3(z, thr[1])
    order = np.argsort(z, kind="stable"); rk = np.empty(len(z)); rk[order] = np.arange(1, len(z) + 1)
    out["rank"][ia] = rk; out["tert"][ia] = np.ceil(3 * rk / len(z))
    out["tau2"] = float(t2); out["thr"] = thr
    return out


def sr_table(P, y, den, yrs):
    """Robson-standardised rate on G6 (national pooled weights) and strata tables."""
    from peerbench import benchmark as bm
    H = P.H
    m = den & np.isin(P.year, yrs) & (P.r7 != 5)
    idx = np.searchsorted(G6, P.r7[m])
    n = np.zeros((H, 6)); O = np.zeros((H, 6))
    np.add.at(n, (P.h[m], idx), 1); np.add.at(O, (P.h[m], idx), y[m])
    w = n.sum(0) / n.sum()
    r = np.divide(O, n, out=np.zeros_like(O), where=n > 0)
    sr = r @ w
    var = np.where(n > 0, (w ** 2)[None, :] * r * (1 - r) / np.maximum(n, 1), 0).sum(1)
    rn = O.sum(0) / np.maximum(n.sum(0), 1)
    sr_nat = float(w @ rn)
    se = np.sqrt(var)
    act = n.sum(1) > 0
    z = np.where(act & (se > 0), (sr - sr_nat) / np.where(se > 0, se, 1), 0.0)
    return dict(sr=np.where(act, sr, np.nan), se=np.where(act, se, np.nan), nat=sr_nat, z=np.where(act, z, np.nan),
                flag=np.where(act, np.where(np.abs(z) > 1.96, np.sign(z), 0), np.nan), n=n, O=O, w=w, rn=rn)


def driving_stratum(tab):
    """c6: argmax_s |(n_hs / n_h)(r_hs - r_nat,s)| over G6 (as R7 index); -1 if hospital absent."""
    n, O, rn = tab["n"], tab["O"], tab["rn"]
    out = np.full(n.shape[0], -1)
    for h in range(n.shape[0]):
        if n[h].sum() == 0:
            continue
        r = np.divide(O[h], n[h], out=np.zeros(6), where=n[h] > 0)
        c = np.abs(n[h] / n[h].sum() * (r - rn))
        out[h] = G6[int(np.argmax(c))]
    return out


def run_g0(P, spec, etas, labels, B=2000, periods=("Wall", "W1", "W2"), flags_periods=FLAG_PERIODS, yearly=False):
    """spec: {kpi: 'M1'|'M2'|'M3'} (recorded); etas: {kpi: eta over all rows (cross-fitted)}; labels: partition (pseudonym order)."""
    from peerbench.clustering import peers_from_labels
    peers_full = peers_from_labels(labels)
    res = dict(per={}, sr={}, c6={}, labels=np.asarray(labels), spec=dict(spec), tau2={})
    pl = list(periods) + ([f"y{t}" for t in range(2014, 2022)] if yearly else [])
    for ki, k in enumerate(KPIS):
        y, den = P.y_den(k)
        for p in pl:
            res["per"][(k, p)] = period_stats(P, y, den, etas[k], PERIODS[p], ki, p, peers_full, labels, B=B, flags=p in flags_periods)
        res["tau2"][k] = res["per"][(k, "Wall")]["tau2"]
        for p in ("Wall", "W1", "W2"):
            res["sr"][(k, p)] = sr_table(P, y, den, PERIODS[p])
        res["c6"][k] = driving_stratum(res["sr"][(k, "Wall")])
    return res
