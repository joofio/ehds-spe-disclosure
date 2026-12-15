"""Pipeline decisions D1-D5s (spec 3.2). Every function runs unchanged on real, bootstrap and synthetic data."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.special import expit
from . import reports as R
from .grid import KPIS
from .synth import schema as sc

SPECS = ("M1", "M2", "M3")


class Prepared:
    """Recoded dataset (memory only): features, KPI codes, hospital index (pseudonym order), year, R7."""

    def __init__(self, cm, smap):
        self.cm = cm
        self.h = np.array([smap[s] for s in cm.hospital])
        self.H = len(smap)
        self.year = cm.year.astype(int)
        self.r7 = cm.r7.astype(int)
        self.X = cm.X
        self.kpi = cm.kpi
        self._M = {}

    def design(self, spec):
        if spec not in self._M:
            from peerbench.riskmodel import DesignSpec
            extra = ["hta_any", "dm_any", "smoking", "cardiac"] if spec == "M3" else []
            M, names = DesignSpec(extra=extra).matrix(self.X)
            if spec == "M1":
                keep = [i for i, n in enumerate(names) if not (n.startswith("nullip_x_") or n.startswith("breech_x_"))]
                M = M[:, keep]
            self._M[spec] = M
        return self._M[spec]

    def y_den(self, k):
        code = self.kpi[k]
        return (code == 2).astype(int), code > 0


def prepare(raw_df, cfg, smap):
    from peerbench.features import recode_obscare
    return Prepared(recode_obscare(raw_df, cfg), smap)


# ---- D1 ------------------------------------------------------------------------------------------------------------
def d1_tiers(c1: pd.DataFrame, cfg):
    """Tier vector over the 21 candidates and hot-deck/MI method per tier. c1: coded frame with column 'h'."""
    from peerbench.features import assign_tier
    H = int(c1["h"].max()) + 1
    ga = np.where(c1["ga_adm"] >= 0, c1["ga_adm"], c1["ga_del"])
    cols = {"age": c1["age"].to_numpy(), "ga": ga, "A_GESTA": c1["A_GESTA"].to_numpy(), "A_PARA": c1["A_PARA"].to_numpy(),
            "CESARIANAS_ANTERIOR": c1["CESARIANAS_ANTERIOR"].to_numpy(), "presentation": c1["presentation"].to_numpy(),
            "BMI": c1["BMI"].to_numpy(), "PESO": c1["PESO"].to_numpy(), "TIPO_GRAVIDEZ": c1["TIPO_GRAVIDEZ"].to_numpy(),
            "VIGIADA": c1["VIGIADA"].to_numpy(), "NUM_CONSULTAS": c1["NUM_CONSULTAS"].to_numpy()}
    hh = c1["h"].to_numpy()
    tiers, maxmiss = {}, {}
    for name, v in cols.items():
        miss = [float((v[hh == h] < 0).mean()) for h in range(H) if (hh == h).any()]
        tiers[name] = assign_tier(cfg, miss_by_h=miss)[0]
        maxmiss[name] = max(miss)
    for name in sc.FLAGS:
        v = c1[name].to_numpy()
        prev = [float(v[hh == h].mean()) for h in range(H) if (hh == h).any()]
        tiers[name] = assign_tier(cfg, prev_by_h=prev, overall_prev=float(v.mean()))[0]
    method = {}
    for t in ("Core", "Extended"):
        mm = [maxmiss[n] for n, tt in tiers.items() if tt == t and n in maxmiss]
        method[t] = None if not mm else ("hotdeck" if max(mm) <= cfg.curation.core_max_missing else "MI")
    vec = tuple(tiers[n] for n in list(cols) + list(sc.FLAGS))
    return dict(tiers=vec, method=(method["Core"], method["Extended"]))


# ---- D3 ------------------------------------------------------------------------------------------------------------
def d3_choose(P: Prepared, seed=0, kpis=KPIS, folds=5, tol=0.001):
    """Pooled 5-fold CV log-loss per spec per KPI; simplest spec within `tol` nats of the minimum. Returns (choice, losses, eta[(k, spec)])."""
    from peerbench.riskmodel import crossfit_pooled
    choice, losses, etas = {}, {}, {}
    for k in kpis:
        y, den = P.y_den(k)
        ll = {}
        for sp in SPECS:
            eta, p = crossfit_pooled(P.design(sp)[den], y[den], P.h[den], folds, seed)
            p = np.clip(p, 1e-12, 1 - 1e-12)
            ll[sp] = float(-(y[den] * np.log(p) + (1 - y[den]) * np.log(1 - p)).mean())
            full = np.zeros(len(y)); full[den] = eta
            etas[(k, sp)] = full
        best = min(ll.values())
        choice[k] = next(sp for sp in SPECS if ll[sp] <= best + tol)
        losses[k] = ll
    return choice, losses, etas


def eta_for(P: Prepared, k, spec, seed=0, folds=5):
    from peerbench.riskmodel import crossfit_pooled
    y, den = P.y_den(k)
    eta, _ = crossfit_pooled(P.design(spec)[den], y[den], P.h[den], folds, seed)
    full = np.zeros(len(y)); full[den] = eta
    return full


# ---- D2 / D2s ------------------------------------------------------------------------------------------------------
class DistanceEngine:
    """Energy distance between hospitals on Core (+ preterm bit), with the public codebook fixed from the real pooled data (spec 3.2 note)."""

    def __init__(self, P_real: Prepared, cfg):
        from peerbench.sharing.domain import core_domain
        from peerbench.sharing.codebook import build_codebook
        self.cfg = cfg
        self.dom = core_domain()
        self.cb = build_codebook(self.dom, self._K(P_real), cfg, cfg.seed)

    def _K(self, P):
        from peerbench.sharing.domain import CORE
        K = P.X[CORE].copy().reset_index(drop=True)
        K["preterm"] = (P.cm.extra["ga_delivery"].to_numpy() < 37).astype(int)
        return K

    def D(self, P: Prepared):
        from peerbench.atoms import AtomTable
        from peerbench.sharing import coordinator as co
        K = self._K(P)
        at = AtomTable.from_frame(K[self.dom.names], P.h, self.cb.emb, P.H)
        eng = co.Engine(at.Xa, self.cb)
        return eng.D("energy", at.C)


def d2_partition(D, k=3, min_size=2, seed=0):
    from peerbench.clustering import cluster
    return cluster(D, k, "pam", min_size, seed)


def same_partition(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :]))


def d2s_k(D, ks=(2, 3, 4), min_size=2, seed=0):
    from peerbench.clustering import select_k
    return select_k(D, list(ks), "pam", min_size, seed)[0]


# ---- D4 / D4s ------------------------------------------------------------------------------------------------------
def d4_pattern(P: Prepared, H=9):
    """Pass (True) / fail (False) of R1 for every Tab-B cell hospital x year x R7 x KPI. Also returns coverage (n_ht > 0)."""
    pat = np.zeros((H, 8, 7, 4), bool); cov = np.zeros((H, 8), bool)
    ti = P.year - 2014
    for j, k in enumerate(KPIS):
        y, den = P.y_den(k)
        n = np.zeros((H, 8, 7)); O = np.zeros((H, 8, 7))
        np.add.at(n, (P.h[den], ti[den], P.r7[den]), 1)
        np.add.at(O, (P.h[den], ti[den], P.r7[den]), y[den])
        pat[..., j] = (n >= 10) & (O >= 10) & (n - O >= 10)
    cov[:] = False
    np.add.at(cov, (P.h, ti), True)
    return pat, cov


def cohen_kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return 1.0 if pe >= 1 else float((po - pe) / (1 - pe))


def d4_agreement(pat_syn, pat_real, cov_real):
    m = np.broadcast_to(cov_real[:, :, None, None], pat_real.shape)
    a, b = pat_syn[m], pat_real[m]
    fp = float(((a) & (~b)).sum() / max(1, (~b).sum())); fn = float(((~a) & (b)).sum() / max(1, b.sum()))
    return cohen_kappa(a, b), fp, fn


def d4s_merges(P: Prepared):
    """Set of (hospital, window, kpi) with merged / hospital-only S2 groups."""
    from . import ssd
    out = set()
    for wname, ts in ssd.WINDOWS.items():
        ti = [t - 2014 for t in ts]
        for j, k in enumerate(KPIS):
            y, den = P.y_den(k)
            sel = den & np.isin(P.year - 2014, ti)
            for h in range(P.H):
                m = sel & (P.h == h)
                if not m.any():
                    continue
                n = np.zeros(7); O = np.zeros(7)
                np.add.at(n, P.r7[m], 1); np.add.at(O, P.r7[m], y[m])
                ng = np.array([n[list(g)].sum() for g in ssd.R4_GROUPS]); og = np.array([O[list(g)].sum() for g in ssd.R4_GROUPS])
                grp, merged = ssd.r4_merge(ng, og)
                if merged or not grp:
                    out.add((h, wname, k, tuple(map(tuple, grp))))
    return frozenset(out)


# ---- D5s -----------------------------------------------------------------------------------------------------------
def d5s_tau(g0res):
    return tuple(bool(g0res["tau2"][k] > 0) for k in KPIS)
