"""E3: UCI Heart Disease, four real centres (methods_spec Section 6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau

from . import benchmark as bm
from .analysis import build_generic_ctx, compute_distances
from .distances.energy import energy_permutation_test
from .embedding import Feature
from .impute import hotdeck_within_hospital
from .riskmodel import fit_logit, linpred

SITES = ["Cleveland", "Hungary", "Switzerland", "VA"]
CORE_FEATS = [Feature("age", "num"), Feature("sex", "bin"), Feature("cp", "cat", (1, 2, 3, 4), ("typ", "atyp", "nonang", "asym")),
              Feature("restecg", "cat", (0, 1, 2), ("normal", "stt", "lvh"))]
DNAMES = ["energy", "energy_std", "mmd", "sliced", "marginal", "agg", "agg_smd"]


def curated_frame(df: pd.DataFrame, seed: int):
    hosp = df["site"].map({s: i for i, s in enumerate(SITES)}).to_numpy()
    X = df[["age", "sex", "cp", "restecg"]].astype(float).copy()
    X, filled = hotdeck_within_hospital(X, hosp, np.zeros(len(X), int), np.random.default_rng(seed), ["restecg"])
    return X, hosp


def naive_frame(df: pd.DataFrame):
    """chol taken at face value (0 = recorded value), trestbps and fbs with an explicit missing category."""
    hosp = df["site"].map({s: i for i, s in enumerate(SITES)}).to_numpy()
    X = df[["age", "sex", "cp", "restecg"]].astype(float).copy()
    X["restecg"] = X["restecg"].fillna(0)
    X["chol"] = df["chol"].fillna(0).astype(float)             # NA read as 0 (naive)
    X["trestbps"] = df["trestbps"].fillna(df["trestbps"].median())
    X["trestbps_missing"] = df["trestbps"].isna().astype(float)
    fbs = df["fbs"].fillna(2.0)
    X["fbs"] = fbs
    feats = CORE_FEATS + [Feature("chol", "num"), Feature("trestbps", "num"), Feature("trestbps_missing", "bin"),
                          Feature("fbs", "cat", (0, 1, 2), ("no", "yes", "missing"))]
    return X, hosp, feats


def pairs():
    return [(i, j) for i in range(4) for j in range(i + 1, 4)]


def kendall_vs_energy(D: dict) -> dict:
    iu = np.triu_indices(4, 1)
    e = D["energy"][iu]
    return {k: float(kendalltau(v[iu], e)[0]) if np.std(v[iu]) > 0 else np.nan for k, v in D.items()}


def run_e3(df: pd.DataFrame, cfg, n_perm: int, B: int, seed: int):
    X, hosp = curated_frame(df, seed)
    ctx = build_generic_ctx(X, hosp, CORE_FEATS, cfg, 4)
    C = ctx.at.C
    D = compute_distances(ctx, C, None, DNAMES)
    n = C.sum(axis=1)
    # permutation tests on raw patients
    Z = ctx.emb.transform(X)
    rng = np.random.default_rng(seed + 5)
    perm = []
    for i, j in pairs():
        e, p = energy_permutation_test(Z[hosp == i], Z[hosp == j], n_perm, rng)
        perm.append(dict(pair=f"{SITES[i]}-{SITES[j]}", energy_U=e, p_perm=p,
                         **{f"D_{k}": D[k][i, j] for k in D}))
    # nearest peer and bootstrap frequency
    nearest = {SITES[h]: SITES[int(np.argsort(D["energy"][h] + np.eye(4)[h] * 1e9)[0])] for h in range(4)}
    rb = np.random.default_rng(seed + 6)
    freq = np.zeros((4, 4))
    for _ in range(B):
        idx = ctx.at.bootstrap_indices(rb)
        Db = compute_distances(ctx, ctx.at.counts_from_indices(idx), None, ["energy"])["energy"]
        for h in range(4):
            freq[h, int(np.argmin(Db[h] + np.eye(4)[h] * 1e9))] += 1
    freq /= B
    # LOHO risk model
    y = (df["num"] > 0).astype(int).to_numpy()
    M = np.column_stack([X["age"], X["sex"]] + [(X["cp"] == l).astype(float) for l in (2, 3, 4)] +
                        [(X["restecg"] == l).astype(float) for l in (1, 2)])
    oe_rows = []
    nearest_idx = {h: int(np.argmin(D["energy"][h] + np.eye(4)[h] * 1e9)) for h in range(4)}
    for h in range(4):
        m = fit_logit(M[hosp != h], y[hosp != h])
        eta = linpred(m, M)
        for label, P in (("Global", [g for g in range(4) if g != h]), ("NearestPeer", [nearest_idx[h]])):
            w = np.isin(hosp, P).astype(float)
            a = bm.solve_alpha(eta, w, (w * y).sum())
            p = expit(eta + a)
            msk = hosp == h
            O, E = y[msk].sum(), p[msk].sum(); V = (p[msk] * (1 - p[msk])).sum()
            oe_rows.append(dict(site=SITES[h], reference=label, n=int(msk.sum()), prevalence=y[msk].mean(), O=O,
                                E=E, oe=O / E, z=(O - E) / np.sqrt(V)))
        # unadjusted (no recalibration): how much of the prevalence gap case-mix explains
        pm = expit(eta[hosp == h]).mean()
        oe_rows.append(dict(site=SITES[h], reference="LOHO_raw", n=int((hosp == h).sum()), prevalence=y[hosp == h].mean(),
                            O=y[hosp == h].sum(), E=pm * (hosp == h).sum(), oe=y[hosp == h].mean() / pm, z=np.nan))
    # naive
    Xn, hn, fn = naive_frame(df)
    ctxn = build_generic_ctx(Xn, hn, fn, cfg, 4)
    Dn = compute_distances(ctxn, ctxn.at.C, None, ["energy", "marginal", "agg"])
    return dict(D=D, D_naive=Dn, perm=pd.DataFrame(perm), kendall=kendall_vs_energy(D), nearest=nearest, freq=freq,
                oe=pd.DataFrame(oe_rows), n=n)
