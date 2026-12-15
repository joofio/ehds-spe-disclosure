"""E2 grid (methods_spec Section 5.6, plus RARE / scaling subset E2e from Section 12.2)."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from .config import load_config
from . import plotting as pl
from .semisynth import Pool, run_cell
from .runtime import ci, save_table

log = logging.getLogger("peerbench")
_POOLS: dict = {}


def make_cells(block: str, cfg) -> list[dict]:
    H0, G0 = cfg.semisynth.H, cfg.semisynth.G
    out = []
    base = dict(H=H0, G=G0, featset="core", artefact=None, outcome=None, extras=False, lovo=False, tau=cfg.semisynth.tau)
    if block == "E2a":
        for scen in ("LOC", "SHP", "JNT", "MIX"):
            for kap in (0.05, 0.10, 0.20, 0.35):
                for n in (200, 500, 1000, 4000, "het"):
                    out.append(dict(base, scenario=scen, kappa=kap, n=n))
        for n in (200, 500, 1000, 4000, "het"):
            out.append(dict(base, scenario="REAL", kappa=np.nan, n=n, G=3))
    elif block == "E2b":
        for H in (30, 45, 60):
            for G in (3, 4, 6):
                for scen in ("LOC", "SHP", "JNT"):
                    out.append(dict(base, scenario=scen, kappa=0.20, n=1000, H=H, G=G))
    elif block == "E2c":
        for kind in ("A1", "A2", "A3"):
            for rho in (0.10, 0.25, 0.50):
                for scen in ("LOC", "JNT"):
                    out.append(dict(base, scenario=scen, kappa=0.20, n=1000, featset="coref", artefact=(kind, rho)))
    elif block == "E2d":
        for scen in ("LOC", "JNT", "REAL"):
            for gm in (0.0, 0.3):
                for OR in (1.2, 1.4):
                    out.append(dict(base, scenario=scen, kappa=0.20, n="het", G=(3 if scen == "REAL" else G0),
                                    outcome=dict(gamma_max=gm, OR=OR)))
    elif block == "E2e":
        for kap in (0.02, 0.05, 0.10):
            for n in (500, 1000, 4000):
                out.append(dict(base, scenario="RARE", kappa=kap, n=n, extras=True, lovo=True))
        for scen in ("LOC", "SHP", "JNT", "MIX"):
            out.append(dict(base, scenario=scen, kappa=0.20, n=1000, extras=True, lovo=True))
    else:
        raise ValueError(block)
    for i, c in enumerate(out):
        c["block"] = block; c["cell"] = i
    return out


def get_pool(featset: str, quick: bool):
    key = (featset, quick)
    if key not in _POOLS:
        from .features import feature_names, feature_specs, recode_obscare
        from .io_obscare import load_obscare
        from .riskmodel import DesignSpec, design_matrix, fit_logit, linpred
        cfg = load_config(quick=quick, overrides={"distances": {"sliced": {"n_proj": 100}}})
        raw = load_obscare(cfg.path("obscare_csv"))
        cm = recode_obscare(raw, cfg)
        del raw
        M, _ = design_matrix(cm.X, DesignSpec())
        eta = linpred(fit_logit(M, cm.y, cfg.riskmodel.tol, cfg.riskmodel.max_iter), M)
        names = feature_names(featset)
        _POOLS[key] = Pool.from_frame(cm.X[names], feature_specs(names), cfg, eta=eta, hosp=cm.hosp_idx)
    return _POOLS[key]


def run_task(cell: dict, rep: int, quick: bool):
    pool = get_pool(cell["featset"], quick)
    return run_cell(cell, rep, pool=pool)


def run_block(block: str, reps: int, n_jobs: int, quick: bool, cells=None, cfg=None):
    from joblib import Parallel, delayed
    cfg = cfg or load_config(quick=quick)
    cells = cells if cells is not None else make_cells(block, cfg)
    tasks = [(c, r) for c in cells for r in range(reps)]
    t = time.time()
    # max_nbytes=None: never memmap arguments to disk (the pool must stay in memory)
    res = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes=None, batch_size=1, verbose=0)(delayed(run_task)(c, r, quick) for c, r in tasks)
    rows = [r for rr in res for r in rr]
    log.info("%s: %d runs, %d rows in %.0fs", block, len(tasks), len(rows), time.time() - t)
    df = pd.DataFrame(rows)
    df["artefact"] = df.get("artefact", "")
    return df, time.time() - t, len(tasks)


GROUP = ["block", "cell", "scenario", "kappa", "n", "H", "G", "featset", "artefact", "rho"]


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw["method"] != "lovo_energy"].copy() if "variable" in raw else raw.copy()
    d["artefact"] = d["artefact"].fillna("")
    metrics = ["ari_oracle", "ari_selected", "exact_oracle", "k_correct", "artefact_capture", "spearman_true", "runtime_s", "sens_o", "fpr_o", "sens_s", "fpr_s"]
    metrics = [m for m in metrics if m in d]
    keys = [k for k in GROUP if k in d]
    g = d.groupby(keys + ["method"], dropna=False)
    out = g[metrics].mean().reset_index()
    out["reps"] = g.size().values
    s = g["ari_oracle"].std().values; out["ari_oracle_ci"] = 1.96 * s / np.sqrt(out["reps"])
    s2 = g["ari_selected"].std().values; out["ari_selected_ci"] = 1.96 * s2 / np.sqrt(out["reps"])
    for a, b in (("energy", "agg"), ("energy", "marginal"), ("energy_std", "energy"), ("mmd_std", "mmd"), ("energy_std", "agg"), ("energy_std", "marginal")):
        pa = d[d.method == a].set_index(keys + ["rep"])["ari_oracle"]; pb = d[d.method == b].set_index(keys + ["rep"])["ari_oracle"]
        diff = (pa - pb).dropna().reset_index(name="diff")
        if len(diff) == 0:
            continue
        gg = diff.groupby(keys, dropna=False)["diff"].agg(["mean", "std", "size"]).reset_index()
        gg["ci"] = 1.96 * gg["std"] / np.sqrt(gg["size"])
        gg["method"] = f"paired_{a}_minus_{b}"
        gg = gg.rename(columns={"mean": "ari_oracle", "ci": "ari_oracle_ci", "size": "reps"}).drop(columns="std")
        out = pd.concat([out, gg], ignore_index=True)
    return out
