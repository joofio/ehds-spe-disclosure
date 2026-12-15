"""Aggregate baseline (methods_spec Section 2.5) and descriptor ladder (E5b)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .marginal import FeatInfo, level_probs


def aggregate_vectors(C, infos: list[FeatInfo], mode: str = "mean"):
    """a_h columns. mode: 'mean' (means / proportions, previous paper), 'meansd', 'deciles'.
    Binary: proportion of level 1 only (the level-0 column is redundant); categorical: every level.
    Returns (A_h: H x m, pooled_sd: m, colinfo)."""
    Cn = C / C.sum(axis=1, keepdims=True)
    pooled = C.sum(axis=0) / C.sum()
    cols, sds, info = [], [], []
    for fi in infos:
        P = Cn @ fi.onehot
        pp = pooled @ fi.onehot
        if fi.kind == "num":
            mu = P @ fi.values
            pmu = pp @ fi.values
            psd = float(np.sqrt(pp @ (fi.values - pmu) ** 2)) if fi.scale == 1.0 else fi.scale
            cols.append(mu[:, None]); sds.append(fi.scale); info.append((fi.name, "mean"))
            if mode in ("meansd", "deciles"):
                sd = np.sqrt(np.maximum(P @ fi.values ** 2 - mu ** 2, 0))
                cols.append(sd[:, None]); sds.append(fi.scale); info.append((fi.name, "sd"))
            if mode == "deciles":
                F = np.cumsum(P, axis=1)
                for qq in np.arange(0.1, 0.95, 0.1):
                    pos = (F >= qq - 1e-12).argmax(axis=1)
                    cols.append(fi.values[pos][:, None]); sds.append(fi.scale); info.append((fi.name, f"q{qq:.1f}"))
        elif fi.kind == "bin":
            i1 = int(np.searchsorted(fi.values, 1.0)) if 1.0 in fi.values else None
            pr = P[:, i1] if i1 is not None else np.zeros(len(P))
            pbar = float(pp[i1]) if i1 is not None else 0.0
            cols.append(pr[:, None]); sds.append(float(np.sqrt(pbar * (1 - pbar))) or 1.0); info.append((fi.name, "p"))
        else:
            for j, v in enumerate(fi.values):
                cols.append(P[:, [j]]); pb = float(pp[j]); sds.append(float(np.sqrt(pb * (1 - pb))) or 1.0)
                info.append((fi.name, f"p{int(v)}"))
    return np.hstack(cols), np.array(sds), info


def aggregate_matrix(A_h: np.ndarray, mode: str = "zscore_hosp", pooled_sd: np.ndarray | None = None) -> np.ndarray:
    """mode='zscore_hosp': z-score each column across hospitals (D_Agg). 'pooled_sd': divide by pooled patient SD (D_AggSMD)."""
    A_h = np.asarray(A_h, dtype=float)
    if mode == "zscore_hosp":
        sd = A_h.std(axis=0, ddof=1)
        keep = sd > 1e-12
        Z = np.zeros_like(A_h)
        Z[:, keep] = (A_h[:, keep] - A_h[:, keep].mean(axis=0)) / sd[keep]
    elif mode == "pooled_sd":
        Z = A_h / np.where(pooled_sd > 0, pooled_sd, 1.0)
    else:
        raise ValueError(mode)
    D = cdist(Z, Z)
    return (D + D.T) / 2


def aggregate_family(C, infos, which: str) -> np.ndarray:
    """Convenience: 'agg' (z-score hospitals), 'agg_smd', 'meansd', 'deciles' (ladder, z-score hospitals)."""
    if which == "agg":
        a, _, _ = aggregate_vectors(C, infos, "mean"); return aggregate_matrix(a)
    if which == "agg_smd":
        a, sd, _ = aggregate_vectors(C, infos, "mean"); return aggregate_matrix(a, "pooled_sd", sd)
    if which in ("meansd", "deciles"):
        a, _, _ = aggregate_vectors(C, infos, which); return aggregate_matrix(a)
    raise ValueError(which)
