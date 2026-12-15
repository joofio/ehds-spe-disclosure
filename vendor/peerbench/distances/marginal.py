"""Marginal-only distances: W1+JSD (M), and the E5 alternatives KS, Hellinger, TV (methods_spec 2.4, 12.1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .categorical import jsd_matrix


@dataclass
class FeatInfo:
    name: str
    kind: str            # 'num' | 'bin' | 'cat'
    values: np.ndarray   # sorted unique values among atoms (L)
    lev_idx: np.ndarray  # A: level index of each atom
    onehot: np.ndarray   # A x L
    scale: float         # s_j for numeric (1 otherwise)


def build_feature_info(Xa: pd.DataFrame, embedder) -> list[FeatInfo]:
    out = []
    for f in embedder.features:
        v = Xa[f.name].to_numpy(dtype=float)
        vals, idx = np.unique(v, return_inverse=True)
        oh = np.zeros((len(v), len(vals)))
        oh[np.arange(len(v)), idx] = 1.0
        out.append(FeatInfo(f.name, f.kind, vals, idx.ravel(), oh, embedder.sd.get(f.name, 1.0)))
    return out


def level_probs(C, info: FeatInfo):
    Cn = C / C.sum(axis=1, keepdims=True)
    return Cn @ info.onehot


def w1_term(values, wa, wb, scale=1.0):
    """W1 between two weighted 1-D distributions on common support `values` (sorted), divided by scale."""
    gaps = np.diff(values)
    return float(np.abs(np.cumsum(wa)[:-1] - np.cumsum(wb)[:-1]) @ gaps) / scale


def js_term(p, q):
    return float(np.sqrt(8.0 * jsd_matrix(np.vstack([p, q]))[0, 1]))


def w1_matrix_levels(P, values, scale=1.0):
    gaps = np.diff(values)
    F = np.cumsum(P, axis=1)[:, :-1] * gaps
    return cdist(F, F, "cityblock") / scale


def marginal_terms(C, infos: list[FeatInfo]) -> list[np.ndarray]:
    """Per-feature d_j(h,g) matrices for M: W1/s_j for numeric, sqrt(8 JSD) otherwise."""
    out = []
    for fi in infos:
        P = level_probs(C, fi)
        if fi.kind == "num":
            out.append(w1_matrix_levels(P, fi.values, fi.scale))
        else:
            out.append(np.sqrt(8.0 * jsd_matrix(P)))
    return out


def marginal_matrix(C, infos, return_terms=False):
    terms = marginal_terms(C, infos)
    D = np.mean(terms, axis=0)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return (D, terms) if return_terms else D


def _ks_like(P, kind_num):
    if kind_num:
        F = np.cumsum(P, axis=1)
        return cdist(F, F, "chebyshev")
    return 0.5 * cdist(P, P, "cityblock")


def marginal_family(C, infos, kind: str) -> np.ndarray:
    """E5a marginal-only alternatives, each averaged over features and in [0, 1].
    ks: sup|F_h - F_g| for numeric/ordinal features, TV for categorical/binary (equal to KS for binary).
    tv: 0.5*L1 between level histograms; hellinger: sqrt(1 - sum sqrt(p q))."""
    mats = []
    for fi in infos:
        P = level_probs(C, fi)
        if kind == "ks":
            mats.append(_ks_like(P, fi.kind == "num"))
        elif kind == "tv":
            mats.append(0.5 * cdist(P, P, "cityblock"))
        elif kind == "hellinger":
            r = np.sqrt(P)
            mats.append(np.sqrt(np.maximum(1.0 - r @ r.T, 0.0)))
        else:
            raise ValueError(kind)
    D = np.mean(mats, axis=0)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return D
