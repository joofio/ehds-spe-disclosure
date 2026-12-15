"""Predicted-risk distributions, risk homogeneity (methods_spec Section 4.5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

QGRID = (np.arange(1000) + 0.5) / 1000


def risk_profiles(p_hat, hospital) -> pd.DataFrame:
    rows = []
    for h in np.unique(hospital):
        p = p_hat[hospital == h]
        d = {"hospital": h, "mean": p.mean(), "sd": p.std(ddof=1), "share_gt_0.5": (p > 0.5).mean()}
        d.update({f"q{int(q * 100)}": np.quantile(p, q) for q in np.arange(0.1, 1.0, 0.1)})
        rows.append(d)
    return pd.DataFrame(rows)


def risk_w1_matrix(p_hat, hospital, idx_by_h=None) -> np.ndarray:
    """W1 between hospitals' predicted-risk distributions via a 1000-point quantile grid (exact for equal n)."""
    H = int(hospital.max()) + 1
    Q = np.zeros((H, len(QGRID)))
    for h in range(H):
        rows = np.flatnonzero(hospital == h) if idx_by_h is None else idx_by_h[h]
        Q[h] = np.quantile(p_hat[rows], QGRID)
    from scipy.spatial.distance import cdist
    return cdist(Q, Q, "cityblock") / len(QGRID)


def risk_homogeneity(Drisk, peers: dict) -> float:
    """RH(P) = mean over hospitals of mean D_risk to its peers (lower = more homogeneous)."""
    v = [np.mean([Drisk[h, g] for g in ps]) for h, ps in peers.items() if len(ps) > 0]
    return float(np.mean(v))


def exact_w1(a, b):
    return wasserstein_distance(a, b)
