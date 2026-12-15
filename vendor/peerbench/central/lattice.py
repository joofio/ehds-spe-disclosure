"""Public lattice corners (numeric min/max x every categorical level): worst-case targets and the candidate index set of G3-P2."""
from __future__ import annotations

import numpy as np
import pandas as pd


def lattice_corners(cb) -> pd.DataFrame:
    dom = cb.domain
    cols = []
    for f in dom.feats:
        lv = np.asarray(dom.levels[f.name], float)
        cols.append([lv.min(), lv.max()] if f.kind == "num" else list(lv))
    grid = np.array(np.meshgrid(*cols, indexing="ij")).reshape(len(cols), -1).T
    return pd.DataFrame(grid, columns=dom.names)


def farthest_corners(cb, Xc: pd.DataFrame, Uc: np.ndarray, mu: np.ndarray, m: int):
    """Indices of the m corners farthest from the mean embedding mu."""
    d = np.linalg.norm(Uc - mu[None, :], axis=1)
    return np.argsort(-d)[:m]
