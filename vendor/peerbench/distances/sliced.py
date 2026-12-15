"""Sliced Wasserstein-1 on weighted atoms (methods_spec Section 2.3)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


class SlicedW1:
    def __init__(self, U: np.ndarray, n_proj: int, rng: np.random.Generator, theta: np.ndarray | None = None):
        U = np.asarray(U, dtype=float)
        q = U.shape[1]
        if theta is None:
            th = rng.normal(size=(n_proj, q))
            th /= np.linalg.norm(th, axis=1, keepdims=True)
        else:
            th = np.asarray(theta, dtype=float)
        self.theta = th
        P = U @ th.T                                   # A x L
        self.order = np.argsort(P, axis=0, kind="stable")   # A x L
        Ps = np.take_along_axis(P, self.order, axis=0)
        self.gaps = np.diff(Ps, axis=0)                # (A-1) x L
        self.L = th.shape[0]

    def matrix(self, C: np.ndarray) -> np.ndarray:
        C = np.asarray(C, dtype=float)
        H = C.shape[0]
        P = C / C.sum(axis=1, keepdims=True)
        D = np.zeros((H, H))
        for l in range(self.L):
            F = np.cumsum(P[:, self.order[:, l]], axis=1)[:, :-1]
            D += cdist(F * self.gaps[:, l], F * self.gaps[:, l], "cityblock")
        D /= self.L
        return (D + D.T) / 2
