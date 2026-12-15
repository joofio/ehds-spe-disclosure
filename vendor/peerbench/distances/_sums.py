"""Pairwise kernel sums S = C K C^T over atoms, exact (cached or chunked)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def _kernel_block(Ub, U, kind, sigma, extra=None):
    if kind == "overlap":
        num, lam = extra
        d2 = cdist(Ub[:, num], U[:, num], "sqeuclidean")
        mism = cdist(Ub[:, ~num], U[:, ~num], "sqeuclidean")   # Gower coordinates: squared distance = #mismatches
        return np.exp(-d2 / (2.0 * sigma ** 2)) * lam ** mism
    if kind == "energy":
        return cdist(Ub, U)
    if kind == "gauss":
        d2 = cdist(Ub, U, "sqeuclidean")
        return np.exp(-d2 / (2.0 * sigma ** 2))
    raise ValueError(kind)


class KernelSums:
    """K_kl = ||u_k - u_l|| (energy) or Gaussian kernel (gauss). sums(C) = C K C^T accumulated in float64."""

    def __init__(self, U: np.ndarray, kind: str = "energy", sigma: float | None = None,
                 chunk: int = 2048, cache_max: int = 12000, dtype=np.float32, extra=None):
        self.U, self.kind, self.sigma, self.chunk = np.asarray(U, dtype=float), kind, sigma, int(chunk)
        self.extra = extra
        self.A = self.U.shape[0]
        self.K = None
        if self.A <= cache_max:
            K = np.empty((self.A, self.A), dtype=dtype)
            for i0 in range(0, self.A, self.chunk):
                K[i0:i0 + self.chunk] = _kernel_block(self.U[i0:i0 + self.chunk], self.U, kind, sigma, extra)
            self.K = K

    def sums(self, C: np.ndarray) -> np.ndarray:
        C = np.asarray(C, dtype=float)
        CK = np.zeros((C.shape[0], self.A))
        blk = 1024 if self.K is not None else self.chunk
        for i0 in range(0, self.A, blk):
            Ci = C[:, i0:i0 + blk]
            if not Ci.any():
                continue
            Kb = self.K[i0:i0 + blk] if self.K is not None else _kernel_block(self.U[i0:i0 + blk], self.U, self.kind, self.sigma, self.extra)
            CK += Ci @ Kb.astype(float, copy=False)
        return CK @ C.T
