"""Profile distance sqrt(8*JSD) (nats) between rows of a probability matrix."""
from __future__ import annotations

import numpy as np


def jsd_matrix(P: np.ndarray) -> np.ndarray:
    """Pairwise Jensen-Shannon divergence (natural log) between rows of P (H x K)."""
    P = np.asarray(P, dtype=float)
    p = P[:, None, :]
    q = P[None, :, :]
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / m), 0.0).sum(axis=2)
        b = np.where(q > 0, q * np.log(q / m), 0.0).sum(axis=2)
    J = 0.5 * (a + b)
    J = np.maximum((J + J.T) / 2, 0.0)
    np.fill_diagonal(J, 0.0)
    return J


def profile_matrix(P: np.ndarray) -> np.ndarray:
    return np.sqrt(8.0 * jsd_matrix(P))
