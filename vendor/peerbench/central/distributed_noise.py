"""Distributed discrete-Laplace noise generation (15.3.5): sum of Polya-difference shares (infinite divisibility)."""
from __future__ import annotations

import numpy as np


def polya_share(r: float, q, size, rng):
    """NB(r, q) - NB'(r, q): negative binomial with failure probability q (pmf ~ q^k). q may be an array broadcast to `size`."""
    q = np.asarray(q, float)
    p = 1.0 - q
    a = rng.negative_binomial(r, p, size=size)
    b = rng.negative_binomial(r, p, size=size)
    return a - b


def distributed_dlap(b, S: int, t: int, size, rng, honest_only: bool = False):
    """Sum of the S parties' shares (r = 1/(S-t)); the honest-only sum uses S-t shares and is exactly discrete Laplace(b)
    (b in grid units: P(z) ~ exp(-|z|/b)). The full sum has variance inflated by S/(S-t)."""
    q = np.exp(-1.0 / np.asarray(b, float))
    r = 1.0 / (S - t)
    n_sh = (S - t) if honest_only else S
    out = np.zeros(size, dtype=np.int64)
    for _ in range(n_sh):
        out = out + polya_share(r, q, size, rng)
    return out
