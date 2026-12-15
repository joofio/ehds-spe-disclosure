"""Tests only: 3-party replicated secret sharing over Z_{2^64} with a message counter (15.10, T13)."""
from __future__ import annotations

import numpy as np

MASK = np.uint64(0xFFFFFFFFFFFFFFFF)


class Counter:
    def __init__(self):
        self.messages = 0
        self.elements = 0


def share(x, rng):
    """x: int array. Returns three additive shares (uint64) with x1 + x2 + x3 = x (mod 2^64); party i holds (x_i, x_{i+1})."""
    x = np.asarray(x).astype(np.int64).astype(np.uint64)
    x1 = rng.integers(0, 2 ** 63, size=x.shape, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, size=x.shape, dtype=np.uint64)
    x2 = rng.integers(0, 2 ** 63, size=x.shape, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, size=x.shape, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x3 = x - x1 - x2
    return [x1, x2, x3]


def reconstruct(sh):
    with np.errstate(over="ignore"):
        return (sh[0] + sh[1] + sh[2]).astype(np.int64)


def dot_rss3(xs, ys, rng, counter: Counter | None = None):
    """Inner product of two replicated-shared vectors: party i computes z_i = sum x_i y_i + x_i y_{i+1} + x_{i+1} y_i + alpha_i with a
    zero-sharing alpha_1 + alpha_2 + alpha_3 = 0, then reshares one element to its neighbour (3 messages of 1 element)."""
    a1 = rng.integers(0, 2 ** 62, dtype=np.uint64); a2 = rng.integers(0, 2 ** 62, dtype=np.uint64)
    with np.errstate(over="ignore"):
        al = [a1, a2, np.uint64(0) - a1 - a2]
        z = []
        for i in range(3):
            j = (i + 1) % 3
            z.append((xs[i] * ys[i]).sum(dtype=np.uint64) + (xs[i] * ys[j]).sum(dtype=np.uint64) + (xs[j] * ys[i]).sum(dtype=np.uint64) + al[i])
    if counter is not None:
        counter.messages += 3; counter.elements += 3
    with np.errstate(over="ignore"):
        return np.int64(z[0] + z[1] + z[2])
