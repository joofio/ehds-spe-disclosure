"""Membership-inference attacker for the Section-15 releases (15.6.3): exact Laplace log-likelihood ratio."""
from __future__ import annotations

import numpy as np


def laplace_llr(obs, mean_in, mean_out, b):
    """Sum over components of log[Lap(obs; mean_in, b) / Lap(obs; mean_out, b)] = (|obs - mean_out| - |obs - mean_in|) / b.
    Vectorised over a leading trial axis; components with b = 0 are skipped (deterministic)."""
    obs = np.asarray(obs, float); b = np.asarray(b, float)
    ok = b > 0
    return ((np.abs(obs - mean_out) - np.abs(obs - mean_in))[..., ok] / b[ok]).sum(axis=-1)


def auc_bound(eps: float) -> float:
    """AUC <= e^eps / (1 + e^eps) for pure eps-DP."""
    return float(np.exp(eps) / (1.0 + np.exp(eps)))


def simulate_llr(mean_in, mean_out, b, n_trials, rng):
    """1000 in / 1000 out: observation = true mean + Laplace(b); the attacker scores with the exact LLR."""
    mean_in, mean_out, b = (np.asarray(x, float) for x in (mean_in, mean_out, b))
    ok = b > 0
    noise_in = rng.laplace(0.0, np.where(ok, b, 1.0), size=(n_trials, len(b))) * ok
    noise_out = rng.laplace(0.0, np.where(ok, b, 1.0), size=(n_trials, len(b))) * ok
    s_in = laplace_llr(mean_in + noise_in, mean_in, mean_out, b)
    s_out = laplace_llr(mean_out + noise_out, mean_in, mean_out, b)
    return s_in, s_out


def partition_stat(partition_obs, part_in, part_out):
    """Deterministic release: 1[P == P(T_in)] - 1[P == P(T_out)] (labels compared as partitions)."""
    def same(a, c):
        a, c = np.asarray(a), np.asarray(c)
        return bool((a[:, None] == a[None, :]).tolist() == (c[:, None] == c[None, :]).tolist())
    return float(same(partition_obs, part_in)) - float(same(partition_obs, part_out))
