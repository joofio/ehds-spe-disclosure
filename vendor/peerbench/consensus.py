"""Patient-level bootstrap consensus (methods_spec Section 3.4)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import agreement as ag
from .clustering import cluster, exact_kmedoids, knn_peers, select_k


@dataclass
class ConsensusResult:
    M: dict                      # name -> H x H co-assignment frequency
    partitions: dict             # name -> list of label arrays
    k_reselected: dict           # name -> list of k
    D_samples: dict              # name -> B x H x H
    knn_freq: dict               # name -> H x H frequency g in N_m(h)
    B: int = 0
    extras: list = field(default_factory=list)


def bootstrap_consensus(at, distance_fn, k_hat: dict, B: int, seed: int, ks=(2, 3, 4), min_size=2, knn_m=3,
                        callback=None, keep_D=True) -> ConsensusResult:
    """distance_fn(idx_by_hospital) -> dict name -> D (H x H). k_hat: name -> k selected on the original data.
    Each replicate is a single draw of patient indices shared by all methods (paired)."""
    rng = np.random.default_rng(seed)
    H = at.H
    names = list(k_hat)
    M = {n: np.zeros((H, H)) for n in names}
    knn = {n: np.zeros((H, H)) for n in names}
    parts = {n: [] for n in names}
    kre = {n: [] for n in names}
    Ds = {n: [] for n in names}
    extras = []
    for b in range(B):
        idx = at.bootstrap_indices(rng)
        Db = distance_fn(idx)
        labs = {}
        for n in names:
            D = Db[n]
            lab = cluster(D, k_hat[n], "pam", min_size)
            if lab is None:                      # infeasible under size constraint: fall back to unconstrained
                lab = exact_kmedoids(D, k_hat[n], 1)[0]
            labs[n] = lab
            parts[n].append(lab)
            M[n] += (lab[:, None] == lab[None, :])
            kr, _ = select_k(D, ks, "pam", min_size)
            kre[n].append(kr)
            for h, ps in knn_peers(D, knn_m).items():
                knn[n][h, ps] += 1
            if keep_D:
                Ds[n].append(D)
        if callback is not None:
            extras.append(callback(b, idx, Db, labs))
    return ConsensusResult(M={n: M[n] / B for n in names}, partitions=parts, k_reselected=kre,
                           D_samples={n: np.array(v) for n, v in Ds.items()}, knn_freq={n: knn[n] / B for n in names},
                           B=B, extras=extras)


def consensus_partition(Mfreq: np.ndarray, k: int, min_size=2):
    lab = cluster(1.0 - Mfreq, k, "pam", min_size)
    return lab if lab is not None else exact_kmedoids(1.0 - Mfreq, k, 1)[0]


def stability(Mfreq, labels):
    H = len(labels)
    s = np.zeros(H)
    for h in range(H):
        g = [j for j in range(H) if j != h and labels[j] == labels[h]]
        s[h] = Mfreq[h, g].mean() if g else np.nan
    return s


def share_equal_partition(parts, point_labels) -> float:
    return float(np.mean([ag.same_partition(p, point_labels) for p in parts]))
