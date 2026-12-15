"""G3-P2 (Amendment A, decision 7): adversarial greedy search for the smallest number r_h of record replacements in hospital h
that changes the released k-partition of the (exact, non-DP) energy distance. Exact count-vector updates of S = C Delta C^T, in memory."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist

from .energy_release import sens_T


def _combos(H, k):
    return np.array(list(combinations(range(H), k)), dtype=int)


def pam_margin(Db: np.ndarray, P0: np.ndarray, k: int, min_size: int = 2, combos: np.ndarray | None = None):
    """Db: (N, H, H) distance matrices; P0: reference labels. Margin = (best cost among valid medoid sets inducing a partition different
    from P0) - (best cost among those inducing P0); margin < 0 means P0 is no longer the optimum (or no longer representable: inf -> -inf)."""
    N, H, _ = Db.shape
    combos = _combos(H, k) if combos is None else combos
    dm = Db[:, :, combos]                                      # N,H,nC,k
    lab = dm.argmin(axis=3)                                    # N,H,nC
    cost = np.take_along_axis(dm, lab[..., None], axis=3)[..., 0].sum(axis=1)      # N,nC
    cnt = (lab[..., None] == np.arange(k)).sum(axis=1)         # N,nC,k
    valid = (cnt >= min_size).all(axis=2)
    co = lab[:, :, None, :] == lab[:, None, :, :]              # N,H,H,nC
    co0 = (P0[:, None] == P0[None, :])
    same = (co == co0[None, :, :, None]).all(axis=(1, 2))      # N,nC
    inf = np.inf
    c0 = np.where(valid & same, cost, inf).min(axis=1)
    c1 = np.where(valid & ~same, cost, inf).min(axis=1)
    with np.errstate(invalid="ignore"):
        m = np.where(np.isinf(c0), -np.inf, c1 - c0)
    return m


def exact_partition(D, k, min_size=2):
    from ..clustering import exact_kmedoids
    return exact_kmedoids(D, k, min_size)[0]


def energy_U_from_S(S, n):
    from .energy_release import energy_U
    return energy_U(S, n)


def radius_search(C, U, h, cand_U, k=3, min_size=2, cap=50, n_remove=200, chunk=2000, return_path=False):
    """C: H x A observed atom counts (integers), U: A x q atom embeddings (public), cand_U: M x q extra candidate atoms (public
    lattice corners / farthest atoms). Greedy: each step takes the replacement (removed record of h x inserted candidate) that minimises
    the PAM margin of the current partition. Removal set per candidate: the n_remove atoms of h closest to the reflection of the candidate
    through h's mean embedding. Returns r_h (cap if no flip within `cap` replacements) and the margin path."""
    C = np.asarray(C, float)
    H, A = C.shape
    n = C.sum(axis=1)
    Uext = np.vstack([U, cand_U])
    Aext = len(Uext)
    Cx = np.hstack([C, np.zeros((H, Aext - A))])
    Delta = cdist(Uext, Uext)
    v = Cx @ Delta                                             # H x Aext: v[g, a] = sum_b c_g[b] Delta[b, a]
    S = v @ Cx.T
    S = (S + S.T) / 2.0
    combos = _combos(H, k)
    D0 = np.sqrt(np.maximum(energy_U_from_S(S, n), 0.0))
    P0 = exact_partition(D0, k, min_size)
    if P0 is None:
        return dict(r=0, margins=[]) if return_path else 0
    nh = n[h]
    others = np.array([g for g in range(H) if g != h])
    cand_idx = np.arange(A, Aext)
    path = []
    for step in range(1, cap + 1):
        supp = np.flatnonzero(Cx[h] > 0)
        mu = (Cx[h] @ Uext) / nh
        refl = 2.0 * mu[None, :] - Uext[cand_idx]              # M x q
        dist = cdist(Uext[supp], refl)                         # |supp| x M
        nr = min(n_remove, len(supp))
        order = np.argpartition(dist, nr - 1, axis=0)[:nr] if nr < len(supp) else np.repeat(np.arange(len(supp))[:, None], len(cand_idx), axis=1)
        a_idx = supp[order].T.ravel()                          # M*nr
        b_idx = np.repeat(cand_idx, order.shape[0])
        keep = a_idx != b_idx
        a_idx, b_idx = a_idx[keep], b_idx[keep]
        best, best_m = None, np.inf
        Sgg = np.diag(S)
        for i0 in range(0, len(a_idx), chunk):
            a, b = a_idx[i0:i0 + chunk], b_idx[i0:i0 + chunk]
            Shh = S[h, h] + 2.0 * (v[h, b] - v[h, a]) - 2.0 * Delta[a, b]
            Shg = S[h, others][None, :] + (v[others][:, b] - v[others][:, a]).T         # N x (H-1)
            Eh = 2.0 * Shg / (nh * n[others])[None, :] - (Shh / (nh * (nh - 1.0)))[:, None] - (Sgg[others] / (n[others] * (n[others] - 1.0)))[None, :]
            Db = np.broadcast_to(D0 if step == 1 else Dcur, (len(a), H, H)).copy()
            d = np.sqrt(np.maximum(Eh, 0.0))
            Db[:, h, others] = d; Db[:, others, h] = d
            m = pam_margin(Db, P0, k, min_size, combos)
            j = int(np.argmin(m))
            if m[j] < best_m:
                best_m, best = float(m[j]), (int(a[j]), int(b[j]))
        a, b = best
        # apply the replacement exactly
        Shh = S[h, h] + 2.0 * (v[h, b] - v[h, a]) - 2.0 * Delta[a, b]
        Shg = S[h, others] + (v[others, b] - v[others, a])
        S[h, h] = Shh; S[h, others] = Shg; S[others, h] = Shg
        v[h] = v[h] - Delta[a] + Delta[b]
        Cx[h, a] -= 1.0; Cx[h, b] += 1.0
        Dcur = np.sqrt(np.maximum(energy_U_from_S(S, n), 0.0))
        path.append(best_m)
        P1 = exact_partition(Dcur, k, min_size)
        if P1 is None or not np.array_equal(P1[:, None] == P1[None, :], P0[:, None] == P0[None, :]):
            return dict(r=step, margins=path) if return_path else step
    return dict(r=cap, margins=path) if return_path else cap


def analytic_radius_bound(D, n, h, gap, diam, D_cap, k_entries=None):
    """Lower bound on r_h (Amendment A): per replacement every one of the H-1 entries of row h moves by at most s_h (clipped sensitivity
    of T), and sqrt-linearisation at the smallest row distance gives |dD| <= s_h / (2 D_min); the PAM costs of the current and of the best
    alternative partition each move by at most (H-1) |dD|, so the gap needs at least gap / (2 (H-1) |dD|) replacements."""
    H = D.shape[0]
    s = float(sens_T(np.array([n[h]]), diam, D_cap)[0])
    row = np.delete(D[h], h)
    dmin = max(float(row.min()), 1e-12)
    dD = s / (2.0 * dmin)
    return gap / (2.0 * (H - 1) * dD)
