"""F3: empirical disclosure risk (methods_spec 13.7.5). Everything runs in memory; only aggregates leave."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

from . import mechanisms as mech


# ---- structure of the non-DP table -----------------------------------------------------------------------
def uniqueness(counts: np.ndarray, k: int = 10) -> dict:
    """counts: per-cell patient counts (cells x layers or cells). Shares are of patients."""
    n_k = np.asarray(counts).reshape(len(counts), -1).sum(axis=1)
    n = n_k.sum()
    return dict(n=int(n), n_cells=int((n_k > 0).sum()), share_unique=float(n_k[n_k == 1].sum() / n),
                share_lt_k=float(n_k[(n_k > 0) & (n_k < k)].sum() / n))


def attribute_disclosure(c0: np.ndarray, c1: np.ndarray, k: int = 10) -> dict:
    """Patients in cells with n_k < k whose outcome is homogeneous (all CS or none): their outcome is revealed."""
    n_k = c0 + c1
    small = (n_k > 0) & (n_k < k)
    hom = small & ((c0 == 0) | (c1 == 0))
    n = n_k.sum()
    return dict(share_homogeneous_small=float(n_k[hom].sum() / n),
                share_homogeneous_of_small=float(n_k[hom].sum() / max(n_k[small].sum(), 1)))


def pooled_uniqueness(tabs: list) -> float:
    """tabs: list of (ids, counts_per_cell). Share of all patients whose full atom key occurs exactly once across ALL
    institutions (an attacker knowing the key learns institution and outcome)."""
    ids = np.concatenate([t[0] for t in tabs]); cnt = np.concatenate([np.asarray(t[1]).reshape(len(t[0]), -1).sum(axis=1) for t in tabs])
    u, inv = np.unique(ids, return_inverse=True)
    tot = np.bincount(inv, weights=cnt)
    return float(tot[tot == 1].sum() / cnt.sum())


# ---- attack metrics ----------------------------------------------------------------------------------------
def auc(s_in, s_out) -> float:
    s = np.concatenate([s_in, s_out]); r = _rank(s)
    n1, n0 = len(s_in), len(s_out)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _rank(x):
    from scipy.stats import rankdata
    return rankdata(x)


def cp_bounds(k: int, n: int, alpha: float = 0.05):
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def empirical_eps(tp: int, n_pos: int, fp: int, n_neg: int, alpha: float = 0.05) -> float:
    """Lower confidence bound on eps: log(TPR_lower / FPR_upper) with Clopper-Pearson bounds (0 if not positive)."""
    tpr_lo = cp_bounds(tp, n_pos, alpha)[0]
    fpr_hi = cp_bounds(fp, n_neg, alpha)[1]
    return float(max(np.log(tpr_lo / fpr_hi), 0.0)) if tpr_lo > 0 else 0.0


def attack_metrics(s_in, s_out, fprs=(0.01, 0.001), alpha: float = 0.05, seed: int = 0) -> dict:
    """The threshold (and orientation) is chosen on a random half of the trials and evaluated on the other half, so
    selection does not inflate the empirical epsilon. Ties are handled with >= thresholds."""
    s_in, s_out = np.asarray(s_in, float), np.asarray(s_out, float)
    rng = np.random.default_rng(seed)
    pi, po = rng.permutation(len(s_in)), rng.permutation(len(s_out))
    ai, bi = pi[: len(pi) // 2], pi[len(pi) // 2:]
    ao, bo = po[: len(po) // 2], po[len(po) // 2:]
    out = dict(auc=auc(s_in, s_out), n_in=len(s_in), n_out=len(s_out))
    # TPR at FPR (thresholds from the out-scores of the selection half, evaluated on the held-out half)
    for f in fprs:
        thr = np.quantile(s_out[ao], 1 - f)
        out[f"tpr_at_fpr_{f}"] = float((s_in[bi] > thr).mean())
        out[f"fpr_obs_at_{f}"] = float((s_out[bo] > thr).mean())
    cands = np.unique(np.quantile(np.concatenate([s_in[ai], s_out[ao]]), np.linspace(0.02, 0.98, 49)))
    best, best_sign, best_t = -np.inf, 1, cands[0]
    for sign in (1, -1):
        for t in cands:
            tp = (sign * s_in[ai] >= sign * t).mean(); fp = (sign * s_out[ao] >= sign * t).mean()
            r = np.log((tp + 0.5 / len(ai)) / (fp + 0.5 / len(ao)))
            if r > best:
                best, best_sign, best_t = r, sign, t
    tp = int((best_sign * s_in[bi] >= best_sign * best_t).sum()); fp = int((best_sign * s_out[bo] >= best_sign * best_t).sum())
    out["eps_hat"] = empirical_eps(tp, len(bi), fp, len(bo), alpha)
    out["tp"], out["fp"] = tp, fp
    out["eps_hat_cap"] = float(np.log(len(bi) / 1.0))     # largest value reachable with this many trials (upper bound of the audit)
    return out


# ---- membership inference ---------------------------------------------------------------------------------
def mia_count_release(base_counts: np.ndarray, cell_star: int, cell_alt: int, eps: float, sens: float, n_trials: int, rng,
                      statistic: str = "pair"):
    """Count-table release. base_counts: table of D_h minus x* with x*'s and x''s contribution removed (flattened
    cells). D_in adds x* at cell_star; D_out adds x' at cell_alt (cell_alt != cell_star: the worst-case neighbouring
    pair). The real mechanism function is applied to the whole released vector in every trial.
    statistic 'cell': released count at x*'s cell; 'pair': released count at x*'s cell minus at x''s cell (the
    attacker knows both candidates; the optimal statistic for Laplace noise up to monotone transforms)."""
    def one(add):
        T = base_counts.astype(np.int64).copy(); T[add] += 1
        R = mech.release_counts(T, eps, sens, rng)
        return R[cell_star] - (R[cell_alt] if statistic == "pair" else 0)
    s_in = np.array([one(cell_star) for _ in range(n_trials)], float)
    s_out = np.array([one(cell_alt) for _ in range(n_trials)], float)
    return s_in, s_out


def mia_gaussian_release(mu_base: np.ndarray, phi_star: np.ndarray, phi_alt: np.ndarray, n: int, eps: float, delta: float,
                         n_trials: int, rng):
    """S_RFF: statistic <mu~, phi(x*) - phi(x')>; real analytic-Gaussian mechanism per trial."""
    d = phi_star - phi_alt
    s_in = np.empty(n_trials); s_out = np.empty(n_trials)
    for t in range(n_trials):
        a, _ = mech.release_rff(mu_base + phi_star / n, n, eps, delta, rng); s_in[t] = a @ d
        b, _ = mech.release_rff(mu_base + phi_alt / n, n, eps, delta, rng); s_out[t] = b @ d
    return s_in, s_out


def mia_laplace_vec_release(v_base: np.ndarray, m_star: np.ndarray, m_alt: np.ndarray, eps: float, l1_sens: float,
                            n_trials: int, rng):
    """S_MOM: statistic <v~, m(x*) - m(x')> where m(x) is the record's contribution vector to the (mean) summary."""
    d = m_star - m_alt
    s_in = np.empty(n_trials); s_out = np.empty(n_trials)
    for t in range(n_trials):
        s_in[t] = mech.release_laplace_vec(v_base + m_star, eps, l1_sens, rng) @ d
        s_out[t] = mech.release_laplace_vec(v_base + m_alt, eps, l1_sens, rng) @ d
    return s_in, s_out
