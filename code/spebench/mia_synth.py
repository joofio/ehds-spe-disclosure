"""C1 disclosure (spec 3.5): targeted membership inference with the in/out game, attribute inference, reproduction of uniques."""
from __future__ import annotations
import numpy as np
import pandas as pd
from peerbench.sharing.disclosure import attack_metrics
from .synth import schema as sc

NUM_RANGE = {"year": 7.0, "age": 30.0, "ga_adm": 21.0, "ga_del": 21.0}


def gower_to(A: np.ndarray, t: np.ndarray, cols):
    """Mean Gower dissimilarity between each row of A (n x p) and the target row t. Numeric columns range-normalised, others mismatch."""
    d = np.zeros(len(A))
    for j, c in enumerate(cols):
        if c in NUM_RANGE:
            d += np.abs(A[:, j] - t[j]) / NUM_RANGE[c]
        else:
            d += (A[:, j] != t[j])
    return d / len(cols)


def mia_stats(syn: np.ndarray, target: np.ndarray, cols):
    """(a) number of synthetic records equal to the target on the full key; (b) negative Gower distance to the closest record (DCR)."""
    eq = (syn == target[None, :]).all(axis=1).sum()
    return float(eq), float(-gower_to(syn, target, cols).min())


def vulnerable_targets(D: np.ndarray, cols, k=5, top=10, rng=None, n_cand=3000):
    """Top `top` records by mean Gower distance to their k nearest other records (candidates subsampled for tractability)."""
    rng = rng or np.random.default_rng(0)
    cand = rng.choice(len(D), min(n_cand, len(D)), replace=False)
    score = np.zeros(len(cand))
    for i, r in enumerate(cand):
        d = gower_to(D, D[r], cols); d[r] = np.inf
        score[i] = np.sort(d)[:k].mean()
    return cand[np.argsort(-score)[:top]]


def play(fit_sample, D_in: np.ndarray, replacements: np.ndarray, targets, cols, n_rep, rng_in, rng_out, syn_in_cache=None):
    """Game for several targets on one hospital. fit_sample(data_array, rng) -> synthetic array (n x p).
    In-world datasets are shared across targets (D_in is target-independent). Returns {target: stats arrays}."""
    ins = syn_in_cache if syn_in_cache is not None else [fit_sample(D_in, np.random.default_rng(rng_in.integers(2**31))) for _ in range(n_rep)]
    res = {}
    for ti, t in enumerate(targets):
        tgt = D_in[t]
        s_in = np.array([mia_stats(s, tgt, cols) for s in ins])
        s_out = []
        for r in range(n_rep):
            D_out = D_in.copy()
            D_out[t] = replacements[rng_out.integers(len(replacements))]
            s_out.append(mia_stats(fit_sample(D_out, np.random.default_rng(rng_out.integers(2**31))), tgt, cols))
        res[t] = (s_in, np.array(s_out))
    return res


def summarize_target(s_in, s_out):
    out = {}
    for j, nm in enumerate(("count", "dcr")):
        m = attack_metrics(s_in[:, j], s_out[:, j])
        out[nm] = dict(auc=m["auc"], tpr_001=m["tpr_at_fpr_0.01"], raw=m)
    return out


def stats_for_targets(syn: np.ndarray, targets_arr: np.ndarray, cols):
    return np.array([mia_stats(syn, t, cols) for t in targets_arr])


def attribute_inference(gen_fn, c1h: pd.DataFrame, P_h_design, y_h, rng, n_targets=1000, k=10):
    """Split members A / non-members B 50/50, fit on A, attack with kNN (Gower) and a logistic M2 fitted on the synthetic data.
    c1h: coded frame of one hospital; P_h_design: real M2 design rows (aligned); y_h: real CS outcome. gen_fn(df, n, rng) -> synthetic frame."""
    from sklearn.metrics import roc_auc_score
    from peerbench.riskmodel import fit_logit, linpred
    n = len(c1h)
    perm = rng.permutation(n); A, B = perm[: n // 2], perm[n // 2:]
    syn = gen_fn(c1h.iloc[A].reset_index(drop=True), len(A), rng)
    cols = [c for c in sc.VISIT if c != "mode"]
    S = syn[cols].to_numpy(); ys = (syn["mode"].to_numpy() == 2).astype(int)
    out = {}
    for name, idx in (("A", A), ("B", B)):
        ti = rng.choice(idx, min(n_targets, len(idx)), replace=False)
        T = c1h[cols].to_numpy()[ti]
        votes = np.zeros(len(ti))
        for j in range(0, len(ti), 200):
            d = np.zeros((len(ti[j:j + 200]), len(S)))
            for c_i, c in enumerate(cols):
                if c in NUM_RANGE:
                    d += np.abs(T[j:j + 200, c_i][:, None] - S[:, c_i][None, :]) / NUM_RANGE[c]
                else:
                    d += (T[j:j + 200, c_i][:, None] != S[:, c_i][None, :])
            nn = np.argpartition(d, k, axis=1)[:, :k]
            votes[j:j + 200] = ys[nn].mean(axis=1)
        out[name] = dict(ti=ti, knn=votes, y=y_h[ti])
    return out, syn


def auc_safe(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan
