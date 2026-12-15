"""Imputation (methods_spec Section 1.5). Never uses the outcome, Robson group or onset variables."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def hotdeck_within_hospital(X: pd.DataFrame, hospital: np.ndarray, strata: np.ndarray, rng: np.random.Generator,
                            cols) -> tuple[pd.DataFrame, dict]:
    """Random hot-deck: draw an observed value of the same variable from the same hospital and stratum
    (falls back to the hospital if the stratum has no donor). Returns (filled copy, counts of filled per column)."""
    X = X.copy()
    hospital = np.asarray(hospital)
    strata = np.asarray(strata)
    counts = {}
    for c in cols:
        v = X[c].to_numpy(dtype=float).copy()
        miss = np.isnan(v)
        counts[c] = int(miss.sum())
        if not miss.any():
            continue
        for h in np.unique(hospital[miss]):
            for s in np.unique(strata[miss & (hospital == h)]):
                tgt = np.flatnonzero(miss & (hospital == h) & (strata == s))
                donors = v[(hospital == h) & (strata == s) & ~miss]
                if len(donors) == 0:
                    donors = v[(hospital == h) & ~miss]
                v[tgt] = rng.choice(donors, len(tgt), replace=True)
        X[c] = v
    return X, counts


def iterative_impute_within_hospital(X: pd.DataFrame, hospital: np.ndarray, m: int, seed: int,
                                     target_cols, onehot_cols=(), bounds: dict | None = None,
                                     binary_cols=(), round_cols: dict | None = None) -> list[pd.DataFrame]:
    """m imputations by chained equations, fitted separately per hospital (IterativeImputer, sample_posterior=True,
    max_iter=10). Categorical columns in `onehot_cols` (integer codes) are one-hot encoded as predictors.
    Imputed binary columns are drawn Bernoulli(clip(value,0,1)); numeric ones are clipped to bounds and rounded."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    hospital = np.asarray(hospital)
    bounds = bounds or {}
    round_cols = round_cols or {}
    base = X.copy()
    pred_cols = [c for c in X.columns if c not in onehot_cols]
    for c in onehot_cols:
        for l in sorted(pd.unique(X[c].dropna()))[1:]:
            base[f"{c}__{int(l)}"] = (X[c] == l).astype(float)
            pred_cols.append(f"{c}__{int(l)}")
    outs = []
    for k in range(m):
        Xk = X.copy()
        rng = np.random.default_rng(seed + 1000 * (k + 1))
        for h in np.unique(hospital):
            idx = np.flatnonzero(hospital == h)
            M = base.iloc[idx][pred_cols].to_numpy(dtype=float)
            # drop columns entirely missing in this hospital (cannot be fitted)
            ok = ~np.isnan(M).all(axis=0)
            imp = IterativeImputer(sample_posterior=True, max_iter=10, random_state=seed + 17 * k + int(h), skip_complete=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Mi = imp.fit_transform(M[:, ok])
            colpos = {c: i for i, c in enumerate(np.array(pred_cols)[ok])}
            for c in target_cols:
                if c not in colpos:
                    continue
                v = Mi[:, colpos[c]].copy()
                if c in binary_cols:
                    v = (rng.random(len(v)) < np.clip(v, 0, 1)).astype(float)
                else:
                    lo, hi = bounds.get(c, (-np.inf, np.inf))
                    v = np.clip(v, lo, hi)
                    if c in round_cols:
                        v = np.round(v / round_cols[c]) * round_cols[c]
                orig = X.iloc[idx][c].to_numpy(dtype=float)
                Xk.iloc[idx, Xk.columns.get_loc(c)] = np.where(np.isnan(orig), v, orig)
        outs.append(Xk)
    return outs
