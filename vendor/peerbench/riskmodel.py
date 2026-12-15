"""CS risk model: unpenalised logistic regression, LOHO and pooled cross-fitting (methods_spec Section 4.3)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

AGE_KNOTS = np.array([16, 24, 30, 35, 46], dtype=float)
GA_KNOTS = np.array([22, 34, 37, 39, 41, 43], dtype=float)
FORBIDDEN_DESIGN = ("hospital", "silo", "onset", "robson", "r10", "induc", "trab")


class DesignSpec:
    """Deterministic design matrix: cubic B-splines with fixed knots for age and GA, one-hot (drop first)
    for parity {0,1,2,3+}, previous CS {0,1,2+}, presentation; gravidity numeric; two interactions.
    `extra` lists additional main effects (flags / BMI) for S1/S2 models."""

    def __init__(self, extra=(), drop_presentation=False):
        self.extra = list(extra)
        self.drop_presentation = drop_presentation
        mk = lambda kn: SplineTransformer(degree=3, knots=kn.reshape(-1, 1), include_bias=False, extrapolation="constant").fit(kn.reshape(-1, 1))
        self.sp_age, self.sp_ga = mk(AGE_KNOTS), mk(GA_KNOTS)

    def matrix(self, X: pd.DataFrame):
        age = X["age"].to_numpy(float)[:, None]; ga = X["ga"].to_numpy(float)[:, None]
        sa, sg = self.sp_age.transform(age), self.sp_ga.transform(ga)
        par = np.minimum(X["parity"].to_numpy(float), 3); pcs = np.minimum(X["prevcs"].to_numpy(float), 2)
        cols, names = [sa, sg], [f"age_s{i}" for i in range(sa.shape[1])] + [f"ga_s{i}" for i in range(sg.shape[1])]
        for lev in (1, 2, 3):
            cols.append((par == lev)[:, None].astype(float)); names.append(f"parity={lev}")
        for lev in (1, 2):
            cols.append((pcs == lev)[:, None].astype(float)); names.append(f"prevcs={lev}")
        if "presentation" in X and not self.drop_presentation:
            pr = X["presentation"].to_numpy(float)
            for lev in (1, 2):
                cols.append((pr == lev)[:, None].astype(float)); names.append(f"presentation={lev}")
        cols.append(X["gravidity"].to_numpy(float)[:, None]); names.append("gravidity")
        nul = (par == 0)[:, None].astype(float)
        cols.append(sa * nul); names += [f"nullip_x_age_s{i}" for i in range(sa.shape[1])]
        if "presentation" in X and not self.drop_presentation:
            cols.append(((X["presentation"].to_numpy(float) == 1)[:, None] * nul)); names.append("breech_x_nullip")
        for e in self.extra:
            cols.append(X[e].to_numpy(float)[:, None]); names.append(e)
        M = np.hstack(cols)
        return M, names


def design_matrix(X, spec: DesignSpec | None = None):
    spec = spec or DesignSpec()
    M, names = spec.matrix(X)
    assert not any(any(f in n.lower() for f in FORBIDDEN_DESIGN) for n in names)
    return M, names


def _newton_polish(Z, y, w, coef, intercept, ridge=0.0, steps=8):
    """Newton / IRLS refinement of the (ridge-penalised) weighted logistic MLE in standardised coordinates."""
    beta = np.concatenate([[intercept], coef]).astype(float)
    X1 = np.hstack([np.ones((len(Z), 1)), Z])
    pen = np.full(len(beta), float(ridge)); pen[0] = 0.0
    for _ in range(steps):
        p = expit(X1 @ beta)
        g = X1.T @ (w * (y - p)) - pen * beta
        Hm = (X1 * (w * p * (1 - p))[:, None]).T @ X1 + np.diag(pen)
        step = np.linalg.solve(Hm + 1e-12 * np.eye(len(beta)), g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-13:
            break
    return beta[1:], beta[0]


def fit_logit(M, y, tol=1e-10, max_iter=5000, sample_weight=None, ridge=0.0, polish=False):
    """Unpenalised (or ridge-penalised, on non-intercept coefficients) logistic regression.
    sample_weight: frequency weights (fractional allowed); the standardisation uses the weighted mean / SD, so
    a fit on weighted atom rows has the same objective as the patient-level fit. polish=True adds Newton steps
    (opt-in; the E1 pipeline does not use it)."""
    M = np.asarray(M, float)
    w = None if sample_weight is None else np.asarray(sample_weight, float)
    if w is None:
        mu, sd = M.mean(axis=0), M.std(axis=0)
    else:
        sw = w.sum()
        mu = (w[:, None] * M).sum(axis=0) / sw
        sd = np.sqrt((w[:, None] * (M - mu) ** 2).sum(axis=0) / sw)
    sd = np.where(sd > 0, sd, 1.0)
    C = np.inf if ridge <= 0 else 1.0 / ridge
    m = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, tol=tol)
    Z = (M - mu) / sd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Z, y, sample_weight=w)
        m.converged_ = bool(m.n_iter_[0] < max_iter)
        if polish:
            ww = np.ones(len(y)) if w is None else w
            c, b = _newton_polish(Z, np.asarray(y, float), ww, m.coef_[0], m.intercept_[0], ridge)
            m.coef_ = c[None, :]; m.intercept_ = np.array([b])
    m.scaler_ = (mu, sd)
    return m


def linpred(model, M):
    mu, sd = model.scaler_
    return model.decision_function((M - mu) / sd)


def fit_loho(M, y, hospital, tol=1e-10, max_iter=5000) -> dict:
    """hospital: int codes. Returns {h: model fitted on all patients NOT in h}. Never sees hospital h."""
    return {h: fit_logit(M[hospital != h], y[hospital != h], tol, max_iter) for h in np.unique(hospital)}


def linear_predictors_loho(models: dict, M) -> np.ndarray:
    """n x H matrix: column h = linear predictor of model^{(-h)} for every patient."""
    H = len(models)
    return np.column_stack([linpred(models[h], M) for h in range(H)])


def crossfit_pooled(M, y, hospital, k=5, seed=0, tol=1e-10, max_iter=5000):
    """Out-of-fold (eta, p) from one model specification; folds stratified by hospital x outcome."""
    strat = hospital.astype(int) * 2 + y.astype(int)
    eta = np.zeros(len(y))
    seen = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(M, strat):
        m = fit_logit(M[tr], y[tr], tol, max_iter)
        eta[te] = linpred(m, M[te]); seen[te] += 1
    assert (seen == 1).all()
    return eta, expit(eta)


def calibration_report(y, p, eta=None) -> dict:
    eta = np.log(p / (1 - p)) if eta is None else eta
    out = {"auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p))}
    cal = LogisticRegression(C=np.inf, max_iter=1000).fit(eta[:, None], y)
    out["cal_slope"] = float(cal.coef_[0, 0])
    # calibration-in-the-large: intercept with slope fixed at 1 (offset) via Newton on one parameter
    a = 0.0
    for _ in range(50):
        pa = expit(eta + a); g = (y - pa).sum(); h = (pa * (1 - pa)).sum()
        step = g / h; a += step
        if abs(step) < 1e-10:
            break
    out["citl"] = float(a)
    return out


def reliability_curve(y, p, bins=10) -> pd.DataFrame:
    q = pd.qcut(p, bins, duplicates="drop", labels=False)
    d = pd.DataFrame({"bin": q, "p": p, "y": y}).groupby("bin").agg(mean_pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return d.reset_index()


class CountsLogit:
    """Result of fit_logit_counts; compatible with linpred()."""

    def __init__(self, coef, intercept, mu, sd, converged, n_iter):
        self.coef_, self.intercept_ = np.asarray(coef)[None, :], np.array([intercept])
        self.scaler_ = (mu, sd); self.converged_, self.n_iter_ = converged, n_iter

    def decision_function(self, Z):
        return Z @ self.coef_[0] + self.intercept_[0]


def fit_logit_counts(M, c1, c0, ridge=0.0, beta0=None, tol=1e-12, max_iter=60):
    """Exact (ridge-penalised) binomial MLE from atom-level counts: the log-likelihood
    sum_k [c1_k eta_k - (c0_k + c1_k) log(1 + exp(eta_k))] equals the patient-level one, so no patient row is needed
    (methods_spec 13.5). Newton with step halving in standardised coordinates; the ridge acts on non-intercept terms."""
    M = np.asarray(M, float); c1 = np.asarray(c1, float); c0 = np.asarray(c0, float)
    n = c1 + c0
    keep = n > 0
    M, c1, n = M[keep], c1[keep], n[keep]
    sw = n.sum()
    mu = (n[:, None] * M).sum(axis=0) / sw
    sd = np.sqrt((n[:, None] * (M - mu) ** 2).sum(axis=0) / sw)
    sd = np.where(sd > 0, sd, 1.0)
    X1 = np.hstack([np.ones((len(M), 1)), (M - mu) / sd])
    pen = np.full(X1.shape[1], float(ridge)); pen[0] = 0.0
    beta = np.zeros(X1.shape[1]) if beta0 is None else np.array(beta0, float)
    if beta0 is None:
        r = np.clip(c1.sum() / sw, 1e-6, 1 - 1e-6); beta[0] = np.log(r / (1 - r))

    def nll(b):
        e = X1 @ b
        return -(c1 @ e - n @ np.logaddexp(0, e)) + 0.5 * pen @ (b * b)

    f0 = nll(beta); conv = False
    for it in range(max_iter):
        p = expit(X1 @ beta)
        g = X1.T @ (c1 - n * p) - pen * beta
        Hm = (X1 * (n * p * (1 - p))[:, None]).T @ X1 + np.diag(pen) + 1e-10 * np.eye(X1.shape[1])
        step = np.linalg.solve(Hm, g)
        t = 1.0
        while t > 1e-6:
            f1 = nll(beta + t * step)
            if f1 <= f0 + 1e-12 * abs(f0):
                break
            t *= 0.5
        beta = beta + t * step; f0 = f1
        if np.max(np.abs(t * step)) < tol:
            conv = True; break
    return CountsLogit(beta[1:], beta[0], mu, sd, conv, it + 1)
