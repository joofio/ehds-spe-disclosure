"""Shared codebook (methods_spec 13.2): every public constant that institutions and the coordinator must agree on.
The SHA-256 hash is stamped into every package; the coordinator rejects a package with a different hash."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ..distances.mmd import median_bandwidth
from ..distances.sliced import SlicedW1
from ..embedding import Embedder
from ..riskmodel import fit_logit, linpred
from .domain import Domain, core_domain, uci_domain

RISK_BINS = 40
RISK_RANGE = (-6.0, 4.0)
VERSION = "1.0"


@dataclass
class Codebook:
    domain: Domain
    emb: Embedder
    sigma: float
    seed: int
    rff_D: int = 256
    n_proj: int = 500
    risk_model: dict | None = None         # external CS model (split-sample emulation): coef, intercept, mu, sd
    risk_rep: np.ndarray | None = None     # bin-mean eta per risk bin (published constant)
    kernel_dtype: type = np.float32
    _cache: dict = field(default_factory=dict, repr=False)

    # ---- public random objects (seeded) ---------------------------------------------------------------
    @property
    def rff(self):
        if "rff" not in self._cache:
            rng = np.random.default_rng([self.seed, 1])
            q = self.emb.q
            self._cache["rff"] = (rng.normal(0, 1.0 / self.sigma, size=(q, self.rff_D)), rng.uniform(0, 2 * np.pi, size=self.rff_D))
        return self._cache["rff"]

    @property
    def theta(self):
        if "theta" not in self._cache:
            rng = np.random.default_rng([self.seed, 2])
            th = rng.normal(size=(self.n_proj, self.emb.q))
            self._cache["theta"] = th / np.linalg.norm(th, axis=1, keepdims=True)
        return self._cache["theta"]

    def phi(self, Z):
        W, b = self.rff
        return np.sqrt(2.0 / self.rff_D) * np.cos(Z @ W + b)

    @property
    def risk_edges(self):
        return np.linspace(RISK_RANGE[0], RISK_RANGE[1], RISK_BINS + 1)

    def risk_bin(self, eta):
        """40 equal-width bins on [-6, 4]; the two end bins are open."""
        return np.clip(np.digitize(eta, self.risk_edges[1:-1]), 0, RISK_BINS - 1)

    def external_eta(self, K: pd.DataFrame) -> np.ndarray:
        m = self.risk_model
        M = self.domain.design_fn(K)
        return ((M - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"]

    # ---- serialisation ---------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = dict(version=VERSION, domain=self.domain.name, seed=int(self.seed), sigma=round(float(self.sigma), 6),
                 rff_D=self.rff_D, n_proj=self.n_proj, embedder=json.loads(self.emb.to_json()),
                 bounds={k: list(v) for k, v in self.domain.bounds.items()}, key_names=self.domain.key_names,
                 n_coarse=self.domain.n_coarse, risk_bins=RISK_BINS, risk_range=list(RISK_RANGE))
        if self.risk_model is not None:
            d["risk_model"] = {k: np.round(np.asarray(v, float), 8).tolist() for k, v in self.risk_model.items()}
            d["risk_rep"] = np.round(self.risk_rep, 8).tolist()
        return d

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def save_codebook(cb: Codebook, path):
    d = cb.to_dict(); d["sha256"] = cb.hash()
    Path(path).write_text(json.dumps(d, indent=1, sort_keys=True))


def load_codebook(path) -> Codebook:
    d = json.loads(Path(path).read_text())
    dom = {"core": core_domain, "uci": uci_domain}[d["domain"]]()
    emb = Embedder.from_json(json.dumps(d["embedder"]))
    cb = Codebook(dom, emb, d["sigma"], d["seed"], d["rff_D"], d["n_proj"])
    if "risk_model" in d:
        cb.risk_model = {k: np.array(v) for k, v in d["risk_model"].items()}; cb.risk_rep = np.array(d["risk_rep"])
    assert d["sha256"] == cb.hash(), "codebook file does not match its hash"
    return cb


def codebook_hash(cb: Codebook) -> str:
    return cb.hash()


def build_codebook(domain: Domain, K_pool: pd.DataFrame, cfg, seed: int, rff_D: int = 256, n_proj: int | None = None) -> Codebook:
    """Public constants set once from pooled data and rounded (the small leak is acknowledged in Section 13.1)."""
    emb = Embedder(domain.feats).fit(K_pool[domain.names])
    emb.mu = {k: round(v, 4) for k, v in emb.mu.items()}
    emb.sd = {k: round(v, 4) for k, v in emb.sd.items()}
    emb.pbar = {k: [round(x, 4) for x in v] for k, v in emb.pbar.items()}
    Z = emb.transform(K_pool[domain.names])
    sigma = round(median_bandwidth(Z, cfg.distances.mmd.n_sub, np.random.default_rng(seed + 12)), 4)
    return Codebook(domain, emb, sigma, seed, rff_D, n_proj or cfg.distances.sliced.n_proj)


def fit_external_risk_model(cb: Codebook, K: pd.DataFrame, y: np.ndarray, hosp: np.ndarray, seed: int):
    """Split-sample emulation of an external CS model (Section 13.5): a seeded 50% sample, stratified by
    hospital x outcome, trains the pooled model; its coefficients and bin-mean eta are published in the codebook.
    Returns the boolean evaluation mask (the other half)."""
    rng = np.random.default_rng([seed, 3])
    train = np.zeros(len(y), bool)
    for h in np.unique(hosp):
        for v in (0, 1):
            idx = np.flatnonzero((hosp == h) & (y == v))
            train[rng.permutation(idx)[: len(idx) // 2]] = True
    M = cb.domain.design_fn(K.loc[train])
    m = fit_logit(M, y[train], polish=True)
    mu, sd = m.scaler_
    cb.risk_model = dict(coef=m.coef_[0], intercept=np.array([m.intercept_[0]]).ravel()[0], mu=mu, sd=sd)
    eta = cb.external_eta(K.loc[train])
    b = cb.risk_bin(eta)
    mid = 0.5 * (cb.risk_edges[:-1] + cb.risk_edges[1:])
    rep = mid.copy()
    for j in range(RISK_BINS):
        if (b == j).any():
            rep[j] = eta[b == j].mean()
    cb.risk_rep = rep
    return ~train
