"""Numeric embedding e(x) (methods_spec Section 2.1)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Feature:
    name: str
    kind: str                      # 'num' | 'bin' | 'cat'
    levels: tuple = ()             # for 'cat': level codes 0..L-1 (names stored for documentation)
    level_names: tuple = ()

    def n_coords(self) -> int:
        return len(self.levels) if self.kind == "cat" else 1


class Embedder:
    """Pooled-scaling embedding. fit() once on the original data; never refit in bootstrap/DP."""

    def __init__(self, features: list[Feature], cat_scaling: str = "gower"):
        self.features = list(features)
        self.mu: dict[str, float] = {}
        self.sd: dict[str, float] = {}
        self.pbar: dict[str, list] = {}       # pooled prevalence per coordinate group (binary: [p]; cat: per level)
        self.cat_scaling = cat_scaling        # 'gower' (Section 2.1) | 'std' (Section 12.2 b)

    @property
    def names(self):
        return [f.name for f in self.features]

    def fit(self, X: pd.DataFrame) -> "Embedder":
        for f in self.features:
            if f.kind == "num":
                v = X[f.name].to_numpy(dtype=float)
                self.mu[f.name] = float(np.nanmean(v))
                sd = float(np.nanstd(v, ddof=1))
                self.sd[f.name] = sd if sd > 0 else 1.0
            elif f.kind == "bin":
                self.pbar[f.name] = [float(np.nanmean(X[f.name].to_numpy(dtype=float)))]
            else:
                v = X[f.name].to_numpy()
                self.pbar[f.name] = [float(np.mean(v == l)) for l in f.levels]
        return self

    def _cat_div(self, f):
        if self.cat_scaling != "std":
            return np.ones(f.n_coords())
        p = np.clip(np.array(self.pbar[f.name]), 1e-6, 1 - 1e-6)
        return np.sqrt(p * (1 - p))

    def with_scaling(self, cat_scaling: str) -> "Embedder":
        e = Embedder(self.features, cat_scaling)
        e.mu, e.sd, e.pbar = self.mu, self.sd, self.pbar
        return e

    def cat_cols(self):
        """Boolean mask over coordinates: True for binary/categorical coordinates."""
        m = []
        for f in self.features:
            m += [f.kind != "num"] * f.n_coords()
        return np.array(m)

    def slices(self) -> dict[str, slice]:
        out, i = {}, 0
        for f in self.features:
            n = f.n_coords()
            out[f.name] = slice(i, i + n)
            i += n
        return out

    @property
    def q(self) -> int:
        return sum(f.n_coords() for f in self.features)

    def coord_names(self):
        out = []
        for f in self.features:
            if f.kind == "cat":
                out += [f"{f.name}={l}" for l in f.levels]
            else:
                out.append(f.name)
        return out

    def transform(self, X: pd.DataFrame, drop: tuple = ()) -> np.ndarray:
        cols = []
        for f in self.features:
            if f.name in drop:
                continue
            v = X[f.name].to_numpy()
            if f.kind == "num":
                cols.append(((v.astype(float) - self.mu[f.name]) / self.sd[f.name])[:, None])
            elif f.kind == "bin":
                cols.append((v.astype(float) / self._cat_div(f)[0])[:, None])
            else:
                oh = np.zeros((len(v), len(f.levels)))
                vi = v.astype(int)
                for j, l in enumerate(f.levels):
                    oh[:, j] = (vi == l)
                cols.append(oh / np.sqrt(2.0) / self._cat_div(f))
        return np.hstack(cols) if cols else np.zeros((len(X), 0))

    def subset(self, names) -> "Embedder":
        e = Embedder([f for f in self.features if f.name in names], self.cat_scaling)
        e.mu = {k: v for k, v in self.mu.items() if k in names}
        e.sd = {k: v for k, v in self.sd.items() if k in names}
        e.pbar = {k: v for k, v in self.pbar.items() if k in names}
        return e

    # persistence (scaling.json holds only aggregates: pooled means and SDs)
    def to_json(self, path=None) -> str:
        d = {"features": [dict(name=f.name, kind=f.kind, levels=list(f.levels), level_names=list(f.level_names))
                          for f in self.features], "mu": self.mu, "sd": self.sd, "pbar": self.pbar, "cat_scaling": self.cat_scaling}
        s = json.dumps(d, indent=2)
        if path:
            Path(path).write_text(s)
        return s

    @classmethod
    def from_json(cls, s_or_path) -> "Embedder":
        p = Path(str(s_or_path)) if len(str(s_or_path)) < 300 else None
        s = p.read_text() if p is not None and p.exists() else s_or_path
        d = json.loads(s)
        e = cls([Feature(f["name"], f["kind"], tuple(f["levels"]), tuple(f["level_names"])) for f in d["features"]], d.get("cat_scaling", "gower"))
        e.mu, e.sd, e.pbar = d["mu"], d["sd"], d.get("pbar", {})
        return e
