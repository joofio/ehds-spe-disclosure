"""G-IM: independent per-column empirical marginals (negative control)."""
from __future__ import annotations
import numpy as np
import pandas as pd


class IM:
    def fit(self, df: pd.DataFrame, rng=None):
        self.cols = list(df.columns)
        self.vals = {c: np.unique(df[c].to_numpy(), return_counts=True) for c in self.cols}
        return self

    def sample(self, n, rng):
        out = {}
        for c in self.cols:
            v, cnt = self.vals[c]
            out[c] = v[rng.choice(len(v), size=n, p=cnt / cnt.sum())]
        return pd.DataFrame(out)
