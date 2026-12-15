"""G-CART: sequential CART synthesiser (synthpop-style, in-house; spec 3.1). Leaf-donor sampling, non-proper, no smoothing."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


class SeqCART:
    def __init__(self, visit_sequence, numeric=(), min_samples_leaf=5, ccp_alpha=0.0):
        self.seq = list(visit_sequence)
        self.numeric = set(numeric)
        self.msl = min_samples_leaf
        self.ccp = ccp_alpha

    def fit(self, df: pd.DataFrame, rng: np.random.Generator):
        d = df[self.seq]
        self.first = d[self.seq[0]].to_numpy().copy()          # first variable: empirical marginal
        self.models = {}
        for j, col in enumerate(self.seq[1:], start=1):
            Xp = d[self.seq[:j]].to_numpy(float)
            y = d[col].to_numpy()
            cls = DecisionTreeRegressor if col in self.numeric else DecisionTreeClassifier
            seed = int(rng.integers(0, 2**31 - 1))
            tree = cls(min_samples_leaf=self.msl, ccp_alpha=self.ccp, random_state=seed).fit(Xp, y)
            leaf = tree.apply(Xp)
            order = np.argsort(leaf, kind="stable")
            ul, start, cnt = np.unique(leaf[order], return_index=True, return_counts=True)
            self.models[col] = dict(tree=tree, y=y[order], leaf=ul, start=start, cnt=cnt)
        self.fitted_sequence = list(self.seq)
        return self

    def leaf_sizes(self, col):
        return self.models[col]["cnt"]

    def sample(self, n, rng: np.random.Generator) -> pd.DataFrame:
        out = {self.seq[0]: self.first[rng.integers(0, len(self.first), n)]}
        for j, col in enumerate(self.seq[1:], start=1):
            m = self.models[col]
            Xp = np.column_stack([out[c] for c in self.seq[:j]]).astype(float)
            lf = m["tree"].apply(Xp)
            pos = np.searchsorted(m["leaf"], lf)
            off = (rng.random(n) * m["cnt"][pos]).astype(int)
            out[col] = m["y"][m["start"][pos] + off]
        return pd.DataFrame(out)[self.seq]
