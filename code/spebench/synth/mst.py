"""G-MST: in-house MST-style zCDP generator (spec 3.1). Gaussian 1-way marginals, exponential-mechanism spanning tree, noisy 2-way
marginals on the tree, forward sampling. No Private-PGM consistency step (declared)."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd


def eps_from_rho(rho, delta):
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def rho_for_eps(eps, delta):
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if eps_from_rho(mid, delta) <= eps else (lo, mid)
    return lo


def rho_split(rho, d):
    """Thirds: 1-way (d marginals), selection (d-1 steps), 2-way (d-1 marginals). Returns per-measurement rho and per-step eps."""
    r3 = rho / 3.0
    return dict(rho1=r3 / d, rho_sel=r3 / (d - 1), eps_step=math.sqrt(8.0 * r3 / (d - 1)), rho2=r3 / (d - 1), total=r3 + r3 + r3)


def gauss_sigma(rho_i, sens=1.0):
    return sens / math.sqrt(2.0 * rho_i)


class MST:
    def __init__(self, domain: dict, rho: float, root: str):
        self.domain = dict(domain); self.cols = list(domain); self.rho = rho; self.root = root

    def fit(self, df: pd.DataFrame, rng: np.random.Generator, noise=True):
        d = len(self.cols); n = len(df); sp = rho_split(self.rho, d)
        X = {c: df[c].to_numpy(int) for c in self.cols}
        k = self.domain
        s1 = gauss_sigma(sp["rho1"]) if noise else 0.0
        self.one = {c: np.bincount(X[c], minlength=k[c]).astype(float) + (rng.normal(0, s1, k[c]) if noise else 0) for c in self.cols}
        est = {}
        for c in self.cols:
            v = np.maximum(self.one[c], 0); est[c] = v / v.sum() * n if v.sum() > 0 else np.full(k[c], n / k[c])
        true2 = {}
        def t2(a, b):
            if (a, b) not in true2:
                true2[(a, b)] = np.bincount(X[a] * k[b] + X[b], minlength=k[a] * k[b]).astype(float).reshape(k[a], k[b])
            return true2[(a, b)]
        # edge selection (Kruskal-style, no cycles) by the exponential mechanism
        comp = {c: c for c in self.cols}
        def find(c):
            while comp[c] != c:
                comp[c] = comp[comp[c]]; c = comp[c]
            return c
        pairs = [(a, b) for i, a in enumerate(self.cols) for b in self.cols[i + 1:]]
        score = {p: np.abs(np.outer(est[p[0]], est[p[1]]) / n - t2(*p)).sum() for p in pairs}
        self.edges = []
        for _ in range(d - 1):
            cand = [p for p in pairs if find(p[0]) != find(p[1])]
            s = np.array([score[p] for p in cand])
            if noise:
                w = 0.5 * sp["eps_step"] * (s - s.max()); pr = np.exp(w); pr /= pr.sum()
                pick = cand[rng.choice(len(cand), p=pr)]
            else:
                pick = cand[int(np.argmax(s))]
            self.edges.append(pick); comp[find(pick[0])] = find(pick[1])
        s2 = gauss_sigma(sp["rho2"]) if noise else 0.0
        self.two = {e: t2(*e) + (rng.normal(0, s2, (k[e[0]], k[e[1]])) if noise else 0) for e in self.edges}
        self.sp = sp
        return self

    def _tree_order(self):
        adj = {c: [] for c in self.cols}
        for a, b in self.edges:
            adj[a].append(b); adj[b].append(a)
        order, seen, stack = [], {self.root}, [(self.root, None)]
        while stack:
            u, p = stack.pop(0)
            order.append((u, p))
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); stack.append((v, u))
        return order

    def tables(self):
        """Conditional tables P(child | parent) from the noisy edge marginals; root marginal."""
        cond = {}
        for child, par in self._tree_order():
            if par is None:
                v = np.maximum(self.one[child], 0); v = v / v.sum() if v.sum() > 0 else np.full(len(v), 1 / len(v)); cond[child] = (None, v); continue
            e = (par, child) if (par, child) in self.two else (child, par)
            T = np.maximum(self.two[e], 0)
            T = T if e == (par, child) else T.T
            fb = np.maximum(self.one[child], 0); fb = fb / fb.sum() if fb.sum() > 0 else np.full(len(fb), 1 / len(fb))
            rs = T.sum(axis=1, keepdims=True)
            P = np.where(rs > 0, T / np.where(rs > 0, rs, 1), fb[None, :])
            cond[child] = (par, P)
        return cond

    def sample(self, n, rng):
        cond = self.tables(); out = {}
        for child, par in self._tree_order():
            _, P = cond[child]
            if par is None:
                out[child] = rng.choice(len(P), size=n, p=P)
            else:
                cum = np.cumsum(P, axis=1)[out[par]]
                out[child] = np.minimum((rng.random(n)[:, None] > cum).sum(axis=1), P.shape[1] - 1)
        return pd.DataFrame(out)[self.cols]

    def model_two_way(self, a, b):
        """Joint P(a,b) implied by the tree model (for edge (a,b) it is the normalised noisy edge table)."""
        cond = self.tables(); order = self._tree_order()
        return cond
