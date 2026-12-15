"""Fine-cell model (spec 2.1): variables x_{h,t,s,m,o}; KPI forms as 0/1 masks over the variables."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp

NM, NO, NS = 3, 4, 7           # modes (0 spont vag, 1 instrumental, 2 CS); onset (0 spont, 1 induced, 2 none, 3 not recorded); R7
M_SV, M_IV, M_CS = 0, 1, 2
O_SP, O_IND, O_NONE, O_NR = 0, 1, 2, 3
KPIS = ("K1", "K2", "K3", "K4")


class Grid:
    """Variables exist for (h, t) with n_ht > 0 (public coverage). x is the true count vector or None."""

    def __init__(self, n_ht: np.ndarray, years):
        self.years = list(years)
        self.H = n_ht.shape[0]
        rows = []
        for h in range(self.H):
            for ti, t in enumerate(self.years):
                if n_ht[h, ti] > 0:
                    for s in range(NS):
                        for m in range(NM):
                            for o in range(NO):
                                rows.append((h, t, s, m, o))
        a = np.array(rows, dtype=int)
        self.h, self.t, self.s, self.m, self.o = a.T
        self.nv = len(a)
        self.n_ht = np.asarray(n_ht)
        self._den = {"K1": np.ones(self.nv, bool), "K2": self.m != M_CS, "K3": self.o != O_NR, "K4": self.o != O_NR}
        self._num = {"K1": self.m == M_CS, "K2": self.m == M_IV, "K3": self.o == O_IND, "K4": (self.m == M_CS) & (self.o == O_NONE)}

    def base(self, hs, ts, ss=None):
        m = np.isin(self.h, list(hs)) & np.isin(self.t, list(ts))
        if ss is not None:
            m &= np.isin(self.s, list(ss))
        return m

    def n_mask(self, hs, ts, ss, k):
        return self.base(hs, ts, ss) & self._den[k]

    def o_mask(self, hs, ts, ss, k):
        return self.base(hs, ts, ss) & self._num[k]

    def public_rows(self):
        """Equality rows: sum over (s, m, o) of x_{h,t} = n_ht, as (csr matrix, rhs)."""
        key = {}
        for i, (h, t) in enumerate(zip(self.h, self.t)):
            key.setdefault((h, t), []).append(i)
        r, c, rhs = [], [], []
        for j, ((h, t), idx) in enumerate(sorted(key.items())):
            r += [j] * len(idx); c += idx
            rhs.append(self.n_ht[h, self.years.index(t)])
        A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(key), self.nv))
        return A, np.array(rhs, float)

    def counts_from_records(self, h, t, s, m, o):
        """Aggregate patient arrays into the variable vector x (in-memory)."""
        lut = {(a, b, c, d, e): i for i, (a, b, c, d, e) in enumerate(zip(self.h, self.t, self.s, self.m, self.o))}
        x = np.zeros(self.nv)
        for key, cnt in zip(*np.unique(np.column_stack([h, t, s, m, o]), axis=0, return_counts=True)):
            x[lut[tuple(key)]] += cnt
        return x


def vec(mask) -> sp.csr_matrix:
    return sp.csr_matrix(np.asarray(mask, float)[None, :])
