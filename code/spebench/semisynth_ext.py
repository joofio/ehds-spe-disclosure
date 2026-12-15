"""R-T1: semi-synthetic replication (spec 2.6). Pool and hospital sampler from peerbench.semisynth (unchanged); the pool is rebuilt in memory
with year, delivery mode, onset and R7 attached to each real row (a virtual patient copies those from a random real row of its atom)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from peerbench import semisynth as ss
from peerbench.features import CORE_NAMES, feature_specs
from . import reports as R
from .grid import KPIS


class RT1Pool:
    def __init__(self, real):
        cm = real.s.cm
        X = cm.X[CORE_NAMES].reset_index(drop=True)
        self.pool = ss.Pool.from_frame(X, feature_specs(CORE_NAMES), real.cfg, eta=None, hosp=cm.hosp_idx)
        at = self.pool.ctx.at
        self.atom_id = at.atom_id
        order = np.argsort(self.atom_id, kind="stable")
        self.sorted_rows = order
        self.start = np.searchsorted(self.atom_id[order], np.arange(self.pool.A))
        self.cnt = np.bincount(self.atom_id, minlength=self.pool.A)
        s = real.s
        self.year, self.mode, self.onset, self.r7 = s.year, s.mode, s.onset, s.r7

    def sample(self, rep, H=45, G=3, lo=300, hi=6000):
        pool = self.pool
        seq = np.random.SeedSequence([20261210, 4, 0, rep])
        r_dir, r_jit, r_size, r_samp, r_row = [np.random.default_rng(x) for x in seq.spawn(5)]
        h9 = pool.real_C.shape[0]
        real_assign = np.repeat(np.arange(G), ss.group_sizes(h9, G))[r_dir.permutation(h9)]
        protos = ss.make_prototypes(pool, "REAL", G, 0.2, r_dir, real_assign)
        groups = np.repeat(np.arange(G), ss.group_sizes(H, G))
        sizes = np.round(np.exp(r_size.uniform(np.log(lo), np.log(hi), H))).astype(int)
        counts = ss.sample_hospitals(pool, protos.W, groups, sizes, 0.05, r_jit, r_samp)
        X5 = np.zeros((H, 8, 7, 3, 4)); picks, hh = [], []
        for h in range(H):
            ids = np.repeat(np.arange(pool.A), counts[h].astype(int))
            pick = self.sorted_rows[self.start[ids] + (r_row.random(len(ids)) * self.cnt[ids]).astype(int)]
            np.add.at(X5[h], (self.year[pick] - 2014, self.r7[pick], self.mode[pick], self.onset[pick]), 1)
            picks.append(pick); hh.append(np.full(len(pick), h))
        peers_g = {h: [g for g in range(H) if g != h and groups[g] == groups[h]] for h in range(H)}
        self.last = (np.concatenate(picks), np.concatenate(hh), groups)
        return R.Cohort(X5), {k: peers_g for k in KPIS}, sizes

    def prepared(self, real):
        """Pseudo-Prepared dataset (patient-level, memory only) for the last sample: features and KPI codes of the picked real rows."""
        from . import decisions as D
        pick, hh, groups = self.last
        cm = real.s.cm
        P = object.__new__(D.Prepared)
        P.cm = None; P.h = hh; P.H = int(hh.max()) + 1; P.year = self.year[pick]; P.r7 = self.r7[pick]
        P.X = cm.X.iloc[pick].reset_index(drop=True); P.kpi = {k: v[pick] for k, v in cm.kpi.items()}; P._M = {}
        return P, groups
