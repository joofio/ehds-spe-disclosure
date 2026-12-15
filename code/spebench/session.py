"""SPESession: ObsCare loaded once, in memory only, through peerbench exactly as W0 (_common.obscare_k1)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import reports as R
from .grid import M_SV, M_IV, M_CS, KPIS

ONSET = {"spont": 0, "induced": 1, "none": 2}
PUBLISHED_N = {"K1": 73291, "K2": 53514, "K3": 65555, "K4": 65555}


class SPESession:
    def __init__(self, cfg=None):
        from peerbench import runtime as rt
        self.cfg = cfg or rt.get_cfg(type("A", (), dict(config=None, quick=False))())
        self.data = rt.Data(self.cfg)
        cm = self.data.cm
        self.cm = cm
        self.H = len(cm.silos)
        self.hosp = cm.hosp_idx                                  # raw silo order index
        self.ps = self.data.ps                                   # pseudonym per index
        self.order = list(self.data.order)                       # indices sorted H1..H9
        self.rank = {int(i): r for r, i in enumerate(self.order)}  # raw index -> position in H1..H9 order
        self.h = np.array([self.rank[int(i)] for i in self.hosp])  # hospital index = pseudonym order (H1 = 0)
        self.names = [f"H{i + 1}" for i in range(self.H)]
        self.year = cm.year.astype(int)
        self.r7 = cm.r7.astype(int)
        k2 = cm.kpi["K2"]
        self.mode = np.where(cm.y == 1, M_CS, np.where(k2 == 2, M_IV, M_SV)).astype(int)
        ons = cm.extra["onset"].map(ONSET)
        self.onset = ons.fillna(3).astype(int).to_numpy()
        X5 = np.zeros((self.H, 8, 7, 3, 4))
        np.add.at(X5, (self.h, self.year - 2014, self.r7, self.mode, self.onset), 1)
        self.coh = R.Cohort(X5)
        self.check()

    def check(self):
        tot = {}
        for k in KPIS:
            n, O = self.coh.val(tuple(range(self.H)), tuple(range(2014, 2022)), None, k)
            tot[k] = (int(n), int(O))
            cm_n = int((self.cm.kpi[k] > 0).sum())
            assert int(n) == cm_n, (k, n, cm_n)
            cm_o = int((self.cm.kpi[k] == (2 if k != "K1" else 2)).sum())
            assert int(O) == cm_o, (k, O, cm_o)
        for k, v in PUBLISHED_N.items():
            assert tot[k][0] == v, (k, tot[k][0], v)
        h6_nr = self.onset[self.h == 5]
        assert (h6_nr == 3).all(), "H6 must have onset not recorded for every record"
        self.totals = tot
