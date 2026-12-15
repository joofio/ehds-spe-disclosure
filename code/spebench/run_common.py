"""Shared run setup: hash check, logging, real-data context (session, prepared data, G0 decisions), cache of aggregates."""
from __future__ import annotations
import json
import logging
import pickle
import sys
import time
import numpy as np
import pandas as pd
import yaml
from . import RESULTS, LOGDIR, CACHE, SPE_CACHE, MASTER_SEED, CODE
from . import prereg, guard


def start(name):
    h = prereg.check_hash()
    LOGDIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOGDIR / f"spe_{name}.log")])
    log = logging.getLogger("spe")
    log.info("prereg hash verified %s", h[:12])
    return log


def config():
    return yaml.safe_load(open(CODE / "config" / "default.yaml"))


def rng_for(block, cell=0, rep=0):
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, block, cell, rep]))


def save_agg(df: pd.DataFrame, name, sub="tables", count_cols=(), also=None):
    d = RESULTS / sub
    d.mkdir(parents=True, exist_ok=True)
    return guard.safe_write(df, d / f"{name}.csv", count_cols, also)


def cache_pickle(obj, name):
    p = SPE_CACHE / name
    guard.assert_no_onedrive(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(obj, open(p, "wb"))


def load_pickle(name):
    p = SPE_CACHE / name
    return pickle.load(open(p, "rb")) if p.exists() else None


class Real:
    """Real-data context. Patient-level arrays live in memory only; only aggregates are cached."""

    def __init__(self, log=None):
        from .session import SPESession
        from . import decisions as D
        from .synth import schema as sc
        t = time.time()
        self.s = SPESession()
        self.cfg = self.s.cfg
        smap = {self.s.data.silos[i]: self.s.rank[i] for i in range(self.s.H)}
        self.smap = smap
        self.silo_by_idx = [None] * self.s.H
        for sname, i in smap.items():
            self.silo_by_idx[i] = sname
        self.P = D.Prepared(self.s.cm, smap)
        self.raw_kept = sc.kept_raw(self.s.data.raw, self.cfg)
        self.c1 = sc.encode(self.raw_kept, self.s.cm, smap)
        self.dist = D.DistanceEngine(self.P, self.cfg)
        if log:
            log.info("real context ready in %.0fs; n=%d", time.time() - t, len(self.c1))
