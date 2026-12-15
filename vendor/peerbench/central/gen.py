"""Generator datasets for Section 15 (scenarios REAL, JNT, LOC at the F2 settings); same construction as f_sharing.generator_dataset."""
from __future__ import annotations

import numpy as np

from ..f_sharing import Dataset
from ..sharing.codebook import build_codebook, fit_external_risk_model
from ..sharing.domain import CORE, core_domain
from ..sharing.gold import Patients

SCEN_ID = {"LOC": 0, "JNT": 1, "REAL": 2}


def generator_dataset_c(pool, cfg, seed: int, scenario: str = "LOC", H: int = 24, G: int = 4, n: int = 1000, kappa: float = 0.2,
                        OR: float = 1.5, gamma_max: float = 0.3, tag: str = "") -> Dataset:
    from .. import semisynth as ss
    seq = np.random.SeedSequence([ss.MASTER_SEED, 91, seed, SCEN_ID[scenario]])
    r = [np.random.default_rng(s) for s in seq.spawn(6)]
    groups = np.repeat(np.arange(G), ss.group_sizes(H, G))
    real_assign = None
    if scenario == "REAL":
        h9 = pool.real_C.shape[0]
        real_assign = np.repeat(np.arange(G), ss.group_sizes(h9, G))[r[0].permutation(h9)]
    protos = ss.make_prototypes(pool, scenario, G, kappa, r[0], real_assign)
    counts = ss.sample_hospitals(pool, protos.W, groups, np.full(H, n), cfg.semisynth.tau, r[1], r[3])
    rows = ss.expand_counts(pool, counts)
    hosp = rows["hosp"].to_numpy()
    K = rows[CORE].copy().reset_index(drop=True)
    K["preterm"] = 0
    y, status = ss.simulate_outcome(pool.eta[rows["atom"].to_numpy()], hosp, groups, gamma_max, OR, r[4])
    P = Patients(K, hosp, H, {"K1": 1 + y})
    cb = build_codebook(core_domain(), K, cfg, seed, n_proj=100)
    mask = fit_external_risk_model(cb, K, y, hosp, seed)
    return Dataset(f"gen_{scenario}{seed}{tag}", P, cb, ["K1"], (2, 3, 4), 2, False, mask, max(1, int(0.05 * H)), None,
                   dict(groups=groups, status=status, G=G, H=H, n=n, scenario=scenario))
