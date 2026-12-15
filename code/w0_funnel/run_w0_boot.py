#!/usr/bin/env python
"""W0 (POST HOC): parametric-bootstrap calibration of the full-contrast-variance funnel at H = 9 (ObsCare K1 plasmode null,
same G2 draws). Per replicate: fit tau2_DL, draw B null worlds X* = V u* + N(0, V) with u* ~ N(0, tau2_DL), recompute the whole
pipeline (alpha over peers, O/E, tau2*_DL, z*) and flag h if |z_h| exceeds the per-hospital 95 % (99.8 %) quantile of |z*_h|.
Aggregates only."""
import time

import _common as C

log = C.logger("boot")

import numpy as np
import pandas as pd
from scipy.special import expit

from peerbench.central import kpi_release as kr
import os
from peerbench.central.g2 import TAU0_2
TAU0_2 = float(os.environ.get("W0_TAU0", TAU0_2))   # sensitivity: scale-matched tau0^2
SUF = ("" if "W0_TAU0" not in os.environ else "_tau0matched") + ("" if "W0_B" not in os.environ else f"_B{os.environ['W0_B']}")
import funnel_w0 as F

R, BLOCK = 2000, 1001
B = int(os.environ.get("W0_B", 500))


def main():
    t0 = time.time()
    d, names = C.obscare_k1()
    H = d.H
    E, V, W = (d.stats[c] for c in ("E", "V", "W"))
    Pm = kr.peer_matrix(d.peers, H)
    ter = d.tercile[d.act]
    ss = np.random.SeedSequence([20261209, 15, 2, BLOCK]).spawn(R)
    fl = {k: np.zeros((R, H, 2), bool) for k in ("fullvar_DL_normal", "fullvar_DL_boot")}
    for r in range(R):
        rng = np.random.default_rng(ss[r])
        u = rng.normal(0.0, np.sqrt(TAU0_2), size=H)
        y = rng.random(len(d.eta)) < expit(d.eta + u[d.hosp])
        X = np.bincount(d.hosp, weights=y, minlength=H) - E
        z_ref, _ = F.z_contrast(X, E, V, W, d.peers)
        z, thr, fb = F.flags_contrast_boot(X, E, V, W, d.peers, np.random.default_rng([BLOCK, r, 7]), B=B)
        assert np.allclose(z, z_ref, atol=1e-10)
        fl["fullvar_DL_normal"][r, :, 0] = np.abs(z) > F.Z1; fl["fullvar_DL_normal"][r, :, 1] = np.abs(z) > F.Z2
        fl["fullvar_DL_boot"][r] = fb.T
        if (r + 1) % 500 == 0:
            log.info("rep %d %ds", r + 1, time.time() - t0)
    idx = np.random.default_rng(0).integers(0, R, (1000, R))
    rows = []
    for k, f in fl.items():
        for t in ("all", 0, 1, 2):
            m = np.ones(H, bool) if t == "all" else ter == t
            pr = f[:, m, :].sum(1); nt = m.sum() * R
            bb = pr[idx].sum(1) / nt
            rows.append(dict(variant=k, tercile=t, n_tests=nt, ffr_196=pr[:, 0].sum() / nt, ffr_196_lo=np.percentile(bb[:, 0], 2.5),
                             ffr_196_hi=np.percentile(bb[:, 0], 97.5), ffr_309=pr[:, 1].sum() / nt, B=B))
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / ("w0_obscare_bootstrap" + SUF + ".csv"), index=False, float_format="%.5f")
    log.info("\n%s\nruntime %ds", df.to_string(), time.time() - t0)


if __name__ == "__main__":
    main()
