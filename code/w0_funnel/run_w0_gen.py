#!/usr/bin/env python
"""W0 H5 (POST HOC relative to the frozen Section 15): FFR of the non-DP RE funnel vs number of hospitals and peer-group size,
on the semi-synthetic generator (scenario LOC, seed 0, n = 1,000 per hospital, prototypes/sampler of generator_dataset_c).

True outcome model = the pool's atom-level linear predictor (pool.eta), also used as the external model, so the external model
is calibrated by construction (as in G2). Null: y ~ Bernoulli(expit(eta + u_h)), u_h ~ N(0, tau0^2), tau0^2 in {0, 0.0039}
(tau0^2 = 0 is the frozen G2 generator null). Peers = leave-one-out within the true groups. Aggregates only."""
import time

import _common as C

log = C.logger("gen")

import numpy as np
import pandas as pd
from scipy.special import expit

from peerbench import semisynth as ss
from peerbench.central import kpi_release as kr
from peerbench.e2 import get_pool
import funnel_w0 as F

R = 2000
TAU0_2 = 0.0039
N_PER = 1000


def configs():
    # (label, H, G): fixed 3 groups (group size grows with H) | groups of 3 (H varies, group size fixed) | G2 replication (G = 4)
    out = []
    for H in (9, 24, 45):
        out.append((f"H{H}_G3", H, 3))
        if H > 9:
            out.append((f"H{H}_groupsof3", H, H // 3))
    out.append(("H24_G4_frozenG2", 24, 4))
    return out


def run_one(pool, label, H, G, tau0_2, seed):
    seq = np.random.SeedSequence([ss.MASTER_SEED, 91, 0, 0])            # LOC, seed 0 as generator_dataset_c
    r = [np.random.default_rng(s) for s in seq.spawn(6)]
    groups = np.repeat(np.arange(G), ss.group_sizes(H, G))
    protos = ss.make_prototypes(pool, "LOC", G, 0.2, r[0], None)
    counts = ss.sample_hospitals(pool, protos.W, groups, np.full(H, N_PER), pool.cfg.semisynth.tau, r[1], r[3])
    p0 = expit(pool.eta)
    E, V, W = counts @ p0, counts @ (p0 * (1 - p0)), counts @ (p0 * (1 - p0) * (1 - 2 * p0))
    peers = {h: [g for g in range(H) if g != h and groups[g] == groups[h]] for h in range(H)}
    r0 = F.oe_ref(np.zeros(H), E, V, W, peers)
    c0, q0, VP0, s2_0 = V / E, r0["q"], r0["VP"], V / E ** 2
    var_true = s2_0 + c0 ** 2 * tau0_2 * (1 + q0) + c0 ** 2 / VP0
    rng = np.random.default_rng(seed)
    names = ("frozen", "unwinsorised_tau", "oracle_tau", "fullvar_oracle", "fullvar_DL", "fullvar_REML", "no_tau", "fullvar_DL_boot")
    f1 = {k: np.zeros((R, H), bool) for k in names}; f2 = {k: np.zeros((R, H), bool) for k in names}
    tw = np.zeros(R)
    nz = counts > 0
    for i in range(R):
        u = rng.normal(0, np.sqrt(tau0_2), H) if tau0_2 > 0 else np.zeros(H)
        pu = expit(pool.eta[None, :] + u[:, None])
        O = np.where(nz, rng.binomial(counts.astype(np.int64), pu), 0).sum(axis=1).astype(float)
        X = O - E
        P = F.oe_ref(X, E, V, W, peers); Gl = F.oe_ref(X, E, V, W, None)
        t_w = F.tau2_spiegelhalter(Gl["oe"], Gl["s"], True); t_nw = F.tau2_spiegelhalter(Gl["oe"], Gl["s"], False)
        uh, vu = F.u_hat(X, V)
        t_dl, t_reml = F.tau2_dl(uh, vu), F.tau2_reml(uh, vu)
        tw[i] = t_w
        s2, d = P["s"] ** 2, P["oe"] - 1
        zs = dict(frozen=d / np.sqrt(s2 + t_w), unwinsorised_tau=d / np.sqrt(s2 + t_nw), oracle_tau=d / np.sqrt(s2 + P["c"] ** 2 * tau0_2),
                  fullvar_oracle=d / np.sqrt(s2 + F.ref_var(P, tau0_2)), fullvar_DL=d / np.sqrt(s2 + F.ref_var(P, t_dl)),
                  fullvar_REML=d / np.sqrt(s2 + F.ref_var(P, t_reml)), no_tau=d / np.sqrt(s2))
        for k, z in zs.items():
            f1[k][i] = np.abs(z) > F.Z1; f2[k][i] = np.abs(z) > F.Z2
        _, _, fb = F.flags_contrast_boot(X, E, V, W, peers, rng, B=500)
        f1["fullvar_DL_boot"][i], f2["fullvar_DL_boot"][i] = fb[0], fb[1]
    rows = []
    an0 = float(np.mean(F.ffr_expected(s2_0, var_true)))
    for k in names:
        b = np.random.default_rng(1).integers(0, R, (1000, R))
        pr = f1[k].sum(axis=1)
        bb = pr[b].sum(axis=1) / (R * H)
        rows.append(dict(config=label, H=H, G=G, peers_per_hospital=float(np.mean([len(peers[h]) for h in range(H)])), tau0_2=tau0_2, variant=k,
                         n_tests=R * H, ffr_196=f1[k].mean(), ffr_196_lo=np.percentile(bb, 2.5), ffr_196_hi=np.percentile(bb, 97.5), ffr_309=f2[k].mean(),
                         analytic_ffr_tau_hat0_noref=an0, tau_hat_frozen_share_zero=float((tw == 0).mean())))
    return rows


def main():
    t0 = time.time()
    pool = get_pool("core", False)
    log.info("pool loaded %ds", time.time() - t0)
    rows = []
    for j, (label, H, G) in enumerate(configs()):
        for tau0_2 in (0.0, TAU0_2):
            rows += run_one(pool, label, H, G, tau0_2, seed=[20261210, j, int(tau0_2 > 0)])
            log.info("%s tau0=%g done %ds", label, tau0_2, time.time() - t0)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "w0_gen_H5.csv", index=False, float_format="%.5f")
    log.info("\n%s", df.pivot_table(index=["config", "tau0_2"], columns="variant", values="ffr_196").round(4).to_string())
    log.info("runtime %ds", time.time() - t0)


if __name__ == "__main__":
    main()
