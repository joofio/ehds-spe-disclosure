#!/usr/bin/env python
"""W0 (POST HOC relative to the frozen Section 15): why does the non-DP RE funnel false-flag 17.4 % on the ObsCare K1 plasmode null?

Re-draws the exact G2 null outcomes (SeedSequence([20261209, 15, 2, 1001]).spawn(2000), as run_g2 block bs = 1) in memory and
evaluates every funnel variant on the same draws (paired). Writes aggregates only (rates; hospitals as H1-H9)."""
import time

import _common as C

log = C.logger("obscare")

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from peerbench.central import kpi_release as kr
import os
from peerbench.central.g2 import TAU0_2
TAU0_2 = float(os.environ.get("W0_TAU0", TAU0_2))   # sensitivity: scale-matched tau0^2
SUF = "" if "W0_TAU0" not in os.environ else "_tau0matched"
from peerbench.central.plasmode import simulate_plasmode
import funnel_w0 as F

R = 2000
BLOCK = 1001
N_BOOT = 1000


def main():
    t0 = time.time()
    d, names = C.obscare_k1()
    log.info("context loaded in %ds", time.time() - t0)
    act, H = d.act, d.H
    assert len(act) == H == 9
    E, V, W = (d.stats[c] for c in ("E", "V", "W"))
    peers = d.peers                                     # LOO, 2 peers each (verified: h not in peers[h])
    assert all(h not in peers[h] for h in peers)
    grp = {h: sorted(peers[h] + [h]) for h in peers}    # self-inclusive group of 3
    allx = {h: list(range(H)) for h in range(H)}        # national, self-inclusive
    ter = d.tercile[act]
    ss = np.random.SeedSequence([20261209, 15, 2, BLOCK]).spawn(R)
    sd0 = np.sqrt(TAU0_2)

    # fixed (alpha = 0) quantities for the analytic target
    r0 = F.oe_ref(np.zeros(H), E, V, W, peers)
    c0, q0, VP0 = V / E, r0["q"], r0["VP"]
    s2_0 = V / E ** 2
    var_true = s2_0 + c0 ** 2 * TAU0_2 * (1 + q0) + c0 ** 2 / VP0

    flags = {}            # variant -> (R, H, 2) bool
    taus = {k: np.zeros(R) for k in ("sp_w_OE", "sp_nw_OE", "dl_u", "reml_u", "dl_OEglobal")}
    contrast = np.zeros((R, H)); dev = np.zeros((R, H)); dev_g = np.zeros((R, H)); u_all = np.zeros((R, H))
    an_frozen = np.zeros((R, H))
    exact_chk = []

    def put(name, r, z):
        flags.setdefault(name, np.zeros((R, H, 2), bool))
        flags[name][r, :, 0] = np.abs(z) > F.Z1
        flags[name][r, :, 1] = np.abs(z) > F.Z2

    for r in range(R):
        rng = np.random.default_rng(ss[r])
        u = rng.normal(0.0, sd0, size=H)
        y = (rng.random(len(d.eta)) < expit(d.eta + u[d.hosp])).astype(int)
        if r < 3:   # identical to the frozen simulator
            assert np.array_equal(y, simulate_plasmode(d.eta, d.hosp, TAU0_2, {}, 1.0, np.random.default_rng(ss[r]), H))
        O = np.bincount(d.hosp, weights=y, minlength=H)
        X = O - E
        P = F.oe_ref(X, E, V, W, peers)           # peers LOO (frozen reference)
        G = F.oe_ref(X, E, V, W, None)            # Global LOO (8 others)
        S = F.oe_ref(X, E, V, W, grp)             # self-inclusive group of 3
        N = F.oe_ref(X, E, V, W, allx)            # national, all 9 incl. self
        # tau^2 estimators
        t_w = F.tau2_spiegelhalter(G["oe"], G["s"], True)          # frozen
        t_nw = F.tau2_spiegelhalter(G["oe"], G["s"], False)
        uh, vu = F.u_hat(X, V)
        t_dl = F.tau2_dl(uh, vu); t_reml = F.tau2_reml(uh, vu)
        t_dlg = F.tau2_dl(G["oe"] - 1.0, G["s"] ** 2)
        for k, v in zip(taus, (t_w, t_nw, t_dl, t_reml, t_dlg)):
            taus[k][r] = v
        u_all[r] = u
        contrast[r] = u - np.array([u[peers[h]] @ V[peers[h]] / V[peers[h]].sum() for h in range(H)])
        dev[r] = P["oe"] - 1.0; dev_g[r] = G["oe"] - 1.0
        T_or = P["c"] ** 2 * TAU0_2                               # oracle tau on the O/E scale
        s2 = P["s"] ** 2
        # --- frozen baseline and tau variants (peers LOO, denominator s^2 + tau)
        put("A0_frozen", r, (P["oe"] - 1) / np.sqrt(s2 + t_w))
        put("A1_unwinsorised_tau", r, (P["oe"] - 1) / np.sqrt(s2 + t_nw))
        put("A2_DL_tau_u", r, (P["oe"] - 1) / np.sqrt(s2 + P["c"] ** 2 * t_dl))
        put("A3_oracle_tau", r, (P["oe"] - 1) / np.sqrt(s2 + T_or))
        put("A4_raw_tau0_logit_scale", r, (P["oe"] - 1) / np.sqrt(s2 + TAU0_2))
        put("A5_no_tau", r, (P["oe"] - 1) / np.sqrt(s2))
        # --- H2 reference variants (denominator s^2 + tau, frozen tau and oracle tau)
        for tag, RR in (("peersLOO", P), ("group3_inclself", S), ("globalLOO", G), ("national9_inclself", N)):
            put(f"B_{tag}_frozen_tau", r, (RR["oe"] - 1) / np.sqrt(RR["s"] ** 2 + t_w))
            put(f"B_{tag}_oracle_tau", r, (RR["oe"] - 1) / np.sqrt(RR["s"] ** 2 + RR["c"] ** 2 * TAU0_2))
        # --- full contrast variance (proposed), LOO references
        for tname, tu in (("oracle", TAU0_2), ("DL", t_dl), ("REML", t_reml)):
            put(f"C_peersLOO_fullvar_{tname}", r, (P["oe"] - 1) / np.sqrt(s2 + F.ref_var(P, tu)))
            put(f"C_globalLOO_fullvar_{tname}", r, (G["oe"] - 1) / np.sqrt(G["s"] ** 2 + F.ref_var(G, tu)))
        # tau^2 leave-h-out (DL on u without h): removes h's own influence on its denominator
        t_loo = np.array([F.tau2_dl(np.delete(uh, h), np.delete(vu, h)) for h in range(H)])
        put("C_peersLOO_fullvar_DLloo", r, (P["oe"] - 1) / np.sqrt(s2 + F.ref_var(P, t_loo)))
        put("C_globalLOO_fullvar_DLloo", r, (G["oe"] - 1) / np.sqrt(G["s"] ** 2 + F.ref_var(G, t_loo)))
        put("A6_globalLOO_unwinsorised_tau", r, (G["oe"] - 1) / np.sqrt(G["s"] ** 2 + t_nw))
        z_fix, t_fix = F.z_contrast(X, E, V, W, peers)
        assert abs(t_fix - t_dl) < 1e-15
        put("C_peersLOO_fullvar_DL_zcontrast_fn", r, z_fix)
        # --- 2^3 factorial for the decomposition: tau source x ref_tau term x ref_samp term
        for ts, T in (("tauhat", np.full(H, t_w)), ("tau0", T_or)):
            for a in (0, 1):
                for b in (0, 1):
                    den = s2 + T * (1 + a * P["q"]) + b * P["c"] ** 2 / P["VP"]
                    put(f"D_{ts}_reftau{a}_refsamp{b}", r, (P["oe"] - 1) / np.sqrt(den))
        an_frozen[r] = F.ffr_expected(s2 + t_w, var_true)
        # --- KAT-T6-style exact check on 100 draws (brentq on peers' patients, exact E_h)
        if r < 100:
            for h in range(H):
                mP = np.isin(d.hosp, peers[h]); mh = d.hosp == h
                OP = y[mP].sum()
                a = brentq(lambda a: expit(d.eta[mP] + a).sum() - OP, -5, 5, xtol=1e-12)
                ph = expit(d.eta[mh] + a)
                oe_ex = O[h] / ph.sum(); s_ex = np.sqrt((ph * (1 - ph)).sum()) / ph.sum()
                exact_chk.append((r, h, oe_ex, s_ex, P["oe"][h], P["s"][h], P["alpha"][h], a,
                                  (oe_ex - 1) / np.sqrt(s_ex ** 2 + t_w), (P["oe"][h] - 1) / np.sqrt(s2[h] + t_w)))
        if (r + 1) % 500 == 0:
            log.info("rep %d  %.0fs", r + 1, time.time() - t0)

    # ------------------------------------------------------------------------------------------------ aggregates
    rng = np.random.default_rng(0)
    idx = rng.integers(0, R, size=(N_BOOT, R))
    rows = []
    for name, f in flags.items():
        for t in ("all", 0, 1, 2):
            m = np.ones(H, bool) if t == "all" else ter == t
            per_rep = f[:, m, :].sum(axis=1)          # (R, 2)
            nt = m.sum() * R
            b = per_rep[idx].sum(axis=1) / (m.sum() * R)
            rows.append(dict(variant=name, tercile=t, n_tests=nt, ffr_196=per_rep[:, 0].sum() / nt,
                             ffr_196_lo=np.percentile(b[:, 0], 2.5), ffr_196_hi=np.percentile(b[:, 0], 97.5),
                             ffr_309=per_rep[:, 1].sum() / nt, ffr_309_lo=np.percentile(b[:, 1], 2.5), ffr_309_hi=np.percentile(b[:, 1], 97.5)))
    var_df = pd.DataFrame(rows)
    var_df.to_csv(C.OUT / ("w0_obscare_variants" + SUF + ".csv"), index=False, float_format="%.5f")

    # tau^2 distributions (scale noted). True: logit 0.0039; O/E scale c^2 tau0^2 (mean over hospitals)
    tau_true_oe = float(np.mean(c0 ** 2) * TAU0_2)
    trows = []
    for k, v in taus.items():
        scale = "logit(u)" if k.endswith("_u") else "O/E"
        tv = TAU0_2 if scale == "logit(u)" else tau_true_oe
        trows.append(dict(estimator=k, scale=scale, true_value=tv, mean=v.mean(), median=np.median(v), q10=np.quantile(v, .1),
                          q90=np.quantile(v, .9), share_zero=float((v == 0).mean()), mean_over_true=v.mean() / tv))
    pd.DataFrame(trows).to_csv(C.OUT / ("w0_obscare_tau2" + SUF + ".csv"), index=False, float_format="%.6g")

    # per hospital: analytic vs empirical
    f0 = flags["A0_frozen"][:, :, 0].mean(axis=0)
    f3 = flags["A3_oracle_tau"][:, :, 0].mean(axis=0)
    n = np.bincount(d.hosp, minlength=H)
    hrows = []
    for h in range(H):
        hrows.append(dict(hospital=names[h], tercile=int(ter[h]), n_round100=int(round(n[h], -2)), peers="+".join(sorted(names[g] for g in peers[h])),
                          c=c0[h], q=q0[h], s2=s2_0[h], tau_term=c0[h] ** 2 * TAU0_2, ref_tau_term=c0[h] ** 2 * TAU0_2 * q0[h],
                          ref_samp_term=c0[h] ** 2 / VP0[h], var_true_lin=var_true[h], var_empirical=dev[:, h].var(),
                          mean_dev_oe=dev[:, h].mean(), var_used_frozen_mean=np.mean(s2_0[h] + taus["sp_w_OE"]),
                          ffr_analytic_oracle_tau=float(F.ffr_expected(s2_0[h] + c0[h] ** 2 * TAU0_2, var_true[h])),
                          ffr_empirical_oracle_tau=f3[h], ffr_analytic_frozen=an_frozen[:, h].mean(), ffr_empirical_frozen=f0[h]))
    hdf = pd.DataFrame(hrows).sort_values("hospital", key=lambda s: s.str[1:].astype(int))
    hdf.to_csv(C.OUT / ("w0_obscare_hospital" + SUF + ".csv"), index=False, float_format="%.6g")

    # Shapley decomposition of FFR(1.96) over three factors (tau source, ref tau term, ref sampling term)
    from itertools import permutations
    val = lambda ts, a, b: flags[f"D_{ts}_reftau{a}_refsamp{b}"][:, :, 0].mean()
    fac = ("tau", "reftau", "refsamp")
    def v_of(S):
        return val("tau0" if "tau" in S else "tauhat", int("reftau" in S), int("refsamp" in S))
    sh = {k: 0.0 for k in fac}
    perms = list(permutations(fac))
    for p in perms:
        S = set()
        for k in p:
            sh[k] += (v_of(S | {k}) - v_of(S)) / len(perms); S = S | {k}
    srows = [dict(component=k, shapley_ffr_reduction=-sh[k]) for k in fac]
    srows += [dict(component="start_frozen", shapley_ffr_reduction=v_of(set())), dict(component="end_all_fixed", shapley_ffr_reduction=v_of(set(fac)))]
    pd.DataFrame(srows).to_csv(C.OUT / ("w0_obscare_shapley" + SUF + ".csv"), index=False, float_format="%.5f")

    # H3: FFR conditional on the realised true contrast u_h - ubar_P (in SDs of its marginal distribution)
    sd_c = np.sqrt(TAU0_2 * (1 + q0))
    zc = np.abs(contrast) / sd_c
    bins = [0, 0.5, 1, 1.5, 2, np.inf]
    crows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (zc >= lo) & (zc < hi)
        crows.append(dict(abs_true_contrast_sd=f"[{lo},{hi})", share_of_tests=m.mean(), ffr_frozen=flags["A0_frozen"][:, :, 0][m].mean(),
                          ffr_C_fullvar_DL=flags["C_peersLOO_fullvar_DL"][:, :, 0][m].mean(), ffr_no_tau=flags["A5_no_tau"][:, :, 0][m].mean()))
    pd.DataFrame(crows).to_csv(C.OUT / ("w0_obscare_conditional_u" + SUF + ".csv"), index=False, float_format="%.5f")

    # H4 checks
    ex = np.array(exact_chk)
    chk = dict(
        reproduced_frozen_ffr196=flags["A0_frozen"][:, :, 0].mean(),
        reproduced_frozen_ffr309=flags["A0_frozen"][:, :, 1].mean(),
        taylor_vs_exact_max_abs_dlog_oe=float(np.max(np.abs(np.log(ex[:, 2]) - np.log(ex[:, 4])))),
        taylor_vs_exact_max_rel_ds=float(np.max(np.abs(ex[:, 3] / ex[:, 5] - 1))),
        taylor_vs_exact_max_abs_dalpha=float(np.max(np.abs(ex[:, 6] - ex[:, 7]))),
        taylor_vs_exact_flag_agreement=float(np.mean((np.abs(ex[:, 8]) > F.Z1) == (np.abs(ex[:, 9]) > F.Z1))),
        corr_z_sign_with_true_contrast=float(np.corrcoef(dev.ravel(), contrast.ravel())[0, 1]),
        mean_dev_oe_peers=float(dev.mean()), max_abs_mean_dev_oe_hospital=float(np.abs(dev.mean(axis=0)).max()),
        mean_X_over_E_at_u_global=float(np.mean(dev_g)),
        mean_ratio_empvar_to_s2_plus_oracle_tau=float(np.mean(dev.var(axis=0) / (s2_0 + c0 ** 2 * TAU0_2))),
        mean_ratio_empvar_to_linearised_truevar=float(np.mean(dev.var(axis=0) / var_true)),
        mean_ratio_empvar_to_s2_plus_frozen_tau=float(np.mean(dev.var(axis=0) / (s2_0 + taus["sp_w_OE"].mean()))),
        analytic_ffr_frozen_all=float(an_frozen.mean()),
        analytic_ffr_oracle_tau_all=float(np.mean(F.ffr_expected(s2_0 + c0 ** 2 * TAU0_2, var_true))),
        analytic_ffr_fullvar_oracle_all=0.05,
        R=R, runtime_s=round(time.time() - t0))
    pd.Series(chk).to_csv(C.OUT / ("w0_obscare_checks" + SUF + ".csv"), header=["value"], float_format="%.6g")
    log.info("done %ds\n%s", time.time() - t0, var_df[var_df.tercile == "all"][["variant", "ffr_196", "ffr_309"]].to_string())


if __name__ == "__main__":
    main()
