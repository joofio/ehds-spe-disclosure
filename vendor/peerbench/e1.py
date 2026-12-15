"""E1 (+E4a): ObsCare analysis, tables 1-8 and figures 2-7 (methods_spec Sections 3-4, 8)."""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from . import agreement as ag
from . import benchmark as bm
from . import plotting as pl
from .analysis import (BOOT_NAMES, DEFS, POINT_EXTRA, Ctx, bench_with_peers, build_ctx, fit_risk, point_analysis,
                       run_bootstrap, compute_distances)
from .clustering import cluster, exact_kmedoids, knn_peers, peers_from_labels, silhouettes
from .consensus import consensus_partition, share_equal_partition, stability
from .consequences import compare_definitions
from .distances.energy import energy_matrix
from .features import documentation_profile, curation_report
from .riskshape import risk_homogeneity
from .robson import validate_against_recorded
from .runtime import ci, save_table

log = logging.getLogger("peerbench")
POINT_DEFS = ["E-PAM", "M-PAM", "MMD-PAM", "SW-PAM", "Agg-PAM", "AggSMD-PAM", "R-PAM", "Estd-PAM", "E-kNN", "Global"]
PRIORITY = [("E-PAM", "Agg-PAM"), ("E-PAM", "R-PAM"), ("E-PAM", "Global"), ("Agg-PAM", "R-PAM"), ("E-PAM", "M-PAM"), ("E-PAM", "E-kNN")]
AGREE_NAMES = ["energy", "mmd", "sliced", "marginal", "agg", "agg_smd", "robson", "energy_std", "ks", "hellinger", "tv", "meansd", "deciles"]
R7_NAMES = ["1+2", "3+4", "5", "6", "7", "9", "10"]


def doc_distance(raw, cm_keep_mask, cfg, rng):
    """D_doc: energy distance on the documentation profile r_i (S3)."""
    R, names = documentation_profile(raw, cm_keep_mask)
    uniq, inv = np.unique(R, axis=0, return_inverse=True)
    return R, uniq, inv.ravel(), names


def doc_matrix_from(raw, keep_mask, hosp_idx, H, cfg, chunk=2048):
    R, uniq, inv, names = doc_distance(raw, keep_mask, cfg, None)
    C = np.zeros((H, len(uniq))); np.add.at(C, (hosp_idx, inv), 1.0)
    ms = cfg.distances.subsample
    if len(uniq) <= ms.max_atoms_exact:
        return energy_matrix(uniq.astype(float), C, chunk=chunk, cache_max=cfg.distances.energy.cache_max_atoms)[0], names
    return energy_matrix(uniq.astype(float), C, chunk=chunk, cache_max=0)[0], names


def _keep_mask(raw, cfg):
    return ~((raw["GRUPO_ROBSON"] == 8) | (np.floor(raw["SEMANAS_GESTACAO_PARTO"].astype(float)) < cfg.exclusions.ga_delivery_min)).to_numpy()


def peer_rate(y, hosp, P):
    m = np.isin(hosp, P)
    return float(y[m].mean()) if m.any() else np.nan


def run_e1(cfg, rdir, data, B: int, seed_offset=0, do_bootstrap=True):
    t_all = time.time()
    cm = data.cm; H = len(cm.silos); ps = data.ps; ordr = data.order
    pn = lambda h: ps[h]
    ctx = build_ctx(cm, "core", cfg)
    ctx.emb.to_json(rdir / "scaling.json")                 # pooled means / SDs only (aggregates)
    ctx.emb_std.to_json(rdir / "scaling_std.json")
    risk = fit_risk(ctx)
    pt = point_analysis(ctx, risk=risk, extra_names=POINT_EXTRA)
    y, hosp = cm.y, ctx.hosp
    n_h = np.bincount(hosp, minlength=H)

    # ---------------- Table 1 -----------------------------------------------------------------------------
    raw_n = pd.Series(cm.log["n_raw_by_h"]); e1 = pd.Series(cm.log["excl_robson8_by_h"]); e2 = pd.Series(cm.log["excl_ga_lt22_by_h"])
    rows = []
    for h in ordr:
        s = cm.silos[h]; m = hosp == h
        yrs = cm.year[m]
        rows.append(dict(hospital=pn(h), n_raw=int(raw_n.get(s, 0)), excl_robson8=int(e1.get(s, 0)), excl_ga_lt22=int(e2.get(s, 0)),
                         n=int(m.sum()), years=f"{int(np.nanmin(yrs))}-{int(np.nanmax(yrs))}",
                         cs_pct=100 * y[m].mean(), instrumental_pct=100 * cm.instrumental[m].mean(),
                         nulliparous_pct=100 * (cm.X["parity"][m] == 0).mean(), prev_cs_pct=100 * (cm.X["prevcs"][m] >= 1).mean(),
                         breech_pct=100 * (cm.X["presentation"][m] == 1).mean(), mean_age=cm.X["age"][m].mean(),
                         median_ga=float(np.median(cm.X["ga"][m]))))
    t1 = pd.DataFrame(rows)
    t1.loc[len(t1)] = dict(hospital="All", n_raw=int(raw_n.sum()), excl_robson8=int(e1.sum()), excl_ga_lt22=int(e2.sum()), n=int(len(y)),
                           years="", cs_pct=100 * y.mean(), instrumental_pct=100 * cm.instrumental.mean(),
                           nulliparous_pct=100 * (cm.X["parity"] == 0).mean(), prev_cs_pct=100 * (cm.X["prevcs"] >= 1).mean(),
                           breech_pct=100 * (cm.X["presentation"] == 1).mean(), mean_age=cm.X["age"].mean(), median_ga=float(np.median(cm.X["ga"])))
    save_table(t1, rdir, "table1_cohort", count_cols=["n_raw", "excl_robson8", "excl_ga_lt22", "n"],
               also={"excl_robson8": [], "excl_ga_lt22": [], "n": ["cs_pct", "instrumental_pct", "nulliparous_pct", "prev_cs_pct", "breech_pct", "mean_age", "median_ga"]})

    # ---------------- Table 2 -----------------------------------------------------------------------------
    cr = curation_report(data.raw, cm, cfg)
    ren = {s: data.pmap[s] for s in cm.silos}
    cr = cr.rename(columns=ren)
    cr = cr[["variable", "metric"] + [ps[h] for h in ordr] + ["max_or_ratio", "tier", "reason", "note"]]
    save_table(cr, rdir, "table2_feature_curation")

    # ---------------- Table 3 -----------------------------------------------------------------------------
    hs = pd.Series(cm.hospital).map(data.pmap)
    val = validate_against_recorded(cm.extra["r10_derived"], cm.extra["recorded_robson"], hs)
    val = val.rename(columns={"h": "hospital"}).sort_values("hospital", key=lambda s: s.str[1:].astype(int))
    cf = pd.crosstab(cm.extra["r10_derived"].astype("Int64").fillna(-1).to_numpy(), cm.extra["recorded_robson"].fillna(-1).astype(int).to_numpy())
    cf.index = [("NA" if i == -1 else int(i)) for i in cf.index]; cf.columns = [("NA" if i == -1 else int(i)) for i in cf.columns]
    cfl = cf.stack().reset_index(); cfl.columns = ["derived", "recorded", "n"]
    cfl.insert(0, "hospital", "All")
    t3 = pd.concat([val.assign(derived="", recorded="", n=np.nan), cfl.assign(n_compared=np.nan, agreement_pct=np.nan)], ignore_index=True)
    t3["n_compared"] = t3["n_compared"]
    save_table(t3, rdir, "table3_robson_validation", count_cols=["n_compared", "n"], also={"n_compared": ["agreement_pct"]})

    # ---------------- Table 4 -----------------------------------------------------------------------------
    rows4 = []
    for d, nm in DEFS.items():
        lab = pt.labels[nm]; sil = pt.sil[nm]
        for h in ordr:
            rows4.append(dict(hospital=pn(h), definition=d, k=int(pt.k_hat[nm]), label=int(lab[h]), silhouette=float(sil[h]),
                              weakly_matched=bool(sil[h] < 0), peers=",".join(pn(g) for g in pt.peers[d][h])))
    for h in ordr:
        rows4.append(dict(hospital=pn(h), definition="E-kNN", k=np.nan, label=np.nan, silhouette=np.nan, weakly_matched=False,
                          peers=",".join(pn(g) for g in pt.peers["E-kNN"][h])))
    save_table(pd.DataFrame(rows4), rdir, "table4_peer_groups")
    rows4b = []
    for nm in pt.D:
        for r in pt.sel_tables[nm]:
            rows4b.append(dict(distance=nm, **r))
    save_table(pd.DataFrame(rows4b), rdir, "table4b_k_selection_all_k")
    rows4c = []
    for nm in pt.D:
        for kk, key in ((pt.k_hat[nm], "k_hat"), (cfg.clustering.common_k, "k3")):
            lab = pt.labels[nm] if key == "k_hat" else pt.labels_k3[nm]
            if lab is None:
                continue
            for h in ordr:
                rows4c.append(dict(distance=nm, kind=key, k=int(kk), hospital=pn(h), label=int(lab[h])))
    save_table(pd.DataFrame(rows4c), rdir, "table4c_labels_k_hat_and_k3")

    # ---------------- Documentation profile / Mantel (S3 core) -----------------------------------------------
    D_doc, doc_names = doc_matrix_from(data.raw, _keep_mask(data.raw, cfg), hosp, H, cfg)
    pt.D["doc"] = D_doc
    ks = list(cfg.clustering.ks_obscare)
    from .analysis import partitions_for
    kd, tabd, labd = partitions_for(D_doc, ks, cfg.clustering.min_size)
    pt.k_hat["doc"], pt.labels["doc"] = kd, labd

    # ---------------- bootstrap ---------------------------------------------------------------------------
    res = None
    if do_bootstrap and B > 0:
        t = time.time()
        res = run_bootstrap(ctx, pt, B, cfg.seed + seed_offset)
        log.info("bootstrap B=%d in %.0fs", B, time.time() - t)
    extras = res.extras if res else []

    # ---------------- Table 5: agreement -------------------------------------------------------------------
    rows5 = []
    for i, a in enumerate(AGREE_NAMES):
        for b in AGREE_NAMES[i + 1:]:
            r, p = ag.mantel_exact(pt.D[a], pt.D[b])
            ja = ag.jaccard_peers(peers_from_labels(pt.labels[a]), peers_from_labels(pt.labels[b])).mean()
            rows5.append(dict(block="pair", a=a, b=b, ari_khat=ag.ari(pt.labels[a], pt.labels[b]),
                              ari_k3=ag.ari(pt.labels_k3[a], pt.labels_k3[b]), spearman=r, mantel_p=p, jaccard_mean=ja))
    for a in [n for n in AGREE_NAMES if n != "doc"]:
        r, p = ag.mantel_exact(pt.D[a], D_doc)
        rows5.append(dict(block="vs_doc", a=a, b="doc", ari_khat=ag.ari(pt.labels[a], labd), spearman=r, mantel_p=p))
    # delta rho vs R7 with paired bootstrap CI
    rho = {n: ag.spearman_upper(pt.D[n], pt.D["robson"]) for n in AGREE_NAMES if n != "robson"}
    ariR = {n: ag.ari(pt.labels[n], pt.labels["robson"]) for n in rho}
    ariRk3 = {n: ag.ari(pt.labels_k3[n], pt.labels_k3["robson"]) for n in rho}
    for n in rho:
        if n == "agg":
            continue
        row = dict(block="delta_rho_vs_R7", a=n, b="agg", rho_R=rho[n], rho_agg_R=rho["agg"], delta_rho=rho[n] - rho["agg"],
                   ari_R=ariR[n], ari_agg_R=ariR["agg"], delta_ari=ariR[n] - ariR["agg"],
                   delta_ari_k3=ariRk3[n] - ariRk3["agg"])
        if extras:
            dr = np.array([e["rho_R"][n] - e["rho_R"]["agg"] for e in extras]); da = np.array([e["ari_R"][n] - e["ari_R"]["agg"] for e in extras])
            row.update(delta_rho_lo=ci(dr)[0], delta_rho_hi=ci(dr)[1], delta_ari_lo=ci(da)[0], delta_ari_hi=ci(da)[1], delta_rho_boot_mean=float(np.nanmean(dr)))
        rows5.append(row)
    t5 = save_table(pd.DataFrame(rows5), rdir, "table5_agreement")

    # consensus summary
    rows5b, rows5c = [], []
    if res:
        for n in BOOT_NAMES:
            Mf = res.M[n]; cl = consensus_partition(Mf, pt.k_hat[n]); s = stability(Mf, cl)
            kr = pd.Series(res.k_reselected[n]).value_counts(normalize=True).sort_index()
            rows5b.append(dict(distance=n, k_hat=pt.k_hat[n], pac=ag.pac(Mf, *cfg.consensus.pac_bounds),
                               share_same_partition=share_equal_partition(res.partitions[n], pt.labels[n]),
                               consensus_equals_point=bool(ag.same_partition(cl, pt.labels[n])),
                               k_reselected=";".join(f"{int(k)}:{v:.2f}" for k, v in kr.items()), mean_stability=float(np.nanmean(s)),
                               **{f"stab_{pn(h)}": s[h] for h in range(H)}))
        save_table(pd.DataFrame(rows5b), rdir, "table5b_consensus")
        for n in ["energy", "agg", "marginal", "robson", "mmd"]:
            lo, hi = np.percentile(res.D_samples[n], [2.5, 97.5], axis=0)
            for i in range(H):
                for j in range(i + 1, H):
                    rows5c.append(dict(distance=n, a=pn(i), b=pn(j), D=pt.D[n][i, j], lo=lo[i, j], hi=hi[i, j]))
        save_table(pd.DataFrame(rows5c), rdir, "table5c_distance_ci")
        knn = [dict(hospital=pn(h), peer=pn(g), freq=res.knn_freq["energy"][h, g]) for h in range(H) for g in range(H) if h != g and res.knn_freq["energy"][h, g] > 0]
        save_table(pd.DataFrame(knn), rdir, "table5d_knn_peer_frequency_energy")

    # ---------------- Table 6: benchmark per hospital x definition ----------------------------------------------
    strata = np.where(cm.r7 == 5, -1, np.where(cm.r7 > 5, cm.r7 - 1, cm.r7))          # drop group 9, 6 strata
    inc = strata >= 0
    w_std = np.bincount(strata[inc], minlength=6) / inc.sum()
    sr_all = bm.robson_standardised(y[inc], strata[inc], hosp[inc], w_std, 6)
    rows6 = []
    for d in POINT_DEFS:
        b = pt.bench[d]; peers = pt.peers[d]
        for h in ordr:
            P = [g for g in range(H) if g != h] if peers is None else peers[h]
            lo, hi = bm.byar(b["O"][h], b["E"][h])
            cl, ch = bm.wilson(b["O"][h], n_h[h])
            # peer SR
            mp = np.isin(hosp, P) & inc
            sr_p = sum(w_std[s] * (y[mp & (strata == s)].mean() if (mp & (strata == s)).any() else 0) for s in range(6)) if mp.any() else np.nan
            rows6.append(dict(hospital=pn(h), definition=d, peers=",".join(pn(g) for g in P), n=int(n_h[h]), O=int(b["O"][h]), E=b["E"][h],
                              oe=b["oe"][h], oe_lo=lo, oe_hi=hi, alpha=b["alpha"][h], z=b["z"][h],
                              z_re=b["z_re"][h], flag=int(b["flag"][h]), flag_unadj=int(b["flag_unadj"][h]), tau2=b["tau2"],
                              crude=b["O"][h] / n_h[h], crude_lo=cl, crude_hi=ch, crude_peer=peer_rate(y, hosp, P),
                              sr=sr_all[h][0], sr_se=sr_all[h][1], sr_peer=sr_p))
    t6 = pd.DataFrame(rows6)
    save_table(t6, rdir, "table6_benchmark", count_cols=["n", "O"], also={"n": ["crude", "crude_lo", "crude_hi", "sr", "sr_se"]})

    # ---------------- Table 7: consequences ---------------------------------------------------------------
    rows7 = []
    defs_all = POINT_DEFS
    pairs = PRIORITY + [(a, b) for i, a in enumerate(defs_all) for b in defs_all[i + 1:] if (a, b) not in PRIORITY]
    for a, b in pairs:
        r = compare_definitions(pt.bench[a], pt.bench[b], pt.peers[a], pt.peers[b])
        row = dict(A=a, B=b, priority=(a, b) in PRIORITY, **r)
        if extras and a in extras[0]["flags"] and b in extras[0]["flags"]:
            fa = np.array([e["flags"][a] for e in extras]); fb = np.array([e["flags"][b] for e in extras])
            dis = (fa != fb).mean(axis=0)
            shift = np.array([np.mean(np.abs(np.log(e["oe"][a]) - np.log(e["oe"][b]))) for e in extras])
            rr = np.array([_rho(e["zre"][a], e["zre"][b]) for e in extras])
            row.update(oe_shift_mean_lo=ci(shift)[0], oe_shift_mean_hi=ci(shift)[1], rank_rho_lo=ci(rr)[0], rank_rho_hi=ci(rr)[1],
                       flag_disagreement_prob_mean=float(dis.mean()), flag_disagreement_prob_max=float(dis.max()),
                       **{f"flagdis_{pn(h)}": float(dis[h]) for h in range(H)})
        rows7.append(row)
    save_table(pd.DataFrame(rows7), rdir, "table7_consequences")
    if extras:
        rows6b = []
        for d in extras[0]["flags"]:
            fl = np.array([e["flags"][d] for e in extras])
            for h in ordr:
                rows6b.append(dict(hospital=pn(h), definition=d, share_same_flag_as_point=float((fl[:, h] == pt.bench[d]["flag"][h]).mean()),
                                   share_alert_or_alarm=float((fl[:, h] != 0).mean())))
        save_table(pd.DataFrame(rows6b), rdir, "table7b_flag_stability")

    # ---------------- Table 8: risk model -------------------------------------------------------------------
    cal = risk.calib.copy()
    cal["hospital"] = [pn(int(i)) if i >= 0 else ("pooled LOHO" if i == -1 else "pooled cross-fitted") for i in cal.hospital_idx]
    save_table(cal.drop(columns="hospital_idx")[["hospital", "n", "auc", "brier", "cal_slope", "citl"]], rdir, "table8_riskmodel", count_cols=["n"])

    # ---------------- E4a: risk homogeneity, stratified O/E, risk distributions -------------------------------
    rows4a = []
    for d in POINT_DEFS:
        row = dict(definition=d, RH=pt.rh[d])
        if extras:
            arr = np.array([e["rh"][d] for e in extras if d in e["rh"]]) if d in extras[0]["rh"] else None
            if arr is not None:
                row.update(RH_lo=ci(arr)[0], RH_hi=ci(arr)[1])
        rows4a.append(dict(row))
    for a, bn, nm in (("Agg-PAM", "E-PAM", "RH(Agg)-RH(E)"), ("R-PAM", "E-PAM", "RH(R)-RH(E)"), ("Global", "E-PAM", "RH(Global)-RH(E)"), ("M-PAM", "E-PAM", "RH(M)-RH(E)")):
        row = dict(definition=nm, RH=pt.rh[a] - pt.rh[bn])
        if extras and a in extras[0]["rh"]:
            arr = np.array([e["rh"][a] - e["rh"][bn] for e in extras]); row.update(RH_lo=ci(arr)[0], RH_hi=ci(arr)[1])
        rows4a.append(row)
    save_table(pd.DataFrame(rows4a), rdir, "tableE4a_risk_homogeneity")
    tert = np.digitize(risk.p_cf, np.quantile(risk.p_cf, [1 / 3, 2 / 3]))
    rows4s = []
    for d in ("E-PAM", "Agg-PAM", "Global"):
        for h in ordr:
            P = [g for g in range(H) if g != h] if pt.peers[d] is None else pt.peers[d][h]
            for s in range(3):
                mp = np.isin(hosp, P) & (tert == s); mh = (hosp == h) & (tert == s)
                eta_h = risk.eta_loho[:, h]
                a = bm.solve_alpha(eta_h[mp], np.ones(mp.sum()), y[mp].sum())
                E = expit(eta_h[mh] + a).sum(); O = y[mh].sum()
                rows4s.append(dict(definition=d, hospital=pn(h), risk_tertile=s + 1, n=int(mh.sum()), O=int(O), E=E, oe=O / E))
    save_table(pd.DataFrame(rows4s), rdir, "tableE4a_risk_stratified_oe", count_cols=["n", "O"], also={"n": ["E", "oe"]})
    prof = pd.DataFrame([dict(hospital=pn(h), mean=risk.p_cf[hosp == h].mean(), sd=risk.p_cf[hosp == h].std(ddof=1),
                              share_gt_0_5=(risk.p_cf[hosp == h] > 0.5).mean(),
                              **{f"q{int(q * 10)}0": np.quantile(risk.p_cf[hosp == h], q) for q in np.arange(0.1, 1.0, 0.1)}) for h in ordr])
    save_table(prof, rdir, "tableE4a_risk_profiles")
    Dr = pd.DataFrame(pt.Drisk[np.ix_(ordr, ordr)], index=[pn(h) for h in ordr], columns=[pn(h) for h in ordr]).reset_index(names="hospital")
    save_table(Dr, rdir, "tableE4a_D_risk")

    # ---------------- figures ---------------------------------------------------------------------------------
    lab_h = [pn(h) for h in range(H)]
    pl.fig_pipeline_placeholder(rdir / "figures" / "fig1_pipeline.pdf")
    o = ordr
    pl.fig_heatmaps({"Energy D_E": pt.D["energy"][np.ix_(o, o)], "Marginal D_M": pt.D["marginal"][np.ix_(o, o)],
                     "Aggregate D_Agg": pt.D["agg"][np.ix_(o, o)], "Robson D_R": pt.D["robson"][np.ix_(o, o)],
                     "Documentation D_doc": D_doc[np.ix_(o, o)]}, [lab_h[i] for i in o], rdir / "figures" / "fig2_distance_heatmaps.pdf")
    pl.fig_mds(pt.D["energy"], pt.labels["energy"], pt.labels["agg"], lab_h, rdir / "figures" / "fig3_mds.pdf")
    if res:
        pl.fig_consensus({"Energy (E-PAM)": res.M["energy"], "Aggregate (Agg-PAM)": res.M["agg"]}, list(o), lab_h, rdir / "figures" / "fig4_consensus.pdf")
    pbar = y.mean()
    panels = {d: dict(E=pt.bench[d]["E"], oe=pt.bench[d]["oe"], flag=pt.bench[d]["flag"], tau2=pt.tau2, pbar=pbar) for d in
              ["E-PAM", "M-PAM", "MMD-PAM", "Agg-PAM", "R-PAM", "E-kNN", "Global"]}
    pl.fig_funnels(panels, lab_h, rdir / "figures" / "fig5_funnels.pdf")
    pl.fig_risk({pn(h): risk.p_cf[hosp == h] for h in ordr}, rdir / "figures" / "fig6_risk_distributions.pdf")
    def trans(a, b):
        T = np.zeros((5, 5))
        for fa, fb in zip(pt.bench[a]["flag"], pt.bench[b]["flag"]):
            T[fa + 2, fb + 2] += 1
        return T
    pl.fig_transition({"E-PAM vs Agg-PAM": trans("E-PAM", "Agg-PAM"), "E-PAM vs Global": trans("E-PAM", "Global")}, rdir / "figures" / "fig7_consequences.pdf")

    # ---------------- headline ---------------------------------------------------------------------------------
    head = dict(n=int(len(y)), H=H, k_hat={n: int(pt.k_hat[n]) for n in pt.k_hat if pt.k_hat[n]},
                ari_E_vs_Agg_khat=ag.ari(pt.labels["energy"], pt.labels["agg"]), ari_E_vs_Agg_k3=ag.ari(pt.labels_k3["energy"], pt.labels_k3["agg"]),
                ari_E_vs_Agg_by_k={int(k): ag.ari(cluster(pt.D["energy"], k, "pam", 2), cluster(pt.D["agg"], k, "pam", 2)) for k in ks},
                delta_rho_E=rho["energy"] - rho["agg"], rho_E_R=rho["energy"], rho_agg_R=rho["agg"],
                tau2=pt.tau2, flag_changes_E_vs_Agg=int(compare_definitions(pt.bench["E-PAM"], pt.bench["Agg-PAM"], pt.peers["E-PAM"], pt.peers["Agg-PAM"])["flag_changes"]),
                flag_changes_E_vs_Global=int(compare_definitions(pt.bench["E-PAM"], pt.bench["Global"], pt.peers["E-PAM"], None)["flag_changes"]),
                rh={d: pt.rh[d] for d in pt.rh}, mantel_E_vs_doc=ag.mantel_exact(pt.D["energy"], D_doc), n_atoms=int(ctx.at.A),
                sigma_mmd=ctx.engines["sigma"], timings_s={k: v for k, v in pt.timings.items()})
    for row in rows5:
        if row.get("block") == "delta_rho_vs_R7" and row["a"] == "energy" and "delta_rho_lo" in row:
            head["delta_rho_E_ci"] = [row["delta_rho_lo"], row["delta_rho_hi"]]
            head["delta_ari_E_ci"] = [row["delta_ari_lo"], row["delta_ari_hi"]]
    (rdir / "e1_headline.json").write_text(json.dumps(head, indent=2, default=float))
    log.info("E1 done in %.0fs", time.time() - t_all)
    return ctx, pt, risk, res, D_doc, head


def _rho(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b)[0]
    return r


def _vec2mat(x):
    return x
