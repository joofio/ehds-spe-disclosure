"""Sensitivity analyses S0-S10 (methods_spec Sections 1.5, 1.6, 4.3, 8, 12). Every analysis returns key-metric rows."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit

from . import agreement as ag
from . import benchmark as bm
from .analysis import (Ctx, bench_with_peers, build_ctx, fit_risk, partitions_for, point_analysis, compute_distances)
from .atoms import AtomTable
from .clustering import average_linkage, cluster, knn_peers, peers_from_labels, select_k
from .consequences import compare_definitions
from .distances._sums import KernelSums
from .distances.aggregate import aggregate_matrix, aggregate_vectors
from .distances.categorical import profile_matrix
from .distances.energy import energy_from_sums
from .distances.marginal import build_feature_info, marginal_matrix
from .embedding import Embedder, Feature
from .features import (CORE_NAMES, EXT_EXTRA, FLAG_NAMES, IMPUTED_EXT, _F, documentation_profile, feature_names,
                       feature_specs, naive_features)
from .impute import iterative_impute_within_hospital
from .e1 import doc_matrix_from, _keep_mask
from .riskmodel import DesignSpec, design_matrix, fit_logit, linpred

log = logging.getLogger("peerbench")


class Primary:
    def __init__(self, cfg, data):
        self.cfg, self.data, self.cm = cfg, data, data.cm
        self.ctx = build_ctx(self.cm, "core", cfg)
        self.risk = fit_risk(self.ctx)
        self.pt = point_analysis(self.ctx, risk=self.risk)
        self.H = self.ctx.H
        self.ks = list(cfg.clustering.ks_obscare)
        self.Dr7 = self.pt.D["robson"]


def _labels(D, ks, ms, method="pam"):
    k, tab, lab = partitions_for(D, ks, ms, method)
    return k, lab


def standard_row(P: Primary, sid, variant, D_E, D_Agg=None, D_M=None, flags_peers=None, note="", method="pam", bench_variant=None):
    cfg = P.cfg; ks = P.ks; ms = cfg.clustering.min_size
    kE, labE = _labels(D_E, ks, ms, method)
    lab3 = cluster(D_E, cfg.clustering.common_k, method, ms)
    row = dict(sid=sid, variant=variant, k_E=kE,
               ari_E_vs_primary_E_khat=ag.ari(labE, P.pt.labels["energy"]), ari_E_vs_primary_E_k3=ag.ari(lab3, P.pt.labels_k3["energy"]),
               spearman_D_vs_primary_E=ag.spearman_upper(D_E, P.pt.D["energy"]), rho_E_R7=ag.spearman_upper(D_E, P.Dr7),
               ari_E_R7_k3=ag.ari(lab3, P.pt.labels_k3["robson"]), note=note)
    if D_Agg is not None:
        kA, labA = _labels(D_Agg, ks, ms, method)
        lab3a = cluster(D_Agg, cfg.clustering.common_k, method, ms)
        row.update(ari_E_vs_Agg_khat=ag.ari(labE, labA), ari_E_vs_Agg_k3=ag.ari(lab3, lab3a),
                   rho_Agg_R7=ag.spearman_upper(D_Agg, P.Dr7), ari_Agg_R7_k3=ag.ari(lab3a, P.pt.labels_k3["robson"]))
        row["delta_rho"] = row["rho_E_R7"] - row["rho_Agg_R7"]
        row["delta_ari_k3"] = row["ari_E_R7_k3"] - row["ari_Agg_R7_k3"]
    # flag changes: variant E-PAM peers (and Agg peers) evaluated on the primary benchmark
    peers_E = peers_from_labels(labE)
    defs = {"E": peers_E}
    if D_Agg is not None:
        defs["Agg"] = peers_from_labels(labA)
    bench, _ = bench_with_peers(P.ctx, P.risk, defs) if bench_variant is None else bench_variant
    row["flag_changes_vs_primary_E"] = int((bench["E"]["flag"] != P.pt.bench["E-PAM"]["flag"]).sum())
    row["oe_shift_vs_primary_E"] = float(np.mean(np.abs(np.log(bench["E"]["oe"]) - np.log(P.pt.bench["E-PAM"]["oe"]))))
    if "Agg" in bench:
        row["flag_changes_E_vs_Agg_variant"] = int((bench["E"]["flag"] != bench["Agg"]["flag"]).sum())
    row["n_flagged_E"] = int((bench["E"]["flag"] != 0).sum())
    return row, labE


def light_distances(X, feats, hosp, H, cfg, names=("energy", "marginal", "agg"), C_override=None):
    emb = Embedder(feats).fit(X)
    at = AtomTable.from_frame(X, hosp, emb, H=H)
    ec = cfg.distances.energy
    out = {}
    if at.A > cfg.distances.subsample.max_atoms_exact:
        raise RuntimeError(f"{at.A} atoms exceeds the exact limit; coarsen BMI")
    if "energy" in names:
        out["energy"] = energy_from_sums(KernelSums(at.U, "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms).sums(at.C), at.n_h)[0]
    infos = build_feature_info(at.Xa, emb)
    if "marginal" in names:
        out["marginal"] = marginal_matrix(at.C, infos)
    if "agg" in names:
        out["agg"] = aggregate_matrix(aggregate_vectors(at.C, infos, "mean")[0])
    return out, at


def energy_subsampled(Z, hosp, H, m, reps, rng):
    """Section 2.7: m-subsamples per hospital, U-statistic energy averaged over reps, then sqrt."""
    Es = np.zeros((H, H)); sd = []
    for r in range(reps):
        idx = [rng.choice(np.flatnonzero(hosp == h), min(m, (hosp == h).sum()), replace=False) for h in range(H)]
        n = np.array([len(i) for i in idx], float)
        S = np.zeros((H, H))
        for i in range(H):
            for j in range(i, H):
                S[i, j] = S[j, i] = cdist(Z[idx[i]], Z[idx[j]]).sum()
        E = 2 * S / np.outer(n, n) - (np.diag(S) / (n * (n - 1)))[:, None] - (np.diag(S) / (n * (n - 1)))[None, :]
        np.fill_diagonal(E, 0); Es += E; sd.append(E)
    Em = Es / reps
    D = np.sqrt(np.maximum(Em, 0)); np.fill_diagonal(D, 0)
    return D, float(np.std(np.array(sd), axis=0).mean())


# ------------------------------------------------------------------------------------------------------------
def run_S(sid: str, P: Primary, rdir, B_small=0):
    cfg, cm, data = P.cfg, P.cm, P.data
    H = P.H; hosp = P.ctx.hosp; ms = cfg.clustering.min_size
    rows, extra_tables = [], {}
    pn = data.ps

    def agg_of(ctx): return ctx.pt_D["agg"]

    if sid == "S0":                                     # complete-case
        cm0 = cm.subset(~cm.core_missing)
        ctx0 = build_ctx(cm0, "core", cfg); pt0 = point_analysis(ctx0)
        row = dict(sid=sid, variant="complete-case (core)", n=len(cm0.y), k_E=pt0.k_hat["energy"],
                   ari_E_vs_primary_E_khat=ag.ari(pt0.labels["energy"], P.pt.labels["energy"]),
                   ari_E_vs_primary_E_k3=ag.ari(pt0.labels_k3["energy"], P.pt.labels_k3["energy"]),
                   spearman_D_vs_primary_E=ag.spearman_upper(pt0.D["energy"], P.pt.D["energy"]),
                   ari_E_vs_Agg_k3=ag.ari(pt0.labels_k3["energy"], pt0.labels_k3["agg"]),
                   rho_E_R7=ag.spearman_upper(pt0.D["energy"], pt0.D["robson"]), rho_Agg_R7=ag.spearman_upper(pt0.D["agg"], pt0.D["robson"]),
                   flag_changes_vs_primary_E=int((pt0.bench["E-PAM"]["flag"] != P.pt.bench["E-PAM"]["flag"]).sum()),
                   flag_changes_E_vs_Agg_variant=int((pt0.bench["E-PAM"]["flag"] != pt0.bench["Agg-PAM"]["flag"]).sum()),
                   note="records with any missing core value (before hot-deck) removed; cohort n is aggregated, not a patient list")
        row["delta_rho"] = row["rho_E_R7"] - row["rho_Agg_R7"]
        rows.append(row)

    elif sid == "S1":                                   # Core + flags (and Core minus presentation as a side row)
        for nm, label in (("coref", "Core+F"), ("core_minus_presentation", "Core minus presentation")):
            ctx = build_ctx(cm, nm, cfg)
            D = {k: v for k, v in compute_distances(ctx, ctx.at.C, ctx.r7_counts(), ["energy", "agg", "marginal"]).items()}
            r, _ = standard_row(P, sid, label, D["energy"], D["agg"], note=f"{ctx.at.A} atoms")
            rows.append(r)

    elif sid == "S10":
        rows, extra_tables = _s10(P, rdir, sid)
    elif sid == "S2":                                   # Extended with imputation == S10a
        r10, _ = _s10(P, rdir, sid)
        rows = [dict(r, sid="S2", variant="Extended (p=16), within-hospital MI M=5") for r in r10 if r["sid"] == "S10a"]

    elif sid == "S3":                                   # documentation profile
        Ddoc, names = doc_matrix_from(data.raw, _keep_mask(data.raw, cfg), hosp, H, cfg)
        kd, labd = _labels(Ddoc, P.ks, ms)
        lab3d = cluster(Ddoc, cfg.clustering.common_k, "pam", ms)
        r_, p_ = ag.mantel_exact(Ddoc, P.pt.D["energy"])
        r2, p2 = ag.mantel_exact(Ddoc, P.pt.D["agg"])
        rows.append(dict(sid=sid, variant="D_doc partitions vs case-mix", k_E=kd, n_doc_indicators=len(names),
                         ari_E_vs_primary_E_khat=ag.ari(labd, P.pt.labels["energy"]), ari_E_vs_primary_E_k3=ag.ari(lab3d, P.pt.labels_k3["energy"]),
                         ari_E_vs_Agg_k3=ag.ari(lab3d, P.pt.labels_k3["agg"]), rho_E_R7=ag.spearman_upper(Ddoc, P.Dr7),
                         spearman_D_vs_primary_E=r_, mantel_p_vs_E=p_, spearman_doc_vs_agg=r2, mantel_p_vs_agg=p2,
                         note="rows: D_doc vs case-mix distances; high Spearman = case-mix distance may reflect recording practice"))

    elif sid == "S4":                                   # years 2019-2020
        cm4 = cm.subset(np.isin(cm.year, [2019, 2020]))
        ctx4 = build_ctx(cm4, "core", cfg); pt4 = point_analysis(ctx4)
        row = dict(sid=sid, variant="2019-2020", n=len(cm4.y), k_E=pt4.k_hat["energy"],
                   ari_E_vs_primary_E_khat=ag.ari(pt4.labels["energy"], P.pt.labels["energy"]),
                   ari_E_vs_primary_E_k3=ag.ari(pt4.labels_k3["energy"], P.pt.labels_k3["energy"]),
                   spearman_D_vs_primary_E=ag.spearman_upper(pt4.D["energy"], P.pt.D["energy"]),
                   ari_E_vs_Agg_k3=ag.ari(pt4.labels_k3["energy"], pt4.labels_k3["agg"]),
                   rho_E_R7=ag.spearman_upper(pt4.D["energy"], pt4.D["robson"]), rho_Agg_R7=ag.spearman_upper(pt4.D["agg"], pt4.D["robson"]),
                   flag_changes_vs_primary_E=int((pt4.bench["E-PAM"]["flag"] != P.pt.bench["E-PAM"]["flag"]).sum()),
                   flag_changes_E_vs_Agg_variant=int((pt4.bench["E-PAM"]["flag"] != pt4.bench["Agg-PAM"]["flag"]).sum()),
                   note="all hospitals restricted to 2019-2020; full refit of risk model and benchmark")
        row["delta_rho"] = row["rho_E_R7"] - row["rho_Agg_R7"]
        rows.append(row)

    elif sid == "S5":                                   # MMD bandwidth
        ctx = P.ctx
        for f in cfg.distances.mmd.factors:
            nm = "mmd" if f == 1.0 else f"mmd_bw{f}"
            D = compute_distances(ctx, ctx.at.C, None, [nm])[nm]
            r, _ = standard_row(P, sid, f"MMD sigma x {f}", D, P.pt.D["agg"], note="E columns refer to the MMD matrix of this bandwidth")
            r["ari_vs_primary_mmd_khat"] = ag.ari(_labels(D, P.ks, ms)[1], P.pt.labels["mmd"])
            r["spearman_D_vs_primary_mmd"] = ag.spearman_upper(D, P.pt.D["mmd"])
            rows.append(r)

    elif sid == "S6":                                   # R10 as reference and for standardisation
        r10 = cm.r10; ok = ~np.isnan(r10)
        G = np.zeros((H, 10))
        for h in range(H):
            G[h] = np.bincount(r10[(hosp == h) & ok].astype(int) - 1, minlength=10)
        G = G[:, G.sum(axis=0) > 0]
        D10 = profile_matrix(G / G.sum(axis=1, keepdims=True))
        k10, lab10 = _labels(D10, P.ks, ms); lab10_3 = cluster(D10, 3, "pam", ms)
        row = dict(sid=sid, variant="R10 reference", k_R10=k10, rho_E_R10=ag.spearman_upper(P.pt.D["energy"], D10),
                   rho_Agg_R10=ag.spearman_upper(P.pt.D["agg"], D10), ari_E_R10_k3=ag.ari(P.pt.labels_k3["energy"], lab10_3),
                   ari_Agg_R10_k3=ag.ari(P.pt.labels_k3["agg"], lab10_3), spearman_D_R10_vs_D_R7=ag.spearman_upper(D10, P.Dr7),
                   ari_R10_vs_R7_k3=ag.ari(lab10_3, P.pt.labels_k3["robson"]))
        row["delta_rho"] = row["rho_E_R10"] - row["rho_Agg_R10"]
        rows.append(row)
        strata = np.where(r10 == 9, -1, r10 - 1 - (r10 > 9)).astype(float)
        inc = (~np.isnan(strata)) & (strata >= 0)
        s_idx = strata[inc].astype(int); S = 8
        s_map = {v: i for i, v in enumerate(sorted(set(s_idx)))}
        s_idx = np.array([s_map[v] for v in s_idx]); S = len(s_map)
        w = np.bincount(s_idx, minlength=S) / len(s_idx)
        sr = bm.robson_standardised(cm.y[inc], s_idx, hosp[inc], w, S)
        extra_tables["tableS6_sr_r10"] = pd.DataFrame([dict(hospital=pn[h], n=int((hosp == h).sum()), sr_r10=sr[h][0], sr_se=sr[h][1]) for h in range(H)])

    elif sid == "S7":                                   # average linkage
        out = {}
        for nm in ("energy", "agg", "marginal"):
            kk, lab = _labels(P.pt.D[nm], P.ks, ms, "average"); out[nm] = (kk, lab)
        r, _ = standard_row(P, sid, "average linkage (P2)", P.pt.D["energy"], P.pt.D["agg"], method="average")
        r["ari_avg_vs_pam_E_khat"] = ag.ari(out["energy"][1], P.pt.labels["energy"])
        r["ari_avg_vs_pam_Agg_khat"] = ag.ari(out["agg"][1], P.pt.labels["agg"])
        r["k_avg_E"], r["k_avg_Agg"], r["k_avg_M"] = out["energy"][0], out["agg"][0], out["marginal"][0]
        rows.append(r)

    elif sid == "S8":                                   # naive raw-column distance
        keep = _keep_mask(data.raw, cfg)
        Xn, feats = naive_features(data.raw, keep)
        emb = Embedder(feats).fit(Xn)
        Z = emb.transform(Xn)
        Dn, mcsd = energy_subsampled(Z, hosp, H, cfg.distances.subsample.m, cfg.distances.subsample.reps, np.random.default_rng(cfg.seed + 8))
        Ddoc, _ = doc_matrix_from(data.raw, keep, hosp, H, cfg)
        r, _ = standard_row(P, sid, "naive (all columns <99% missing)", Dn, P.pt.D["agg"], note=f"{len(feats)} naive features, q={Z.shape[1]}; subsampled m=3000 x10; MC SD of E {mcsd:.4f}")
        rn, pn_ = ag.mantel_exact(Dn, Ddoc); rc, pc_ = ag.mantel_exact(P.pt.D["energy"], Ddoc)
        r.update(mantel_r_naive_vs_doc=rn, mantel_p_naive_vs_doc=pn_, mantel_r_curated_vs_doc=rc, mantel_p_curated_vs_doc=pc_)
        rows.append(r)

    elif sid == "S9":                                   # full peer refit of the risk model
        spec = DesignSpec(); M, _ = design_matrix(cm.X, spec)
        y = cm.y; tau2 = P.pt.tau2
        out = {}
        for d in ("E-PAM", "Agg-PAM"):
            oe = np.full(H, np.nan); s = np.full(H, np.nan); skipped = 0
            for h in range(H):
                Pp = P.pt.peers[d][h]
                m = np.isin(hosp, Pp)
                if m.sum() < cfg.riskmodel.s9_min_peer_n:
                    skipped += 1; continue
                mod = fit_logit(M[m], y[m], cfg.riskmodel.tol, cfg.riskmodel.max_iter)
                p = expit(linpred(mod, M[hosp == h]))
                E = p.sum(); O = y[hosp == h].sum(); V = (p * (1 - p)).sum()
                oe[h] = O / E; s[h] = np.sqrt(V) / E
            zr = bm.z_re(oe, s, tau2); fl = bm.flags(np.nan_to_num(zr))
            out[d] = (oe, fl, skipped)
        base = P.pt.bench
        for d, (oe, fl, skipped) in out.items():
            ok = ~np.isnan(oe)
            rows.append(dict(sid=sid, variant=f"S9 full refit on {d} peers", n_skipped_lt2000=skipped,
                             flag_changes_vs_recalibration=int((fl[ok] != base[d]["flag"][ok]).sum()),
                             oe_shift_vs_recalibration=float(np.mean(np.abs(np.log(oe[ok]) - np.log(base[d]["oe"][ok])))),
                             n_flagged_refit=int((fl != 0).sum()), n_flagged_recal=int((base[d]["flag"] != 0).sum())))
    else:
        raise ValueError(sid)
    return rows, extra_tables


def _s10(P: Primary, rdir, sid):
    """S10a-d (and S2 = S10a): how blanks are treated, Extended feature set (methods_spec 12.2 item 2)."""
    cfg, cm, data = P.cfg, P.cm, P.data
    H = P.H; hosp = P.ctx.hosp
    pn = data.ps
    ext = feature_names("extended")
    X0 = cm.X[ext].copy()
    # per-hospital % missing of each imputed variable
    miss = pd.DataFrame([dict(hospital=pn[h], **{f"missing_pct_{v}": 100 * X0.loc[hosp == h, v].isna().mean() for v in IMPUTED_EXT}) for h in range(H)])
    # 'BMI invalid' counted as missing (already NaN)
    rows, tabs = [], {"tableS10_missingness": miss}
    M_imp = cfg.impute.iterative_m
    t = time.time()
    # S10a: M imputations, distance averaged
    onehot = ["presentation"]
    imps = iterative_impute_within_hospital(X0, hosp, M_imp, cfg.seed + 5, IMPUTED_EXT, onehot_cols=onehot,
                                            bounds={"bmi": tuple(cfg.features.bmi_bounds)}, binary_cols=["art", "no_prenatal"],
                                            round_cols={"bmi": 1.0})
    feats = feature_specs(ext)
    Ds = []
    for k, Xk in enumerate(imps):
        D, at = light_distances(Xk, feats, hosp, H, cfg, ("energy", "agg", "marginal"))
        Ds.append(D)
        log.info("S10a imputation %d: %d atoms (%.0fs)", k, at.A, time.time() - t)
    Dmean = {n: np.mean([d[n] for d in Ds], axis=0) for n in Ds[0]}
    results = {}
    r, lab = standard_row(P, "S10a", "within-hospital MI (M=5), distances averaged", Dmean["energy"], Dmean["agg"], note="Extended p=16; Core risk model used for flags to isolate the peer effect")
    r["sd_across_imputations_of_D"] = float(np.std([d["energy"][np.triu_indices(H, 1)] for d in Ds], axis=0).mean())
    rows.append(r); results["S10a"] = (Dmean["energy"], lab)
    # S10b: drop BMI, ART, no prenatal care
    b_names = feature_names("extended_no_imputed")
    Xb = cm.X[b_names]
    Db, _ = light_distances(Xb, feature_specs(b_names), hosp, H, cfg, ("energy", "agg", "marginal"))
    r, lab = standard_row(P, "S10b", "drop imputed variables (BMI, ART, no prenatal care)", Db["energy"], Db["agg"], note=f"p={len(b_names)}")
    rows.append(r); results["S10b"] = (Db["energy"], lab)
    # S10c: missing as information
    Xc = X0.copy()
    med = np.nanmedian(Xc["bmi"])
    Xc["bmi_missing"] = Xc["bmi"].isna().astype(float)
    Xc["bmi"] = np.round(Xc["bmi"].fillna(med))
    for v in ("art", "no_prenatal"):
        Xc[v] = Xc[v].fillna(2.0)
    fc = [(_F["art3"] if f == "art" else _F["no_prenatal3"] if f == "no_prenatal" else _F[f]) for f in ext] + [_F["bmi_missing"]]
    Xc["bmi"] = Xc["bmi"]
    Dc, _ = light_distances(Xc, fc, hosp, H, cfg, ("energy", "agg", "marginal"))
    r, lab = standard_row(P, "S10c", "missing as information (indicator / 'not recorded' level)", Dc["energy"], Dc["agg"], note="bmi_missing indicator + median fill; ART and no-prenatal get a 3rd level")
    rows.append(r); results["S10c"] = (Dc["energy"], lab)
    # S10d: complete-case on the Extended features
    ccm = ~X0[IMPUTED_EXT].isna().any(axis=1).to_numpy()
    Xd = X0[ccm].copy(); Xd["bmi"] = np.round(Xd["bmi"])
    Dd, atd = light_distances(Xd.reset_index(drop=True), feats, hosp[ccm], H, cfg, ("energy", "agg", "marginal"))
    r, lab = standard_row(P, "S10d", "complete-case (Extended)", Dd["energy"], Dd["agg"], note=f"cohort restricted to complete records; share kept {ccm.mean():.2f}")
    r["share_records_kept"] = float(ccm.mean())
    rows.append(r); results["S10d"] = (Dd["energy"], lab)
    # pairwise between S10 partitions and vs Core
    rowsA = []
    names = list(results)
    for a in names:
        rowsA.append(dict(a=a, b="Core (primary E-PAM)", ari=ag.ari(results[a][1], P.pt.labels["energy"]),
                          spearman_D=ag.spearman_upper(results[a][0], P.pt.D["energy"])))
        for b in names:
            if a < b:
                rowsA.append(dict(a=a, b=b, ari=ag.ari(results[a][1], results[b][1]), spearman_D=ag.spearman_upper(results[a][0], results[b][0])))
    tabs["tableS10_ari"] = pd.DataFrame(rowsA)
    mats = []
    for n, (D, lab) in results.items():
        for i in range(H):
            for j in range(i + 1, H):
                mats.append(dict(variant=n, a=pn[i], b=pn[j], D_energy=D[i, j]))
    tabs["tableS10_distances"] = pd.DataFrame(mats)
    labs = []
    for n, (D, lab) in results.items():
        for h in range(H):
            labs.append(dict(variant=n, hospital=pn[h], label=int(lab[h])))
    tabs["tableS10_partitions"] = pd.DataFrame(labs)
    log.info("S10 done in %.0fs", time.time() - t)
    return rows, tabs
