"""E5: which distances, descriptors and variables matter (methods_spec Section 12.1 and 12.2). Descriptive only."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import agreement as ag
from . import plotting as pl
from .analysis import bench_with_peers, compute_distances, partitions_for
from .clustering import cluster, peers_from_labels
from .distances._sums import KernelSums
from .distances.energy import energy_from_sums
from .distances.marginal import marginal_terms
from .features import IMPUTED_EXT, feature_names, feature_specs
from .impute import iterative_impute_within_hospital
from .runtime import save_table
from .sensitivity import light_distances

log = logging.getLogger("peerbench")
DIST_ORDER = ["energy", "energy_std", "mmd", "mmd_std", "mmd_ov0.5", "sliced", "sliced_std", "marginal", "ks", "hellinger", "tv", "agg", "agg_smd"]


def _load_raw(rdir):
    d = Path(rdir) / "tables" / "raw"
    frames = [pd.read_csv(f) for f in sorted(d.glob("semisynth_raw_E2*.csv")) if "_pilot" not in f.name]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def e5a(P, rdir, raw):
    cfg = P.cfg; ms = cfg.clustering.min_size
    rows = []
    pt = P.pt
    # E1 (+ extra point distances)
    from .analysis import POINT_EXTRA
    ctx = P.ctx
    for nm in DIST_ORDER:
        if nm not in pt.D:
            pt.D[nm] = compute_distances(ctx, ctx.at.C, ctx.r7_counts(), [nm])[nm]
        if nm not in pt.labels_k3 or nm not in pt.k_hat:
            k, tab, lab = partitions_for(pt.D[nm], P.ks, ms); pt.k_hat[nm], pt.labels[nm] = k, lab
            pt.labels_k3[nm] = cluster(pt.D[nm], 3, "pam", ms)
    cons = pd.read_csv(Path(rdir) / "tables" / "table5b_consensus.csv") if (Path(rdir) / "tables" / "table5b_consensus.csv").exists() else pd.DataFrame()
    uci = pd.read_csv(Path(rdir) / "tables" / "table10b_uci_kendall.csv") if (Path(rdir) / "tables" / "table10b_uci_kendall.csv").exists() else pd.DataFrame()
    for nm in DIST_ORDER:
        r = dict(distance=nm, rho_vs_R7=ag.spearman_upper(pt.D[nm], P.Dr7), ari_vs_R7_k3=ag.ari(pt.labels_k3[nm], pt.labels_k3["robson"]),
                 compute_time_s_E1=pt.timings.get(nm, np.nan))
        if len(cons) and nm in set(cons.distance):
            c = cons[cons.distance == nm].iloc[0]; r.update(boot_share_same_partition=c.share_same_partition, boot_pac=c.pac)
        if len(uci) and nm in set(uci.method):
            r["uci_kendall_vs_E"] = float(uci[uci.method == nm].kendall_tau_vs_energy.iloc[0])
        if len(raw):
            d = raw[(raw.method == nm) & (raw["kappa"] == 0.20) & (raw.n.astype(str) == "1000")]
            for scen in ("LOC", "SHP", "JNT", "MIX", "RARE"):
                x = d[(d.scenario == scen) & (d.artefact.fillna("") == "") & (d.H == 45) & (d.G == 4) & d.block.isin(["E2a", "E2e"])]
                if scen == "RARE":
                    x = raw[(raw.method == nm) & (raw.scenario == "RARE") & (raw.n.astype(str) == "1000") & (raw.kappa == 0.05)]
                if len(x):
                    r[f"e2_ari_{scen}"] = x.ari_oracle.mean()
            art = raw[(raw.method == nm) & (raw.block == "E2c")]
            if len(art):
                r["e2c_ari_mean"] = art.ari_oracle.mean(); r["e2c_artefact_capture"] = art.artefact_capture.mean()
                base = raw[(raw.method == nm) & (raw.block == "E2a") & (raw.kappa == 0.2) & (raw.n.astype(str) == "1000") & raw.scenario.isin(["LOC", "JNT"])]
                if len(base):
                    r["e2c_ari_drop_vs_clean"] = base.ari_oracle.mean() - art.ari_oracle.mean()
            allr = raw[(raw.method == nm) & raw.runtime_s.notna()]
            if len(allr):
                r["compute_time_s_E2"] = allr.runtime_s.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    rank_cols = [c for c in t.columns if c.startswith("e2_ari_") or c in ("rho_vs_R7", "ari_vs_R7_k3", "boot_share_same_partition", "uci_kendall_vs_E")]
    rank_cols_low = [c for c in ("e2c_ari_drop_vs_clean", "e2c_artefact_capture", "compute_time_s_E1") if c in t.columns]
    rk = pd.concat([t[c].rank(ascending=False) for c in rank_cols] + [t[c].rank(ascending=True) for c in rank_cols_low], axis=1)
    t["mean_rank"] = rk.mean(axis=1)
    t = t.sort_values("mean_rank")
    save_table(t, rdir, "tableE5a_distance_ranking")
    return t


def e5b(P, rdir, raw):
    pt = P.pt
    ladder = [("means", "agg"), ("means+SD", "meansd"), ("deciles", "deciles"), ("full marginals (M)", "marginal"), ("full joint (E)", "energy")]
    rows = []
    for lab, nm in ladder:
        r = dict(level=lab, distance=nm, ari_vs_E_k3=ag.ari(pt.labels_k3[nm], pt.labels_k3["energy"]), ari_vs_E_khat=ag.ari(pt.labels[nm], pt.labels["energy"]),
                 rho_vs_R7=ag.spearman_upper(pt.D[nm], P.Dr7), delta_rho_vs_R7_vs_E=ag.spearman_upper(pt.D[nm], P.Dr7) - ag.spearman_upper(pt.D["energy"], P.Dr7),
                 spearman_D_vs_E=ag.spearman_upper(pt.D[nm], pt.D["energy"]))
        if len(raw):
            for scen in ("LOC", "SHP", "JNT"):
                x = raw[(raw.method == nm) & (raw.scenario == scen) & (raw.kappa == 0.2) & (raw.n.astype(str) == "1000") & (raw.block == "E2a")]
                if len(x):
                    r[f"e2_ari_{scen}"] = x.ari_oracle.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    ecols = [c for c in t.columns if c.startswith("e2_ari_")]
    if ecols:
        eref = t[t.distance == "energy"][ecols].iloc[0]
        t["not_worse_than_E_by_gt_0.05_in_all_scenarios"] = [bool(((eref - t.loc[i, ecols]).dropna() <= 0.05).all()) for i in t.index]
        ok = t[t["not_worse_than_E_by_gt_0.05_in_all_scenarios"]]
        t["cheapest_ok"] = False
        if len(ok):
            t.loc[ok.index[0], "cheapest_ok"] = True
    save_table(t, rdir, "tableE5b_descriptor_ladder")
    return t


def _lovo_energy(ctx, C, scaling):
    emb = ctx.emb.with_scaling(scaling)
    ec = ctx.cfg.distances.energy
    n = C.sum(axis=1)
    full = energy_from_sums(KernelSums(emb.transform(ctx.at.Xa), "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms).sums(C), n)[0]
    out = {}
    for f in ctx.emb.features:
        out[f.name] = energy_from_sums(KernelSums(emb.transform(ctx.at.Xa, drop=(f.name,)), "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms).sums(C), n)[0]
    return full, out


def e5c(P, rdir, raw, data):
    cfg = P.cfg; ms = cfg.clustering.min_size; ctx = P.ctx; H = P.H; iu = np.triu_indices(H, 1)
    rows = []
    kinds = {f.name: ("numeric" if f.kind == "num" else "categorical") for f in ctx.emb.features}
    for scaling in ("gower", "std"):
        full, sub = _lovo_energy(ctx, ctx.at.C, scaling)
        kf, labf = partitions_for(full, P.ks, ms)[0::2]; l3f = cluster(full, 3, "pam", ms)
        for j, Dj in sub.items():
            kj, labj = partitions_for(Dj, P.ks, ms)[0::2]; l3j = cluster(Dj, 3, "pam", ms)
            peers = {"E": peers_from_labels(labj)}
            b, _ = bench_with_peers(ctx, P.risk, peers)
            rows.append(dict(analysis="LOVO", scaling=scaling, variable=j, kind=kinds[j], importance_1_minus_ratio=1 - Dj[iu].mean() / full[iu].mean(),
                             ari_vs_full_khat=ag.ari(labj, labf), ari_vs_full_k3=ag.ari(l3j, l3f),
                             delta_rho_R7_vs_full=ag.spearman_upper(Dj, P.Dr7) - ag.spearman_upper(full, P.Dr7),
                             flag_changes_vs_full=int((b["E"]["flag"] != bench_with_peers(ctx, P.risk, {"E": peers_from_labels(labf)})[0]["E"]["flag"]).sum())))
    # add-one-variable
    ext = feature_names("extended")
    X1 = iterative_impute_within_hospital(data.cm.X[ext].copy(), ctx.hosp, 1, cfg.seed + 9, IMPUTED_EXT, onehot_cols=["presentation"],
                                          bounds={"bmi": tuple(cfg.features.bmi_bounds)}, binary_cols=["art", "no_prenatal"], round_cols={"bmi": 1.0})[0]
    core = feature_names("core")
    Dc = P.pt.D["energy"]; labc3 = P.pt.labels_k3["energy"]
    for v in [n for n in ext if n not in core]:
        names = core + [v]
        D, _ = light_distances(X1[names], feature_specs(names), ctx.hosp, H, cfg, ("energy",))
        l3 = cluster(D["energy"], 3, "pam", ms)
        rows.append(dict(analysis="ADD_ONE", scaling="gower", variable=v, kind=("numeric" if v == "bmi" else "binary"),
                         importance_1_minus_ratio=D["energy"][iu].mean() / Dc[iu].mean() - 1, ari_vs_full_k3=ag.ari(l3, labc3),
                         delta_rho_R7_vs_full=ag.spearman_upper(D["energy"], P.Dr7) - ag.spearman_upper(Dc, P.Dr7)))
    t = pd.DataFrame(rows)
    save_table(t, rdir, "tableE5c_variable_usefulness")
    # per-variable marginal distance matrices (per hospital pair)
    terms = marginal_terms(ctx.at.C, ctx.infos)
    mt = []
    ps = data.ps
    for fi, T in zip(ctx.infos, terms):
        for i in range(H):
            for j in range(i + 1, H):
                mt.append(dict(variable=fi.name, a=ps[i], b=ps[j], d_marginal=T[i, j]))
    save_table(pd.DataFrame(mt), rdir, "tableE5c_marginal_distance_by_variable")
    order = data.order
    pl.fig_heatmaps({fi.name: T[np.ix_(order, order)] for fi, T in zip(ctx.infos, terms)}, [ps[i] for i in order], rdir / "figures" / "figE5c_marginal_heatmaps.pdf")
    # summarise by kind (categorical vs numeric) for each scaling
    s = t[t.analysis == "LOVO"].groupby(["scaling", "kind"])["importance_1_minus_ratio"].agg(["mean", "max", "count"]).reset_index()
    save_table(s, rdir, "tableE5c_lovo_by_kind")
    # E2 LOVO
    if len(raw) and "variable" in raw and raw["variable"].notna().any():
        lv = raw[raw.method == "lovo_energy"]
        g = lv.groupby(["scenario", "kappa", "n", "cat_scaling", "kind"])[["importance", "planted_share"]].mean().reset_index()
        save_table(g, rdir, "tableE5c_e2_lovo_by_kind")
        r = lv.drop_duplicates(["block", "cell", "rep", "cat_scaling"]).groupby(["scenario", "kappa", "n", "cat_scaling"])[["spearman_planted", "top_is_planted_top"]].mean().reset_index()
        save_table(r, rdir, "tableE5c_e2_lovo_planted_rank")
    return t


def e5d(P, rdir, raw):
    cfg = P.cfg; ms = cfg.clustering.min_size; ctx = P.ctx; pt = P.pt
    rows = []
    for fam, a, others in (("energy", "energy", ["energy_std"]), ("mmd", "mmd", ["mmd_std", "mmd_ov0.1", "mmd_ov0.5", "mmd_ov0.9"]), ("sliced", "sliced", ["sliced_std"])):
        for nm in [a] + others:
            if nm not in pt.D:
                pt.D[nm] = compute_distances(ctx, ctx.at.C, None, [nm])[nm]
            kk, labs = partitions_for(pt.D[nm], P.ks, ms)[0::2]
            l3 = cluster(pt.D[nm], 3, "pam", ms)
            ka, la = partitions_for(pt.D[a], P.ks, ms)[0::2]; l3a = cluster(pt.D[a], 3, "pam", ms)
            b, _ = bench_with_peers(ctx, P.risk, {"v": peers_from_labels(labs), "a": peers_from_labels(la)})
            rows.append(dict(family=fam, convention=nm, convention_label={"energy": "(a) Gower", "mmd": "(a) Gower", "sliced": "(a) Gower", "energy_std": "(b) standardised",
                             "mmd_std": "(b) standardised", "sliced_std": "(b) standardised"}.get(nm, f"(c) overlap lambda={nm[6:]}"),
                             k_hat=kk, ari_vs_a_khat=ag.ari(labs, la), ari_vs_a_k3=ag.ari(l3, l3a), rho_vs_R7=ag.spearman_upper(pt.D[nm], P.Dr7),
                             delta_rho_vs_Agg=ag.spearman_upper(pt.D[nm], P.Dr7) - ag.spearman_upper(pt.D["agg"], P.Dr7),
                             flag_changes_vs_a=int((b["v"]["flag"] != b["a"]["flag"]).sum()), spearman_D_vs_a=ag.spearman_upper(pt.D[nm], pt.D[a])))
    t = pd.DataFrame(rows)
    save_table(t, rdir, "tableE5d_categorical_scaling_E1")
    if len(raw):
        d = raw[raw.method.isin(["energy", "energy_std", "mmd", "mmd_std", "mmd_ov0.5", "sliced", "sliced_std", "marginal", "agg", "agg_smd"]) & raw.scenario.isin(["RARE", "LOC", "SHP", "JNT", "MIX"]) & (raw.block == "E2e")]
        if len(d):
            g = d.groupby(["scenario", "kappa", "n", "method"])["ari_oracle"].agg(["mean", "std", "count"]).reset_index()
            g["ci95"] = 1.96 * g["std"] / np.sqrt(g["count"])
            save_table(g.rename(columns={"mean": "ari_oracle_mean"}), rdir, "tableE5d_categorical_scaling_E2")
            # falsification check for RARE: (b) >= (a) + 0.1 at n >= 1000
            piv = g[g.scenario == "RARE"].pivot_table(index=["kappa", "n"], columns="method", values="mean").reset_index()
            if "energy_std" in piv and "energy" in piv:
                piv["std_minus_gower_energy"] = piv["energy_std"] - piv["energy"]
                if "mmd_std" in piv:
                    piv["std_minus_gower_mmd"] = piv["mmd_std"] - piv["mmd"]
                if "sliced_std" in piv:
                    piv["std_minus_gower_sw"] = piv["sliced_std"] - piv["sliced"]
                save_table(piv, rdir, "tableE5d_RARE_std_minus_gower")
    return t


def run_e5(P, rdir, data):
    raw = _load_raw(rdir)
    a = e5a(P, rdir, raw); b = e5b(P, rdir, raw); c = e5c(P, rdir, raw, data); d = e5d(P, rdir, raw)
    return a, b, c, d
