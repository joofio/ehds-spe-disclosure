"""Main-paper figures/tables (methods_spec 14.3) and the numbers file. Reads aggregate tables only."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from . import plotting as pl
from .plotting import MARKERS, OKABE

log = logging.getLogger("peerbench")
PKG_ORDER = ["FULL", "MIN", "MARG", "RFF", "RFF_R"]
PKG_LABEL = {"FULL": "PK-FULL", "MIN": "PK-MIN", "MARG": "PK-MARG", "RFF": "PK-RFF", "RFF_R": "PK-RFF+R"}
PKG_COL = dict(zip(PKG_ORDER, [OKABE[0], OKABE[1], OKABE[2], OKABE[3], OKABE[5]]))
KPI_LABEL = {"K1": "K1 CS", "K2": "K2 instrumental", "K3": "K3 induction", "K4": "K4 pre-labour CS"}
M = dict(ari=0.8, spearman_D=0.9, sr_pp=0.5, log_oe=0.02, rank_rho=0.9)


class Numbers:
    """Registry of every number quoted in the paper text: (key, text, point, lo, hi, source)."""

    def __init__(self):
        self.rows = []

    def add(self, key, desc, val, lo=None, hi=None, src=""):
        self.rows.append(dict(key=key, description=desc, value=val, lo=lo, hi=hi, source=src))

    def write(self, path: Path, header: str):
        L = [header, "", "| key | description | value | 95% interval | source |", "|---|---|---|---|---|"]
        for r in self.rows:
            v = "n/a" if r["value"] is None or (isinstance(r["value"], float) and not np.isfinite(r["value"])) else (f"{r['value']:.4g}" if isinstance(r["value"], (float, np.floating)) else str(r["value"]))
            ci = "" if r["lo"] is None or not np.isfinite(r["lo"]) else f"[{r['lo']:.4g}, {r['hi']:.4g}]"
            L.append(f"| {r['key']} | {r['description']} | {v} | {ci} | {r['source']} |")
        path.write_text("\n".join(L) + "\n")


def _read(rdir: Path, name: str, fallback: Path | None = None):
    for d in (rdir, fallback):
        if d is not None and (d / "tables" / f"{name}.csv").exists():
            return pd.read_csv(d / "tables" / f"{name}.csv")
    return None


def _band(g, col):
    x = g[col].to_numpy(float)
    return np.nanmean(x), np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)


def _save_tab(df: pd.DataFrame, path: Path, caption: str = ""):
    from .runtime import latex
    df.to_csv(path.with_suffix(".csv"), index=False)
    latex(df, path.with_suffix(".tex"))


# ======================================================================================================
def worst(df, kpi_col="kpi", by=("package", "kpi")):
    """Worst case over the fixed k in {2,3,4} (peer criteria are repeated per KPI row; they do not depend on the KPI)."""
    agg = dict(ari=("ari", "min"), spearman_D=("spearman_D", "min"), sr_max_pp=("sr_max_pp", "max"), logoe_max=("logoe_max", "max"),
               flag_diff=("flag_diff", "max"), rank_rho=("rank_rho", "min"), equivalent=("equivalent", "all"), n_active=("n_active", "min"))
    return df.groupby(list(by)).agg(**agg).reset_index()


def recompute_equivalence(d):
    """Equivalence from the stored metrics (NaN rank rho counts as met only when the O/E values themselves agree within the margin)."""
    if d is None or "ari" not in d:
        return d
    d = d.copy()
    H = d["dataset"].map(lambda x: 24 if str(x).startswith("gen") else (4 if x == "uci" else 9))
    fmax = np.where(d["dataset"].astype(str).str.startswith("gen"), 1, 1)
    rr = d["rank_rho"].where(d["rank_rho"].notna(), np.where(d["logoe_max"] <= M["log_oe"], 1.0, 0.0))
    ok = (d["spearman_D"] >= M["spearman_D"]) & (d["sr_max_pp"] <= M["sr_pp"]) & (d["logoe_max"] <= M["log_oe"]) & (d["flag_diff"] <= fmax) & (rr >= M["rank_rho"])
    ok &= (d["ari"].fillna(1.0) >= M["ari"]) | (d["k"] == 0)
    d["equivalent"] = ok
    return d


def build(cfg, rdir: Path):
    pdir = rdir / "paper"; sdir = rdir / "supplementary"
    pdir.mkdir(parents=True, exist_ok=True); sdir.mkdir(parents=True, exist_ok=True)
    full = Path(cfg.path("results_dir"))
    N = Numbers()
    f1 = _read(rdir, "tableF1_fidelity_raw"); f2 = _read(rdir, "tableF2_utility_raw")
    nk = _read(rdir, "tableF2_nkpis_raw"); op = _read(rdir, "tableF2_opublic_raw"); hosp = _read(rdir, "tableF2_hospital_raw")
    f3s = _read(rdir, "tableF3_structure"); f3p = _read(rdir, "tableF3_pooled"); f3d = _read(rdir, "tableF3_differencing"); f3m = _read(rdir, "tableF3_mia")
    f4 = _read(rdir, "tableF4_comm"); f0 = _read(rdir, "tableF0_kpis")
    e5b = _read(rdir, "tableE5b_descriptor_ladder", full); s10 = _read(rdir, "tableS10_ari", full); s10m = _read(rdir, "tableS_S10", full)

    f1 = recompute_equivalence(f1); f2 = recompute_equivalence(f2)
    pl.fig_sharing_schematic(pdir / "fig1_schematic.pdf")
    if f0 is not None:
        tab1(f0, pdir, N)
    if f1 is not None:
        tab2_fig2(f1, pdir, sdir, N)
    if f2 is not None:
        fig3_tab3(f2, nk, op, hosp, f3m, pdir, sdir, N, cfg)
    if f3m is not None:
        fig4(f3s, f3p, f3d, f3m, pdir, sdir, N)
    fig5_tab4(f1, f2, f4, e5b, s10, s10m, pdir, sdir, N)
    N.write(pdir / "RESULTS_SUMMARY.md",
            "# Results summary (generated by scripts/make_paper.py)\n\nEvery number below is read from an aggregate table under results/ (column named in the last field). "
            "Intervals: percentile intervals across independent DP draws (or generator replicates); deterministic non-DP comparisons on the real cohort are point values.")
    log.info("paper outputs written to %s", pdir)


# ----- Table 1 ---------------------------------------------------------------------------------------
def tab1(f0, pdir, N):
    d = f0.copy()
    out = pd.DataFrame({"Hospital": d.hospital, "n": d.n})
    for k in ("K1", "K2", "K3", "K4"):
        out[f"{k} den"] = d[f"{k}_den"]
        out[f"{k} % (95% CI)"] = [("--" if not np.isfinite(p) else f"{p:.1f} ({lo:.1f}-{hi:.1f})") for p, lo, hi in zip(d[f"{k}_pct"], d[f"{k}_lo"], d[f"{k}_hi"])]
    _save_tab(out, pdir / "tab1_cohort_kpis")
    allr = d[d.hospital == "All"].iloc[0]
    for k in ("K1", "K2", "K3", "K4"):
        N.add(f"cohort.{k}.pct", f"pooled {KPI_LABEL[k]} rate (%)", float(allr[f"{k}_pct"]), float(allr[f"{k}_lo"]), float(allr[f"{k}_hi"]), "tableF0_kpis.csv:" + f"{k}_pct")
        N.add(f"cohort.{k}.den", f"pooled {k} denominator", int(allr[f"{k}_den"]), src=f"tableF0_kpis.csv:{k}_den")
    for k in ("K3", "K4"):
        z = d[(d.hospital != "All") & (d[f"{k}_den"] == 0)].hospital.tolist()
        N.add(f"cohort.{k}.excluded", f"hospital(s) with no recorded onset (excluded from {k})", ",".join(z), src="tableF0_kpis.csv")
    N.add("cohort.N", "pooled cohort size", int(allr.n), src="tableF0_kpis.csv:n")


# ----- R1: Table 2 + Figure 2 ------------------------------------------------------------------------
def tab2_fig2(f1, pdir, sdir, N):
    ob = f1[(f1.dataset == "obscare")]
    nd = ob[(ob.release == "nondp") & (ob.reference == "G0")]
    tot = worst(nd)
    gm = worst(ob[(ob.release == "nondp") & (ob.reference == "Gm")])
    gap = worst(ob[ob.release == "estimand_gap"]) if (ob.release == "estimand_gap").any() else None
    t = tot.copy(); t["package"] = pd.Categorical(t.package, PKG_ORDER, ordered=True); t = t.sort_values(["package", "kpi"])
    g = gm.set_index(["package", "kpi"])
    out = pd.DataFrame({"Summary": [PKG_LABEL[p] for p in t.package], "KPI": [KPI_LABEL[k] for k in t.kpi],
                        "ARI (min k)": t.ari, "Spearman D": t.spearman_D, "max |dSR| (pp)": t.sr_max_pp, "max |dlogO/E|": t.logoe_max,
                        "flag diff (max)": t.flag_diff, "rank rho (min)": t.rank_rho,
                        "within margins": np.where(t.equivalent, "yes", "no"),
                        "sharing loss max |dlogO/E|": [g.loc[(p, k), "logoe_max"] if (p, k) in g.index else np.nan for p, k in zip(t.package, t.kpi)]})
    _save_tab(out, pdir / "tab2_fidelity")
    for name, d in (("sharing_loss_vs_Gm", gm), ("estimand_gap_Gm_vs_G0", gap)):
        if d is not None:
            d.to_csv(sdir / f"tabS_fidelity_{name}.csv", index=False)
    # other datasets
    for dsn, d in f1[f1.dataset != "obscare"].groupby("dataset"):
        d.to_csv(sdir / f"tabS_F1_{dsn}.csv", index=False)
    # suppression baselines
    sup = ob[ob.release.str.startswith("supp")]
    if len(sup):
        worst(sup, by=("release", "kpi")).to_csv(sdir / "tabS_F1_suppression_baseline.csv", index=False)
    for _, r in tot.iterrows():
        for col, lab in (("ari", "ARI (min over k)"), ("sr_max_pp", "max |dSR| (pp)"), ("logoe_max", "max |dlogO/E|"), ("flag_diff", "flag differences (max over k)"),
                         ("rank_rho", "rank Spearman (min over k)"), ("spearman_D", "Spearman of distances (min over k)")):
            N.add(f"R1.{r.package}.{r.kpi}.{col}", f"{PKG_LABEL[r.package]} vs G0, {KPI_LABEL[r.kpi]}: {lab}", float(r[col]), src=f"tableF1_fidelity_raw.csv:{col} (obscare, nondp, G0)")
        N.add(f"R1.{r.package}.{r.kpi}.equivalent", f"{PKG_LABEL[r.package]} within all margins, {r.kpi}", bool(r.equivalent), src="tableF1_fidelity_raw.csv:equivalent")
    # figure 2
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    metrics = [("sr_max_pp", "max |dSR| (pp)", M["sr_pp"], True), ("logoe_max", "max |dlog O/E|", M["log_oe"], True),
               ("flag_diff", "flag differences", 1, False), ("rank_rho", "rank Spearman", M["rank_rho"], False)]
    ypos = {p: i for i, p in enumerate(PKG_ORDER[::-1])}
    for ax, (col, lab, marg, lg) in zip(axs, metrics):
        for j, k in enumerate(("K1", "K2", "K3", "K4")):
            d = tot[tot.kpi == k]
            ax.scatter([max(v, 1e-5) if lg else v for v in d[col]], [ypos[p] + (j - 1.5) * 0.13 for p in d.package], c=OKABE[j], marker=MARKERS[j], s=22,
                       edgecolor="k", linewidth=0.4, label=KPI_LABEL[k], zorder=3)
        ax.axvline(marg, color="#666666", ls="--", lw=0.8, zorder=1)
        if lg:
            ax.set_xscale("log")
        ax.set_xlabel(lab)
    axs[0].set_yticks(range(len(PKG_ORDER))); axs[0].set_yticklabels([PKG_LABEL[p] for p in PKG_ORDER[::-1]])
    axs[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, fontsize=6)
    for a, s in zip(axs, "abcd"):
        a.text(-0.02, 1.02, s, transform=a.transAxes, fontweight="bold", va="bottom", ha="right")
    fig.tight_layout()
    pl._save(fig, pdir / "fig2_fidelity.pdf")


# ----- R2: Figure 3 + Table 3 ------------------------------------------------------------------------
def _per_eps(d, col):
    rows = []
    for (pk, e), g in d.groupby(["package", "eps"]):
        m, lo, hi = _band(g, col)
        rows.append(dict(package=pk, eps=e, mean=m, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def eps_star(d, mask_fn, share=0.9):
    """Smallest eps in the grid at which the share of draws satisfying the criterion is >= share (and stays so)."""
    ok = []
    for e, g in d.groupby("eps"):
        ok.append((e, float(mask_fn(g).mean())))
    ok = sorted(ok)
    for i, (e, s) in enumerate(ok):
        if all(x[1] >= share for x in ok[i:]):
            return e
    return np.inf


def fig3_tab3(f2, nk, op, hosp, f3m, pdir, sdir, N, cfg):
    ob = f2[f2.dataset == "obscare"] if (f2.dataset == "obscare").any() else f2
    k3 = ob[(ob.k == 3)]
    gm = k3[k3.reference == "Gm"]; g0 = k3[k3.reference == "G0"]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    def lines(ax, d, col, ylab, marg=None, lg=False, kpi=None):
        dd = d[d.kpi == kpi] if kpi else d
        for p in PKG_ORDER:
            e = _per_eps(dd[dd.package == p], col)
            if e.empty:
                continue
            e = e.sort_values("eps")
            ax.plot(e.eps, e["mean"], marker=MARKERS[PKG_ORDER.index(p)], ms=3.5, lw=1.1, color=PKG_COL[p], label=PKG_LABEL[p])
            ax.fill_between(e.eps, e.lo, e.hi, color=PKG_COL[p], alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_xlabel("epsilon (total, per hospital)"); ax.set_ylabel(ylab)
        if lg:
            ax.set_yscale("log")
        if marg is not None:
            ax.axhline(marg, color="#666666", ls="--", lw=0.8)
    lines(axs[0, 0], gm, "ari", "ARI vs pooled (k=3)", M["ari"], kpi="K1")
    lines(axs[0, 1], gm, "logoe_max", "max |dlog O/E| (K1, k=3)", M["log_oe"], True, "K1")
    lines(axs[0, 2], gm, "flag_diff", "flag differences (K1, k=3)", 1, kpi="K1")
    axs[0, 0].legend(frameon=False, fontsize=6, loc="lower right")
    # (d) utility vs number of KPIs
    ax = axs[1, 0]
    if nk is not None and len(nk):
        d = nk[(nk.k == 3) & (nk.kpi == "K1")]
        for col, lab, c in (("logoe_max", "max |dlog O/E|", OKABE[0]),):
            xs, ms, los, his = [], [], [], []
            for n_, g in d.groupby("n_kpis"):
                m, lo, hi = _band(g, col); xs.append(n_); ms.append(m); los.append(lo); his.append(hi)
            ax.errorbar(xs, ms, yerr=[np.array(ms) - np.array(los), np.array(his) - np.array(ms)], marker="o", ms=4, color=c, capsize=2, lw=1)
        ax.axhline(M["log_oe"], color="#666666", ls="--", lw=0.8)
        ax.set_xticks(sorted(d.n_kpis.unique()))
    ax.set_xlabel("KPIs shared (PK-FULL, eps = 1)"); ax.set_ylabel("max |dlog O/E| for K1")
    # (e) small-hospital effect
    ax = axs[1, 1]
    if hosp is not None and len(hosp):
        h = hosp[(hosp.dataset == "obscare") & (hosp.package == "FULL")] if (hosp.dataset == "obscare").any() else hosp[hosp.package == "FULL"]
        for i, (e, g) in enumerate(h.groupby("eps")):
            if e in (0.5, 1.0, 5.0):
                ax.scatter(g.n, g.abs_dlog_oe_k3_mean, s=16, color=OKABE[[0.5, 1.0, 5.0].index(e)], marker=MARKERS[[0.5, 1.0, 5.0].index(e)], edgecolor="k", linewidth=0.3, label=f"eps={e:g}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.legend(frameon=False, fontsize=6)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel("hospital size n_h"); ax.set_ylabel("mean |dlog O/E| (K1, PK-FULL)")
    # (f) O_h public vs protected
    ax = axs[1, 2]
    if op is not None and len(op):
        d = op[(op.k == 3) & (op.kpi == "K1")]
        for i, v in enumerate(("protected", "O_public")):
            e = _per_eps(d[d.variant == v].assign(package="FULL"), "logoe_max").sort_values("eps")
            ax.plot(e.eps, e["mean"], marker=MARKERS[i], ms=3.5, color=OKABE[i], label={"protected": "O_h protected", "O_public": "O_h public"}[v])
            ax.fill_between(e.eps, e.lo, e.hi, color=OKABE[i], alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(M["log_oe"], color="#666666", ls="--", lw=0.8); ax.legend(frameon=False, fontsize=6)
    ax.set_xlabel("epsilon"); ax.set_ylabel("max |dlog O/E| (K1, PK-FULL)")
    for a, s in zip(axs.ravel(), "abcdef"):
        a.text(-0.02, 1.02, s, transform=a.transAxes, fontweight="bold", va="bottom", ha="right")
    fig.tight_layout()
    pl._save(fig, pdir / "fig3_utility_vs_epsilon.pdf")

    # ---- Table 3 and numbers
    rows = []
    e1 = float(cfg.sharing.eps_default)
    for p in PKG_ORDER:
        for k in ("K1", "K2", "K3", "K4"):
            d = gm[(gm.package == p) & (gm.kpi == k)]
            d0 = g0[(g0.package == p) & (g0.kpi == k)]
            if d.empty:
                continue
            at1 = d[d.eps == e1] if (d.eps == e1).any() else d.iloc[:0]
            peers_eps = eps_star(d, lambda g: g.ari >= M["ari"])
            flags_eps = eps_star(d, lambda g: (g.flag_diff <= 1) & (g.rank_rho >= M["rank_rho"]))
            r = dict(Summary=PKG_LABEL[p], KPI=KPI_LABEL[k], eps_peers=peers_eps, eps_flags=flags_eps)
            if len(at1):
                for col, nm in (("ari", "ARI"), ("logoe_max", "max |dlogO/E|"), ("flag_diff", "flag diff"), ("rank_rho", "rank rho"), ("sr_max_pp", "max |dSR| pp")):
                    m, lo, hi = _band(at1, col); r[f"{nm} @eps=1"] = f"{m:.3g} [{lo:.3g}, {hi:.3g}]"
                    N.add(f"R2.{p}.{k}.{col}.eps1", f"{PKG_LABEL[p]} {k} at eps=1 vs same-method pooled, k=3: {nm}", m, lo, hi, f"tableF2_utility_raw.csv:{col} (obscare, k=3, Gm, eps=1)")
                if len(d0[d0.eps == e1]):
                    m, lo, hi = _band(d0[d0.eps == e1], "logoe_max")
                    N.add(f"R2.{p}.{k}.logoe.eps1.vsG0", f"{PKG_LABEL[p]} {k} eps=1 vs G0, k=3: max |dlog O/E|", m, lo, hi, "tableF2_utility_raw.csv:logoe_max (G0)")
            N.add(f"R2.{p}.{k}.eps_peers", f"{PKG_LABEL[p]} smallest eps preserving peers (ARI>=0.8 in >=90% draws, vs same-method pooled, k=3)", peers_eps, src="tableF2_utility_raw.csv:ari")
            N.add(f"R2.{p}.{k}.eps_flags", f"{PKG_LABEL[p]} smallest eps preserving flags and ranks ({k}; <=1 flag difference and rank rho>=0.9 in >=90% draws)", flags_eps, src="tableF2_utility_raw.csv:flag_diff,rank_rho")
            rows.append(r)
    t3 = pd.DataFrame(rows)
    t3.to_csv(sdir / "tabS_F2_eps_star_all.csv", index=False)
    # main table 3: PK-FULL and PK-RFF+R etc. at KPI K1 plus attack summary rows
    main = t3[t3.KPI == KPI_LABEL["K1"]].copy()
    att = []
    if f3m is not None:
        m1 = f3m[(f3m.dataset == "obscare")] if (f3m.dataset == "obscare").any() else f3m
        for mech_, g in m1.groupby("mechanism"):
            if "suppression" in mech_:
                continue
            nd = g[~np.isfinite(g.eps_total.astype(float))]
            d1 = g[g.eps_total.astype(float) == e1]
            att.append(dict(Mechanism=mech_, auc_nondp=float(nd.auc.iloc[0]) if len(nd) else np.nan, auc_eps1=float(d1.auc.iloc[0]) if len(d1) else np.nan,
                            eps_hat_eps1=float(d1.eps_hat.iloc[0]) if len(d1) else np.nan, eps_part_eps1=float(d1.eps_part.iloc[0]) if len(d1) else np.nan))
    _save_tab(main, pdir / "tab3_privacy_utility")
    if att:
        pd.DataFrame(att).to_csv(sdir / "tabS_F3_attack_summary.csv", index=False)
    # supplementary: n_kpis, O public, per-dataset copies
    if nk is not None and len(nk):
        s = nk[nk.k == 3].groupby(["kpi", "n_kpis"]).agg(logoe_max=("logoe_max", "mean"), flag_diff=("flag_diff", "mean"), rank_rho=("rank_rho", "mean")).reset_index()
        s.to_csv(sdir / "tabS_F2_nkpis.csv", index=False)
        d = nk[(nk.k == 3) & (nk.kpi == "K1")]
        for n_, g in d.groupby("n_kpis"):
            m, lo, hi = _band(g, "logoe_max")
            N.add(f"R2.nkpis.{n_}.K1.logoe", f"PK-FULL eps=1, {n_} KPI(s) shared: K1 max |dlog O/E| (k=3)", m, lo, hi, "tableF2_nkpis_raw.csv:logoe_max")
    if op is not None and len(op):
        for v, g in op[(op.k == 3) & (op.kpi == "K1") & (op.eps == e1)].groupby("variant"):
            m, lo, hi = _band(g, "logoe_max")
            N.add(f"R2.opublic.{v}", f"PK-FULL eps=1 K1 max |dlog O/E| with O_h {v}", m, lo, hi, "tableF2_opublic_raw.csv:logoe_max")
    if hosp is not None and len(hosp):
        h = hosp[(hosp.package == "FULL") & (hosp.eps == e1)]
        if len(h):
            h = h[h.dataset == "obscare"] if (h.dataset == "obscare").any() else h
            sm = h.sort_values("n").iloc[0]; lg = h.sort_values("n").iloc[-1]
            N.add("R2.small.smallest_hospital.err", f"smallest hospital ({sm.hospital}, n={int(sm.n)}) mean |dlog O/E| K1 at eps=1", float(sm.abs_dlog_oe_k3_mean), src="tableF2_hospital_raw.csv")
            N.add("R2.small.largest_hospital.err", f"largest hospital ({lg.hospital}, n={int(lg.n)}) mean |dlog O/E| K1 at eps=1", float(lg.abs_dlog_oe_k3_mean), src="tableF2_hospital_raw.csv")
    f2.groupby(["dataset", "package", "eps", "k", "kpi", "reference"]).agg(
        ari=("ari", "mean"), spearman_D=("spearman_D", "mean"), sr_max_pp=("sr_max_pp", "mean"), logoe_max=("logoe_max", "mean"),
        flag_diff=("flag_diff", "mean"), rank_rho=("rank_rho", "mean"), p_equivalent=("equivalent", "mean")).reset_index().to_csv(sdir / "tabS_F2_utility_all.csv", index=False)


# ----- R2: Figure 4 -----------------------------------------------------------------------------------
def fig4(f3s, f3p, f3d, f3m, pdir, sdir, N):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    m = f3m[f3m.dataset == "obscare"] if (f3m.dataset == "obscare").any() else f3m
    ax = axs[0]
    for i, (mech_, g) in enumerate([(a, b) for a, b in m.groupby("mechanism") if "suppression" not in a]):
        g = g[np.isfinite(g.eps_total.astype(float))].sort_values("eps_part")
        ax.plot(g.eps_part, g.eps_hat, marker=MARKERS[i], color=OKABE[i], lw=1, ms=4, label=mech_)
        for _, r in g.iterrows():
            N.add(f"R2.mia.{mech_.split()[0]}.eps{r.eps_total:g}", f"MIA empirical eps-hat, {mech_}, total eps {r.eps_total:g} (nominal part eps {r.eps_part:.3g}); AUC {r.auc:.3f}",
                  float(r.eps_hat), src="tableF3_mia.csv:eps_hat")
    xs = np.logspace(-2, 1.2, 20); ax.plot(xs, xs, color="#666666", ls="--", lw=0.8, label="nominal")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.05); ax.set_xlabel("nominal epsilon of the part"); ax.set_ylabel("empirical epsilon (lower bound)")
    ax.legend(frameon=False, fontsize=5.5)
    ax = axs[1]
    for i, (mech_, g) in enumerate([(a, b) for a, b in m.groupby("mechanism") if "suppression" not in a]):
        g2 = g.copy(); g2["x"] = g2.eps_total.astype(float)
        fin = g2[np.isfinite(g2.x)].sort_values("x")
        ax.plot(fin.x, fin.auc, marker=MARKERS[i], color=OKABE[i], lw=1, ms=4, label=mech_)
        inf = g2[~np.isfinite(g2.x)]
        if len(inf):
            ax.scatter([fin.x.max() * 2.5], inf.auc, marker=MARKERS[i], color=OKABE[i], s=30, edgecolor="k", linewidth=0.5)
            N.add(f"R2.mia.{mech_.split()[0]}.nondp.auc", f"MIA AUC without DP, {mech_}", float(inf.auc.iloc[0]), src="tableF3_mia.csv:auc")
    ax.axhline(0.5, color="#666666", ls="--", lw=0.8); ax.set_xscale("log"); ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("total epsilon (rightmost point: no DP)"); ax.set_ylabel("attack AUC")
    ax = axs[2]
    labs, vals, cols = [], [], []
    if f3s is not None and len(f3s):
        s = f3s[f3s.dataset == "obscare"] if (f3s.dataset == "obscare").any() else f3s
        for col, lab in (("share_unique_full", "unique in\nfull lattice"), ("share_lt10_full", "cell < 10\n(full)"), ("share_lt10_coarse", "cell < 10\n(coarse)"),
                         ("share_homogeneous_small", "outcome\nrevealed")):
            labs.append(lab); vals.append((s[col].mean(), s[col].min(), s[col].max()))
            N.add(f"R2.disc.{col}", f"{lab.replace(chr(10), ' ')}: mean share of patients across hospitals (min-max in interval)", float(s[col].mean()), float(s[col].min()), float(s[col].max()), f"tableF3_structure.csv:{col}")
    if f3d is not None and len(f3d):
        d = f3d[f3d.dataset == "obscare"] if (f3d.dataset == "obscare").any() else f3d
        for _, r in d.iterrows():
            labs.append(f"differencing\nk_s={int(r.k_s)}"); vals.append((r.share_patients_recovered, r.share_patients_recovered, r.share_patients_recovered))
            N.add(f"R2.diff.ks{int(r.k_s)}", f"share of patients in sub-threshold cells recovered by differencing, k_s={int(r.k_s)}", float(r.share_patients_recovered), src="tableF3_differencing.csv:share_patients_recovered")
    if labs:
        x = np.arange(len(labs)); v = np.array(vals)
        ax.bar(x, v[:, 0], color=OKABE[2], edgecolor="k", linewidth=0.5)
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="k", capsize=2, lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=5.5, rotation=60, ha="right"); ax.set_ylabel("share of patients")
        ax.set_yscale("symlog", linthresh=1e-3)
    sup = m[m.mechanism.str.contains("suppression")]
    for _, r in sup.iterrows():
        N.add(f"R2.suppr.{r.mechanism}", f"membership AUC under {r.mechanism}", float(r.auc), src="tableF3_mia.csv:auc")
    for a, s_ in zip(axs, "abc"):
        a.text(-0.02, 1.02, s_, transform=a.transAxes, fontweight="bold", va="bottom", ha="right")
    fig.tight_layout()
    pl._save(fig, pdir / "fig4_disclosure.pdf")
    if f3p is not None and len(f3p):
        N.add("R2.disc.pooled_unique", "share of patients whose full atom key is unique across all hospitals", float(f3p.pooled_unique_share.iloc[0]), src="tableF3_pooled.csv")
    f3s.to_csv(sdir / "tabS_F3_structure_by_hospital.csv", index=False) if f3s is not None else None
    f3d.to_csv(sdir / "tabS_F3_differencing.csv", index=False) if f3d is not None else None
    f3m.to_csv(sdir / "tabS_F3_mia_all.csv", index=False)


# ----- R3: Figure 5 + Table 4 ------------------------------------------------------------------------
def s10_series(s10m):
    """S10 agreement with the primary Core partition at the FIXED k = 3 (headline) and at each partition's own k-hat."""
    return pd.DataFrame({"sid": s10m["sid"], "ari_k3": s10m["ari_E_vs_primary_E_k3"], "ari_khat": s10m["ari_E_vs_primary_E_khat"]})


def fig5_tab4(f1, f2, f4, e5b, s10, s10m, pdir, sdir, N):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    gen = None
    if f2 is not None and f2["dataset"].astype(str).str.startswith("gen").any():
        gen = f2[f2.dataset.astype(str).str.startswith("gen") & (f2.k == 4)]
    xs = np.arange(len(PKG_ORDER))
    if gen is not None and "ari_truth" in gen:
        for j, (lab, e) in enumerate((("eps=1", 1.0), ("eps=10", 10.0))):
            ys, lo, hi = [], [], []
            for p in PKG_ORDER:
                g = gen[(gen.package == p) & (gen.eps == e) & (gen.kpi == "K1") & (gen.reference == "G0")]
                m, l, h = _band(g, "ari_truth") if len(g) else (np.nan,) * 3
                ys.append(m); lo.append(l); hi.append(h)
                if len(g):
                    N.add(f"R3.gen.{p}.{lab}.ari_truth", f"generator, {PKG_LABEL[p]} at {lab}: ARI vs planted groups (k=4)", m, l, h, "tableF2_utility_raw.csv:ari_truth (gen*, k=4)")
            ax.errorbar(xs + (j - 0.5) * 0.15, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt=MARKERS[j], color=OKABE[j], capsize=2, ms=4, label=lab)
    if f1 is not None and f1["dataset"].astype(str).str.startswith("gen").any():
        g1 = f1[f1.dataset.astype(str).str.startswith("gen") & (f1.release == "nondp") & (f1.reference == "G0") & (f1.k == 4) & (f1.kpi == "K1")]
        ys = [g1[g1.package == p].ari.mean() for p in PKG_ORDER]
        ax.scatter(xs - 0.3, ys, marker="_", s=60, color="k", label="no DP (ARI vs G0)", zorder=4)
        for p, y in zip(PKG_ORDER, ys):
            N.add(f"R3.gen.{p}.nondp.ari_vs_G0", f"generator, {PKG_LABEL[p]} without DP: ARI vs pooled E-PAM (k=4)", float(y), src="tableF1_fidelity_raw.csv:ari (gen*, k=4, G0)")
    ax.set_xticks(xs); ax.set_xticklabels([PKG_LABEL[p].replace("PK-", "") for p in PKG_ORDER], fontsize=6.5)
    ax.set_ylabel("ARI (k=4)"); ax.legend(frameon=False, fontsize=5.5); ax.set_title("E2 generator", fontsize=7)
    ax = axs[1]
    if e5b is not None:
        d = e5b.copy(); xs = np.arange(len(d)); w = 0.26
        for j, col in enumerate(("e2_ari_LOC", "e2_ari_SHP", "e2_ari_JNT")):
            ax.bar(xs + (j - 1) * w, d[col], w, color=OKABE[j], edgecolor="k", linewidth=0.4, label=col.replace("e2_ari_", ""))
            for lv, v in zip(d.level, d[col]):
                N.add(f"R3.E5b.{lv}.{col}", f"descriptor level {lv}: E2 ARI vs planted groups, scenario {col[-3:]}", float(v), src=f"tableE5b_descriptor_ladder.csv:{col}")
        ax.set_xticks(xs); ax.set_xticklabels(d.level, rotation=60, ha="right", fontsize=6); ax.set_ylabel("ARI vs planted groups"); ax.legend(frameon=False, fontsize=6, ncol=3)
        ax.set_title("descriptor ladder (E2, E5b)", fontsize=7)
    ax = axs[2]
    if s10m is not None:
        d = s10_series(s10m)
        ax.bar(range(len(d)), d.ari_k3, color=OKABE[4], edgecolor="k", linewidth=0.4)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(d.sid, fontsize=6.5); ax.set_ylabel("ARI vs primary Core peers (k=3)"); ax.set_ylim(0, 1.05)
        ax.set_title("documentation / missingness variants (S10)", fontsize=7)
        for _, r in d.iterrows():
            N.add(f"R3.S10.{r.sid}.ari_k3", f"missingness variant {r.sid}: ARI vs primary Core E-PAM peers at fixed k=3", float(r.ari_k3), src="tableS_S10.csv:ari_E_vs_primary_E_k3")
            N.add(f"R3.S10.{r.sid}.ari_khat", f"missingness variant {r.sid}: ARI vs primary at each partition's own k-hat (not the headline)", float(r.ari_khat), src="tableS_S10.csv:ari_E_vs_primary_E_khat")
    for a, s_ in zip(axs, "abc"):
        a.text(-0.02, 1.02, s_, transform=a.transAxes, fontweight="bold", va="bottom", ha="right")
    fig.tight_layout()
    pl._save(fig, pdir / "fig5_what_to_share.pdf")

    # Table 4: package contents, size, and what each preserves
    rows = []
    if f4 is not None:
        f4o = f4[f4.dataset == "obscare"] if (f4.dataset == "obscare").any() else f4
        for p in PKG_ORDER:
            r = dict(Summary=PKG_LABEL[p])
            for rel, tag in (("nondp_sparse", "no DP"), ("dp_dense", "DP (dense)")):
                g = f4o[(f4o.package == p) & (f4o.release == rel)]
                if len(g):
                    r[f"numbers per hospital, {tag}"] = float(g.n_numbers_mean.iloc[0]); r[f"KiB raw, {tag}"] = float(g.bytes_raw_mean.iloc[0] / 1024)
                    N.add(f"F4.{p}.{rel}.numbers", f"{PKG_LABEL[p]} {tag}: numbers per hospital", float(g.n_numbers_mean.iloc[0]), src="tableF4_comm.csv:n_numbers_mean")
                    N.add(f"F4.{p}.{rel}.kib", f"{PKG_LABEL[p]} {tag}: raw KiB per hospital", float(g.bytes_raw_mean.iloc[0] / 1024), src="tableF4_comm.csv:bytes_raw_mean")
                    N.add(f"F4.{p}.{rel}.coord_s", f"{PKG_LABEL[p]} {tag}: coordinator time (s)", float(g.coordinator_s.iloc[0]), src="tableF4_comm.csv:coordinator_s")
            if f1 is not None:
                g = f1[(f1.dataset == "obscare") & (f1.release == "nondp") & (f1.reference == "G0") & (f1.package == p)]
                if len(g):
                    w = worst(g)
                    r["within all margins vs G0 (of 4 KPIs)"] = int(w.equivalent.sum())
            rows.append(r)
    t4 = pd.DataFrame(rows)
    _save_tab(t4, pdir / "tab4_package_size_and_scope")
