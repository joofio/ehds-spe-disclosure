"""make_paper: applies spec 6.1-6.2 literally to the stored aggregates, writes criteria.json, tables, figures and RESULTS_SUMMARY.md."""
import sys, json, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from spebench import run_common as rc, prereg, RESULTS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = rc.start("make_paper")
conf = rc.config()
PAPER = RESULTS / "paper"; SUPP = RESULTS / "supplementary"
PAPER.mkdir(exist_ok=True, parents=True)
NC = "not computed"
crit = {"prereg_sha256": prereg.sha256(), "criteria": {}}

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))

rows = rc.load_pickle("t1_rows.pkl"); fid = rc.load_pickle("t1_fid.pkl")
t2 = rc.load_pickle("t2_runs.pkl"); t3 = rc.load_pickle("t3_runs.pkl")
g0c = rc.load_pickle("g0_real.pkl")
T = RESULTS / "tables"

# ---------------- P1 ----------------
if rows:
    d = pd.DataFrame(rows)
    a3 = d[(d.spec == "S1") & (d.adversary == "A3") & (d.removed_channel == "none")].iloc[0]
    holds = bool(a3.M1 >= 1 or a3.M3_cells >= 1)
    crit["criteria"]["P1"] = dict(value=dict(M1=int(a3.M1), M3_cells=int(a3.M3_cells), M1_share=float(a3.M1_share), sensitive=int(a3.n_sensitive)),
                                  rule="S1 insufficient holds iff M1>=1 or M3>=1 (ObsCare, S1, A3)", branch="M1>=1 or M3>=1" if holds else "M1=0 and M3=0",
                                  result="holds" if holds else "fails", prediction="holds; M1 in the tens", prediction_confirmed=bool(holds and 10 <= a3.M1 < 100))
    # ---------------- P2 ----------------
    s2 = d[(d.spec == "S2") & (d.removed_channel == "none")]
    i_ok = bool((s2.M1 == 0).all() and (s2.M3_cells == 0).all())
    ii_ok = bool((s2.M2 == 0).all())
    lpf = SUPP / "t1_s2_lp_relaxation.csv"; pb = SUPP / "t1_s2_public_baseline.csv"
    lp = pd.read_csv(lpf) if lpf.exists() else None
    if lp is not None:   # literal rule on the full-universe LP relaxation (the integer interval lies inside the LP interval)
        i_ok = bool(i_ok and (lp.lp_determined.astype(str).str.replace("<10", "1").astype(float) == 0).all())
        ii_ok = bool(ii_ok and (lp.lp_width_le2.astype(str).str.replace("<10", "1").astype(float) == 0).all())
    p2 = dict(lp_relaxation_full_universe=(lp.to_dict("records") if lp is not None else NC), public_baseline=(pd.read_csv(pb).to_dict("records") if pb.exists() else NC),
              note="literal rule fails only through quantities whose interval is identical under public information alone (no S2 contribution); sampled MILP audit: all quantities undecided (timeouts), M1=M3=0",
              i_all_M1_M3_zero=i_ok, ii_no_width_le_2=ii_ok, worst_M1=int(s2.M1.max()), worst_M3=int(s2.M3_cells.max()), n_adversary_rows=int(len(s2)))
    delta = None
    if t3:
        t3d = pd.DataFrame([r for r in t3 if not r.get("failed")])
        c2 = pd.read_csv(T / "t3_amplification.csv") if (T / "t3_amplification.csv").exists() else None
        if c2 is not None:
            sub = c2[c2.spec == "S2"]
            delta = {r.gen: float(r.delta) for r in sub.itertuples()}
    p2["iii_T3_delta_S2"] = delta if delta is not None else NC
    iii_ok = None if delta is None else bool(all(v < conf["P"]["p2_delta"] for v in delta.values()))
    p2["iii_ok"] = iii_ok if iii_ok is not None else NC
    passed = (i_ok and ii_ok and iii_ok) if iii_ok is not None else NC
    crit["criteria"]["P2"] = dict(value=p2, rule="passes iff (i) M1=0 and M3=0 under every adversary, (ii) no sensitive quantity of width <= 2, (iii) T3 amplification < 0.05 for every generator under S2",
                                  result=("pass" if passed is True else "fail" if passed is False else NC), prediction="passes")
else:
    crit["criteria"]["P1"] = crit["criteria"]["P2"] = NC

# ---------------- P3 ----------------
if fid:
    f = pd.DataFrame(fid)
    s2f = f[(f.spec == "S2") & f.recall.notna()].iloc[0]
    wrong = json.load(open(T / "p3_wrong.json"))["s2_wrong_c1_c3"] if (T / "p3_wrong.json").exists() else {}
    ok = bool(s2f.recall >= conf["P"]["p3_recall"] and sum(wrong.values()) == 0)
    crit["criteria"]["P3"] = dict(value=dict(recall=float(s2f.recall), error=float(s2f.error), wrong_c1_c3=wrong, completeness=float(s2f.completeness)),
                                  rule="recall >= 0.95 and zero wrong conclusions in c1-c3 for every KPI (S2 vs G0)", result="pass" if ok else "fail", prediction="passes")
    byt = f[(f.spec == "S2") & f.type.notna()].groupby("type")[["reproduced", "wrong", "n"]].sum()
    crit["criteria"]["P3"]["by_type"] = byt.to_dict("index")
else:
    crit["criteria"]["P3"] = NC

# ---------------- P4 / P5 / P6 / V1 ----------------
if t2:
    d2 = pd.DataFrame([r for r in t2 if "error" not in r])
    prim = ["D1", "D2", "D3", "D4"]
    boot = d2[d2.gen == "BOOT"]
    Ab = {k: float(boot[k].mean()) for k in prim + ["D2s", "D4s", "D5s"]}
    elig = [k for k in prim if Ab[k] >= 0.5]
    comp_b = float(boot[elig].all(axis=1).mean()) if elig else np.nan
    p4 = {}
    for gname in ("IM", "CART", "MST", "MSTinf"):
        sub = d2[d2.gen == gname]
        if len(sub) == 0: continue
        comp = float(sub[elig].all(axis=1).mean()) if elig else np.nan
        p4[gname] = dict(A_g_comp=comp, A_boot_comp=comp_b, ratio=comp / comp_b if comp_b > 0 else np.nan, passes=bool(comp >= conf["P"]["p4_ratio"] * comp_b),
                         per_decision={k: float(sub[k].mean()) for k in prim + ["D2s", "D4s", "D5s"]}, n=int(len(sub)))
    crit["criteria"]["P4"] = dict(value=p4, A_boot=Ab, eligible=elig, unstable=[k for k in prim if k not in elig],
                                  rule="A_g(comp) >= 0.80 x A_boot(comp) over eligible D1-D4 (A_boot >= 0.5)", prediction="IM fails, MST fails, CART passes (low confidence), D1 transfers",
                                  result={g: ("pass" if v["passes"] else "fail") for g, v in p4.items()})
    crit["criteria"]["V1"] = dict(rule="G-IM must fail P4", value=p4.get("IM"), result=("holds" if (p4.get("IM") and not p4["IM"]["passes"]) else "violated: P4 uninformative"))
    d2.to_csv(SUPP / "t2_per_run_agreement.csv", index=False) if len(d2) <= 1000 else None
else:
    crit["criteria"]["P4"] = NC; crit["criteria"]["V1"] = NC

mia = pd.read_csv(T / "c1_mia_primary.csv") if (T / "c1_mia_primary.csv").exists() else None
att = pd.read_csv(T / "c1_attribute_summary.csv") if (T / "c1_attribute_summary.csv").exists() else None
if mia is not None and att is not None:
    p5 = {}
    for gname in ("IM", "CART", "MST"):
        m = float(mia[mia.gen == gname].primary_mia.iloc[0]); a = float(att[att.gen == gname].advantage_max.iloc[0])
        p5[gname] = dict(primary_mia=m, attr_advantage_max=a, passes=bool(m <= conf["P"]["p5_auc"] and a <= conf["P"]["p5_adv"]))
    crit["criteria"]["P5"] = dict(value=p5, rule="primary MIA <= 0.60 and attribute-inference advantage <= 0.05", result={g: ("pass" if v["passes"] else "fail") for g, v in p5.items()},
                                  prediction="IM passes, MST passes, CART fails (MIA)")
else:
    crit["criteria"]["P5"] = NC
if (T / "t3_amplification.csv").exists():
    a = pd.read_csv(T / "t3_amplification.csv")
    r = a[(a.spec == "S1") & (a.gen == "CART")].iloc[0]
    holds = bool(r.delta >= conf["P"]["p6_delta"] and r.delta_lo > 0)
    crit["criteria"]["P6"] = dict(value=dict(delta=float(r.delta), lo=float(r.delta_lo), hi=float(r.delta_hi), rho_C1=float(r.rho_C1), rho_C2=float(r.rho_C2), rho_C1C2=float(r.rho_C1C2)),
                                  rule="amplification holds iff delta >= 0.05 and lower 95% bound > 0 (S1, G-CART)", result="holds" if holds else "fails", prediction="holds (delta 0.05-0.25)",
                                  other_generators={f"{x.gen}_{x.spec}": float(x.delta) for x in a.itertuples()})
else:
    crit["criteria"]["P6"] = NC
if p4 if t2 else False:
    joint = [g for g in ("IM", "CART", "MST") if g in p4 and p4[g]["passes"] and (crit["criteria"]["P5"] != NC and crit["criteria"]["P5"]["value"][g]["passes"])] if crit["criteria"]["P5"] != NC else NC
    crit["criteria"]["joint_reading"] = dict(c1_fit_for_decisions=(bool(joint) if joint != NC else NC), generators_passing_both=joint, prediction="none passes both")
# V3 / V4 / V2
V3 = next((x for x in (fid or []) if x.get("spec") == "S0" and "recall" in x and pd.notna(x.get("recall"))), None)
crit["criteria"]["V3"] = dict(value=V3 and dict(recall=V3["recall"], error=V3["error"]), result=("holds" if V3 and V3["recall"] == 1 and V3["error"] == 0 else NC))
v4 = json.load(open(T / "v4.json")) if (T / "v4.json").exists() else None
crit["criteria"]["V4"] = dict(value=v4, result=("holds" if v4 and v4["V4_share_determined"] == 1.0 else NC))
tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(rc.CODE / "tests")], capture_output=True, text=True, cwd=str(rc.CODE))
crit["criteria"]["V2"] = dict(value=tests.stdout.strip().splitlines()[-1] if tests.stdout.strip() else "", result="holds" if tests.returncode == 0 else "violated")
json.dump(crit, open(PAPER / "criteria.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
log.info("criteria.json written")

# =============================================== tables ===============================================
def put(df, name, main=True, count_cols=()):
    return rc.save_agg(df, name, sub="paper" if main else "supplementary", count_cols=count_cols)

# tab1
if (T / "t0_g0_flags.csv").exists():
    fl = pd.read_csv(T / "t0_g0_flags.csv"); ts = pd.read_csv(T / "t0_tau2_spec.csv")
    t1 = fl.pivot_table(index="hospital", columns="kpi", values=["oe", "alert"], aggfunc="first")
    t1.columns = [f"{a}_{b}" for a, b in t1.columns]
    t1 = t1.reset_index().merge(pd.read_csv(T / "t0_partition.csv"), on="hospital")
    n1 = fl[fl.kpi == "K1"][["hospital", "n"]].rename(columns={"n": "n_deliveries"})
    t1 = n1.merge(t1, on="hospital")
    put(t1, "tab1_cohort_g0_hospitals", count_cols=["n_deliveries"])
    put(ts.round(4), "tab1_cohort_g0_kpis")
# tab2: the disclosure-safe specification (static)
tab2 = pd.DataFrame([
    ["Windows", "Fixed W1 = 2014-2017 (end 2017), W2 = 2018-2021 and Wall = 2014-2021 (end 2021); no yearly, rolling or cumulative-to-date releases", "D-a", "Years/windows (ch. 4); differencing", "Yearly and cumulative-to-date tables of every annual report"],
    ["Hospital line", "n rounded to nearest 10; O/E (2 dp); alert and alarm flags; rank tertile; SR (% 1 dp); funnel limits at rounded n. No O, E, CI, z or exact rank", "D-b", "Derived-statistic inversion (ch. 3); exact counts", "Tab-A (n, O, E, rate, O/E, CI, z, flags, exact rank)"],
    ["Robson groups", "R4 = {1+2, 3+4, 5, 6+7+9+10}: group size % and rate % (1 dp); merge {6+7+9+10} into {5} and {3+4} into {1+2} when n, O or n-O < 10; hospital line only if a merged group still fails", "D-c", "Small strata (ch. 5)", "Tab-B R7 counts and rates"],
    ["National reference", "Per window x KPI x R4 group: size % and rate % (1 dp)", "D-d", "Hospital vs national differencing", "Tab-C national R7 cells"],
    ["Structure", "k = 3 partition labels once; tau^2 to 2 significant digits; no peer-pooled or Global-reference values", "D-e", "Leave-one-out peer references (ch. 1)", "Tab-D pooled peer and Global reference cells; Tab-F funnel curves"],
], columns=["element", "released", "rule", "attack channel closed", "S1 element replaced"])
put(tab2, "tab2_output_spec")

# tab3 + fig2 / fig3
if rows:
    d = pd.DataFrame(rows)
    d = d[d.removed_channel == "none"]
    recs = []
    fidd = pd.DataFrame(fid) if fid else pd.DataFrame()
    def fr(spec, col):
        r = fidd[(fidd.spec == spec) & fidd.recall.notna()] if len(fidd) else []
        return float(r[col].iloc[0]) if len(r) else np.nan
    for spec in ("S1", "S2"):
        for adv in ("A0", "A0h", "A3", "A3h"):
            sub = d[(d.spec == spec) & (d.adversary == adv)]
            if sub.empty: continue
            w = sub.sort_values("M1", ascending=False).iloc[0]
            recs.append(dict(spec=spec, adversary=adv, worst_recipient=w.recipient, sensitive_quantities=int(w.n_sensitive), M1=int(w.M1), M1_patients=w.M1_patients, M1_share_pct=round(100 * w.M1_share, 3),
                             M2=int(w.M2), M3_cells=int(w.M3_cells), M3_patients=w.M3_patients, M3_share_pct=round(100 * w.M3_share, 3), unique_record_patients=w.unique_patients,
                             min_width=w.min_width_sens, timeouts=int(sub.timeouts.sum()), completeness=fr(spec, "completeness"), recall=fr(spec, "recall"), error=fr(spec, "error")))
    recs.insert(0, dict(spec="S0", adversary="any", M1="all", recall=fr("S0", "recall"), error=fr("S0", "error"), completeness=1.0))
    tab3 = pd.DataFrame(recs)
    put(tab3, "tab3_t1_results", count_cols=["M1_patients", "M3_patients", "unique_record_patients"])
    # fig2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lab, v1, v3 = [], [], []
    for spec in ("S1", "S2"):
        for adv in ("A0", "A0h", "A3", "A3h"):
            sub = d[(d.spec == spec) & (d.adversary == adv)]
            if sub.empty: continue
            lab.append(f"{spec}\n{adv}"); v1.append(100 * sub.M1_share.max()); v3.append(100 * sub.M3_share.max())
    x = np.arange(len(lab)); ax[0].bar(x - 0.2, v1, 0.4, label="M1 exact"); ax[0].bar(x + 0.2, v3, 0.4, label="M3 class")
    ax[0].set_xticks(x); ax[0].set_xticklabels(lab, fontsize=8); ax[0].set_ylabel("% of all patients (worst recipient)"); ax[0].legend(frameon=False); ax[0].set_title("Residual disclosure")
    full = pd.DataFrame(rows); base = full[(full.spec == "S1") & (full.adversary == "A3") & (full.recipient == "")]
    labs = ["none", "ch1 peers", "ch2 nested KPIs", "ch4 years", "ch6 public n"]
    keys = ["none", "ch1", "ch2", "ch4", "ch6"]
    vals = [float(base[base.removed_channel == k].M1.iloc[0]) if (base.removed_channel == k).any() else np.nan for k in keys]
    ax[1].bar(range(len(vals)), vals, color="#4c78a8"); ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(labs, rotation=20, fontsize=8)
    ax[1].set_ylabel("M1 (quantities), S1, A3"); ax[1].set_title("Channel attribution (channel removed)")
    fig.tight_layout(); fig.savefig(PAPER / "fig2_t1_disclosure.png", dpi=200); plt.close(fig)
    # fig3
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for spec, col in (("S0", "k"), ("S1", "#e45756"), ("S2", "#54a24b")):
        rr = fr(spec, "recall")
        dd = 100 * (d[(d.spec == spec) & (d.adversary == "A3")].M1_share.max() if spec != "S0" else 1.0)
        ax[0].scatter(dd, rr, c=col, s=60, label=spec)
    au = rc.load_pickle("s1audit.pkl")
    if au:
        ax[0].scatter(0.0, au["recall"], c="#f58518", marker="s", s=60, label="S1-audit")
    ax[0].set_xlabel("M1 patients, % (A3)"); ax[0].set_ylabel("recall of conclusions"); ax[0].legend(frameon=False); ax[0].set_xscale("symlog", linthresh=0.01)
    if (SUPP / "a1_determinacy.csv").exists():
        a1 = pd.read_csv(SUPP / "a1_determinacy.csv"); pv = a1.pivot(index="spec", columns="kpi", values="determined")
        pv.plot.bar(ax=ax[1], rot=0); ax[1].set_ylabel("share of patients determined (A1)"); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(PAPER / "fig3_t1_tradeoff.png", dpi=200); plt.close(fig)

# fig4
if t2:
    d2 = pd.DataFrame([r for r in t2 if "error" not in r])
    fig, ax = plt.subplots(figsize=(8, 4))
    names = ["D1", "D2", "D3", "D4"]; gens = ["BOOT", "IM", "CART", "MST", "MSTinf"]
    for j, gname in enumerate(gens):
        sub = d2[d2.gen == gname]
        for i, dn in enumerate(names):
            if len(sub) == 0: continue
            k = int(sub[dn].sum()); n = len(sub); lo, hi = wilson(k, n)
            ax.errorbar(i + (j - 2) * 0.12, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt="o", label=gname if i == 0 else None, capsize=2)
    ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_ylabel("agreement with real decision"); ax.legend(frameon=False, title="source (BOOT = ceiling)")
    fig.tight_layout(); fig.savefig(PAPER / "fig4_t2_decisions.png", dpi=200); plt.close(fig)

# fig5
if mia is not None or (T / "t3_amplification.csv").exists():
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    if (T / "c1_mia.csv").exists():
        m = pd.read_csv(T / "c1_mia.csv"); m = m[m.stat == "count"]
        for j, gname in enumerate(("IM", "CART", "MST")):
            for i, tt in enumerate(("random", "vulnerable")):
                v = m[(m.gen == gname) & (m.target_type == tt)].auc_mean
                ax[0].scatter([j + (i - 0.5) * 0.25] * len(v), v, c="#4c78a8" if tt == "random" else "#e45756", label=tt if j == 0 else None)
        ax[0].axhline(0.731, ls="--", c="grey", lw=1); ax[0].text(-0.3, 0.735, "DP bound 0.731", fontsize=7); ax[0].axhline(0.60, ls=":", c="k", lw=1)
        ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["IM", "CART", "MST"]); ax[0].set_ylabel("MIA AUC (count statistic), mean per hospital"); ax[0].legend(frameon=False)
    if (T / "t3_amplification.csv").exists():
        a = pd.read_csv(T / "t3_amplification.csv")
        lbl = [f"{r.gen}\n{r.spec}" for r in a.itertuples()]; x = np.arange(len(a))
        ax[1].bar(x - 0.25, a.rho_C1, 0.25, label="C1"); ax[1].bar(x, a.rho_C2, 0.25, label="C2"); ax[1].bar(x + 0.25, a.rho_C1C2, 0.25, label="C1+C2")
        ax[1].set_xticks(x); ax[1].set_xticklabels(lbl, fontsize=7); ax[1].set_ylabel("exact-guess rate of target cells"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(PAPER / "fig5_c1_and_t3.png", dpi=200); plt.close(fig)

# fig1 workflow (schematic)
fig, ax = plt.subplots(figsize=(10, 3.6)); ax.axis("off")
def box(x, y, w, h, t, fc="#eef"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="k")); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
box(0.2, 1.2, 2.2, 1.4, "Data permit\nreal data inside the SPE\n(ObsCare, 9 hospitals)", "#ffe")
box(3.4, 2.3, 2.3, 0.9, "C1 synthetic extract\n(CART, MST eps=1, IM)\nA2 holds C1 [T2, T3]", "#fee")
box(3.4, 0.4, 2.3, 0.9, "C2 checked outputs\nS1 rules-based / S2 safe spec\nA0, A0h, A3, A3h [T1]", "#efe")
box(6.8, 1.2, 2.6, 1.4, "Recipient / public\nadversaries A0-A3, A1\nT3: C1 + C2 combined", "#eef")
for (a, b) in (((2.4, 2.1), (3.4, 2.7)), ((2.4, 1.7), (3.4, 0.9)), ((5.7, 2.7), (6.8, 2.2)), ((5.7, 0.9), (6.8, 1.6))):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->"))
ax.set_xlim(0, 9.6); ax.set_ylim(0, 3.4)
fig.tight_layout(); fig.savefig(PAPER / "fig1_workflow.png", dpi=200); plt.close(fig)

# tab4
cj = json.load(open(PAPER / "criteria.json"))
t4 = []
for k, v in cj["criteria"].items():
    if v == NC:
        t4.append(dict(id=k, value=NC, rule="", result=NC, prediction="")); continue
    t4.append(dict(id=k, value=json.dumps(v.get("value"), default=str)[:300], rule=v.get("rule", ""), result=json.dumps(v.get("result"), default=str)[:200], prediction=str(v.get("prediction", ""))))
put(pd.DataFrame(t4), "tab4_criteria")
log.info("tables and figures written")

# =============================================== RESULTS_SUMMARY.md ===============================================
def fmt(v):
    return json.dumps(v, default=str)
lines = ["# RESULTS_SUMMARY (generated by make_paper.py from the stored aggregates; spec v1.1, hash " + crit["prereg_sha256"][:12] + ")", ""]
for k, v in cj["criteria"].items():
    if v == NC:
        lines.append(f"- {k}: {NC}"); continue
    lines.append(f"- **{k}**: result = {fmt(v.get('result'))}; rule: {v.get('rule', '')}; prediction: {v.get('prediction', '')}")
    lines.append(f"  - value: {fmt(v.get('value'))[:600]}")
lines += ["", "Secondary arms: S1-audit (8-round cap) final residual and A1 determinacy are in results/supplementary (s1audit_summary.csv, a1_determinacy.csv); G0-LOHO in g0_loho.csv; R-T1 in rt1_summary.csv (inconclusive for S1, see DEVIATIONS 20-21).",
          "All deviations: code/DEVIATIONS.md. Post-freeze amendments: code/results/AMENDMENTS_post_freeze.md."]
(RESULTS / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n")
log.info("RESULTS_SUMMARY.md written")
