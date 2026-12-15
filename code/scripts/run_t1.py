"""T1: output tier. S0 / S1 / S2 under adversaries A0, A0h, A3, A3h; channel attribution; fidelity. Aggregates only."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from peerbench.clustering import peers_from_labels
from spebench import run_common as rc, reports as R, attacks as A, ilp as I, fidelity as F, conclusions as cc
from spebench.grid import KPIS
from spebench.session import SPESession

NJ = 12
S2_SENS, S2_OTH, S2_TL = 200, 100, 15.0
log = rc.start("t1")
t00 = time.time()
cfg = rc.config()
s = SPESession()
coh, g = s.coh, s.coh.grid
cache = rc.load_pickle("g0_real.pkl")
g0, C, labels = cache["g0"], cache["C"], cache["labels"]
pl = peers_from_labels(labels)
peers = {k: pl for k in KPIS}
N = float(coh.x.sum())
s0 = [(Y, R.s0_report(coh, peers, Y)) for Y in cfg["release_years"]]
s1 = R.s1_release(coh, peers)
s2rel = R.s2_release(coh)
univ = A.collect_universe(s0)
s2cells = R.s2_universe_cells(coh)

def build(spec, reps=None, exclude=()):
    B = I.Builder(g.nv); R.add_public(B, g)
    if spec == "S1":
        for Y, cells in s1:
            if reps is None or Y in reps:
                R.add_s1_constraints(B, g, cells)
    elif spec == "S2":
        R.add_s2_constraints(B, g, s2rel, reps=reps or (2017, 2021))
    elif spec == "S0":
        for Y, cells in s0:
            if reps is None or Y in reps:
                for c in cells: c["supp"] = False
                R.add_s1_constraints(B, g, cells)
    return B.build(exclude_tags=exclude)

def universe_for(spec):
    cells = list(univ) + (s2cells if spec == "S2" else [])
    forms, meta, cm = A.quantity_forms(g, cells)
    return cells, forms, meta, cm

def run_adv(spec, reps, recipient=None, base_iv=None, exclude=(), tag=""):
    cells, forms, meta, cm = universe_for(spec)
    Aa, lb, ub = build(spec, reps, exclude)
    assert (Aa @ coh.x >= lb - 1e-9).all() and (Aa @ coh.x <= ub + 1e-9).all(), "truth infeasible"
    need = A.audit_set(forms, meta, cm, cells)
    if spec == "S2":      # declared deviation D-18: sampled audit (MILP on S2 does not close within the time limit)
        rs = np.random.default_rng(20261210)
        sens_ = [i for i in need if 1 <= meta[i]["true"] <= 9]; oth_ = [i for i in need if not (1 <= meta[i]["true"] <= 9)]
        need = sorted(list(rs.choice(sens_, min(S2_SENS, len(sens_)), replace=False)) + list(rs.choice(oth_, min(S2_OTH, len(oth_)), replace=False)))
    tl = S2_TL if spec == "S2" else cfg["ilp"]["time_limit_s"]
    fixed = None
    own = None
    if recipient is not None:
        idx = np.flatnonzero(g.h == recipient)
        fixed = (idx, coh.x[idx]); own = np.zeros(g.nv, bool); own[idx] = True
        need = [i for i in need if (forms[i] > 0)[~own].any()]      # quantities entirely inside the recipient's own hospital are not disclosures
    iv = {}
    todo = []
    for i in need:
        if base_iv is not None and i in base_iv and base_iv[i][0] == base_iv[i][1] and base_iv[i][2] != "timeout":
            iv[i] = base_iv[i]
        else:
            todo.append(i)
    res = I.audit([forms[i] for i in todo], Aa, lb, ub, g.nv, fixed=fixed, time_limit=tl, n_jobs=NJ)
    iv.update(dict(zip(todo, res)))
    cells_f = cells
    if recipient is not None:
        # restrict summary to cells not entirely own
        keep = [j for j, c in enumerate(cells) if c["hs"] != (recipient,)]
        cells_f = [cells[j] for j in keep]; cm_f = [cm[j] for j in keep]
    else:
        cm_f = cm
    m = A.summarise(g, coh.x, cells_f, forms, meta, cm_f, iv, N)
    m.update(spec=spec, rows=Aa.shape[0], seconds=0)
    return m, iv

rows = rc.load_pickle('t1_rows.pkl') or []
def record(m, adv, rec="", chan="none"):
    m = dict(m); m.update(adversary=adv, recipient=rec, removed_channel=chan)
    rows.append(m)
    log.info("%s %s %s %s: sens=%s M1=%s (%.4f) M2=%s M3=%s timeouts=%s min_width=%s", m["spec"], adv, rec, chan, m["n_sensitive"], m["M1"], m["M1_share"], m["M2"],
             m["M3_cells"], m["timeouts"], m["min_width_sens"])

def save():
    rc.cache_pickle(rows, "t1_rows.pkl")
    rc.save_agg(pd.DataFrame(rows), "t1_audit_raw", sub="supplementary", count_cols=["M1_patients", "M3_patients", "unique_patients"])

# V4: S0 determines everything (sample)
t = time.time()
cells0, forms0, meta0, cm0 = universe_for("S0")
A0_, lb0, ub0 = build("S0")
samp = np.random.default_rng(0).choice([i for i, m in enumerate(meta0) if 1 <= m["true"] <= 9], 300, replace=False)
res = I.audit([forms0[i] for i in samp], A0_, lb0, ub0, g.nv, n_jobs=NJ)
v4 = float(np.mean([(r[0] == r[1] == meta0[i]["true"]) for r, i in zip(res, samp)]))
log.info("V4: share of sampled sensitive quantities determined under S0 = %.3f", v4)
json.dump(dict(V4_share_determined=v4), open(rc.RESULTS / "tables" / "v4.json", "w"))

hsz = np.bincount(g.h, weights=coh.x, minlength=s.H); r3 = [int(i) for i in np.argsort(hsz)[[0, s.H // 2, s.H - 1]]]
for spec in ("S1", "S2"):
    if spec == "S1" and any(r["spec"] == "S1" and r["removed_channel"] == "ch6" for r in rows):
        log.info("S1 rows resumed from cache"); continue
    base = {}
    for adv, reps in (("A0", (2021,)), ("A3", (2016, 2017, 2018, 2019, 2020, 2021) if spec == "S1" else (2017, 2021))):
        t = time.time()
        m, iv = run_adv(spec, reps)
        m["seconds"] = time.time() - t
        record(m, adv); base[adv] = iv
        save()
        # recipients
        for r in (range(s.H) if spec == "S1" else r3):
            m, _ = run_adv(spec, reps, recipient=r, base_iv=iv)
            record(m, adv + "h", f"H{r + 1}")
        save()
    if spec == "S1":
        for ch in ("ch1", "ch2", "ch4", "ch6"):
            m, _ = run_adv(spec, (2016, 2017, 2018, 2019, 2020, 2021), exclude=(ch,))
            record(m, "A3", chan=ch); save()
        m, _ = run_adv(spec, (2016, 2017, 2018, 2019, 2020, 2021), exclude=("ch3-not-separable",))
log.info("T1 audit done in %.0fs", time.time() - t00)

# ---- fidelity ----
fid = []
for name, derived, comp in (("S0", cc.derive_from_s0(C, g0), 1.0), ("S1", F.derive_s1(s1, g0, C), F.completeness_s1(s1)),
                            ("S2", F.derive_s2(s2rel, g0, C), F.completeness_s2(s0, s2rel))):
    sc_ = cc.score(C, derived)
    fid.append(dict(spec=name, recall=sc_["recall"], error=sc_["error"], reproduced=sc_["reproduced"], wrong=sc_["wrong"], n=sc_["n"], completeness=comp))
    for (t, k), (a, b, n) in sorted(sc_["by"].items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        fid.append(dict(spec=name, type=t, kpi=k, reproduced=a, wrong=b, n=n))
rc.cache_pickle(fid, "t1_fid.pkl")
rc.save_agg(pd.DataFrame(fid), "t1_fidelity")
# P3 rule inputs: wrong in c1-c3 per kpi for S2
d2 = F.derive_s2(s2rel, g0, C)
wr = {}
for key, v in C.items():
    if key[0] in ("c1", "c2", "c3") and d2.get(key) is not None and d2[key] != v:
        wr[f"{key[0]}_{key[1]}"] = wr.get(f"{key[0]}_{key[1]}", 0) + 1
json.dump(dict(s2_wrong_c1_c3=wr), open(rc.RESULTS / "tables" / "p3_wrong.json", "w"))
# S1 release composition (aggregates)
comp = []
for Y, cells in s1:
    for tab in ("A", "B", "C", "D", "G"):
        sub = [c for c in cells if c["tab"] == tab]
        comp.append(dict(report=Y, table=tab, cells=len(sub), primary_R1=sum(c["why"] == "R1" for c in sub), secondary_R3=sum(c["why"] == "R3" for c in sub),
                         differencing_R5=sum(c["why"] == "R5" for c in sub)))
rc.save_agg(pd.DataFrame(comp), "t1_s1_composition", sub="supplementary")
s2c = pd.DataFrame([dict(window=r["window"], kpi=r["kpi"], merged=r["merged"], hosp_only=r["hosp_only"]) for r in s2rel if r["h"] >= 0])
rc.save_agg(s2c.groupby(["window", "kpi"]).agg(lines=("merged", "size"), merged=("merged", "sum"), hospital_only=("hosp_only", "sum")).reset_index(), "t1_s2_merges", sub="supplementary")
log.info("T1 finished in %.0fs", time.time() - t00)
