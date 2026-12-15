"""S1-audit (spec 2.3 secondary): iterative audit-driven suppression under A3h until no disclosure remains (<= 50 rounds), plus A1 determinacy."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from peerbench.clustering import peers_from_labels
from spebench import run_common as rc, reports as R, attacks as A, ilp as I, fidelity as F, conclusions as cc, a1
from spebench.grid import KPIS
from spebench.session import SPESession

NJ = 12
MAXR = 8
log = rc.start("t1_audit")
cfg = rc.config()
s = SPESession(); coh, g = s.coh, s.coh.grid
cache = rc.load_pickle("g0_real.pkl"); g0, C, labels = cache["g0"], cache["C"], cache["labels"]
peers = {k: peers_from_labels(labels) for k in KPIS}
rows = rc.load_pickle("t1_rows.pkl")
d = pd.DataFrame(rows)
sub = d[(d.spec == "S1") & (d.adversary == "A3h")]
rec = int(sub.assign(t=sub.M1 + sub.M3_cells).sort_values("t").iloc[-1].recipient[1:]) - 1
log.info("worst-case A3h recipient index fixed (pseudonym withheld)")
N = float(coh.x.sum())
s0 = [(Y, R.s0_report(coh, peers, Y)) for Y in cfg["release_years"]]
univ = A.collect_universe(s0)
forms, meta, cm = A.quantity_forms(g, univ)
need0 = A.audit_set(forms, meta, cm, univ)
idx_own = np.flatnonzero(g.h == rec); own = np.zeros(g.nv, bool); own[idx_own] = True
need0 = [i for i in need0 if (forms[i] > 0)[~own].any()]
cells_keep = [j for j, c in enumerate(univ) if c["hs"] != (rec,)]
cells_f = [univ[j] for j in cells_keep]; cm_f = [cm[j] for j in cells_keep]
extra, cand, hist = set(), set(need0), []
t0 = time.time()
for rnd in range(MAXR + 1):
    s1 = R.s1_release(coh, peers, extra_supp=extra)
    B = I.Builder(g.nv); R.add_public(B, g)
    for Y, cells in s1: R.add_s1_constraints(B, g, cells)
    Aa, lb, ub = B.build()
    todo = sorted(cand)
    res = I.audit([forms[i] for i in todo], Aa, lb, ub, g.nv, fixed=(idx_own, coh.x[idx_own]), time_limit=cfg["ilp"]["time_limit_s"], n_jobs=NJ)
    iv = dict(zip(todo, res))
    m = A.summarise(g, coh.x, cells_f, forms, meta, cm_f, {i: iv[i] for i in iv}, N)
    disclosed = [i for i in todo if 1 <= meta[i]["true"] <= 9 and iv[i][0] == iv[i][1] and iv[i][2] != "timeout"]
    cls = []
    for c, (fn, fo, fc) in zip(univ, cm):
        if c["hs"] == (rec,) or c["n"] < 1: continue
        if fn in iv and iv[fn][0] >= 1 and ((c["O"] == 0 and fo in iv and iv[fo][1] == 0) or (c["n"] - c["O"] == 0 and fc in iv and iv[fc][1] == 0)):
            cls.append((c, fn))
    hist.append(dict(round=rnd, M1=m["M1"], M3_cells=m["M3_cells"], extra_suppressed=len(extra), supp_total=sum(c["supp"] for _, cs in s1 for c in cs)))
    log.info("round %d: M1=%d M3=%d extra=%d (%.0fs)", rnd, m["M1"], m["M3_cells"], len(extra), time.time() - t0)
    if m["M1"] == 0 and m["M3_cells"] == 0:
        break
    cand = set(disclosed) | {fn for _, fn in cls} | {i for c, (fn, fo, fc) in zip(univ, cm) if fn in {x for _, x in cls} for i in (fo, fc)}
    # binding cells: smallest-n released container of each disclosed cell
    rel = [(Y, c) for Y, cells in s1 for c in cells if not c["supp"]]
    disc_cells = [c for c, (fn, fo, fc) in zip(univ, cm) if c["hs"] != (rec,) and (fn in disclosed or fo in disclosed or fc in disclosed)] + [c for c, _ in cls]
    for c in disc_cells:
        best = None
        for Y, d_ in rel:
            if d_["kpi"] == c["kpi"] and d_["key"] != c["key"] and set(c["hs"]) <= set(d_["hs"]) and set(c["ts"]) <= set(d_["ts"]) and (d_["ss"] is None or (c["ss"] is not None and set(c["ss"]) <= set(d_["ss"]))):
                if best is None or d_["n"] < best[1]["n"]:
                    best = (Y, d_)
        if best is None:
            for Y, d_ in rel:
                if d_["kpi"] == c["kpi"] and set(c["hs"]) & set(d_["hs"]) and d_["ts"] == c["ts"]:
                    if best is None or d_["n"] < best[1]["n"]:
                        best = (Y, d_)
        if best is not None:
            extra.add((best[0], best[1]["tab"], best[1]["key"]))
final = F.derive_s1(s1, g0, C)
sc_ = cc.score(C, final)
rc.save_agg(pd.DataFrame(hist), "s1audit_rounds", sub="supplementary")
rc.save_agg(pd.DataFrame([dict(rounds=len(hist) - 1, M1_final=hist[-1]["M1"], M3_final=hist[-1]["M3_cells"], extra_suppressed=len(extra), completeness=F.completeness_s1(s1),
                               recall=sc_["recall"], error=sc_["error"])]), "s1audit_summary", sub="supplementary")
rc.cache_pickle(dict(hist=hist, recall=sc_["recall"], error=sc_["error"], completeness=F.completeness_s1(s1)), "s1audit.pkl")
# A1 determinacy (count-based)
rows_a = []
s1_plain = rc.load_pickle("t1_rows.pkl") and R.s1_release(coh, peers)
rel2 = R.s2_release(coh)
for k in KPIS:
    rows_a.append(dict(spec="S0", kpi=k, determined=1.0))
    rows_a.append(dict(spec="S1", kpi=k, determined=a1.determinacy_s1(g, coh.x, [c for _, cs in s1_plain for c in cs], k)))
    rows_a.append(dict(spec="S1-audit", kpi=k, determined=a1.determinacy_s1(g, coh.x, [c for _, cs in s1 for c in cs], k)))
    rows_a.append(dict(spec="S2", kpi=k, determined=a1.determinacy_s2(coh, rel2, g0, k)))
rc.save_agg(pd.DataFrame(rows_a), "a1_determinacy", sub="supplementary")
log.info("done %.0fs", time.time() - t0)
