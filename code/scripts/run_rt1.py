"""R-T1: semi-synthetic replication of T1 with small hospitals (H = 45, G = 3, n 300-6000, R = 10). Sampled ILP audit. Aggregates only."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from spebench import run_common as rc, reports as R, attacks as A, ilp as I, fidelity as F, conclusions as cc, g0 as G, decisions as D
from spebench.semisynth_ext import RT1Pool
from spebench.grid import KPIS

NJ = 12
NSAMP = int(sys.argv[1]) if len(sys.argv) > 1 else 200      # sensitive cells sampled per audit
log = rc.start("rt1")
conf = rc.config()
real = rc.Real(log)
pool = RT1Pool(real)
done = rc.load_pickle("rt1_rows.pkl") or []
have = {r["rep"] for r in done}
t0 = time.time()
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else conf["rt1"]["R"]
for rep in range(NREP):
    if rep in have:
        continue
    coh, peers, sizes = pool.sample(rep)
    g = coh.grid
    N = float(coh.x.sum())
    s1 = R.s1_release(coh, peers)
    s2rel = R.s2_release(coh)
    s0 = [(Y, R.s0_report(coh, peers, Y)) for Y in conf["release_years"]]
    univ = A.collect_universe(s0)
    rng = rc.rng_for(4, 1, rep)
    sens = [c for c in univ if (1 <= c["n"] <= 9) or (1 <= c["O"] <= 9) or (1 <= c["n"] - c["O"] <= 9)]
    zero = [c for c in univ if c["n"] >= 1 and (c["O"] == 0 or c["n"] == c["O"])]
    cs = [sens[i] for i in rng.choice(len(sens), min(NSAMP, len(sens)), replace=False)] + [zero[i] for i in rng.choice(len(zero), min(NSAMP // 2, len(zero)), replace=False)]
    forms, meta, cm = A.quantity_forms(g, cs)
    need = A.audit_set(forms, meta, cm, cs)
    order = np.argsort(sizes)
    recips = {"smallest": int(order[0]), "median": int(order[len(order) // 2]), "largest": int(order[-1])}
    log.info('rep %d sampled %.0fs', rep, time.time() - t0)
    P, groups = pool.prepared(real)
    P.H = 45
    # G0 on the virtual data (M2 fixed, true groups)
    etas = {k: D.eta_for(P, k, "M2", seed=rep) for k in KPIS}
    g0 = G.run_g0(P, {k: "M2" for k in KPIS}, etas, groups, B=2000, yearly=True)
    log.info('rep %d g0 done %.0fs', rep, time.time() - t0)
    C = cc.conclusion_set(g0)
    fid1 = cc.score(C, F.derive_s1(s1, g0, C, H=45)); fid2 = cc.score(C, F.derive_s2(s2rel, g0, C, H=45))
    for spec in ("S1", "S2"):
        B = I.Builder(g.nv); R.add_public(B, g)
        if spec == "S1":
            for Y, cells in s1: R.add_s1_constraints(B, g, cells)
        else:
            R.add_s2_constraints(B, g, s2rel)
        Aa, lb, ub = B.build()
        assert (Aa @ coh.x >= lb - 1e-9).all() and (Aa @ coh.x <= ub + 1e-9).all()
        for adv, rec in [("A3", None), ("A3h", recips["median"])]:
            fixed = None; nd = need
            if rec is not None:
                idx = np.flatnonzero(g.h == rec); fixed = (idx, coh.x[idx]); own = np.zeros(g.nv, bool); own[idx] = True
                nd = [i for i in need if (forms[i] > 0)[~own].any()]
            res = I.audit([forms[i] for i in nd], Aa, lb, ub, g.nv, fixed=fixed, time_limit=30.0, n_jobs=NJ, ilp=False)
            iv = dict(zip(nd, res))
            sensq = [i for i in nd if 1 <= meta[i]["true"] <= 9]
            det = [i for i in sensq if iv[i][0] == iv[i][1] and iv[i][2] != "timeout"]
            ncls = 0; ncls_tot = 0
            for c, (fn, fo, fc) in zip(cs, cm):
                if c["n"] >= 1 and (c["O"] == 0 or c["n"] == c["O"]) and fn in iv:
                    ncls_tot += 1
                    if iv[fn][0] >= 1 and ((c["O"] == 0 and iv[fo][1] == 0) or (c["n"] == c["O"] and iv[fc][1] == 0)):
                        ncls += 1
            log.info('rep %d %s %s audited %.0fs', rep, spec, adv, time.time() - t0)
            done.append(dict(rep=rep, spec=spec, adversary=adv, recipient=("" if rec is None else [k for k, v in recips.items() if v == rec][0]),
                             n_sensitive_audited=len(sensq), M1_rate=len(det) / max(1, len(sensq)), M3_rate=ncls / max(1, ncls_tot), timeouts=sum(1 for v in iv.values() if v[2] == "timeout"),
                             recall=(fid1 if spec == "S1" else fid2)["recall"], error=(fid1 if spec == "S1" else fid2)["error"],
                             s2_merge_share=(float(np.mean([r["merged"] or r["hosp_only"] for r in s2rel if r["h"] >= 0])) if spec == "S2" else np.nan),
                             n_sens_cells_total=len(sens)))
    rc.cache_pickle(done, "rt1_rows.pkl")
    log.info("rep %d done (%.0fs)", rep, time.time() - t0)
df = pd.DataFrame(done)
rc.save_agg(df.groupby(["spec", "adversary", "recipient"]).agg(M1_rate=("M1_rate", "mean"), M3_rate=("M3_rate", "mean"), recall=("recall", "mean"), error=("error", "mean"),
                                                            s2_merge_share=("s2_merge_share", "mean"), timeouts=("timeouts", "sum"), reps=("rep", "nunique")).reset_index(), "rt1_summary", sub="supplementary")
log.info("R-T1 done")
