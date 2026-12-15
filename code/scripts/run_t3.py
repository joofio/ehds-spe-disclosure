"""T3: cross-channel attack (C1 alone, C2 alone, C1 + C2) under S1 and S2 for each generator. Resumable, aggregates only."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from joblib import Parallel, delayed
from peerbench.clustering import peers_from_labels
from spebench import run_common as rc, reports as R, ilp as I, crosschannel as X, transfer as T, attacks as A
from spebench.grid import KPIS

NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 12
log = rc.start("t3")
conf = rc.config()
TL = conf["ilp"]["time_limit_s"]
GENS3 = ("IM", "CART", "MST")

def base():
    real, cache, _ = T.ctx()
    coh = real.s.coh
    pl = peers_from_labels(np.asarray(cache["dec"]["d2"]))
    peers = {k: pl for k in KPIS}
    s1 = R.s1_release(coh, peers)
    s2rel = R.s2_release(coh)
    g = coh.grid
    out = {}
    for spec in ("S1", "S2"):
        B = I.Builder(g.nv); R.add_public(B, g)
        if spec == "S1":
            for Y, cells in s1: R.add_s1_constraints(B, g, cells)
        else:
            R.add_s2_constraints(B, g, s2rel)
        out[spec] = B
    s0y = [c for Y in (2016, 2017, 2018, 2019, 2020, 2021) for c in R.s0_report(coh, peers, Y) if c["tab"] == "B" and c["ptype"] == "Y"]
    seen = {}
    for c in s0y:
        seen.setdefault(c["key"], c)
    targets = [c for c in seen.values() if (1 <= c["O"] <= 9) or (1 <= c["n"] - c["O"] <= 9)]
    forms = [(g.n_mask(c["hs"], c["ts"], c["ss"], c["kpi"]).astype(float), g.o_mask(c["hs"], c["ts"], c["ss"], c["kpi"]).astype(float)) for c in targets]
    tn = np.array([c["n"] for c in targets]); to = np.array([c["O"] for c in targets])
    return real, coh, g, out, forms, tn, to

def syn_fine(real, coh, syn):
    P = T.prepared_from_c1(syn, real)
    g = coh.grid
    X5 = np.zeros((coh.H, 8, 7, 3, 4))
    np.add.at(X5, (P.h, P.year - 2014, P.r7, syn["mode"].to_numpy(), syn["onset"].to_numpy()), 1)
    return np.array([X5[h, t - 2014, s, m, o] for h, t, s, m, o in zip(g.h, g.t, g.s, g.m, g.o)])

def task(gen, spec, rep):
    real, coh, g, builders, forms, tn, to = base()
    syn = T.synthesize(gen, real.c1, rc.rng_for(3, GENS3.index(gen), rep))
    xs = syn_fine(real, coh, syn)
    n_ht = coh.X5.sum(axis=(2, 3, 4))
    p1 = X.c1_fine_prior(xs, g, n_ht)
    B = builders[spec]
    A_, lb, ub = B.build()
    Ae, rhs = X.equality_rows(B)
    p2 = X.ipf_prior(Ae, rhs, g.nv)
    out = {}
    nh, oh = X.estimates(p1, forms); out["C1"] = X.metrics(tn, to, nh, oh)
    x12 = X.l1_solve(A_, lb, ub, X.combine_prior(p1, p2), g.nv, TL)
    if x12 is None:
        return dict(gen=gen, spec=spec, rep=rep, failed=True)
    nh, oh = X.estimates(x12, forms); out["C1+C2"] = X.metrics(tn, to, nh, oh)
    # T3b: fine cells pinned to one patient by the combined estimate; precision of 'this synthetic record exists in the real data' is evaluated on keys
    return dict(gen=gen, spec=spec, rep=rep, **{f"{a}_{k}": v for a, d in out.items() for k, v in d.items()})

def c2_task(spec):
    real, coh, g, builders, forms, tn, to = base()
    B = builders[spec]
    A_, lb, ub = B.build()
    Ae, rhs = X.equality_rows(B)
    p2 = X.ipf_prior(Ae, rhs, g.nv)
    x2 = X.l1_solve(A_, lb, ub, p2, g.nv, TL)
    nh, oh = X.estimates(x2, forms)
    m = X.metrics(tn, to, nh, oh)
    return dict(spec=spec, n_targets=len(tn), **{f"C2_{k}": v for k, v in m.items()})

t0 = time.time()
done = rc.load_pickle("t3_runs.pkl") or []
c2 = [c2_task(s) for s in ("S1", "S2")]
log.info("C2 alone: %s", c2)
have = {(r["gen"], r["spec"], r["rep"]) for r in done}
jobs = [(g, s, r) for g in GENS3 for s in ("S1", "S2") for r in range(conf["synth_R"]) if (g, s, r) not in have]
for i in range(0, len(jobs), NJ * 2):
    done += Parallel(n_jobs=NJ)(delayed(task)(*j) for j in jobs[i:i + NJ * 2])
    rc.cache_pickle(done, "t3_runs.pkl"); log.info("T3 %d/%d %.0fs", len(done), len(GENS3) * 2 * conf["synth_R"], time.time() - t0)
df = pd.DataFrame([r for r in done if not r.get("failed")])
c2d = {r["spec"]: r for r in c2}
rows = []
for (g, s), d in df.groupby(["gen", "spec"]):
    c = c2d[s]
    # C1 alone: its own metric; C2 alone constant; Delta per draw
    delta = d["C1+C2_rho_O"] - np.maximum(d["C1_rho_O"], c["C2_rho_O"])
    rows.append(dict(gen=g, spec=s, n_targets=c["n_targets"], rho_C1=d["C1_rho_O"].mean(), rho_C2=c["C2_rho_O"], rho_C1C2=d["C1+C2_rho_O"].mean(),
                     rho_n_C1=d["C1_rho_n"].mean(), rho_n_C2=c["C2_rho_n"], rho_n_C1C2=d["C1+C2_rho_n"].mean(),
                     mae_C1=d["C1_mae"].mean(), mae_C2=c["C2_mae"], mae_C1C2=d["C1+C2_mae"].mean(),
                     claim_prec_C1C2=d["C1+C2_claim_precision"].mean(), delta=delta.mean(), delta_lo=np.percentile(delta, 2.5), delta_hi=np.percentile(delta, 97.5), draws=len(d)))
rc.save_agg(pd.DataFrame(rows), "t3_amplification", sub="tables")
log.info("T3 done %.0fs", time.time() - t0)
