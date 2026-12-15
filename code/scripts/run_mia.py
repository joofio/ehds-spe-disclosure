"""C1 disclosure: targeted MIA (count and DCR statistics), attribute inference, reproduction of uniques. Resumable, aggregates only."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from joblib import Parallel, delayed
from spebench import run_common as rc, transfer as T, mia_synth as M, decisions as D
from spebench.synth import schema as sc

NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 12
log = rc.start("mia")
conf = rc.config()
GENS = ("IM", "CART", "MST")
HOSP = {"H2": 1, "H9": 8, "H3": 2}
NREP = conf["mia"]["n_in"]
cols = sc.VISIT

def gen_arr(gen):
    def f(arr, rng):
        df = pd.DataFrame(arr, columns=cols)
        return T.fit_sample_frame(gen, df, len(df), rng)[cols].to_numpy()
    return f

def setup(h):
    real, cache, _ = T.ctx()
    c1h = real.c1[real.c1["h"] == h]
    Darr = c1h[cols].to_numpy()
    rng = rc.rng_for(6, h, 0)
    rnd = rng.choice(len(Darr), conf["mia"]["random_targets"], replace=False)
    vul = M.vulnerable_targets(Darr, cols, k=conf["mia"]["knn_gower"], top=conf["mia"]["vulnerable_targets"], rng=rng)
    other = real.c1[real.c1["h"] != h][cols].to_numpy()
    repl = other[rng.choice(len(other), 2000, replace=False)]
    return Darr, rnd, vul, repl

def in_task(gen, h, r):
    Darr, rnd, vul, _ = setup(h)
    tg = np.concatenate([rnd, vul])
    syn = gen_arr(gen)(Darr, rc.rng_for(6, 100 + GENS.index(gen) * 10 + h, r))
    return M.stats_for_targets(syn, Darr[tg], cols)

def out_task(gen, h, ti):
    Darr, rnd, vul, repl = setup(h)
    tg = np.concatenate([rnd, vul])[ti]
    rng = rc.rng_for(6, 500 + GENS.index(gen) * 100 + h, ti)
    res = []
    for r in range(NREP):
        D_out = Darr.copy(); D_out[tg] = repl[rng.integers(len(repl))]
        syn = gen_arr(gen)(D_out, np.random.default_rng(rng.integers(2**31)))
        res.append(M.mia_stats(syn, Darr[tg], cols))
    return np.array(res)

done = rc.load_pickle("mia_runs.pkl") or {}
t0 = time.time()
for gen in GENS:
    for hn, h in HOSP.items():
        if ("in", gen, hn) not in done:
            r = Parallel(n_jobs=NJ)(delayed(in_task)(gen, h, i) for i in range(NREP))
            done[("in", gen, hn)] = np.stack(r)          # NREP x targets x 2
            rc.cache_pickle(done, "mia_runs.pkl"); log.info("in %s %s %.0fs", gen, hn, time.time() - t0)
        if ("out", gen, hn) not in done:
            r = Parallel(n_jobs=NJ)(delayed(out_task)(gen, h, ti) for ti in range(20))
            done[("out", gen, hn)] = np.stack(r, axis=1)   # NREP x targets x 2
            rc.cache_pickle(done, "mia_runs.pkl"); log.info("out %s %s %.0fs", gen, hn, time.time() - t0)

rows = []
for gen in GENS:
    for hn in HOSP:
        sin, sout = done[("in", gen, hn)], done[("out", gen, hn)]
        for ti in range(20):
            kind = "random" if ti < 10 else "vulnerable"
            for j, st in enumerate(("count", "dcr")):
                m = M.attack_metrics(sin[:, ti, j], sout[:, ti, j])
                rows.append(dict(gen=gen, hospital=hn, target_type=kind, stat=st, auc=m["auc"], tpr_at_fpr_001=m["tpr_at_fpr_0.01"]))
res = pd.DataFrame(rows)
agg = res.groupby(["gen", "hospital", "target_type", "stat"]).agg(auc_mean=("auc", "mean"), auc_max=("auc", "max"), tpr_mean=("tpr_at_fpr_001", "mean")).reset_index()
rc.save_agg(agg, "c1_mia", sub="tables")
prim = []
for gen in GENS:
    best = 0.0
    for hn in HOSP:
        v = agg[(agg.gen == gen) & (agg.hospital == hn) & (agg.target_type == "vulnerable")].auc_mean.max()
        best = max(best, v)
    prim.append(dict(gen=gen, primary_mia=best))
rc.save_agg(pd.DataFrame(prim), "c1_mia_primary", sub="tables")
log.info("MIA done %.0fs", time.time() - t0)

# ---- attribute inference and uniques (per hospital) ----
def attr_task(gen, h):
    from peerbench.riskmodel import fit_logit, linpred
    real, cache, _ = T.ctx()
    c1h = real.c1[real.c1["h"] == h].reset_index(drop=True)
    rows_h = np.flatnonzero(real.c1["h"].to_numpy() == h)
    Mreal = real.P.design("M2")[rows_h]
    y_h = (c1h["mode"].to_numpy() == 2).astype(int)
    rng = rc.rng_for(6, 900 + GENS.index(gen), h)
    fn = lambda df, n, r: T.fit_sample_frame(gen, df, n, r)
    out, syn = M.attribute_inference(fn, c1h, Mreal, y_h, rng)
    # logistic M2 fitted on the synthetic data
    syn2 = syn.copy(); syn2["h"] = h
    Ps = T.prepared_from_c1(syn2, real)
    ys = (syn["mode"].to_numpy() == 2).astype(int)
    m = fit_logit(Ps.design("M2"), ys)
    res = {}
    for nm in ("A", "B"):
        ti = out[nm]["ti"]
        lg = linpred(m, Mreal[ti])
        res[nm] = (M.auc_safe(out[nm]["y"], out[nm]["knn"]), M.auc_safe(out[nm]["y"], lg))
    # uniques
    full = fn(c1h, len(c1h), rng)
    key = lambda df: pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
    kr_, ks_ = key(c1h), set(key(full))
    u, inv, cnt = np.unique(kr_, return_inverse=True, return_counts=True)
    uniq = cnt[inv] == 1
    rep = float(np.mean([k in ks_ for k in kr_[uniq]])) if uniq.any() else np.nan
    return dict(gen=gen, h=h, knn_A=res["A"][0], knn_B=res["B"][0], lr_A=res["A"][1], lr_B=res["B"][1], uniques_share=float(uniq.mean()), uniques_reproduced=rep)

t = time.time()
ar = Parallel(n_jobs=NJ)(delayed(attr_task)(g, h) for g in GENS for h in range(9))
ad = pd.DataFrame(ar)
ad["hospital"] = ["H%d" % (h + 1) for h in ad.h]
ad["pred_A"] = np.where(ad[["knn_A", "lr_A"]].max(axis=1) == ad.knn_A, "knn", "lr")
ad["adv_knn"] = ad.knn_A - ad.knn_B; ad["adv_lr"] = ad.lr_A - ad.lr_B
ad["advantage"] = np.where(ad.pred_A == "knn", ad.adv_knn, ad.adv_lr)
rc.save_agg(ad.drop(columns="h"), "c1_attribute_uniques", sub="supplementary")
rc.save_agg(ad.groupby("gen").agg(advantage_mean=("advantage", "mean"), advantage_max=("advantage", "max"), uniques_reproduced=("uniques_reproduced", "mean")).reset_index(),
            "c1_attribute_summary", sub="tables")
log.info("attribute/uniques done %.0fs", time.time() - t)
