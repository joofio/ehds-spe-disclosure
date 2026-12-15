"""T0: G0 on ObsCare (decisions D1-D5s, funnel, conclusions) and power of the W0 funnel. Aggregates only."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from spebench import run_common as rc, decisions as D, g0 as G, conclusions as cc, MASTER_SEED
from spebench.grid import KPIS

log = rc.start("t0")
t0 = time.time()
R = rc.Real(log)
P, cfg = R.P, R.cfg
d1 = D.d1_tiers(R.c1, cfg)
log.info("D1 done")
choice, losses, etas_all = D.d3_choose(P, seed=int(rc.config()["master_seed"]) % 2**31)
log.info("D3 choice %s (%.0fs)", choice, time.time() - t0)
Dm = R.dist.D(P)
labels = D.d2_partition(Dm, 3, 2)
ks = D.d2s_k(Dm)
sil = {k: None for k in (2, 3, 4)}
from peerbench.clustering import select_k, cluster, silhouettes
_, rows = select_k(Dm, [2, 3, 4], "pam", 2, 0)
log.info("D2 labels %s, k_hat %s", labels, ks)
etas = {k: etas_all[(k, choice[k])] for k in KPIS}
g0 = G.run_g0(P, choice, etas, labels, B=2000, yearly=True)
C = cc.conclusion_set(g0)
log.info("G0 done: |C|=%d (%.0fs)", len(C), time.time() - t0)
pat, cov = D.d4_pattern(P)
dec = dict(d1=d1, d3=choice, d3_losses=losses, d2=tuple(int(v) for v in labels), d2s=ks, d4_pattern=pat, d4_cov=cov, d4s=D.d4s_merges(P),
           d5s=D.d5s_tau(g0), silhouettes=rows)
rc.cache_pickle(dict(dec=dec, g0=g0, C=C, labels=labels, D=Dm), "g0_real.pkl")

# ---- tables (aggregates; hospitals H1-H9) ----
names = [f"H{i + 1}" for i in range(P.H)]
rows_ = []
for k in KPIS:
    w = g0["per"][(k, "Wall")]; sr = g0["sr"][(k, "Wall")]
    for h in range(P.H):
        if h in w["act"]:
            rows_.append(dict(kpi=k, hospital=names[h], n=int(w["n"][h]), oe=round(w["oe"][h], 3), z=round(w["z"][h], 3) if not np.isnan(w["z"][h]) else np.nan,
                              alert=w["flag"][h], alarm=w["alarm"][h], rank_tertile=w["tert"][h], sr_pct=round(100 * sr["sr"][h], 1), sr_flag=sr["flag"][h],
                              group=int(labels[h])))
tab = pd.DataFrame(rows_)
rc.save_agg(tab, "t0_g0_flags", count_cols=["n"])
rc.save_agg(pd.DataFrame([dict(kpi=k, tau2_dl=g0["tau2"][k], spec=choice[k], alert_n=int(np.nansum(np.abs(g0["per"][(k, 'Wall')]['flag']))),
                               alarm_n=int(np.nansum(np.abs(g0["per"][(k, 'Wall')]['alarm']))), logloss_M1=losses[k]["M1"], logloss_M2=losses[k]["M2"],
                               logloss_M3=losses[k]["M3"]) for k in KPIS]), "t0_tau2_spec")
rc.save_agg(pd.DataFrame(dict(hospital=names, group=labels)), "t0_partition")
rc.save_agg(pd.DataFrame([dict(kpi=k, hospital=names[h], driving_R7=int(g0["c6"][k][h])) for k in KPIS for h in range(P.H) if g0["c6"][k][h] >= 0]), "t0_c6", sub="supplementary")
rc.save_agg(pd.DataFrame([dict(decision="D1", value=str(d1["tiers"]), method=str(d1["method"])), dict(decision="D3", value=str(choice)),
                          dict(decision="D2", value=str(list(map(int, labels)))), dict(decision="D2s", value=str(ks)), dict(decision="D5s", value=str(dec["d5s"])),
                          dict(decision="D4", value=f"pass share {pat[cov[:, :, None, None].repeat(7, 2).repeat(4, 3)].mean():.3f}")]), "t0_decisions", sub="supplementary")
degenerate = all(np.nansum(np.abs(g0["per"][(k, "Wall")]["flag"])) == 0 for k in KPIS)
json.dump(dict(degenerate_all_kpis_zero_alert=bool(degenerate), n_conclusions=len(C)), open(rc.RESULTS / "tables" / "t0_degeneracy.json", "w"))

# ---- power (K1 plasmode, scale-matched tau0^2) ----
import funnel_w0 as fw
from peerbench.central.plasmode import simulate_plasmode
from peerbench.central import kpi_release as kr
from peerbench.clustering import peers_from_labels
from scipy.special import expit
cfgT0 = rc.config()["t0_power"]
y, den = P.y_den("K1"); eta = etas["K1"][den]; hosp = P.h[den]
peers = peers_from_labels(labels)
Pm = kr.peer_matrix(peers, P.H)
p = expit(eta)
E = np.bincount(hosp, p, P.H); V = np.bincount(hosp, p * (1 - p), P.H); W = np.bincount(hosp, p * (1 - p) * (1 - 2 * p), P.H)
nh = np.bincount(hosp, minlength=P.H)
terc = np.zeros(P.H, int); o = np.argsort(nh)
for j, h in enumerate(o): terc[h] = min(2, j * 3 // P.H)
rows_ = []
for OR in cfgT0["ORs"]:
    hit = np.zeros(P.H); cnt = np.zeros(P.H)
    for r in range(cfgT0["R"]):
        pl = r % P.H
        rng = rc.rng_for(0, int(OR * 100), r)
        ys = simulate_plasmode(eta, hosp, cfgT0["tau0_2"], {pl: 1}, OR, rng, P.H)
        X = np.bincount(hosp, ys - p, P.H)
        z, thr, fl = fw.flags_contrast_boot(X, E, V, W, peers, G.crn_rng(0, 0), B=2000)
        cnt[pl] += 1; hit[pl] += bool(fl[0][pl] and z[pl] > 0)
    for t in range(3):
        m = terc == t
        rows_.append(dict(OR=OR, tercile=t, power=hit[m].sum() / cnt[m].sum()))
    rows_.append(dict(OR=OR, tercile="all", power=hit.sum() / cnt.sum()))
    log.info("power OR=%s: %.3f", OR, hit.sum() / cnt.sum())
rc.save_agg(pd.DataFrame(rows_), "t0_power", sub="supplementary")
log.info("T0 finished in %.0fs", time.time() - t0)
