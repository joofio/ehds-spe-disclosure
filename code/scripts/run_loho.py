"""G0-LOHO sensitivity (spec 1.2): O/E from leave-one-hospital-out M2 models with the W0 funnel; report flag agreement with G0."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from spebench import run_common as rc, g0 as G
from spebench.grid import KPIS
from peerbench.riskmodel import fit_logit, linpred
from peerbench.central import kpi_release as kr
from peerbench.clustering import peers_from_labels
from peerbench.sharing import coordinator as co
from scipy.special import expit

log = rc.start("loho")
real = rc.Real(log); P = real.P
cache = rc.load_pickle("g0_real.pkl"); g0 = cache["g0"]; labels = cache["labels"]
peers = peers_from_labels(labels)
M = P.design("M2")
rows = []
for ki, k in enumerate(KPIS):
    y, den = P.y_den(k)
    w = g0["per"][(k, "Wall")]
    act = w["act"]; pe = co.restrict_peers(peers, act)
    thr = w["thr"]; t2 = w["tau2"]
    ok = [i for i in range(len(act)) if len(pe[i]) > 0]
    oe = np.full(P.H, np.nan); z = np.full(P.H, np.nan)
    for i, h in enumerate(act):
        if i not in ok:
            continue
        use = den & (P.h != h)
        m = fit_logit(M[use], y[use], polish=True)
        eta = linpred(m, M)
        st = kr.kpi_stats(eta, y, den, P.h, P.H)
        Xa, Ea, Va, Wa = (st[c][act] for c in ("X", "E", "V", "W"))
        al = kr.alpha_taylor(Xa, Va, Wa, pe)
        o, s, Eadj, Vadj = kr.oe_taylor(Xa, Ea, Va, Wa, al)
        c = Vadj[i] / Eadj[i]; VP = Va[pe[i]].sum(); q = (Va[pe[i]] ** 2).sum() / VP ** 2
        z[h] = (o[i] - 1) / np.sqrt(s[i] ** 2 + c ** 2 * t2 * (1 + q) + c ** 2 / VP); oe[h] = o[i]
    sub = [h for h in act if not np.isnan(z[h])]
    # G0 thresholds are per hospital among the hospitals with peers (same order as in G0)
    thr_h = {h: thr[0][j] for j, h in enumerate([h for h in act if not np.isnan(w["z"][h])])}
    f_loho = {h: int(np.sign(z[h]) * (abs(z[h]) > thr_h[h])) for h in sub if h in thr_h}
    f_g0 = {h: int(w["flag"][h]) for h in sub if h in thr_h}
    diff = sum(f_loho[h] != f_g0[h] for h in f_g0)
    rows.append(dict(kpi=k, n_hospitals=len(f_g0), alert_g0=int(sum(abs(v) for v in f_g0.values())), alert_loho=int(sum(abs(v) for v in f_loho.values())), flags_differing=diff,
                     max_abs_dlogoe=float(np.nanmax(np.abs(np.log(oe[sub]) - np.log(w["oe"][sub]))))))
    log.info("%s %s", k, rows[-1])
rc.save_agg(pd.DataFrame(rows), "g0_loho", sub="supplementary")
