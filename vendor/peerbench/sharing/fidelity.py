"""Fidelity metrics between two benchmarking results (methods_spec 13.7.2) and the equivalence rule."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

from .. import agreement as ag
from .coordinator import Out

MARGINS = dict(ari=0.80, spearman_D=0.90, sr_pp=0.5, log_oe=0.02, flags_frac=0.05, rank_rho=0.90)


def _jacc(PA: dict, PB: dict) -> float:
    v = []
    for h in PA:
        a, b = set(PA[h]), set(PB[h])
        v.append(1.0 if not (a | b) else len(a & b) / len(a | b))
    return float(np.mean(v))


def peer_metrics(rel: Out, ref: Out, k: int | None, nn1=False) -> dict:
    m = dict(spearman_D=ag.spearman_upper(rel.D, ref.D))
    if k is not None:
        la, lb = rel.labels.get(k), ref.labels.get(k)
        m["ari"] = ag.ari(la, lb) if la is not None and lb is not None else np.nan
        m["jaccard_peers"] = _jacc(rel.peers[f"k{k}"], ref.peers[f"k{k}"]) if la is not None and lb is not None else np.nan
    m["jaccard_knn"] = _jacc(rel.peers["knn"], ref.peers["knn"])
    if nn1:
        m["nn1_agree"] = float(np.mean([rel.peers["nn1"][h] == ref.peers["nn1"][h] for h in rel.peers["nn1"]]))
    return m


def kpi_metrics(rel: Out, ref: Out, kpi: str, defname: str) -> dict:
    a, b = rel.kpi[kpi], ref.kpi[kpi]
    act = a.active & b.active
    d = dict(n_active=int(act.sum()))
    d["sr_max_pp"] = float(np.nanmax(np.abs(a.sr - b.sr)[act]) * 100); d["sr_mean_pp"] = float(np.nanmean(np.abs(a.sr - b.sr)[act]) * 100)
    ra, rb = a.by_def[defname], b.by_def[defname]
    dl = np.abs(ra["logoe"] - rb["logoe"])[act]
    d["logoe_max"] = float(np.nanmax(dl)); d["logoe_mean"] = float(np.nanmean(dl))
    d["flag_diff"] = int((ra["flag"][act] != rb["flag"][act]).sum())
    za, zb = ra["z_re"][act], rb["z_re"][act]
    d["rank_rho"] = (1.0 if np.allclose(za, zb, atol=1e-9, equal_nan=True) else float(spearmanr(za, zb)[0])) if len(za) > 2 else np.nan
    d["rank_maxdiff"] = float(np.max(np.abs(rankdata(za) - rankdata(zb))))
    return d


def compare(rel: Out, ref: Out, kpis, ks=(2, 3, 4), nn1=False) -> list[dict]:
    """Long list of metric rows: one dict per (k or 'knn'/'nn1', kpi, metric)."""
    rows = []
    for k in ks:
        pm = peer_metrics(rel, ref, k, nn1)
        for kp in kpis:
            if f"k{k}" not in rel.peers or f"k{k}" not in ref.peers:
                continue
            km = kpi_metrics(rel, ref, kp, f"k{k}")
            rows.append(dict(k=k, kpi=kp, **pm, **km))
    if nn1:
        pm = peer_metrics(rel, ref, None, True)
        for kp in kpis:
            rows.append(dict(k=0, kpi=kp, **pm, **kpi_metrics(rel, ref, kp, "nn1")))
    rows_k = dict(k_hat_agree=float(rel.k_hat == ref.k_hat) if rel.k_hat is not None else np.nan)
    for r in rows:
        r.update(rows_k)
    return rows


def equivalent(rows: list[dict], kpi: str, H: int, margins=MARGINS, flags_abs: int | None = None) -> bool:
    """Equivalent when every margin holds at every k for the given KPI (peer criteria are KPI-independent)."""
    fmax = flags_abs if flags_abs is not None else max(1, int(np.floor(margins["flags_frac"] * H + 1e-9))) if H > 9 else 1
    rr = [r for r in rows if r["kpi"] == kpi]
    if not rr:
        return False
    for r in rr:
        ok = (r["spearman_D"] >= margins["spearman_D"] and r["sr_max_pp"] <= margins["sr_pp"] and r["logoe_max"] <= margins["log_oe"]
              and r["flag_diff"] <= fmax and r["rank_rho"] >= margins["rank_rho"])
        if "ari" in r and r["k"] != 0:
            ok = ok and r["ari"] >= margins["ari"]
        if not ok:
            return False
    return True
