"""Budget and composition for the Section-15 release (15.3.8, Amendment A decision 4). Pure eps-DP, basic composition."""
from __future__ import annotations

import numpy as np

FRACTIONS = dict(X=0.55, E=0.10, V=0.10, W=0.05, SR=0.20)
KPI_SENS = dict(X=2.0, E=1.0, V=0.25, W=np.sqrt(3.0) / 9.0, SR=4.0)
KPIS = ("K1", "K2", "K3", "K4")


def budget_central(eps_total: float, kpis=KPIS, peer_mode: str = "mpc", kpi_frac: float = 1.0) -> dict:
    """peer_mode 'mpc' (Amendment A): peers consume no eps; the KPI part is eps_total * kpi_frac, split equally over `kpis`
    (kpi_frac = 0.5 gives C-MPC-half). peer_mode 'dp' (C-MAIN, C-TEE, C-EXP, C-LAP): eps_peer = eps_total / 2 and the other half
    is split equally over the KPIs. Returns eps parts and Laplace scales (inf eps -> zero scales)."""
    if peer_mode not in ("mpc", "dp"):
        raise ValueError(peer_mode)
    kpis = tuple(kpis)
    if peer_mode == "mpc":
        eps_peer, kpi_total = 0.0, eps_total * kpi_frac
    else:
        eps_peer, kpi_total = eps_total / 2.0, eps_total / 2.0
    eps_K = kpi_total / len(kpis)
    parts = {k: {c: FRACTIONS[c] * eps_K for c in FRACTIONS} for k in kpis}
    scale = {k: {c: (0.0 if np.isinf(eps_K) else KPI_SENS[c] / parts[k][c]) for c in FRACTIONS} for k in kpis}
    return dict(eps_total=eps_total, peer_mode=peer_mode, eps_peer=eps_peer, eps_K=eps_K, parts=parts, scale=scale,
                eps_spent=eps_peer + sum(sum(parts[k].values()) for k in kpis))


def assert_composition(b: dict, tol: float = 1e-12):
    """The sum of every released component's eps equals the spent budget (and never exceeds the intended total)."""
    tot = b["eps_peer"] + sum(sum(b["parts"][k].values()) for k in b["parts"])
    if np.isinf(tot):
        return
    assert abs(tot - b["eps_spent"]) <= tol * max(1.0, tot), (tot, b["eps_spent"])
    if b["peer_mode"] == "dp":
        assert abs(tot - b["eps_total"]) <= tol * max(1.0, tot)
    else:
        assert tot <= b["eps_total"] + tol
