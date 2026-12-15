"""Small-cell suppression baseline (T-trusted only; no formal guarantee) and the differencing attack on it."""
from __future__ import annotations

import numpy as np


def suppress(tab: np.ndarray, k_s: int):
    """tab: (cells x layers) counts. Cells with total < k_s are set aside; their mass is returned as one 'other' vector."""
    tab = np.asarray(tab)
    small = tab.sum(axis=1) < k_s
    return tab[~small], tab[small].sum(axis=0), small


def suppress_package_tables(pkg, k_s: int):
    """In place: sub-threshold cells (decided on the K1 table) are removed from every tab:* part (sparse) or zeroed
    (dense); their mass is kept as one 'other:*' vector, which the coordinator ignores."""
    small = pkg.parts["tab:K1"].sum(axis=1) < k_s
    sparse = "tab_ids" in pkg.parts
    for name in [n for n in pkg.parts if n.startswith("tab:")]:
        T = pkg.parts[name]
        pkg.parts["other:" + name[4:]] = T[small].sum(axis=0)
        if sparse:
            pkg.parts[name] = T[~small]
        else:
            T = T.copy(); T[small] = 0; pkg.parts[name] = T
    if sparse:
        pkg.parts["tab_ids"] = pkg.parts["tab_ids"][~small]
    pkg.meta["suppressed_k"] = int(k_s)
    pkg.meta["n_suppressed_cells"] = int(small.sum())


def differencing_attack(tab_t1: dict, tab_t2: dict, k_s: int) -> dict:
    """tab_t1, tab_t2: published suppressed cumulative tables {cell id: count} for periods <= t1 and <= t2 (sub-threshold
    cells are absent). The attacker subtracts: a cell visible in both gives the t2-only count exactly, including
    counts below k_s."""
    rec_cells, rec_pat = 0, 0
    for cid, c2 in tab_t2.items():
        if cid in tab_t1:
            d = c2 - tab_t1[cid]
            if 0 < d < k_s:
                rec_cells += 1; rec_pat += int(d)
    return dict(n_cells_recovered=rec_cells, n_patients_recovered=rec_pat)


def marginal_recovery(n_stratum: np.ndarray, visible: dict, suppressed_by_stratum: dict) -> dict:
    """Variant 2: the attacker knows which cells are suppressed (flagged, count hidden) and the published stratum totals.
    A suppressed cell that is the only suppressed one of its stratum is recovered as total - sum(visible)."""
    rec_cells = rec_pat = 0
    for s, cells in suppressed_by_stratum.items():
        if len(cells) == 1:
            rec_cells += 1; rec_pat += int(n_stratum[s] - visible.get(s, 0))
    return dict(n_cells_recovered=rec_cells, n_patients_recovered=rec_pat)
