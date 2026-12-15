"""Metrics M1-M3, reconstruction rate, channel attribution helpers, A1 determinacy (spec 2.5)."""
from __future__ import annotations
import numpy as np
from . import ilp as ilpm


def collect_universe(reports):
    """Unique cells (by key) over all reports of the S0 universe."""
    seen = {}
    for _, cells in reports:
        for c in cells:
            seen.setdefault(c["key"], c)
    return list(seen.values())


def quantity_forms(grid, cells):
    """Distinct linear forms with their true values and metadata. Returns (forms: ndarray (F, nv) bool as float32 rows list, meta list, cell->form ids)."""
    forms, idx, meta, cellmap = [], {}, [], []
    def fid(mask, true, kind):
        key = mask.tobytes()
        if key not in idx:
            idx[key] = len(forms); forms.append(np.asarray(mask, bool)); meta.append(dict(true=float(true), kind=kind))
        return idx[key]
    for c in cells:
        nm = grid.n_mask(c["hs"], c["ts"], c["ss"], c["kpi"]); om = grid.o_mask(c["hs"], c["ts"], c["ss"], c["kpi"])
        fn = fid(nm, c["n"], "n"); fo = fid(om, c["O"], "O")
        # n - O: restrict to denominator patients without the outcome
        fc = fid(nm & ~om, c["n"] - c["O"], "c")
        cellmap.append((fn, fo, fc))
    return forms, meta, cellmap


def patients_union(grid, x, forms, ids):
    """Distinct patients in the union of the supports of the given forms (true counts)."""
    if not ids:
        return 0.0
    m = np.zeros(grid.nv, bool)
    for i in ids:
        m |= forms[i] > 0
    return float(x[m].sum())


def summarise(grid, x, cells, forms, meta, cellmap, iv, total_patients):
    """iv: {form id: (min, max, status)}. Returns M1, M2, M3 etc. (counts, patients, share)."""
    sens = [i for i, m in enumerate(meta) if 1 <= m["true"] <= 9 and i in iv]
    det = [i for i in sens if iv[i][0] == iv[i][1] and iv[i][2] != "timeout"]
    near = [i for i in sens if iv[i][2] != "timeout" and iv[i][1] - iv[i][0] <= 2]
    cls_cells = 0; cls_ids = []
    for c, (fn, fo, fc) in zip(cells, cellmap):
        if c["n"] < 1:
            continue
        ok = False
        if fn in iv and iv[fn][2] != "timeout" and iv[fn][0] >= 1:
            if c["O"] == 0 and fo in iv and iv[fo][1] == 0:
                ok = True
            if c["n"] - c["O"] == 0 and fc in iv and iv[fc][1] == 0:
                ok = True
        if ok:
            cls_cells += 1; cls_ids += [fn]
    ones = [i for i in det if meta[i]["true"] == 1]
    return dict(n_sensitive=len(sens), M1=len(det), M1_patients=patients_union(grid, x, forms, det),
                M1_share=patients_union(grid, x, forms, det) / total_patients, M2=len(near),
                min_width_sens=min([iv[i][1] - iv[i][0] for i in sens if iv[i][2] != "timeout"], default=np.nan),
                M3_cells=cls_cells, M3_patients=patients_union(grid, x, forms, cls_ids), M3_share=patients_union(grid, x, forms, cls_ids) / total_patients,
                unique_patients=patients_union(grid, x, forms, ones), timeouts=sum(1 for v in iv.values() if v[2] == "timeout"))


def audit_set(forms, meta, cellmap, cells, sens_only=True):
    """Form ids that must be audited: sensitive quantities + class-disclosure checks (O for O=0 cells, n-O for n-O=0 cells, and n)."""
    need = {i for i, m in enumerate(meta) if 1 <= m["true"] <= 9}
    for c, (fn, fo, fc) in zip(cells, cellmap):
        if c["n"] >= 1 and c["O"] == 0:
            need |= {fn, fo}
        if c["n"] >= 1 and c["n"] - c["O"] == 0:
            need |= {fn, fc}
    return sorted(need)


def a1_determinacy_counts(changed):
    """Share of patients whose KPI outcome is determined by a count-based release: dict fine-cell -> bool changed under the flip."""
    return changed
