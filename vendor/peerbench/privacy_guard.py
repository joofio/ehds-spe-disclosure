"""Data-protection helpers (methods_spec Section 10.1)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

FORBIDDEN_SUBSTR = ("onedrive", "cloudstorage")
PATIENT_KEYS = ("patient", "id_utente", "nir", "episodio", "episode", "row_id", "data_parto")


def assert_safe_path(p) -> Path:
    """Raise if p is under OneDrive / CloudStorage (for patient-level caches)."""
    rp = str(Path(p).expanduser().resolve()).lower()
    if any(s in rp for s in FORBIDDEN_SUBSTR):
        raise PermissionError(f"Refusing patient-level path under cloud-synced folder: {p}")
    return Path(p).expanduser()


def suppress_small_cells(df: pd.DataFrame, count_cols, min_count: int = 10, also=None) -> pd.DataFrame:
    """Replace patient-count cells < min_count by '<10'.

    `count_cols` must be given explicitly (patient counts only; hospital counts must NOT be passed).
    `also`: dict {count_col: [dependent columns]} whose cells are blanked to '<10' when the count is small
    (e.g. a rate computed from a small count).
    """
    out = df.copy()
    for c in count_cols:
        if c not in out.columns:
            continue
        small = pd.to_numeric(out[c], errors="coerce") < min_count
        deps = (also or {}).get(c, [])
        out[c] = out[c].astype(object)
        out.loc[small, c] = f"<{min_count}"
        for d in deps:
            if d in out.columns:
                out[d] = out[d].astype(object)
                out.loc[small, d] = f"<{min_count}"
    return out


def safe_to_csv(df: pd.DataFrame, path, max_rows: int = 1000, index: bool = False, **kw) -> Path:
    """Write an aggregated table; refuse large frames carrying patient-level keys."""
    cols = [str(c).lower() for c in df.columns]
    if len(df) > max_rows and any(any(k in c for k in PATIENT_KEYS) for c in cols):
        raise PermissionError("Refusing to write a large frame with patient-level key columns")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, **kw)
    return path
