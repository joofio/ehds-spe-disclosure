"""Write guards (spec 7.2): no patient-derived data under OneDrive, counts < 10 shown as '<10', no large frames."""
from pathlib import Path
import pandas as pd
from . import CACHE, SPE_CACHE, LOGDIR
from peerbench import privacy_guard as pg


def assert_no_onedrive(path) -> Path:
    return pg.assert_safe_path(path)


def cache_dir(sub="spe") -> Path:
    d = assert_no_onedrive(CACHE / sub)
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe_write(df: pd.DataFrame, path, count_cols=(), also=None, min_cell=10, max_rows=1000) -> Path:
    """Aggregates only: suppress count columns < 10, refuse frames with > max_rows rows."""
    if len(df) > max_rows:
        raise PermissionError(f"Refusing to write {len(df)} rows (> {max_rows})")
    out = pg.suppress_small_cells(df, list(count_cols), min_cell, also) if count_cols else df
    return pg.safe_to_csv(out, path, max_rows=max_rows)


def write_synthetic(df: pd.DataFrame, path) -> Path:
    """Patient-derived (synthetic ObsCare) frames may only be written under ~/.cache/obscare-bench (never OneDrive)."""
    p = assert_no_onedrive(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p) if str(p).endswith(".parquet") else df.to_csv(p, index=False)
    return p
