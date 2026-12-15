"""ObsCare loader. Reads in place; never copies. Never logs rows."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

NA_VALUES = ["", "NA", "NaN", "NULL"]


def load_obscare(path) -> pd.DataFrame:
    path = Path(path).expanduser()
    return pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=NA_VALUES)
