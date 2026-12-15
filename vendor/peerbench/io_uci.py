"""UCI Heart Disease (4 centres): public data; the only network access of the project."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SITES = {"cleveland": "Cleveland", "hungarian": "Hungary", "switzerland": "Switzerland", "va": "VA"}
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.{}.data"


def download_uci_heart(directory) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for s in SITES:
        f = d / f"processed.{s}.data"
        if not f.exists():
            urllib.request.urlretrieve(URL.format(s), f)


def load_uci_heart(directory) -> pd.DataFrame:
    parts = []
    for s, name in SITES.items():
        df = pd.read_csv(Path(directory) / f"processed.{s}.data", header=None, names=COLS, na_values="?")
        df["site"] = name
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    for c in COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out
