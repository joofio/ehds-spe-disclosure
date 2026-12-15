"""Robson Ten-Group Classification derivation and validation (methods_spec Section 1.7).

No outcome information is used: the functions only read the component columns listed below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

R7_GROUPS = ["1+2", "3+4", "5", "6", "7", "9", "10"]
R7_MAP = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 3, 7: 4, 9: 5, 10: 6}
COMPONENTS = ["parity", "prevcs", "presentation", "ga_delivery", "onset"]


def _base(df: pd.DataFrame):
    par = df["parity"].to_numpy(dtype=float)
    prev = df["prevcs"].to_numpy(dtype=float) >= 1
    pres = df["presentation"].to_numpy(dtype=float)           # 0 cephalic, 1 breech, 2 other
    ga = df["ga_delivery"].to_numpy(dtype=float)
    return par == 0, prev, pres, ga


def robson7(df: pd.DataFrame) -> np.ndarray:
    """Onset-free R7 index 0..6 (1+2, 3+4, 5, 6, 7, 9, 10); no onset or outcome needed."""
    nul, prev, pres, ga = _base(df)
    g = np.zeros(len(df), dtype=int)               # default 0 = '1+2'
    other = pres == 2
    breech = pres == 1
    preterm = ga < 37
    cls = np.full(len(df), 1)                      # 3+4 default (multiparous w/o prevCS)
    cls = np.where(nul, 0, cls)
    cls = np.where(prev & ~nul, 2, cls)
    cls = np.where(preterm & ~breech & ~other, 6, cls)
    cls = np.where(breech & ~other & nul, 3, cls)
    cls = np.where(breech & ~other & ~nul, 4, cls)
    cls = np.where(other, 5, cls)
    return cls


def derive_robson10(df: pd.DataFrame) -> pd.Series:
    """Conventional groups 1..10 (8 is empty by construction); precedence as in methods_spec 1.7.
    Groups 1-4 need `onset` ('spont' | 'induced' | 'none'); where onset is missing they are <NA>."""
    nul, prev, pres, ga = _base(df)
    onset = df["onset"].astype(object).to_numpy()
    spont = onset == "spont"
    known = pd.notna(df["onset"]).to_numpy()
    other, breech, preterm = pres == 2, pres == 1, ga < 37
    out = np.full(len(df), np.nan)
    m_rest = ~other & ~breech & ~preterm
    out[m_rest & ~nul & ~prev & known] = np.where(spont, 3, 4)[m_rest & ~nul & ~prev & known]
    out[m_rest & nul & known] = np.where(spont, 1, 2)[m_rest & nul & known]
    out[m_rest & prev & ~nul] = 5
    out[~other & ~breech & preterm] = 10
    out[breech & ~other] = np.where(nul, 6, 7)[breech & ~other]
    out[other] = 9
    return pd.Series(out).astype("Int64")


def onset_from_text(s: pd.Series) -> pd.Series:
    """TRAB_PARTO_NO_PARTO -> 'spont' | 'induced' | 'none' (NaN if missing/unknown)."""
    t = s.astype("object")
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[t == "Espontâneo"] = "spont"
    out[t.fillna("").astype(str).str.startswith("Indu")] = "induced"
    out[t == "Ausência de trabalho de parto"] = "none"
    return out


def validate_against_recorded(derived: pd.Series, recorded: pd.Series, hospital: pd.Series) -> pd.DataFrame:
    """Per hospital: n compared and agreement % (records where both exist)."""
    d = pd.DataFrame({"d": derived.to_numpy(dtype=float), "r": recorded.to_numpy(dtype=float), "h": hospital.to_numpy()})
    d = d.dropna(subset=["d", "r"])
    g = d.assign(ok=(d.d == d.r)).groupby("h").agg(n_compared=("ok", "size"), agree=("ok", "mean"))
    g["agreement_pct"] = (100 * g.agree).round(1)
    return g.drop(columns="agree").reset_index()
