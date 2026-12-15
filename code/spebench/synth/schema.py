"""C1 schema (spec 3.1): 25 raw-level columns, NA coded as -1 (a level), encode from ObsCare, decode to a raw-like frame, MST coarsening."""
from __future__ import annotations
import numpy as np
import pandas as pd

VISIT = ["year", "age", "A_GESTA", "A_PARA", "CESARIANAS_ANTERIOR", "ga_adm", "ga_del", "presentation", "TIPO_GRAVIDEZ", "VIGIADA",
         "NUM_CONSULTAS", "BMI", "PESO", "hta_any", "dm_any", "smoking", "cardiac", "rpm", "respiratory", "haematological", "ALCOOL",
         "CEREBRAL", "ESTUPEFACIENTES", "onset", "mode"]
NUMERIC = ("age", "ga_adm", "ga_del")
FLAGS = VISIT[13:23]
VALUE_COLS = ["age", "ga", "A_GESTA", "A_PARA", "CESARIANAS_ANTERIOR", "presentation", "BMI", "PESO", "TIPO_GRAVIDEZ", "VIGIADA", "NUM_CONSULTAS"]
BMI_EDGES = [18.5, 25, 30, 35, 40]
PESO_EDGES = [50, 60, 70, 80, 90, 100]
CONS_EDGES = [1, 4, 7, 10]
BMI_MID = np.array([17.0, 22.0, 27.5, 32.5, 37.5, 42.0])
PESO_MID = np.array([45.0, 55, 65, 75, 85, 95, 105])
CONS_MID = np.array([0.0, 2, 5, 8, 12])
PRES_TXT = {0: "Cefálica de vértice", 1: "Pélvica", 2: "Espádua"}
GA_MST_EDGES = [28, 32, 34, 37, 38, 39, 40, 41, 42]      # bins: 22-27, 28-31, 32-33, 34-36, 37, 38, 39, 40, 41, 42-43


def kept_raw(raw, cfg):
    ex1 = raw["GRUPO_ROBSON"] == 8
    ga = np.floor(raw["SEMANAS_GESTACAO_PARTO"].astype(float))
    ex2 = (~ex1) & (ga < cfg.exclusions.ga_delivery_min)
    return raw[~(ex1 | ex2)].reset_index(drop=True)


def _bin(v, edges):
    v = np.asarray(v, float)
    out = np.searchsorted(edges, v, side="right")
    return np.where(np.isnan(v), -1, out)


def encode(raw_kept: pd.DataFrame, cm, smap: dict) -> pd.DataFrame:
    """Coded C1 frame aligned with cm (same rows). Returns frame with 25 columns plus 'h' (pseudonym index)."""
    from peerbench.features import split_weeks_days, PRESENTATION_MAP
    r = raw_kept
    na = lambda s: np.where(pd.isna(s), -1, s).astype(int)
    sim = lambda c: (r[c] == "Sim").to_numpy().astype(int)
    out = pd.DataFrame(index=r.index)
    out["year"] = cm.year.astype(int)
    age = r["IDADE_MATERNA"].astype(float).clip(16, 46).round()
    out["age"] = na(age)
    for c, src, cap in (("A_GESTA", "A_GESTA", 5), ("A_PARA", "A_PARA", 3), ("CESARIANAS_ANTERIOR", "CESARIANAS_ANTERIOR", 2)):
        out[c] = na(np.minimum(r[src].astype(float), cap))
    out["ga_adm"] = na(split_weeks_days(r["IDADE_GESTACIONAL_ADMISSAO"]).clip(22, 43))
    out["ga_del"] = na(split_weeks_days(r["SEMANAS_GESTACAO_PARTO"]).clip(22, 43))
    out["presentation"] = na(r["APRESENTACAO_NO_PARTO"].map(PRESENTATION_MAP).astype(float))
    tg = r["TIPO_GRAVIDEZ"]
    out["TIPO_GRAVIDEZ"] = np.where(tg.isna(), -1, (tg != "ESPONTANEA").astype(int))
    vg = r["VIGIADA"]
    out["VIGIADA"] = np.where(vg == "Sim", 1, np.where(vg == "Não", 0, -1))
    out["NUM_CONSULTAS"] = _bin(r["NUMERO_CONSULTAS_PRE_NATAL"].astype(float), CONS_EDGES)
    # 0 consultations is its own bin (<1)
    out["BMI"] = _bin(r["IMC"].astype(float), BMI_EDGES)
    out["PESO"] = _bin(r["PESO_INICIAL"].astype(float), PESO_EDGES)
    hta = sim("HIPERTENSAO_CRONICA") | sim("HIPERTENSAO_GESTACIONAL") | sim("HIPERTENSAO_PRE_ECLAMPSIA")
    dm = np.zeros(len(r), int)
    for c in ["DIABETES_GESTACIONAL", "DIABETES_GESTACIONAL_DIETA", "DIABETES_GESTACIONAL_INSULINA", "DIABETES_GESTACIONAL_ANTIBIO",
              "DIABETES_MATERNA", "DIABETES_TIPO1", "DIABETES_TIPO2"]:
        dm |= sim(c)
    out["hta_any"], out["dm_any"] = hta, dm
    for c, src in (("smoking", "CIGARROS"), ("cardiac", "CARDIACA"), ("rpm", "RPM"), ("respiratory", "RESPIRATORIA"),
                   ("haematological", "HEMATOLOGICA"), ("ALCOOL", "ALCOOL"), ("CEREBRAL", "CEREBRAL"), ("ESTUPEFACIENTES", "ESTUPEFACIENTES")):
        out[c] = sim(src)
    out["onset"] = pd.Series(cm.extra["onset"]).map({"spont": 0, "induced": 1, "none": 2}).fillna(3).astype(int).to_numpy()
    out["mode"] = np.where(cm.y == 1, 2, np.where(cm.kpi["K2"] == 2, 1, 0)).astype(int)
    out = out[VISIT].astype(int)
    out["h"] = np.array([smap[s] for s in cm.hospital])
    return out


def decode(c1: pd.DataFrame, silo_names: list) -> pd.DataFrame:
    """Coded C1 frame (with column 'h') -> raw-like frame readable by peerbench.features.recode_obscare."""
    n = len(c1)
    nan = np.nan
    f = lambda c: c1[c].to_numpy()
    d = pd.DataFrame(index=range(n))
    d["silo"] = np.array(silo_names, dtype=object)[f("h")]
    d["GRUPO_ROBSON"] = nan
    ga_del = np.where(f("ga_del") < 0, nan, f("ga_del").astype(float))
    d["SEMANAS_GESTACAO_PARTO"] = ga_del
    d["IDADE_GESTACIONAL_ADMISSAO"] = np.where(f("ga_adm") < 0, nan, f("ga_adm").astype(float))
    d["IDADE_MATERNA"] = np.where(f("age") < 0, nan, f("age").astype(float))
    for c in ("A_GESTA", "A_PARA", "CESARIANAS_ANTERIOR"):
        d[c] = np.where(f(c) < 0, nan, f(c).astype(float))
    d["APRESENTACAO_NO_PARTO"] = pd.Series(f("presentation")).map(PRES_TXT)
    d["IMC"] = np.where(f("BMI") < 0, nan, BMI_MID[np.maximum(f("BMI"), 0)])
    d["PESO_INICIAL"] = np.where(f("PESO") < 0, nan, PESO_MID[np.maximum(f("PESO"), 0)])
    d["NUMERO_CONSULTAS_PRE_NATAL"] = np.where(f("NUM_CONSULTAS") < 0, nan, CONS_MID[np.maximum(f("NUM_CONSULTAS"), 0)])
    d["TIPO_GRAVIDEZ"] = pd.Series(f("TIPO_GRAVIDEZ")).map({0: "ESPONTANEA", 1: "ART"})
    d["VIGIADA"] = pd.Series(f("VIGIADA")).map({1: "Sim", 0: "Não"})
    sim = lambda a: pd.Series(np.where(a == 1, "Sim", None), dtype=object)
    for c in ("HIPERTENSAO_GESTACIONAL", "HIPERTENSAO_PRE_ECLAMPSIA", "DIABETES_GESTACIONAL_DIETA", "DIABETES_GESTACIONAL_INSULINA",
              "DIABETES_GESTACIONAL_ANTIBIO", "DIABETES_MATERNA", "DIABETES_TIPO1", "DIABETES_TIPO2"):
        d[c] = pd.Series([None] * n, dtype=object)
    d["HIPERTENSAO_CRONICA"] = sim(f("hta_any")); d["DIABETES_GESTACIONAL"] = sim(f("dm_any"))
    for c, src in (("CIGARROS", "smoking"), ("CARDIACA", "cardiac"), ("RPM", "rpm"), ("RESPIRATORIA", "respiratory"),
                   ("HEMATOLOGICA", "haematological"), ("ALCOOL", "ALCOOL"), ("CEREBRAL", "CEREBRAL"), ("ESTUPEFACIENTES", "ESTUPEFACIENTES")):
        d[c] = sim(f(src))
    d["DATA_PARTO"] = ["01/01/" + str(y) for y in f("year")]
    mode = f("mode")
    d["TIPO_PARTO_REDUCE"] = pd.Series(mode).map({0: "Eutócico", 1: "auxiliado", 2: "Cesariana"})
    d["TIPO_PARTO"] = pd.Series(mode).map({0: "Parto eutócico", 1: "Parto auxiliado por ventosa", 2: "Cesariana"})
    d["TRAB_PARTO_NO_PARTO"] = pd.Series(f("onset")).map({0: "Espontâneo", 1: "Induzido", 2: "Ausência de trabalho de parto"})
    return d


# ---- MST coarsened domain (public, data-independent) ---------------------------------------------------------------
def mst_sizes(c1_template: pd.DataFrame):
    """Public level counts (from the schema definition, not from data)."""
    s = {"year": 8, "age": 12, "ga_adm": 11, "ga_del": 11, "A_GESTA": 7, "A_PARA": 5, "CESARIANAS_ANTERIOR": 4, "presentation": 4,
         "TIPO_GRAVIDEZ": 3, "VIGIADA": 3, "NUM_CONSULTAS": 6, "BMI": 7, "PESO": 8, "onset": 4, "mode": 3}
    for c in FLAGS:
        s[c] = 2
    return s


def to_mst_codes(c1: pd.DataFrame) -> pd.DataFrame:
    """Public coarsening. NA level = last level of each column (schema-defined)."""
    sz = mst_sizes(None)
    X = pd.DataFrame(index=c1.index)
    X["year"] = c1["year"] - 2014
    X["age"] = np.where(c1["age"] < 0, 11, (c1["age"].clip(16, 46) - 16) // 3)
    for c in ("ga_adm", "ga_del"):
        X[c] = np.where(c1[c] < 0, 10, np.searchsorted(GA_MST_EDGES, c1[c].clip(22, 43), side="right"))
    for c in VISIT:
        if c in X.columns:
            continue
        v = c1[c].to_numpy()
        X[c] = np.where(v < 0, sz[c] - 1, v)
    return X[VISIT].astype(int)


def from_mst_codes(X: pd.DataFrame, rng) -> pd.DataFrame:
    """Back to the C1 coded schema; values inside a bin are drawn uniformly (spec 3.1 step 1)."""
    sz = mst_sizes(None)
    n = len(X)
    out = pd.DataFrame(index=X.index)
    out["year"] = X["year"] + 2014
    a = X["age"].to_numpy()
    out["age"] = np.where(a == 11, -1, 16 + 3 * a + rng.integers(0, 3, n)).clip(-1, 46)
    edges = [22] + GA_MST_EDGES + [44]
    for c in ("ga_adm", "ga_del"):
        b = X[c].to_numpy()
        lo = np.array(edges)[np.minimum(b, 9)]; hi = np.array(edges)[np.minimum(b, 9) + 1]
        out[c] = np.where(b == 10, -1, lo + (rng.random(n) * (hi - lo)).astype(int))
    for c in VISIT:
        if c in out.columns:
            continue
        v = X[c].to_numpy()
        out[c] = np.where(v == sz[c] - 1, -1, v) if c not in FLAGS and c not in ("onset", "mode") else v
    return out[VISIT].astype(int)
