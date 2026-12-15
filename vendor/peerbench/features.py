"""Curation, structural recoding and feature sets (methods_spec Section 1)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .embedding import Feature
from .impute import hotdeck_within_hospital
from .robson import derive_robson10, onset_from_text, robson7

PRESENTATION_MAP = {"Cefálica de vértice": 0, "Face": 0, "Pélvica": 1, "Espádua": 2}
CORE_NAMES = ["age", "ga", "gravidity", "parity", "prevcs", "presentation"]
FLAG_NAMES = ["hta_any", "dm_any", "smoking", "cardiac"]
EXT_EXTRA = ["bmi", "art", "no_prenatal", "rpm", "respiratory", "haematological"]
IMPUTED_EXT = ["bmi", "art", "no_prenatal"]

_F = {
    "age": Feature("age", "num"), "ga": Feature("ga", "num"), "gravidity": Feature("gravidity", "num"),
    "parity": Feature("parity", "num"), "prevcs": Feature("prevcs", "num"),
    "presentation": Feature("presentation", "cat", (0, 1, 2), ("cephalic", "breech", "other")),
    "hta_any": Feature("hta_any", "bin"), "dm_any": Feature("dm_any", "bin"), "smoking": Feature("smoking", "bin"),
    "cardiac": Feature("cardiac", "bin"), "bmi": Feature("bmi", "num"), "art": Feature("art", "bin"),
    "no_prenatal": Feature("no_prenatal", "bin"), "rpm": Feature("rpm", "bin"),
    "respiratory": Feature("respiratory", "bin"), "haematological": Feature("haematological", "bin"),
    "bmi_missing": Feature("bmi_missing", "bin"),
    "art3": Feature("art", "cat", (0, 1, 2), ("no", "yes", "not_recorded")),
    "no_prenatal3": Feature("no_prenatal", "cat", (0, 1, 2), ("no", "yes", "not_recorded")),
}


def feature_names(setname: str) -> list[str]:
    if setname == "core":
        return list(CORE_NAMES)
    if setname == "core_minus_presentation":
        return [n for n in CORE_NAMES if n != "presentation"]
    if setname == "coref":
        return CORE_NAMES + FLAG_NAMES
    if setname == "extended":
        return CORE_NAMES + FLAG_NAMES + EXT_EXTRA
    if setname == "extended_no_imputed":      # S10b
        return CORE_NAMES + FLAG_NAMES + [n for n in EXT_EXTRA if n not in IMPUTED_EXT]
    raise ValueError(setname)


def feature_specs(names) -> list[Feature]:
    return [_F[n] for n in names]


@dataclass
class CaseMix:
    X: pd.DataFrame                 # curated features (core hot-decked; bmi/art/no_prenatal raw, NaN = missing)
    hospital: np.ndarray            # silo codes (str)
    y: np.ndarray                   # 1 = caesarean
    r7: np.ndarray                  # 0..6
    r10: np.ndarray                 # float with NaN (derived; recorded where onset missing)
    year: np.ndarray
    log: dict = field(default_factory=dict)
    core_missing: np.ndarray = None  # bool: any core value was missing before hot-deck
    extra: pd.DataFrame = None       # ga_delivery, onset, recorded_robson (patient-level; memory only)
    instrumental: np.ndarray = None
    kpi: dict = None                # K1..K4 codes: 0 = not in denominator, 1 = KPI 0, 2 = KPI 1 (Section 14.2)

    @property
    def silos(self):
        return sorted(set(self.hospital))

    @property
    def hosp_idx(self):
        m = {s: i for i, s in enumerate(self.silos)}
        return np.array([m[s] for s in self.hospital])

    def subset(self, mask) -> "CaseMix":
        mask = np.asarray(mask)
        return CaseMix(self.X[mask].reset_index(drop=True), self.hospital[mask], self.y[mask], self.r7[mask],
                       self.r10[mask], self.year[mask], dict(self.log), self.core_missing[mask],
                       self.extra[mask].reset_index(drop=True), self.instrumental[mask],
                       None if self.kpi is None else {k: v[mask] for k, v in self.kpi.items()})


def split_weeks_days(v: pd.Series) -> pd.Series:
    """weeks.days notation -> completed weeks; invalid (fractional digit > 6, <22 or >=44) -> NaN."""
    v = v.astype(float)
    tenths = np.round(v * 10)
    frac = tenths % 10
    wk = np.floor(tenths / 10)
    ok = v.notna() & (frac <= 6) & (v >= 22) & (v < 44)
    return pd.Series(np.where(ok, wk, np.nan), index=v.index)


def _flag(s: pd.Series) -> np.ndarray:
    return (s == "Sim").to_numpy().astype(int)


def recode_obscare(raw: pd.DataFrame, cfg, rng: np.random.Generator | None = None) -> CaseMix:
    """Structural recoding + exclusions + hot-deck for the Core. Logs only aggregated counts."""
    fcfg = cfg.features
    rng = rng or np.random.default_rng(cfg.seed + 1)
    log: dict = {}
    df = raw
    silo = df["silo"].astype(str)
    log["n_raw_by_h"] = silo.value_counts().to_dict()
    ex1 = (df["GRUPO_ROBSON"] == 8) if cfg.exclusions.robson8_recorded else pd.Series(False, index=df.index)
    ga_del_raw = np.floor(df["SEMANAS_GESTACAO_PARTO"].astype(float))
    ex2 = (~ex1) & (ga_del_raw < cfg.exclusions.ga_delivery_min)
    log["excl_robson8_by_h"] = silo[ex1].value_counts().to_dict()
    log["excl_ga_lt22_by_h"] = silo[ex2].value_counts().to_dict()
    keep = ~(ex1 | ex2)
    df = df[keep].reset_index(drop=True)
    silo = df["silo"].astype(str).to_numpy()

    # parity / previous CS / gravidity
    parity = df["A_PARA"].fillna(0).to_numpy(dtype=float)
    prevcs = df["CESARIANAS_ANTERIOR"].fillna(0).to_numpy(dtype=float)
    fix_par = parity < prevcs
    parity = np.where(fix_par, prevcs, parity)
    grav = df["A_GESTA"].to_numpy(dtype=float)
    log["n_gravidity_na_set_min"] = int(np.isnan(grav).sum())
    grav = np.where(np.isnan(grav), parity + 1, grav)       # missing gravidity -> consistent minimum parity + 1
    fix_grav = grav < parity + 1
    grav = np.where(fix_grav, parity + 1, grav)
    log["n_parity_set_to_prevcs"] = int(fix_par.sum())
    log["n_gravidity_raised"] = int(fix_grav.sum())

    # gestational age (completed weeks); admission first, fallback to delivery
    ga_adm = split_weeks_days(df["IDADE_GESTACIONAL_ADMISSAO"])
    ga_del = split_weeks_days(df["SEMANAS_GESTACAO_PARTO"])
    log["n_ga_adm_invalid"] = int((df["IDADE_GESTACIONAL_ADMISSAO"].notna() & ga_adm.isna()).sum())
    ga = ga_adm.fillna(ga_del).clip(*fcfg.ga_bounds)

    age = df["IDADE_MATERNA"].astype(float)
    log["n_age_winsor_low"] = int((age < fcfg.age_bounds[0]).sum())
    log["n_age_winsor_high"] = int((age > fcfg.age_bounds[1]).sum())
    age = age.clip(*fcfg.age_bounds).round()

    pres = df["APRESENTACAO_NO_PARTO"].map(PRESENTATION_MAP).astype(float)
    bmi = df["IMC"].astype(float)
    bmi = bmi.where((bmi >= fcfg.bmi_bounds[0]) & (bmi <= fcfg.bmi_bounds[1]))
    tg = df["TIPO_GRAVIDEZ"]
    art = pd.Series(np.where(tg.isna(), np.nan, (tg != "ESPONTANEA").astype(float)), index=df.index)
    vig = df["VIGIADA"]
    nopre = pd.Series(np.where(vig == "Não", 1.0, np.where(vig == "Sim", 0.0, np.nan)), index=df.index)

    hta = _flag(df["HIPERTENSAO_CRONICA"]) | _flag(df["HIPERTENSAO_GESTACIONAL"]) | _flag(df["HIPERTENSAO_PRE_ECLAMPSIA"])
    dm_cols = ["DIABETES_GESTACIONAL", "DIABETES_GESTACIONAL_DIETA", "DIABETES_GESTACIONAL_INSULINA",
               "DIABETES_GESTACIONAL_ANTIBIO", "DIABETES_MATERNA", "DIABETES_TIPO1", "DIABETES_TIPO2"]
    dm = np.zeros(len(df), dtype=int)
    for c in dm_cols:
        dm |= _flag(df[c])

    X = pd.DataFrame({
        "age": age.to_numpy(), "ga": ga.to_numpy(), "gravidity": np.minimum(grav, fcfg.gravidity_cap),
        "parity": np.minimum(parity, fcfg.parity_cap), "prevcs": np.minimum(prevcs, fcfg.prevcs_cap),
        "presentation": pres.to_numpy(), "hta_any": hta, "dm_any": dm, "smoking": _flag(df["CIGARROS"]),
        "cardiac": _flag(df["CARDIACA"]), "bmi": bmi.to_numpy(), "art": art.to_numpy(),
        "no_prenatal": nopre.to_numpy(), "rpm": _flag(df["RPM"]), "respiratory": _flag(df["RESPIRATORIA"]),
        "haematological": _flag(df["HEMATOLOGICA"])})
    core_missing = X[CORE_NAMES].isna().any(axis=1).to_numpy()
    log["n_core_missing_by_h"] = pd.Series(silo[core_missing]).value_counts().to_dict()
    log["core_missing_by_var"] = {c: int(X[c].isna().sum()) for c in CORE_NAMES}

    # onset-free pre-hot-deck copy for the validation of the recorded Robson group
    strata = (X["parity"].fillna(0).to_numpy() > 0).astype(int)
    X, filled = hotdeck_within_hospital(X, silo, strata, rng, ["age", "ga", "presentation"])
    log["hotdeck_filled"] = filled

    onset = onset_from_text(df["TRAB_PARTO_NO_PARTO"])
    ga_delivery = ga_del.fillna(X["ga"])
    comp = pd.DataFrame({"parity": X["parity"], "prevcs": X["prevcs"], "presentation": X["presentation"],
                         "ga_delivery": ga_delivery.to_numpy(), "onset": onset.to_numpy()})
    r7 = robson7(comp)
    r10d = derive_robson10(comp)
    rec = df["GRUPO_ROBSON"].astype(float)
    r10 = r10d.astype(float).to_numpy()
    r10 = np.where(np.isnan(r10), rec.to_numpy(), r10)
    year = pd.to_numeric(df["DATA_PARTO"].astype(str).str[-4:], errors="coerce").to_numpy()
    y = (df["TIPO_PARTO_REDUCE"] == "Cesariana").to_numpy().astype(int)
    instr = (df["TIPO_PARTO_REDUCE"] == "auxiliado").to_numpy().astype(int)
    kpi, kpi_log = build_kpis(df, y, onset)
    log["kpi_check"] = kpi_log
    extra = pd.DataFrame({"ga_delivery": ga_delivery.to_numpy(), "onset": onset.to_numpy(),
                          "recorded_robson": rec.to_numpy(), "r10_derived": r10d.astype(float).to_numpy()})
    return CaseMix(X=X, hospital=silo, y=y, r7=r7, r10=r10, year=year, log=log, core_missing=core_missing,
                   extra=extra, instrumental=instr, kpi=kpi)


INSTRUMENTAL_TYPES = ("Parto auxiliado por ventosa", "Parto auxiliado por fórceps", "part.vent.forc.3")


def build_kpis(df: pd.DataFrame, y: np.ndarray, onset: pd.Series):
    """The four post-delivery KPIs of methods_spec 14.2, as codes 0 (not in the denominator) / 1 (KPI = 0) / 2 (KPI = 1).
    K1 CS rate (all deliveries); K2 instrumental vaginal delivery (vaginal deliveries); K3 induction of labour and
    K4 pre-labour CS (deliveries with a recorded onset). Aggregated consistency counts are returned for the log."""
    cs = y == 1
    tipo = df["TIPO_PARTO"].astype(object)
    instr = tipo.isin(INSTRUMENTAL_TYPES).to_numpy()
    k2 = np.where(~cs, 1 + instr.astype(int), 0)
    rec = onset.notna().to_numpy()
    ind = (onset == "induced").to_numpy()
    none = (onset == "none").to_numpy()
    k3 = np.where(rec, 1 + ind.astype(int), 0)
    k4 = np.where(rec, 1 + (none & cs).astype(int), 0)
    red_aux = (df["TIPO_PARTO_REDUCE"] == "auxiliado").to_numpy()
    raw_ind = df["TRAB_PARTO_NO_PARTO"].astype(object).fillna("").astype(str).str.startswith("Indu").to_numpy()
    chk = dict(n_instr_tipo_parto=int(instr.sum()), n_instr_reduce=int(red_aux.sum()), n_disagree_instr=int((instr != red_aux).sum()),
               n_induced_prefix=int(raw_ind.sum()), n_induced_onset=int(ind.sum()), n_onset_recorded=int(rec.sum()),
               n_onset_text_present=int(df["TRAB_PARTO_NO_PARTO"].notna().sum()))
    return {"K1": 1 + y.astype(int), "K2": k2, "K3": k3, "K4": k4}, chk


# ---------------------------------------------------------------------------------------------------------
# curation rule (C4)
# ---------------------------------------------------------------------------------------------------------
def assign_tier(cfg, miss_by_h=None, prev_by_h=None, overall_prev=None) -> tuple[str, str]:
    """Return (tier, reason). Value columns use the per-hospital missing share; presence-only flags use prevalence."""
    c = cfg.curation
    if prev_by_h is not None:
        prev = np.asarray(list(prev_by_h), dtype=float)
        op = float(overall_prev if overall_prev is not None else prev.mean())
        if op < c.flag_min_prev:
            return "Excluded", f"overall prevalence {op:.3f} < {c.flag_min_prev}"
        ratio = prev.max() / prev.min() if prev.min() > 0 else np.inf
        if ratio <= c.flag_max_ratio:
            return "Flag", f"prevalence ratio {ratio:.1f} <= {c.flag_max_ratio}"
        if op < c.ext_flag_min_prev:
            return "Excluded", f"ratio {ratio:.1f} > {c.flag_max_ratio} and prevalence {op:.3f} < {c.ext_flag_min_prev}"
        return "Extended", f"prevalence ratio {ratio:.1f} > {c.flag_max_ratio}"
    m = float(np.max(list(miss_by_h)))
    if m <= c.core_max_missing:
        return "Core", f"max missing {m:.3f} <= {c.core_max_missing}"
    if m <= c.ext_max_missing:
        return "Extended", f"max missing {m:.3f} <= {c.ext_max_missing}"
    return "Excluded", f"max missing {m:.3f} > {c.ext_max_missing}"


def curation_report(raw: pd.DataFrame, cm: CaseMix, cfg) -> pd.DataFrame:
    """Section 1.4 recomputed: per-hospital metric (missing share after structural recoding, or prevalence for
    presence-only flags), max, rule-based tier. Values are shares (not counts)."""
    silos = cm.silos
    sil = raw["silo"].astype(str)
    rows = []

    def add(var, kind, vals, tier_reason, note=""):
        rows.append(dict(variable=var, metric=kind, **{s: v for s, v in zip(silos, vals)},
                         max_or_ratio=(np.max(vals) if kind == "missing_share" else
                                       (np.max(vals) / np.min(vals) if np.min(vals) > 0 else np.inf)),
                         tier=tier_reason[0], reason=tier_reason[1], note=note))

    def miss_by_h(series, host=sil):
        return [float(series[host == s].isna().mean()) for s in silos]

    def prev_by_h(series, host=sil):
        return [float((series[host == s] == "Sim").mean()) for s in silos]

    # value columns, structural recoding applied (core features measured before hot-deck)
    Xraw = cm.X.copy()
    hh = pd.Series(cm.hospital)
    # core missing after recoding = cm.log counts per variable by hospital is not stored; recompute from raw
    def core_missing_share():
        out = {}
        for c in ["age", "ga", "gravidity", "parity", "prevcs", "presentation"]:
            out[c] = None
        return out
    # recompute from raw with identical rules
    keep = ~((raw["GRUPO_ROBSON"] == 8) | (np.floor(raw["SEMANAS_GESTACAO_PARTO"].astype(float)) < cfg.exclusions.ga_delivery_min))
    r = raw[keep].reset_index(drop=True)
    s2 = r["silo"].astype(str)
    ga_ad = split_weeks_days(r["IDADE_GESTACIONAL_ADMISSAO"]).fillna(split_weeks_days(r["SEMANAS_GESTACAO_PARTO"]))
    pres = r["APRESENTACAO_NO_PARTO"].map(PRESENTATION_MAP)
    spec = [("IDADE_MATERNA", r["IDADE_MATERNA"]), ("GA (admission, fallback delivery)", ga_ad),
            ("A_GESTA", r["A_GESTA"]), ("A_PARA (raw, before NA->0)", r["A_PARA"]),
            ("CESARIANAS_ANTERIOR (raw, before NA->0)", r["CESARIANAS_ANTERIOR"]),
            ("APRESENTACAO_NO_PARTO", pres), ("IMC", r["IMC"]), ("PESO_INICIAL", r["PESO_INICIAL"]),
            ("TIPO_GRAVIDEZ", r["TIPO_GRAVIDEZ"]), ("VIGIADA", r["VIGIADA"]),
            ("NUMERO_CONSULTAS_PRE_NATAL", r["NUMERO_CONSULTAS_PRE_NATAL"])]
    for name, ser in spec:
        vals = miss_by_h(ser, s2)
        tier = assign_tier(cfg, miss_by_h=vals)
        note = ""
        if name.startswith("A_PARA") or name.startswith("CESARIANAS"):
            tier = ("Core", "structural recoding NA -> 0 (validated against recorded Robson)")
            note = "tier after recoding"
        if name == "NUMERO_CONSULTAS_PRE_NATAL":
            tier = ("Excluded", "C4: location of the distribution differs across hospitals (recording practice)")
        if name == "PESO_INICIAL":
            tier = ("Excluded", "redundant with BMI")
        if name in ("TIPO_GRAVIDEZ", "VIGIADA"):
            tier = ("Extended", tier[1] + "; selective recording suspected, NA not recoded")
        add(name, "missing_share", vals, tier, note)
    flags = {"HTA_any": ["HIPERTENSAO_CRONICA", "HIPERTENSAO_GESTACIONAL", "HIPERTENSAO_PRE_ECLAMPSIA"],
             "DM_any": ["DIABETES_GESTACIONAL", "DIABETES_GESTACIONAL_DIETA", "DIABETES_GESTACIONAL_INSULINA",
                        "DIABETES_GESTACIONAL_ANTIBIO", "DIABETES_MATERNA", "DIABETES_TIPO1", "DIABETES_TIPO2"],
             "CIGARROS": ["CIGARROS"], "CARDIACA": ["CARDIACA"], "RPM": ["RPM"], "RESPIRATORIA": ["RESPIRATORIA"],
             "HEMATOLOGICA": ["HEMATOLOGICA"], "ALCOOL": ["ALCOOL"], "CEREBRAL": ["CEREBRAL"],
             "ESTUPEFACIENTES": ["ESTUPEFACIENTES"]}
    for name, cols in flags.items():
        any_sim = pd.Series(False, index=r.index)
        for c in cols:
            any_sim |= (r[c] == "Sim")
        ser = pd.Series(np.where(any_sim, "Sim", None), index=r.index)
        vals = prev_by_h(ser, s2)
        tier = assign_tier(cfg, prev_by_h=vals, overall_prev=float(any_sim.mean()))
        add(name, "prevalence", vals, tier)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------
# Documentation profile (S3) and naive features (S8)
# ---------------------------------------------------------------------------------------------------------
_EXCL_DOC = {"silo", "DATA_PARTO", "TIPO_PARTO", "TIPO_PARTO_REDUCE"}


def documentation_profile(raw: pd.DataFrame, keep_mask=None) -> tuple[np.ndarray, list[str]]:
    """r_i in {0,1}^V: 'is NA' for value columns, 'is Sim' for presence-only flags; ESTIMATIVA_PESO_ECO_* and
    APRESENTACAO_<week> blocks collapse to two indicators. Columns with overall missingness in [1%, 99%]."""
    df = raw if keep_mask is None else raw[keep_mask]
    cols, names = [], []
    eco = [c for c in df.columns if c.startswith("ESTIMATIVA_PESO_ECO_")]
    apr = [c for c in df.columns if c.startswith("APRESENTACAO_") and c.split("_")[-1].isdigit()]
    cols.append(df[eco].notna().any(axis=1).to_numpy().astype(np.uint8)); names.append("any_us_weight")
    cols.append(df[apr].notna().any(axis=1).to_numpy().astype(np.uint8)); names.append("any_presentation_24_41")
    for c in df.columns:
        if c in _EXCL_DOC or c in eco or c in apr:
            continue
        miss = df[c].isna().mean()
        if not (0.01 <= miss <= 0.99):
            continue
        nn = df[c].dropna()
        presence_only = len(nn) > 0 and (nn.astype(str).nunique() == 1) and nn.astype(str).iloc[0] == "Sim"
        cols.append((df[c] == "Sim").to_numpy().astype(np.uint8) if presence_only else df[c].isna().to_numpy().astype(np.uint8))
        names.append(c)
    return np.column_stack(cols), names


def naive_features(raw: pd.DataFrame, keep_mask=None, max_levels: int = 8):
    """S8 negative control: every source column with <99% missing (excluding outcome, silo, date), NA is its own
    category for categoricals, missing indicator + median fill for numerics. Returns (X, features)."""
    df = raw if keep_mask is None else raw[keep_mask]
    out = {}
    feats = []
    for c in df.columns:
        if c in _EXCL_DOC:
            continue
        s = df[c]
        if s.isna().mean() >= 0.99:
            continue
        if pd.api.types.is_numeric_dtype(s) and c != "GRUPO_ROBSON":
            miss = s.isna()
            out[c] = s.fillna(s.median()).to_numpy(dtype=float)
            feats.append(Feature(c, "num"))
            if miss.any():
                out[c + "__missing"] = miss.to_numpy().astype(float)
                feats.append(Feature(c + "__missing", "bin"))
        else:
            sv = s.astype("object").where(s.notna(), "__NA__").astype(str)
            top = sv.value_counts().index[:max_levels]
            sv = sv.where(sv.isin(top), "__other__")
            codes, uniq = pd.factorize(sv, sort=True)
            if len(uniq) == 2:
                out[c] = codes.astype(float)
                feats.append(Feature(c, "bin"))
            else:
                out[c] = codes.astype(float)
                feats.append(Feature(c, "cat", tuple(range(len(uniq))), tuple(map(str, uniq))))
    return pd.DataFrame(out), feats
