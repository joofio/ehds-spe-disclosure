import numpy as np
import pandas as pd
from spebench import conclusions as cc, decisions as D
from spebench.synth import schema as sc


def fake_c0():
    return {("c1", "K1", 0): 1, ("c1", "K1", 1): 0, ("c6", "K1", 0): 3, ("c5", "K1", 0): -1, ("c4", None, None): (0, 0, 1, 1, 2, 2, 0, 1, 2)}


def test_conc1_s0_recall1_error0_and_removed_cell_lowers_recall():
    C = fake_c0()
    s = cc.score(C, cc.derive_from_s0(C, None))
    assert s["recall"] == 1 and s["error"] == 0                      # V3
    d = dict(C); d[("c6", "K1", 0)] = None                            # one Tab-B cell removed -> c6 not preserved
    s2 = cc.score(C, d)
    assert abs(s2["recall"] - (len(C) - 1) / len(C)) < 1e-12 and s2["error"] == 0
    d[("c1", "K1", 1)] = 1                                            # wrong value counted as error
    assert cc.score(C, d)["wrong"] == 1
    assert cc.same_labels((0, 0, 1), (5, 5, 7)) and not cc.same_labels((0, 0, 1), (0, 1, 1))   # label permutation
    assert cc.direction(0.009) == 0 and cc.direction(-0.02) == -1


def make_c1(n=3000, H=3, seed=0, miss_h=(0.0, 0.0, 0.0), prev_by_h=(0.05, 0.05, 0.05)):
    rng = np.random.default_rng(seed)
    d = {c: rng.integers(0, 3, n) for c in sc.VISIT}
    d["age"] = rng.integers(16, 46, n); d["ga_adm"] = rng.integers(30, 42, n); d["ga_del"] = rng.integers(30, 42, n)
    d["h"] = rng.integers(0, H, n)
    c1 = pd.DataFrame(d)
    for c in sc.FLAGS:
        c1[c] = 0
    for h in range(H):
        m = c1.h == h
        c1.loc[m & (rng.random(n) < prev_by_h[h]), "smoking"] = 1
        c1.loc[m & (rng.random(n) < miss_h[h]), "BMI"] = -1
    return c1


def test_dec1_d1_planted_missingness_and_prevalence():
    from peerbench.config import load_config
    cfg = load_config(None)
    c1 = make_c1(miss_h=(0.0, 0.02, 0.30), prev_by_h=(0.05, 0.06, 0.05))
    t = D.d1_tiers(c1, cfg)
    names = ["age", "ga", "A_GESTA", "A_PARA", "CESARIANAS_ANTERIOR", "presentation", "BMI", "PESO", "TIPO_GRAVIDEZ", "VIGIADA", "NUM_CONSULTAS"] + sc.FLAGS
    tv = dict(zip(names, t["tiers"]))
    assert tv["age"] == "Core" and tv["BMI"] == "Extended"            # max missing 0.30 -> Extended
    assert tv["smoking"] == "Flag"                                    # prevalence ratio <= 2, prevalence >= 1 %
    assert tv["hta_any"] == "Excluded"                                # prevalence 0 < 1 %
    assert t["method"] == ("hotdeck", "MI")
    c1b = make_c1(prev_by_h=(0.02, 0.10, 0.05))                       # ratio 5 > 2 and overall >= 2 % -> Extended
    tv2 = dict(zip(names, D.d1_tiers(c1b, cfg)["tiers"]))
    assert tv2["smoking"] == "Extended"


def test_dec1_cohen_kappa_and_partition_equivalence():
    a = np.array([1, 1, 0, 0, 1, 0], bool)
    assert D.cohen_kappa(a, a) == 1.0
    assert D.cohen_kappa(a, ~a) == -1.0
    assert D.same_partition([0, 0, 1, 1], [3, 3, 7, 7]) and not D.same_partition([0, 0, 1, 1], [0, 1, 1, 1])


def test_dec1_d2_recovers_three_planted_groups():
    from peerbench.clustering import cluster
    rng = np.random.default_rng(1)
    pts = np.repeat([0.0, 10.0, 20.0], 3) + rng.normal(0, 0.1, 9)
    Dm = np.abs(pts[:, None] - pts[None, :])
    lab = D.d2_partition(Dm, 3, 2)
    assert D.same_partition(lab, [0, 0, 0, 1, 1, 1, 2, 2, 2])


def test_dec1_d3_selects_m2_with_planted_interaction():
    # planted nullip x age interaction (M2 contains it; M1 does not) with large n -> M2 (or M3 if equal within tol) must beat M1
    from peerbench.riskmodel import DesignSpec
    rng = np.random.default_rng(2)
    n = 40000
    X = pd.DataFrame({"age": rng.integers(18, 44, n).astype(float), "ga": rng.integers(34, 42, n).astype(float), "gravidity": rng.integers(1, 4, n).astype(float),
                      "parity": rng.integers(0, 3, n).astype(float), "prevcs": np.zeros(n), "presentation": np.zeros(n)})
    for c in ("hta_any", "dm_any", "smoking", "cardiac"):
        X[c] = rng.integers(0, 2, n)
    nul = (X.parity == 0)
    eta = -1.0 + 0.9 * nul * (X.age - 30) / 6.0
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    class Fake: pass
    P = Fake(); P.X = X; P.h = rng.integers(0, 3, n); P.H = 3; P._M = {}; P.kpi = {"K1": y + 1}
    P.design = D.Prepared.design.__get__(P); P.y_den = D.Prepared.y_den.__get__(P)
    choice, losses, _ = D.d3_choose(P, kpis=("K1",))
    assert losses["K1"]["M2"] < losses["K1"]["M1"] - 0.001 and choice["K1"] == "M2"
