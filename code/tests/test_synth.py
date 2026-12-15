import numpy as np
import pandas as pd
from scipy.stats import chi2
from spebench.synth.im import IM
from spebench.synth.cart import SeqCART
from spebench.synth import mst as M


def test_im1_marginals_within_3se():
    rng = np.random.default_rng(1)
    n = 10**6
    df = pd.DataFrame({"a": rng.choice(3, n, p=[.2, .5, .3]), "b": rng.choice(2, n, p=[.9, .1])})
    syn = IM().fit(df).sample(n, np.random.default_rng(2))
    for c, p in (("a", [.2, .5, .3]), ("b", [.9, .1])):
        f = np.bincount(syn[c]) / n
        se = np.sqrt(np.array(p) * (1 - np.array(p)) / n)
        assert (np.abs(f - p) < 3 * se).all()
    assert abs(np.corrcoef(syn.a, syn.b)[0, 1]) < 0.01      # dependence lost by construction


def _cart_fixture(n_each=40):
    rng = np.random.default_rng(0)
    x = np.repeat([0, 1, 2], n_each)
    return pd.DataFrame({"x": x, "z": (rng.random(len(x)) < 0.3).astype(int), "y": (x == 2).astype(int)})


def test_cart1_known_answer():
    df = _cart_fixture()
    g = SeqCART(["x", "z", "y"], min_samples_leaf=5).fit(df, np.random.default_rng(3))
    assert g.fitted_sequence == ["x", "z", "y"]                         # declared visit sequence
    assert all(g.leaf_sizes(c).min() >= 5 for c in ("z", "y"))           # every leaf has >= 5 training records
    syn = g.sample(30000, np.random.default_rng(4))
    assert ((syn.y == 1) == (syn.x == 2)).all()                          # pure leaves
    for c in df:
        assert set(syn[c]) <= set(df[c])                                 # donor property
    f = np.bincount(syn.x) / len(syn)
    assert (np.abs(f - 1 / 3) < 3 * np.sqrt(1 / 3 * 2 / 3 / 30000) + 0.012).all()   # first variable: empirical marginal (+ MC slack)


def test_cart1_isolated_record_more_often_under_din():
    rng = np.random.default_rng(5)
    base = pd.DataFrame({"a": rng.integers(0, 4, 400), "b": rng.integers(0, 4, 400), "c": rng.integers(0, 2, 400)})
    target = pd.DataFrame({"a": [9], "b": [9], "c": [1]})              # isolated key
    other = pd.DataFrame({"a": [0], "b": [0], "c": [0]})
    hit_in = hit_out = 0
    for r in range(60):
        for tag, d in (("in", pd.concat([base, target], ignore_index=True)), ("out", pd.concat([base, other], ignore_index=True))):
            g = SeqCART(["a", "b", "c"], min_samples_leaf=1).fit(d, np.random.default_rng(100 + r))
            s = g.sample(len(d), np.random.default_rng(200 + r))
            h = int(((s.a == 9) & (s.b == 9) & (s.c == 1)).sum())
            if tag == "in": hit_in += h
            else: hit_out += h
    # with min_samples_leaf = 5 the leaf of the isolated record contains look-alikes; the signal must exist for leaf size 1 fixture and be >= out
    assert hit_in > hit_out and hit_out == 0


def test_mst1_accounting():
    rho = M.rho_for_eps(1.0, 1e-6)
    assert 0.0174 < rho < 0.0176 and M.eps_from_rho(rho, 1e-6) <= 1.0 + 1e-9
    assert 0.99 <= M.eps_from_rho(0.0175, 1e-6) <= 1.01
    d = 25
    sp = M.rho_split(0.0175, d)
    assert abs(d * sp["rho1"] + (d - 1) * sp["rho_sel"] + (d - 1) * sp["rho2"] - 0.0175) < 1e-12
    assert abs(M.gauss_sigma(sp["rho1"]) - 1 / np.sqrt(2 * sp["rho1"])) < 1e-12     # add/remove sensitivity 1 (spec 3.1.2)


def test_mst2_infinite_rho_reproduces_tree_tables():
    rng = np.random.default_rng(7)
    n = 200000
    a = rng.integers(0, 3, n); b = (a + (rng.random(n) < 0.3)) % 3; c = (b + (rng.random(n) < 0.2)) % 3
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    g = M.MST({"a": 3, "b": 3, "c": 3}, rho=np.inf, root="a").fit(df, np.random.default_rng(1), noise=False)
    syn = g.sample(n, np.random.default_rng(2))
    for u, v in g.edges:
        o = pd.crosstab(df[u], df[v]).to_numpy(); s = pd.crosstab(syn[u], syn[v]).to_numpy()
        stat = np.nansum((o - s) ** 2 / np.where(o + s > 0, o + s, np.nan))
        assert stat < chi2.ppf(0.9999, df=(3 - 1) * (3 - 1))
