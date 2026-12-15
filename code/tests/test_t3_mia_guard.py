import numpy as np
import pandas as pd
import pytest
from spebench import crosschannel as X, ilp as I, mia_synth as M, guard
from spebench.ilp import Builder


def tiny_problem():
    # 6 fine variables = 3 cells x 2 outcomes; public n per cell, released only the total O
    true = np.array([4, 6, 3, 7, 5, 5], float)
    B = Builder(6)
    for c in range(3):
        f = np.zeros(6); f[2 * c:2 * c + 2] = 1; B.add_eq(f, true[2 * c:2 * c + 2].sum(), "ch6")
    f = np.zeros(6); f[[0, 2, 4]] = 1; B.add_eq(f, true[[0, 2, 4]].sum())
    return B, true


def test_t3_1_c1_truth_gives_exact_and_c1_zero_equals_c2_alone():
    B, true = tiny_problem()
    A, lb, ub = B.build()
    forms = [(np.eye(6)[2 * c] + np.eye(6)[2 * c + 1], np.eye(6)[2 * c]) for c in range(3)]
    tn = np.array([10, 10, 10.0]); to = np.array([4, 3, 5.0])
    x = X.l1_solve(A, lb, ub, true.copy(), 6)                     # C1 = truth
    nh, oh = X.estimates(x, forms)
    assert X.metrics(tn, to, nh, oh)["rho_O"] == 1.0
    Ae, rhs = X.equality_rows(B)
    p2 = X.ipf_prior(Ae, rhs, 6)
    xc2 = X.l1_solve(A, lb, ub, p2, 6)
    xz = X.l1_solve(A, lb, ub, X.combine_prior(np.zeros(6), p2), 6)   # C1 = 0 -> falls back to the C2 prior
    assert np.array_equal(xc2, xz)


def test_mia1_copying_generator_auc1_and_im_unique_key_near_half():
    from spebench.synth.im import IM
    rng = np.random.default_rng(0)
    cols = ["year", "a", "b"]
    D = np.column_stack([rng.integers(0, 8, 300), rng.integers(0, 3, 300), rng.integers(0, 3, 300)])
    D[0] = [7, 2, 2]; D[1:, 0] = rng.integers(0, 6, 299)      # record 0 has a unique key
    repl = np.column_stack([np.zeros(50, int), np.zeros(50, int), np.zeros(50, int)])
    copy = lambda d, r: d.copy()
    res = M.play(copy, D, repl, [0], cols, 40, np.random.default_rng(1), np.random.default_rng(2))
    s_in, s_out = res[0]
    assert M.summarize_target(s_in, s_out)["count"]["auc"] == 1.0
    def im_gen(d, r):
        g = IM().fit(pd.DataFrame(d, columns=cols)); return g.sample(len(d), r).to_numpy()
    res = M.play(im_gen, D, repl, [0], cols, 200, np.random.default_rng(3), np.random.default_rng(4))
    auc = M.summarize_target(*res[0])["count"]["auc"]
    assert abs(auc - 0.5) < 3 * np.sqrt(1 / 12 / 200 * 2) + 0.02


def test_guard1_onedrive_refused_and_small_counts_suppressed(tmp_path):
    df = pd.DataFrame({"n": [3, 50], "rate": [0.1, 0.2]})
    with pytest.raises(PermissionError):
        guard.write_synthetic(df, "/Users/x/Library/CloudStorage/OneDrive-Pessoal/synth.csv")
    p = guard.safe_write(df, tmp_path / "t.csv", count_cols=["n"], also={"n": ["rate"]})
    out = pd.read_csv(p)
    assert out.loc[0, "n"] == "<10" and out.loc[0, "rate"] == "<10" and str(out.loc[1, "n"]) == "50"
    with pytest.raises(PermissionError):
        guard.safe_write(pd.DataFrame({"a": range(1001)}), tmp_path / "big.csv")


def test_prereg_hash_check_refuses_mismatch(tmp_path):
    from spebench import prereg
    assert prereg.check_hash() == prereg.LITERAL
    f = tmp_path / "x.md"; f.write_text("changed")
    h = tmp_path / "x.sha"; h.write_text(prereg.LITERAL + "  x.md\n")
    with pytest.raises(SystemExit):
        prereg.check_hash(f, h)
