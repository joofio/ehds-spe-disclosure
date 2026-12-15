import numpy as np
from spebench import ssd


def test_ssd1_r4_merge_tree():
    # all groups large: no merges
    rel, merged = ssd.r4_merge([100, 80, 60, 50], [30, 20, 15, 12])
    assert rel == [(0,), (1,), (2,), (3,)] and not merged
    # group 6+7+9+10 small (O=6) -> merges into {5}
    rel, merged = ssd.r4_merge([100, 80, 60, 20], [30, 20, 15, 6])
    assert rel == [(0,), (1,), (2, 3)] and merged
    # {3+4} fails (n-O = 4) -> merges into {1+2}
    rel, merged = ssd.r4_merge([100, 14, 60, 50], [30, 10, 15, 12])
    assert rel == [(0, 1), (2,), (3,)] and merged
    # merged group still fails -> hospital-level line only
    rel, merged = ssd.r4_merge([100, 80, 12, 8], [30, 20, 5, 3])
    assert rel == []


def test_ckm1_table_unbiased_var_and_determinism():
    keys = np.arange(256)
    d = ssd.ckm_d(keys)
    assert abs(d.mean()) < 1e-12
    assert abs(d.var() - 1.2) < 0.02                       # 1.211 with the 8-bit discretisation (documented)
    assert abs(ssd.PT_P.sum() - 1) < 1e-12 and np.abs(ssd.PT_P - ssd.PT_P_SPEC).max() < 0.005
    assert (ssd.ckm_d(77) == ssd.ckm_d(77)).all()          # same key -> same noise across tables
    assert ssd.ckm_count(1, 0) == 0 and ssd.ckm_count(5, 0) == 3   # clipped at 0; key 0 -> d = -2
    # LR at the edge d = +2: P(+2)/P(0) under truth vs flipped count differing by one
    lp = ssd.ptable_logprob(np.array([2, 1]))
    assert abs(np.exp(lp[0] - lp[1]) - 26 / 51) < 1e-12
