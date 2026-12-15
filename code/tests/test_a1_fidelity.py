import numpy as np
from spebench import a1, reports as R
from tests.test_reports import tiny_cohort, peers3


class FakeP:
    def __init__(self, n=30000, seed=0):
        rng = np.random.default_rng(seed)
        self.h = rng.integers(0, 3, n); self.year = rng.integers(2014, 2022, n); self.r7 = rng.integers(0, 7, n)
        y = (rng.random(n) < 0.3).astype(int); self.kpi = {"K1": y + 1}
    def y_den(self, k):
        code = self.kpi[k]; return (code == 2).astype(int), code > 0


def test_a1_llr_auc_between_half_and_one_and_s0_determinacy_full():
    P = FakeP()
    r = a1.s2c_llr(P, "K1", np.random.default_rng(1))
    assert 0.5 <= r["auc"] <= 1.0 and 0 <= r["tpr_at_fpr_001"] <= 1
    coh = tiny_cohort()
    rep = R.s1_release(coh, peers3(), years=(2016,))
    d = a1.determinacy_s1(coh.grid, coh.x, [c for _, cs in rep for c in cs], "K1")
    assert 0 <= d <= 1
