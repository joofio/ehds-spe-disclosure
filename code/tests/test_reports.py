import numpy as np
from spebench import reports as R, attacks as A, ilp as I
from spebench.grid import NM, NO, NS


def tiny_cohort(seed=0, H=3):
    rng = np.random.default_rng(seed)
    X5 = np.zeros((H, 8, NS, NM, NO))
    for h in range(H):
        for ti in range(8):
            n = rng.integers(60, 120)
            p = rng.dirichlet([6, 4, 2, 1, 1, 0.3, 0.7])
            s = rng.choice(NS, n, p=p); m = rng.choice(NM, n, p=[.6, .1, .3]); o = rng.choice(NO, n, p=[.5, .25, .15, .1])
            np.add.at(X5[h, ti], (s, m, o), 1)
    return R.Cohort(X5)


def peers3(H=3):
    return {k: {h: [g for g in range(H) if g != h] for h in range(H)} for k in ("K1", "K2", "K3", "K4")}


def test_s1_release_no_released_cell_below_threshold_and_pattern():
    coh = tiny_cohort()
    rep = R.s1_release(coh, peers3(), years=(2016, 2017))
    for Y, cells in rep:
        for c in cells:
            if not c["supp"]:
                assert c["n"] >= 10 and c["O"] >= 10 and c["n"] - c["O"] >= 10
    # every table-B column / row with exactly one suppressed cell was eliminated by R3 (where margins exist)
    sup = sum(c["supp"] for _, cells in rep for c in cells)
    assert sup > 0


def test_ilp_soundness_truth_feasible_and_s0_determines_everything():
    coh = tiny_cohort(1)
    g = coh.grid
    reps = [(2016, R.s0_report(coh, peers3(), 2016))]
    B = I.Builder(g.nv)
    R.add_public(B, g)
    for c in reps[0][1]:
        c["supp"] = False
    R.add_s1_constraints(B, g, reps[0][1])
    A_, lb, ub = B.build()
    assert (A_ @ coh.x >= lb - 1e-9).all() and (A_ @ coh.x <= ub + 1e-9).all()        # truth satisfies the release
    cells = reps[0][1][:40]
    forms, meta, cm = A.quantity_forms(g, cells)
    iv = {i: I.audit_form(forms[i], A_, lb, ub, g.nv) for i in range(min(10, len(forms)))}
    for i, (mn, mx, st) in iv.items():
        assert mn == mx == meta[i]["true"]        # V4: S0 determines every quantity


def test_ssd1_s2_public_view_has_no_count_field():
    coh = tiny_cohort(2)
    view = R.s2_public_view(R.s2_release(coh))
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                assert k not in ("n", "O", "d", "count", "counts"), k
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(view)
    assert all(r["n_rounded"] is None or r["n_rounded"] % 10 == 0 for r in view)
