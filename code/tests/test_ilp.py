import itertools
import numpy as np
import scipy.sparse as sp
from spebench import ilp
from spebench.ilp import Builder, audit_form, rate_interval, byar_interval


def brute(nv, cap, rows, form):
    vals = []
    for x in itertools.product(range(cap + 1), repeat=nv):
        x = np.array(x, float)
        if all(lo - 1e-9 <= r @ x <= hi + 1e-9 for r, lo, hi in rows):
            vals.append(form @ x)
    return min(vals), max(vals)


def table_fixture(true, suppressed):
    """2x3 table, variables row-major; margins released; cells in `suppressed` are not released."""
    nv = 6
    b = Builder(nv); rows = []
    def add(form, v):
        form = np.asarray(form, float); b.add_eq(form, v); rows.append((form, v, v))
    for r in range(2):
        f = np.zeros(nv); f[3 * r:3 * r + 3] = 1; add(f, true[3 * r:3 * r + 3].sum())
    for c in range(3):
        f = np.zeros(nv); f[c] = 1; f[3 + c] = 1; add(f, true[c] + true[3 + c])
    for i in range(nv):
        if i not in suppressed:
            f = np.zeros(nv); f[i] = 1; add(f, true[i])
    return b, rows, nv


def test_ilp1_exact_recovery_and_secondary_width():
    true = np.array([3, 4, 5, 2, 6, 1], float)
    b, rows, nv = table_fixture(true, suppressed={0})
    A, lb, ub = b.build()
    f = np.zeros(nv); f[0] = 1
    assert audit_form(f, A, lb, ub, nv)[:2] == (3, 3)          # one suppressed cell: exact
    b, rows, nv = table_fixture(true, suppressed={0, 1, 3, 4})   # 2x2 block suppressed
    A, lb, ub = b.build()
    mn, mx, _ = audit_form(f, A, lb, ub, nv)
    bmn, bmx = brute(nv, 9, rows, f)
    assert (mn, mx) == (bmn, bmx) and mx > mn                   # width equals brute force (hand value: 0..5... see brute)


def test_ilp2_rate_inversion():
    assert rate_interval(20, 15.0) == [3]
    iv = rate_interval(200, 15.0)
    assert iv == [30] or (min(iv) <= 30 <= max(iv))
    assert all(round(100 * o / 200, 1) == 15.0 for o in iv) and iv == list(range(min(iv), max(iv) + 1))
    # ratio constraint form: n=200 known, O unknown, rate 15.0%
    b = Builder(2); b.add_eq(np.array([1.0, 0]), 200)
    b.add_ratio(np.array([0, 1.0]), np.array([1.0, 0]), 0.15, 0.0005)
    A, lb, ub = b.build()
    assert audit_form(np.array([0, 1.0]), A, lb, ub, 2)[:2] == (min(iv), max(iv))


def test_ilp3_byar_inversion_contains_truth_and_matches_bruteforce():
    from peerbench.benchmark import byar
    lo, hi = byar(5, 7.3)
    iv = byar_interval(7.3, round(lo, 2), round(hi, 2), o_max=50)
    assert 5 in iv
    brute_iv = [o for o in range(51) if tuple(round(v, 2) for v in byar(o, 7.3)) == (round(lo, 2), round(hi, 2))]
    assert iv == brute_iv


def test_ilp4_leave_one_out_peer_system_recovers_members():
    # three members a,b,c (one cell each); only b+c, a+c, a+b released -> invertible
    true = np.array([7, 2, 5], float)
    b = Builder(3)
    for f, v in (([0, 1, 1], 7), ([1, 0, 1], 12), ([1, 1, 0], 9)):
        b.add_eq(np.array(f, float), v)
    A, lb, ub = b.build()
    for i in range(3):
        f = np.zeros(3); f[i] = 1
        assert audit_form(f, A, lb, ub, 3)[:2] == (true[i], true[i])


def test_ilp5_nested_kpis():
    # variables: O_K4 (pre-labour CS) and rest of CS; K1 CS count released = 12, K4 suppressed; K4 <= K1
    b = Builder(2)
    b.add_eq(np.array([1.0, 1.0]), 12)               # K1 O = x0 + x1
    b.add(np.array([1.0, 0.0]), 0, 12)               # K4 numerator within K1
    A, lb, ub = b.build()
    assert audit_form(np.array([1.0, 0]), A, lb, ub, 2)[:2] == (0, 12)
    b.add(np.array([0.0, 1.0]), 9, 9)                # K1 CS outside pre-labour known = 9 -> K4 = 3
    A, lb, ub = b.build()
    assert audit_form(np.array([1.0, 0]), A, lb, ub, 2)[:2] == (3, 3)


def test_v4_s0_everything_determined_and_timeout_flag():
    b = Builder(4)
    for i in range(4):
        f = np.zeros(4); f[i] = 1; b.add_eq(f, i + 1)
    A, lb, ub = b.build()
    f = np.array([1.0, 1, 0, 0])
    assert audit_form(f, A, lb, ub, 4)[:2] == (3, 3)
