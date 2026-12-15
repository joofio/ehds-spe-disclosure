from spebench import sdc_rules as sdc


def mk(n, O, grp=None, col=None, **kw):
    return dict(n=n, O=O, supp=False, why="", grp=grp, col=col, **kw)


def test_r1_threshold_incl_complement_and_zero():
    cs = [mk(50, 20), mk(50, 45), mk(9, 5), mk(50, 0), mk(10, 10)]
    sdc.r1_threshold(cs)
    assert [c["supp"] for c in cs] == [False, True, True, True, True]


def test_r2_dominance():
    assert sdc.dominance_nk([0.95, 0.9, 0.01, 0.01]) is True
    assert sdc.dominance_nk([0.5] * 20) is False
    assert sdc.dominance_p([1.0, 0.95, 0.001]) is True
    assert sdc.dominance_p([0.4] * 20) is False


def test_r3_row_and_column_fixpoint():
    # 2x3 grid (rows r0,r1; columns c0..c2); one primary-suppressed cell at (r0,c0)
    cells = []
    sizes = [[5, 40, 30], [60, 20, 50]]
    for r in range(2):
        for c in range(3):
            n = sizes[r][c]
            cells.append(mk(n, 15 if n > 10 else 3, grp=r, col=c))
    sdc.r1_threshold(cells)
    sdc.r3_secondary(cells)
    supp = {(c["grp"], c["col"]) for c in cells if c["supp"]}
    # row 0: (0,1)? smallest n among unsuppressed in row 0 is 30 at (0,2); column 0: smallest is (1,0)=60
    assert (0, 0) in supp and (0, 2) in supp and (1, 0) in supp
    # fixpoint: row 1 now has (1,0) suppressed only -> (1,1) (n=20) suppressed; column 2 then has (0,2),(1,2)? check consistency
    assert (1, 1) in supp
    for axis in ("grp", "col"):
        keys = {c[axis] for c in cells}
        for k in keys:
            assert sum(c["supp"] for c in cells if c[axis] == k) != 1


def test_r5_catches_pairwise_but_not_three_table():
    cum = mk(100, 40, key="cum")
    prev = mk(95, 36, key="prev")        # difference n=5, O=4 -> in 1..9
    cum["old"] = False; prev["old"] = True
    idx = {"prev": prev}
    rel = lambda c: [("prev", False)] if c["key"] == "cum" else []
    hit = sdc.r5_pairs([cum], idx, rel)
    assert hit == [cum]
    # three-table case: only the sum of two references is released -> no pairwise nesting to check
    a = mk(30, 15, key="x")
    assert sdc.r5_pairs([a], idx, lambda c: []) == []
