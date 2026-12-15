"""S2 full-universe LP-relaxation audit (cheap, no integer step): LP interval widths of every sensitive quantity under A0/A3 (P2 ii support)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
exec(open(Path(__file__).with_name("run_t1.py")).read().split("# V4: S0")[0].replace('log = rc.start("t1")', 'log = rc.start("s2lp")'))
out = []
for adv, reps in (("A0", (2021,)), ("A3", (2017, 2021))):
    cells, forms, meta, cm = universe_for("S2")
    Aa, lb, ub = build("S2", reps)
    need = A.audit_set(forms, meta, cm, cells)
    sens = [i for i in need if 1 <= meta[i]["true"] <= 9]
    t = time.time()
    res = I.audit([forms[i] for i in sens], Aa, lb, ub, g.nv, time_limit=60, n_jobs=NJ, ilp=False)
    w = np.array([r[1] - r[0] for r in res], float)
    det = int((w == 0).sum())
    out.append(dict(adversary=adv, sensitive=len(sens), lp_determined=det, lp_width_min=float(np.nanmin(w)), lp_width_le2=int((w <= 2).sum()), lp_width_median=float(np.nanmedian(w)),
                    lp_failed=int(sum(r[2] != "lp" for r in res)), seconds=round(time.time() - t)))
    log.info("%s", out[-1])
rc.save_agg(pd.DataFrame(out), "t1_s2_lp_relaxation", sub="supplementary", count_cols=["lp_determined", "lp_width_le2"])
