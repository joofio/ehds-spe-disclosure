"""Post-hoc re-run of the S2 exact (MILP) audit with a longer per-solve limit (amendment A2). Same sampled quantities as run_t1.py (seed 20261210).
usage: run_s2_milp.py TIME_LIMIT N_PILOT   (N_PILOT = 0: full sample)"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
exec(open(Path(__file__).with_name("run_t1.py")).read().split("# V4: S0")[0].replace('log = rc.start("t1")', 'log = rc.start("s2milp")'))
from collections import Counter
TL = float(sys.argv[1]); NP = int(sys.argv[2])
cells, forms, meta, cm = universe_for("S2")
Aa, lb, ub = build("S2", (2021,))
need = A.audit_set(forms, meta, cm, cells)
rs = np.random.default_rng(20261210)
sens_ = [i for i in need if 1 <= meta[i]["true"] <= 9]; oth_ = [i for i in need if not (1 <= meta[i]["true"] <= 9)]
need = sorted(list(rs.choice(sens_, min(S2_SENS, len(sens_)), replace=False)) + list(rs.choice(oth_, min(S2_OTH, len(oth_)), replace=False)))
if NP:
    need = list(np.random.default_rng(1).choice(need, NP, replace=False))
t = time.time()
res = I.audit([forms[i] for i in need], Aa, lb, ub, g.nv, time_limit=TL, n_jobs=NJ)
el = time.time() - t
st = Counter(r[2] for r in res)
det = sum(1 for r in res if r[0] == r[1] and r[2] != "timeout")
log.info("TL=%s n=%d wall=%.0fs status=%s determined=%d", TL, len(need), el, dict(st), det)
