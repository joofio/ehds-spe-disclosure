"""Post-hoc (amendment A2 continuation): feasible-witness certificate of non-disclosure for the sampled S2 quantities.
min/max by MILP with a short limit; the best integer-feasible incumbents (verified against all constraints) plus the true point give an inner interval
contained in the true integer interval. Certified iff inner width > 2. usage: run_s2_witness.py TL N_PILOT ADV(A0|A3|all)"""
import sys, time, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
exec(open(Path(__file__).with_name("run_t1.py")).read().split("# V4: S0")[0].replace('log = rc.start("t1")', 'log = rc.start("s2wit")'))
from scipy.optimize import milp, LinearConstraint, Bounds
from joblib import Parallel, delayed
import scipy.sparse as sp
TL = float(sys.argv[1]); NP = int(sys.argv[2]); ADV = sys.argv[3] if len(sys.argv) > 3 else "A0"

def witness(f, A, lb, ub, nv, fixed, x_true, tl, BOX):
    """Feasibility MILPs (zero objective): find integer x feasible for all released constraints with f.x >= true+3 (upper witness) or f.x <= true-3 (lower witness).
    Every accepted point is re-verified against all constraints. Returns (inner_min, inner_max); the true point is always included."""
    c = np.asarray(f, float).ravel()
    lo = np.maximum(0.0, x_true - BOX); hi = x_true + BOX      # trust region around the true point: any feasible point inside is feasible globally (sound witness)
    if fixed is not None:
        lo[fixed[0]] = fixed[1]; hi[fixed[0]] = fixed[1]
    tv = float(c @ x_true); vals = [tv]
    for sgn, thr in ((1.0, tv + 3.0), (-1.0, tv - 3.0)):
        if sgn < 0 and thr < 0:
            continue
        extra = LinearConstraint(sp.csr_matrix(c.reshape(1, -1)), thr if sgn > 0 else -np.inf, np.inf if sgn > 0 else thr)
        r = milp(np.zeros(nv), constraints=[LinearConstraint(A, lb, ub), extra], integrality=np.ones(nv), bounds=Bounds(lo, hi), options=dict(time_limit=tl, presolve=True))
        if r.x is not None:
            x = np.rint(r.x)
            ok = (x >= lo - 1e-9).all() and (x <= hi + 1e-9).all() and (np.abs(r.x - x).max() < 1e-4)
            ax = A @ x
            ok = ok and (ax >= lb - 1e-7).all() and (ax <= ub + 1e-7).all()
            v = float(c @ x)
            if ok and ((sgn > 0 and v >= thr - 1e-9) or (sgn < 0 and v <= thr + 1e-9)):
                vals.append(v)
        if max(vals) - min(vals) > 2:
            break
    return min(vals), max(vals)

def chunk(forms, *a):
    return [witness(f, *a) for f in forms]

def lpw(forms, A, lb, ub, nv, fixed):
    return [r[1] - r[0] for r in I.audit(forms, A, lb, ub, nv, fixed=fixed, time_limit=60, n_jobs=NJ, ilp=False)]

cells, forms, meta, cm = universe_for("S2")
need0 = A.audit_set(forms, meta, cm, cells)
rs = np.random.default_rng(20261210)
sens_ = [i for i in need0 if 1 <= meta[i]["true"] <= 9]; oth_ = [i for i in need0 if not (1 <= meta[i]["true"] <= 9)]
need_all = sorted(list(rs.choice(sens_, min(S2_SENS, len(sens_)), replace=False)) + list(rs.choice(oth_, min(S2_OTH, len(oth_)), replace=False)))
if NP:
    need_all = list(np.random.default_rng(1).choice(need_all, NP, replace=False))
hsz = np.bincount(g.h, weights=coh.x, minlength=s.H); r3 = [int(i) for i in np.argsort(hsz)[[0, s.H // 2, s.H - 1]]]
audits = [("A0", None, (2021,)), ("A3", None, (2017, 2021))] if ADV == "all" else [(ADV, None, (2021,) if ADV == "A0" else (2017, 2021))]
if ADV == "all" and not os.environ.get("WIT_NO_RECIP"):
    audits += [("A0h", r, (2021,)) for r in r3] + [("A3h", r, (2017, 2021)) for r in r3]
rows = []; state = rc.load_pickle("s2wit_state.pkl") or {}
BOXES = [float(b) for b in sys.argv[4].split(",")]          # e.g. 6,20,60
PASS_AUDITS = {1: [x[0] + ("" if x[1] is None else "") for x in audits]}
def prep(adv, rec, reps):
    Aa, lb, ub = build("S2", reps)
    fixed = None; need = need_all
    if rec is not None:
        idx = np.flatnonzero(g.h == rec); fixed = (idx, coh.x[idx]); own = np.zeros(g.nv, bool); own[idx] = True
        need = [i for i in need_all if (forms[i] > 0)[~own].any()]
    return Aa, lb, ub, fixed, need
def run_pass(name, adv, rec, reps, box, todo_only, solve=True):
    Aa, lb, ub, fixed, need = prep(adv, rec, reps)
    st = state.setdefault(name, {})
    todo = [i for i in need if (not todo_only) or (i not in st) or st[i] <= 2]
    if todo_only:      # wider-box passes: sensitive quantities only (time budget)
        todo = [i for i in todo if 1 <= meta[i]["true"] <= 9]
    if not solve:
        todo = []
    t = time.time()
    chunks = np.array_split(np.arange(len(todo)), min(NJ * 4, max(1, len(todo))))
    out = Parallel(n_jobs=NJ)(delayed(chunk)([forms[todo[i]] for i in ch], Aa, lb, ub, g.nv, fixed, coh.x, TL, box) for ch in chunks) if todo else []
    res = [r for rr in out for r in rr]
    for i, (a_, b_) in zip(todo, res):
        st[i] = max(st.get(i, 0), b_ - a_)
    rc.cache_pickle(state, "s2wit_state.pkl")
    sens = {i for i in need if 1 <= meta[i]["true"] <= 9}
    und = [i for i in need if st[i] <= 2]
    row = dict(audit=name, box=box, quantities=len(need), sensitive=len(sens), certified=len(need) - len(und), certified_sensitive=len(sens) - sum(1 for i in und if i in sens),
               undecided=len(und), undecided_sensitive=sum(1 for i in und if i in sens), seconds=round(time.time() - t))
    if und:
        w = np.array(lpw([forms[i] for i in und], Aa, lb, ub, g.nv, fixed), float)
        row.update(und_lp_width_le2=int((w <= 2).sum()), und_lp_width_3_to_20=int(((w > 2) & (w <= 20)).sum()), und_lp_width_gt20=int((w > 20).sum()), und_lp_width_median=float(np.median(w)))
    rows.append(row); log.info("%s", row)
    pd.DataFrame(rows).to_csv(rc.CACHE / "s2wit_rows.csv", index=False) if hasattr(rc, "CACHE") else None
names = {}
for adv, rec, reps in audits:
    nm = adv + ("" if rec is None else f"h{rec}")
    names[nm] = (adv, rec, reps)
    run_pass(nm, adv, rec, reps, BOXES[0], False, solve=not (nm in state and len(state[nm]) >= len(prep(adv, rec, reps)[4])))
for nm in [n for n in ("A0", "A3") if n in names]:
    for box in BOXES[1:]:
        adv, rec, reps = names[nm]
        run_pass(nm, adv, rec, reps, box, True)
if not NP:
    out_ = pd.DataFrame(rows).drop(columns=[], errors="ignore")
    rc.save_agg(out_, "t1_s2_witness_certificate", sub="supplementary", count_cols=[c for c in out_.columns if c not in ("audit", "box", "seconds", "und_lp_width_median")])
