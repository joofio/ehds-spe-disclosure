"""T2: decision transfer (isolated mode) vs the real-data bootstrap ceiling; secondary conclusion fidelity. Resumable."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import spebench
from joblib import Parallel, delayed
from spebench import run_common as rc, transfer as T
from spebench.guard import assert_no_onedrive

NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 12
log = rc.start("t2")
conf = rc.config()
done = rc.load_pickle("t2_runs.pkl") or []
have = {(r["gen"], r["rep"]) for r in done}
jobs = [("BOOT", r) for r in range(conf["bootstrap_B"])] + [(g, r) for g in T.GENS for r in range(conf["synth_R"])]
todo = [j for j in jobs if j not in have]
log.info("%d jobs done, %d to do", len(done), len(todo))

def one(j):
    try:
        return T.run_boot(j[1]) if j[0] == "BOOT" else T.run_synth(j[0], j[1])
    except Exception as e:                       # keep the error text (no data) and continue
        return dict(gen=j[0], rep=j[1], error=repr(e)[:300])

t0 = time.time()
for i in range(0, len(todo), NJ * 2):
    res = Parallel(n_jobs=NJ)(delayed(one)(j) for j in todo[i:i + NJ * 2])
    done += res
    rc.cache_pickle(done, "t2_runs.pkl")
    log.info("progress %d/%d (%.0fs)", len(done), len(jobs), time.time() - t0)
errs = [r for r in done if "error" in r]
log.info("errors: %d %s", len(errs), errs[:2])
