"""W0 shared setup: import the frozen peerbench (read-only) and build the ObsCare K1 plasmode context in memory.
Post hoc relative to the frozen Section 15. Nothing patient- or plasmode-level is written to disk."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

PREV = Path(__file__).resolve().parents[2] / "vendor"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREV))
sys.path.insert(0, str(OUT))

LOGDIR = Path("~/.cache/obscare-bench/logs").expanduser()


def logger(name: str):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOGDIR / f"w0_{name}.log")])
    return logging.getLogger("w0")


def obscare_k1():
    """Returns (G2Data for K1 exactly as run_g2 builds it, pseudonyms of active hospitals)."""
    from peerbench import f_sharing as fs, runtime as rt
    from peerbench.central import g2
    from peerbench.central.pipeline import Ctx
    cfg = rt.get_cfg(type("A", (), dict(config=None, quick=False))())
    data = rt.Data(cfg)
    ds = fs.obscare_dataset(data, cfg)
    ctx = Ctx(ds, cfg)
    d = g2.make_data(ctx, "K1")
    names = [data.ps[h] for h in d.act]
    return d, names
