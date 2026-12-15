"""spebench: disclosure-safe benchmarking inside an EHDS SPE (spec v1.1). Imports peerbench and w0_funnel read-only."""
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
PREV = ROOT / "vendor"
W0 = CODE / "w0_funnel"
for _p in (PREV, W0, CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
RESULTS = CODE / "results"
CACHE = Path("~/.cache/obscare-bench").expanduser()
LOGDIR = CACHE / "logs"
SPE_CACHE = CACHE / "spe"
MASTER_SEED = 20261210
