"""Shared runtime helpers for the experiment scripts: loading, pseudonyms, safe table/figure writers, manifest."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CODE_DIR, load_config
from .features import recode_obscare
from .io_obscare import load_obscare
from .labels import pseudonym_map
from .privacy_guard import assert_safe_path, safe_to_csv, suppress_small_cells

log = logging.getLogger("peerbench")


def setup_logging(results_dir: Path, name: str):
    # Logs live outside OneDrive (cloud sync blocks log flushes and stalls long runs); they contain no patient data.
    logdir = Path("~/.cache/obscare-bench/logs").expanduser()
    logdir.mkdir(parents=True, exist_ok=True)
    for n in ('fontTools', 'matplotlib', 'PIL'):
        logging.getLogger(n).setLevel(logging.WARNING)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / f"{name}.log")])


def std_args(desc: str):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--quick", action="store_true", help="small B / reps / grids for a fast end-to-end check")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="results directory override (quick mode defaults to results_quick)")
    return ap


def get_cfg(args):
    cfg = load_config(args.config, quick=args.quick)
    return cfg


def results_dir(cfg, args) -> Path:
    if getattr(args, "out", None):
        d = Path(args.out)
    else:
        d = cfg.path("results_dir")
        if getattr(args, "quick", False):
            d = d.parent / (d.name + "_quick")
    for sub in ("tables", "figures", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


class Data:
    """Loaded ObsCare cohort (memory only) and the pseudonym map."""

    def __init__(self, cfg):
        assert_safe_path(cfg.path("cache_dir"))
        self.raw = load_obscare(cfg.path("obscare_csv"))
        self.cm = recode_obscare(self.raw, cfg)
        self.pmap = pseudonym_map(self.cm.silos, cfg.path("cache_dir"), cfg.seed)
        self.silos = self.cm.silos
        self.ps = [self.pmap[s] for s in self.silos]            # pseudonym per hospital index
        self.order = np.argsort([int(p[1:]) for p in self.ps])  # indices sorted H1..H9

    def name(self, h):
        return self.ps[h]


def latex(df: pd.DataFrame, path: Path, floatfmt="{:.3f}"):
    cols = list(df.columns)
    esc = lambda s: str(s).replace("_", "\\_").replace("%", "\\%").replace("<", "$<$").replace("&", "\\&")
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return esc(v)
    lines = ["\\begin{tabular}{" + "l" * len(cols) + "}", "\\hline", " & ".join(esc(c) for c in cols) + " \\\\", "\\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(fmt(v) for v in r.tolist()) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    Path(path).write_text("\n".join(lines))


def save_table(df: pd.DataFrame, rdir: Path, name: str, count_cols=(), also=None, min_cell=10, tex=True):
    """Write an aggregated table (CSV + LaTeX). count_cols must list the *patient-count* columns only."""
    out = suppress_small_cells(df, list(count_cols), min_cell, also) if count_cols else df
    safe_to_csv(out, rdir / "tables" / f"{name}.csv")
    if tex and len(out) <= 400:
        latex(out, rdir / "tables" / f"{name}.tex")
    log.info("table %s: %s", name, out.shape)
    return out


def write_manifest(rdir: Path, cfg, script: str, extra: dict | None = None):
    f = rdir / "manifest.json"
    m = json.loads(f.read_text()) if f.exists() else {"entries": {}}
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=CODE_DIR).stdout.strip() or None
    except Exception:
        commit = None
    m["entries"][script] = dict(config_hash=cfg.hash, git_commit=commit, seed=cfg.seed,
                                timestamp=_dt.datetime.now().isoformat(timespec="seconds"), **(extra or {}))
    f.write_text(json.dumps(m, indent=2, default=str))


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, float)
    return float(np.nanpercentile(a, lo)), float(np.nanpercentile(a, hi))
