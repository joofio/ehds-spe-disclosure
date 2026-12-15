"""Hospital pseudonyms H1-H9: seeded random assignment; mapping stored only in cache_dir (outside OneDrive)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .privacy_guard import assert_safe_path


def pseudonym_map(silos, cache_dir, seed: int) -> dict:
    cache_dir = assert_safe_path(Path(cache_dir).expanduser())
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / "pseudonyms.csv"
    silos = sorted(set(map(str, silos)))
    if f.exists():
        m = pd.read_csv(f)
        d = dict(zip(m.silo, m.pseudonym))
        if set(d) >= set(silos):
            return d
    perm = np.random.default_rng(seed + 7).permutation(len(silos))
    d = {s: f"H{perm[i] + 1}" for i, s in enumerate(silos)}
    pd.DataFrame({"silo": list(d), "pseudonym": list(d.values())}).to_csv(f, index=False)
    return d
