"""C-LAP: bounded negative-type transform Delta^L = 1 - exp(-Delta / sigma_L) (15.3.4)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def delta_L(Delta: np.ndarray, sigma_L: float) -> np.ndarray:
    return 1.0 - np.exp(-Delta / sigma_L)


def sigma_L_public(cb, n_sample: int = 3000, seed: int = 15) -> float:
    """Median of Delta over the public lattice with uniform weights (seeded uniform sample of valid lattice cells; public, data-independent)."""
    dom = cb.domain
    lat = dom.lattice_full()
    rng = np.random.default_rng([seed, 1])
    idx = rng.choice(len(lat), size=min(n_sample, len(lat)), replace=False)
    U = cb.emb.transform(lat.iloc[idx][dom.names])
    d = cdist(U, U)
    return float(np.median(d[np.triu_indices(len(U), 1)]))


def sens_T_L(n, D_cap_L: float):
    n = np.asarray(n, float)
    return 2.0 * np.sqrt(2.0) * D_cap_L / n + 2.0 / n ** 2
