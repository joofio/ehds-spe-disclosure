"""Plasmode outcomes (in memory only): real case-mix, simulated outcomes (15.6.2)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def simulate_plasmode(eta_ext, hosp, tau0_2: float, planted: dict | None, OR: float, rng, H: int | None = None):
    """y* ~ Bernoulli(expit(eta + u_h + a_h)), u_h ~ N(0, tau0_2); planted = {hospital: +1/-1} gets a_h = sign * log OR."""
    H = int(hosp.max()) + 1 if H is None else H
    u = rng.normal(0.0, np.sqrt(tau0_2), size=H) if tau0_2 > 0 else np.zeros(H)
    a = np.zeros(H)
    for h, sgn in (planted or {}).items():
        a[h] = sgn * np.log(OR)
    return (rng.random(len(eta_ext)) < expit(np.asarray(eta_ext) + (u + a)[hosp])).astype(int)
