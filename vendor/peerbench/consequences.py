"""Consequences of the peer definition (methods_spec Section 4.6)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

from .agreement import jaccard_peers


def _material(fa, fb):
    """In control <-> alarm, or alert <-> alarm with sign change (and alarm <-> opposite alert)."""
    if fa == fb:
        return False
    if (fa == 0 and abs(fb) == 2) or (fb == 0 and abs(fa) == 2):
        return True
    if abs(fa) == 2 and abs(fb) == 1 and np.sign(fa) != np.sign(fb):
        return True
    if abs(fb) == 2 and abs(fa) == 1 and np.sign(fa) != np.sign(fb):
        return True
    return abs(fa) == abs(fb) and np.sign(fa) != np.sign(fb)


def compare_definitions(bA: dict, bB: dict, peersA, peersB) -> dict:
    """bA/bB: dicts with arrays oe, z_re, flag. peers*: dict h -> list (None for Global)."""
    H = len(bA["oe"])
    fa, fb = bA["flag"], bB["flag"]
    ch = fa != fb
    mat = np.array([_material(a, b) for a, b in zip(fa, fb)])
    ra, rb = rankdata(bA["z_re"]), rankdata(bB["z_re"])
    shift = np.abs(np.log(bA["oe"]) - np.log(bB["oe"]))
    if peersA is None:
        peersA = {h: [g for g in range(H) if g != h] for h in range(H)}
    if peersB is None:
        peersB = {h: [g for g in range(H) if g != h] for h in range(H)}
    return dict(flag_changes=int(ch.sum()), flag_changes_material=int(mat.sum()),
                flag_changes_minor=int(ch.sum() - mat.sum()),
                rank_rho=float(spearmanr(bA["z_re"], bB["z_re"])[0]),
                rank_abs_change_mean=float(np.abs(ra - rb).mean()), rank_abs_change_max=float(np.abs(ra - rb).max()),
                oe_shift_mean=float(shift.mean()), oe_shift_max=float(shift.max()),
                jaccard_mean=float(jaccard_peers(peersA, peersB).mean()))


def flag_disagreement_prob(flags_A_b: np.ndarray, flags_B_b: np.ndarray) -> np.ndarray:
    """B x H arrays of flags per replicate -> per-hospital share of replicates where flags differ."""
    return (flags_A_b != flags_B_b).mean(axis=0)
