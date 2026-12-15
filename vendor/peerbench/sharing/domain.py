"""Data domains for the sharing protocol: the atom key, lattices (full and coarse), strata, risk-model design.

A Domain is public code (part of the codebook): it contains no data. `core_domain()` is ObsCare / the E2 generator
(Core features + the preterm bit); `uci_domain()` is the UCI Heart Disease analysis."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .. import dp
from ..embedding import Feature
from ..features import feature_specs
from ..riskmodel import DesignSpec
from ..robson import R7_GROUPS, robson7

CORE = ["age", "ga", "gravidity", "parity", "prevcs", "presentation"]
BOUNDS = {"age": (16, 46), "ga": (22, 43), "gravidity": (1, 5), "parity": (0, 3), "prevcs": (0, 2)}


@dataclass
class Domain:
    name: str
    feats: list                       # embedding features (no aux columns)
    aux: list                         # aux key columns (e.g. preterm), not part of e(x)
    levels: dict                      # key column -> sorted array of allowed values (full lattice)
    bounds: dict                      # numeric feature -> (a, b) public clipping bounds
    strata_names: list
    sr_idx: list                      # strata used for SR and Robson-indirect O/E (G6)
    stratum_fn: Callable = None       # key frame -> int array
    valid_fn: Callable = None         # key frame -> bool array (False = structural zero)
    design_fn: Callable = None        # key frame -> design matrix
    coarse_cells: pd.DataFrame = None # coarse lattice cells (feature reps + aux + level indices)
    coarse_fn: Callable = None        # key frame -> coarse cell index (-1 if outside)
    coarse_levels: dict = field(default_factory=dict)   # feature -> (cells column with level index, representative values)
    design_cells_fn: Callable = None  # coarse cells frame -> frame suitable for design_fn

    @property
    def names(self):
        return [f.name for f in self.feats]

    @property
    def key_names(self):
        return self.names + self.aux

    # ---- full lattice ---------------------------------------------------------------------------------
    @property
    def radix(self):
        return [len(self.levels[k]) for k in self.key_names]

    @property
    def box_size(self) -> int:
        return int(np.prod(self.radix, dtype=np.int64))

    def encode(self, K: pd.DataFrame) -> np.ndarray:
        ids = np.zeros(len(K), dtype=np.int64)
        for k, r in zip(self.key_names, self.radix):
            v = K[k].to_numpy(float)
            pos = np.searchsorted(self.levels[k], v)
            pos = np.clip(pos, 0, r - 1)
            if not (self.levels[k][pos] == v).all():
                raise ValueError(f"value outside the codebook levels in column {k}")
            ids = ids * r + pos
        return ids

    def decode(self, ids: np.ndarray) -> pd.DataFrame:
        ids = np.asarray(ids, dtype=np.int64).copy()
        out = {}
        for k, r in reversed(list(zip(self.key_names, self.radix))):
            out[k] = self.levels[k][ids % r]
            ids //= r
        return pd.DataFrame({k: out[k] for k in self.key_names})

    def lattice_size(self) -> int:
        """Number of valid (non structural-zero) cells of the full lattice."""
        if getattr(self, "_lsize", None) is None:
            grids = np.indices(self.radix).reshape(len(self.radix), -1).T
            K = pd.DataFrame({k: self.levels[k][grids[:, i]] for i, k in enumerate(self.key_names)})
            self._lsize = int(self.valid_fn(K).sum()) if self.valid_fn else self.box_size
        return self._lsize

    def lattice_full(self) -> pd.DataFrame:
        grids = np.indices(self.radix).reshape(len(self.radix), -1).T
        K = pd.DataFrame({k: self.levels[k][grids[:, i]] for i, k in enumerate(self.key_names)})
        return K[self.valid_fn(K)].reset_index(drop=True) if self.valid_fn else K

    @property
    def n_coarse(self) -> int:
        return len(self.coarse_cells)


# ---------------------------------------------------------------------------------------------------------
# Core domain (ObsCare, semi-synthetic)
# ---------------------------------------------------------------------------------------------------------
def _core_stratum(K: pd.DataFrame) -> np.ndarray:
    df = pd.DataFrame({"parity": K["parity"].to_numpy(float), "prevcs": K["prevcs"].to_numpy(float),
                       "presentation": K["presentation"].to_numpy(float),
                       "ga_delivery": np.where(K["preterm"].to_numpy() == 1, 30.0, 40.0)})
    return robson7(df)


def _core_valid(K: pd.DataFrame) -> np.ndarray:
    par, grav, pcs = K["parity"].to_numpy(float), K["gravidity"].to_numpy(float), K["prevcs"].to_numpy(float)
    return (grav >= par + 1) & (pcs <= par)


_SPEC = DesignSpec()


def _core_design(K: pd.DataFrame) -> np.ndarray:
    return _SPEC.matrix(K[CORE])[0]


def _core_design_cells(cells: pd.DataFrame) -> pd.DataFrame:
    c = cells[CORE].copy()
    c["parity"] = np.where(c["parity"] > 2, 2.0, c["parity"])      # class "2+" represented by 2 in the model design
    return c


def core_domain() -> Domain:
    lev = dict(age=np.arange(16, 47), ga=np.arange(22, 44), gravidity=np.arange(1, 6), parity=np.arange(0, 4),
               prevcs=np.arange(0, 3), presentation=np.arange(0, 3), preterm=np.arange(0, 2))
    cells0 = dp.coarse_cells()
    cells = pd.concat([cells0.assign(preterm=0), cells0.assign(preterm=1)], ignore_index=True)
    n0 = len(cells0)

    def coarse_fn(K):
        ci = dp.cell_index(K[CORE], cells0)
        out = ci * 1 + n0 * K["preterm"].to_numpy(int)
        return np.where(ci < 0, -1, out)

    cl = {"age": ("ai", np.array(dp.AGE_REP, float)), "ga": ("gi", np.array(dp.GA_REP, float)),
          "gravidity": ("vi", np.array(dp.GRAV_REP, float)), "parity": ("pi", np.array(dp.PAR_REP, float)),
          "prevcs": ("ci", np.array(dp.PCS_REP, float)), "presentation": ("presentation", np.array([0.0, 1.0, 2.0]))}
    return Domain("core", feature_specs(CORE), ["preterm"], lev, dict(BOUNDS), list(R7_GROUPS), [0, 1, 2, 3, 4, 6],
                  _core_stratum, _core_valid, _core_design, cells, coarse_fn, cl, _core_design_cells)


# ---------------------------------------------------------------------------------------------------------
# UCI domain (age, sex, cp, restecg; strata = chest-pain type)
# ---------------------------------------------------------------------------------------------------------
UCI_AGE_EDGES = [40, 50, 60]
UCI_AGE_REP = [35.0, 45.0, 55.0, 65.0]


def uci_domain() -> Domain:
    lev = dict(age=np.arange(25, 81), sex=np.arange(0, 2), cp=np.arange(1, 5), restecg=np.arange(0, 3))
    feats = [Feature("age", "num"), Feature("sex", "bin"), Feature("cp", "cat", (1, 2, 3, 4), ("typ", "atyp", "nonang", "asym")),
             Feature("restecg", "cat", (0, 1, 2), ("normal", "stt", "lvh"))]
    rows = []
    for ai, a in enumerate(UCI_AGE_REP):
        for s in (0, 1):
            for c in (1, 2, 3, 4):
                for r in (0, 1, 2):
                    rows.append(dict(age=a, sex=s, cp=c, restecg=r, ai=ai))
    cells = pd.DataFrame(rows)
    key = (cells.ai * 2 + cells.sex) * 4 + (cells.cp - 1)
    key = key * 3 + cells.restecg
    order = {int(k): i for i, k in enumerate(key)}

    def coarse_fn(K):
        ai = np.searchsorted(UCI_AGE_EDGES, K["age"].to_numpy(float), side="right")
        kk = ((ai * 2 + K["sex"].to_numpy(int)) * 4 + (K["cp"].to_numpy(int) - 1)) * 3 + K["restecg"].to_numpy(int)
        return np.array([order[int(v)] for v in kk])

    def design(K):
        a = K["age"].to_numpy(float)
        return np.column_stack([a, K["sex"].to_numpy(float)] + [(K["cp"].to_numpy() == l).astype(float) for l in (2, 3, 4)] +
                               [(K["restecg"].to_numpy() == l).astype(float) for l in (1, 2)])

    cl = {"age": ("ai", np.array(UCI_AGE_REP)), "sex": ("sex", np.array([0.0, 1.0])), "cp": ("cp", np.array([1.0, 2, 3, 4])),
          "restecg": ("restecg", np.array([0.0, 1, 2]))}
    return Domain("uci", feats, [], lev, {"age": (25, 80)}, ["cp1", "cp2", "cp3", "cp4"], [0, 1, 2, 3],
                  lambda K: K["cp"].to_numpy(int) - 1, None, design, cells, coarse_fn, cl, lambda c: c)
