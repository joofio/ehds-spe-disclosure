"""Atom representation (methods_spec Section 2.2).

Atoms are the distinct curated feature patterns. An AtomTable holds the atoms, hospital count vectors
and the patient -> atom map. Patient-level arrays are kept in memory only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .embedding import Embedder


@dataclass
class AtomTable:
    U: np.ndarray             # A x q embedded atoms
    C: np.ndarray             # H x A counts (float64)
    atom_id: np.ndarray       # n
    hospital: np.ndarray      # n (int 0..H-1)
    first_idx: np.ndarray     # A: index of a representative patient per atom
    Xa: pd.DataFrame          # A x p raw feature values of the atoms
    embedder: Embedder
    H: int
    rows_by_h: list = field(default_factory=list)   # per hospital: patient row indices

    @property
    def A(self):
        return self.U.shape[0]

    @property
    def n_h(self):
        return self.C.sum(axis=1)

    @classmethod
    def from_frame(cls, X: pd.DataFrame, hospital: np.ndarray, embedder: Embedder, H: int | None = None) -> "AtomTable":
        names = embedder.names
        codes = np.column_stack([pd.factorize(X[n], sort=True)[0] if X[n].dtype == object else X[n].to_numpy(dtype=float)
                                 for n in names])
        uniq, first_idx, atom_id = np.unique(codes, axis=0, return_index=True, return_inverse=True)
        atom_id = atom_id.ravel()
        hospital = np.asarray(hospital).astype(int)
        H = int(H if H is not None else hospital.max() + 1)
        Xa = X.iloc[first_idx].reset_index(drop=True)
        U = embedder.transform(Xa)
        C = np.zeros((H, len(first_idx)))
        np.add.at(C, (hospital, atom_id), 1.0)
        rows = [np.flatnonzero(hospital == h) for h in range(H)]
        return cls(U=U, C=C, atom_id=atom_id, hospital=hospital, first_idx=first_idx, Xa=Xa,
                   embedder=embedder, H=H, rows_by_h=rows)

    def counts_from_indices(self, idx_by_hospital: dict | list) -> np.ndarray:
        Cb = np.zeros((self.H, self.A))
        for h in range(self.H):
            Cb[h] = np.bincount(self.atom_id[idx_by_hospital[h]], minlength=self.A)
        return Cb

    def bootstrap_indices(self, rng: np.random.Generator) -> list:
        """Patient-level resample with replacement within each hospital (single source of truth)."""
        return [rows[rng.integers(0, len(rows), len(rows))] for rows in self.rows_by_h]

    def coarsen(self, bins: dict) -> "AtomTable":
        raise NotImplementedError("coarsening is implemented in dp.py (histogram cells)")
