"""Patient-level references (methods_spec 13.7.1): G0 (primary gold) and G_m (same-method pooled references).
These run on pooled patient rows with the SAME public codebook constants as the packages, but through independent code
paths (AtomTable, patient-level fits), so agreement with the coordinator is a real check of sufficiency."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import benchmark as bm
from ..atoms import AtomTable
from ..distances.aggregate import aggregate_family
from ..riskmodel import fit_logit, linpred
from . import coordinator as co
from .codebook import Codebook


@dataclass
class Patients:
    K: pd.DataFrame            # key frame (feature columns + aux), one row per patient (memory only)
    hosp: np.ndarray           # int 0..H-1
    H: int
    codes: dict                # kpi -> {0 not in denominator, 1 KPI=0, 2 KPI=1}

    def subset(self, mask) -> "Patients":
        m = np.asarray(mask)
        return Patients(self.K[m].reset_index(drop=True), self.hosp[m], self.H, {k: v[m] for k, v in self.codes.items()})


def atoms_of(P: Patients, cb: Codebook):
    at = AtomTable.from_frame(P.K[cb.domain.names], P.hosp, cb.emb, P.H)
    return at


def strata_tables(P: Patients, cb: Codebook, kpis) -> dict:
    s = cb.domain.stratum_fn(P.K)
    S = len(cb.domain.strata_names)
    out = {}
    for k in kpis:
        L = 2 if k == "K1" else 3
        T = np.zeros((P.H, S, L))
        lay = P.codes[k] - 1 if k == "K1" else P.codes[k]
        np.add.at(T, (P.hosp, s, lay), 1)
        out[k] = T
    return out


def distance_gold(P: Patients, cb: Codebook, method: str, engine=None):
    at = atoms_of(P, cb)
    eng = engine or co.Engine(at.Xa, cb)
    if method in ("energy", "mmd", "sliced", "marginal"):
        return eng.D(method, at.C), at, eng
    if method == "agg":
        return aggregate_family(at.C, eng.infos, "agg"), at, eng
    if method == "rff":
        Z = cb.emb.transform(P.K[cb.domain.names])
        Phi = cb.phi(Z)
        mus = [Phi[P.hosp == h].mean(axis=0) for h in range(P.H)]
        n = np.bincount(P.hosp, minlength=P.H)
        return co.rff_matrix(mus, [0.0] * P.H, list(n)), at, eng
    raise ValueError(method)


def gold_out(P: Patients, cb: Codebook, peer_method: str, oe_kind: str, kpis, cfg, ks=co.KS_DEFAULT, min_size=None,
             nn1=False, D=None) -> co.Out:
    """peer_method: energy | agg | marginal | rff | mmd.  oe_kind: model (patient-level LOHO fits) | robson | riskhist."""
    dom = cb.domain
    if D is None:
        D, at, eng = distance_gold(P, cb, peer_method)
    else:
        at = atoms_of(P, cb)
    labels, peers, k_hat = co.peer_definitions(D, ks, cfg, min_size, nn1=nn1)
    rob = strata_tables(P, cb, kpis)
    M_atoms = dom.design_fn(at.Xa)
    M_rows = None
    out = {}
    for k in kpis:
        n_hs, o_hs = co.kpi_n_o(rob[k], k)
        if oe_kind == "model":
            if M_rows is None:
                M_rows = dom.design_fn(P.K)
            code = P.codes[k]; den = code > 0; y = (code == 2).astype(int)
            C1 = np.zeros((P.H, at.A)); C0 = np.zeros((P.H, at.A))
            np.add.at(C1, (P.hosp[den & (y == 1)], at.atom_id[den & (y == 1)]), 1)
            np.add.at(C0, (P.hosp[den & (y == 0)], at.atom_id[den & (y == 0)]), 1)

            def factory(act, C1=C1, C0=C0, den=den, y=y, code=code):
                eta = np.zeros((len(act), at.A))
                for i, h in enumerate(act):
                    use = den & np.isin(P.hosp, act) & (P.hosp != h)
                    m = fit_logit(M_rows[use], y[use], cfg.riskmodel.tol, cfg.riskmodel.max_iter, polish=True)
                    eta[i] = linpred(m, M_atoms)
                Cn = (C1 + C0)[act]
                return lambda pe: bm.oe_from_counts(eta, Cn, C1[act].sum(axis=1), pe)
            lab = "model"
        elif oe_kind == "riskhist":
            eta_atom = cb.external_eta(at.Xa)
            code = P.codes[k]; y = (code == 2).astype(int)
            C1 = np.zeros((P.H, at.A)); C0 = np.zeros((P.H, at.A))
            np.add.at(C1, (P.hosp[y == 1], at.atom_id[y == 1]), 1); np.add.at(C0, (P.hosp[y == 0], at.atom_id[y == 0]), 1)

            def factory(act, C1=C1, C0=C0, eta_atom=eta_atom):
                return lambda pe: bm.oe_from_counts(np.tile(eta_atom, (len(act), 1)), (C1 + C0)[act], C1[act].sum(axis=1), pe)
            lab = "riskhist_exact"
        else:
            def factory(act, n_hs=n_hs, o_hs=o_hs):
                return lambda pe: co.oe_robson_indirect(n_hs[act], o_hs[act], pe, dom.sr_idx)
            lab = "robson_indirect"
        out[k] = co.kpi_from_oe(factory, n_hs, o_hs, peers, dom.sr_idx, cfg, lab)
    return co.Out(D, labels, peers, k_hat, out)


def package_peer_method(package: str) -> str:
    return {"FULL": "energy", "MIN": "agg", "MARG": "marginal", "RFF": "rff", "RFF_R": "rff"}[package]


def gold_for_package(P: Patients, cb: Codebook, package: str, kpis, cfg, **kw) -> co.Out:
    """G_m: pooled patient rows, same estimator as the package (peers and KPI method)."""
    kind = {"FULL": "model", "MIN": "robson", "MARG": "robson", "RFF": "robson", "RFF_R": "robson"}[package]
    out = gold_out(P, cb, package_peer_method(package), kind, kpis, cfg, **kw)
    if package == "RFF_R" and "K1" in kpis:
        alt = gold_out(P, cb, "rff", "riskhist", ["K1"], cfg, D=out.D, **kw)
        out.kpi["K1"] = alt.kpi["K1"]
    return out
