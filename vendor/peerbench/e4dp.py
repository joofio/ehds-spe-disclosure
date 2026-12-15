"""E4b: differentially private peer construction (methods_spec Section 7)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import agreement as ag
from . import dp
from .analysis import bench_with_peers, build_generic_ctx
from .clustering import cluster, peers_from_labels, select_k
from .distances._sums import KernelSums
from .distances.aggregate import aggregate_matrix
from .distances.categorical import profile_matrix
from .distances.energy import energy_from_sums
from .distances.marginal import w1_matrix_levels
from .distances.categorical import jsd_matrix
from .distances.mmd import mmd_from_sums, rff_features
from .distances.sliced import SlicedW1
from .features import feature_specs
from .robson import robson7
from .runtime import save_table

log = logging.getLogger("peerbench")
CORE = ["age", "ga", "gravidity", "parity", "prevcs", "presentation"]
BOUNDS = {"age": (16, 46), "ga": (22, 43), "gravidity": (1, 5), "parity": (0, 3), "prevcs": (0, 2)}
METHODS = ["energy", "mmd", "sliced", "marginal", "agg", "robson", "rff_mmd"]


class DPContext:
    """Public hyper-parameters set once from pooled data: embedder, bin edges, MMD bandwidth, projections, RFF."""

    def __init__(self, Xpool: pd.DataFrame, cfg, rng):
        self.cfg = cfg
        self.cells = dp.coarse_cells()
        feats = feature_specs(CORE)
        from .embedding import Embedder
        self.emb = Embedder(feats).fit(Xpool[CORE])
        cellX = self.cells[CORE]
        self.ctx = build_generic_ctx(cellX, np.zeros(len(cellX), int), feats, cfg, 1, emb=self.emb)
        self.sigma = self.ctx.engines["sigma"]            # placeholder; replaced by the pooled-data bandwidth below
        from .distances.mmd import median_bandwidth
        Zp = self.emb.transform(Xpool[CORE])
        self.sigma = median_bandwidth(Zp, cfg.distances.mmd.n_sub, np.random.default_rng(cfg.seed + 21))
        ec = cfg.distances.energy
        at = self.ctx.at
        self.U = at.U
        self.ks_E = KernelSums(at.U, "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms)
        self.ks_M = KernelSums(at.U, "gauss", self.sigma, ec.chunk, ec.cache_max_atoms)
        self.sw = SlicedW1(at.U, 100, np.random.default_rng(cfg.seed + 22))
        cid_atom = dp.cell_index(at.Xa, self.cells)              # atom -> cell
        self.cell_of_atom = cid_atom
        self.atom_of_cell = np.full(len(self.cells), -1); self.atom_of_cell[cid_atom] = np.arange(len(cid_atom))
        self.rff = rff_features(Zp[:2], cfg.dp.rff_D, self.sigma, np.random.default_rng(cfg.seed + 23))[1]
        # marginal structure on bins
        self.bins = {"age": dp.AGE_REP, "ga": dp.GA_REP, "gravidity": dp.GRAV_REP, "parity": dp.PAR_REP, "prevcs": dp.PCS_REP, "presentation": [0, 1, 2]}

    def hist(self, X: pd.DataFrame):
        ci = dp.cell_index(X, self.cells)
        h = np.bincount(ci[ci >= 0], minlength=len(self.cells)).astype(float)
        return h, int((ci < 0).sum())

    def atoms_from_cells(self, hc):
        return hc[:, self.cell_of_atom]

    def marg_hists(self, hc):
        """True p marginal histograms (per feature) from the coarse cell histogram, H x bins."""
        c = self.cells
        out = {}
        for f, idxcol in (("age", "ai"), ("ga", "gi"), ("gravidity", "vi"), ("parity", "pi"), ("prevcs", "ci"), ("presentation", "presentation")):
            L = len(self.bins[f]); col = c[idxcol].to_numpy()
            out[f] = np.stack([np.bincount(col, weights=hc[h], minlength=L) for h in range(hc.shape[0])])
        return out


def distances_private(dpc: DPContext, hc, n_h, Xpat_by_h, eps, rng, delta):
    """Return dict method -> H x H distance under budget eps for each method (ε = inf: non-private coarsened)."""
    H = hc.shape[0]
    out = {}
    # joint histogram (E, MMD, SW): Laplace(2/eps) per cell, clip, rescale
    noisy = dp.laplace_hist(hc, eps, 2.0, rng)
    C = dpc.atoms_from_cells(dp.postprocess_hist(noisy, n_h) if np.isfinite(eps) else hc)
    out["energy"] = energy_from_sums(dpc.ks_E.sums(C), C.sum(axis=1))[0]
    out["mmd"] = mmd_from_sums(dpc.ks_M.sums(C), C.sum(axis=1))[0]
    out["sliced"] = dpc.sw.matrix(C)
    # marginals: separate release, Laplace(2p/eps)
    mh = dpc.marg_hists(hc); p = len(mh); terms = []
    for f, h_ in mh.items():
        nz = dp.laplace_hist(h_, eps, 2.0 * p, rng)
        P = dp.postprocess_hist(nz, n_h) if np.isfinite(eps) else h_
        P = P / P.sum(axis=1, keepdims=True)
        if f in BOUNDS:
            terms.append(w1_matrix_levels(P, np.array(dpc.bins[f], float), dpc.emb.sd[f]))
        else:
            terms.append(np.sqrt(8 * jsd_matrix(P)))
    out["marginal"] = np.mean(terms, axis=0)
    # aggregate: noisy means and proportions
    A = []
    for h in range(H):
        Xh = Xpat_by_h[h]
        cols = [Xh[f].to_numpy(float) for f in BOUNDS] + [(Xh["presentation"].to_numpy() == l).astype(float) for l in (0, 1, 2)]
        Xm = np.column_stack(cols)
        A.append(dp.dp_means(Xm, [BOUNDS[f] for f in BOUNDS] + [(0, 1)] * 3, eps, rng, n=n_h[h], cat_cols=(5, 6, 7)))
    out["agg"] = aggregate_matrix(np.array(A))
    # R7 histogram
    R = np.zeros((H, 7))
    for h in range(H):
        Xh = Xpat_by_h[h]
        r7 = robson7(pd.DataFrame(dict(parity=Xh["parity"].to_numpy(), prevcs=Xh["prevcs"].to_numpy(), presentation=Xh["presentation"].to_numpy(),
                                       ga_delivery=Xh["ga"].to_numpy())))
        R[h] = np.bincount(r7, minlength=7)
    Rn = dp.postprocess_hist(dp.laplace_hist(R, eps, 2.0, rng), n_h) if np.isfinite(eps) else R
    out["robson"] = profile_matrix(Rn / Rn.sum(axis=1, keepdims=True))
    # RFF mean embedding with the analytic Gaussian mechanism
    mus, sigs = [], []
    for h in range(H):
        phi, _ = rff_features(dpc.emb.transform(Xpat_by_h[h][CORE]), dpc.cfg.dp.rff_D, dpc.sigma, rng, params=dpc.rff)
        mu, sg = dp.dp_rff_embedding(phi, eps, delta, rng, n=n_h[h])
        mus.append(mu); sigs.append(sg)
    M = np.zeros((H, H))
    for i in range(H):
        for j in range(i + 1, H):
            M[i, j] = M[j, i] = np.sqrt(dp.dp_mmd2(mus[i], sigs[i], mus[j], sigs[j]))
    out["rff_mmd"] = M
    return out


def _labels_for(D, k, ms, seed):
    lab = cluster(D, k, "pam", ms, seed)
    return lab if lab is not None else cluster(D, k, "pam", 1, seed)


def run_dp_obscare(cfg, data, P, ndraw, eps_list, rdir):
    cm = data.cm; H = P.H
    Xpool = cm.X[CORE]
    dpc = DPContext(Xpool, cfg, np.random.default_rng(cfg.seed + 30))
    hosp = P.ctx.hosp
    Xh = [Xpool[hosp == h] for h in range(H)]
    hc = np.zeros((H, len(dpc.cells))); lost = 0
    for h in range(H):
        hc[h], l = dpc.hist(Xh[h]); lost += l
    n_h = np.bincount(hosp, minlength=H).astype(float)
    rng = np.random.default_rng(cfg.seed + 31)
    base = distances_private(dpc, hc, n_h, Xh, np.inf, rng, cfg.dp.delta)
    ms = cfg.clustering.min_size; seed = cfg.seed
    khat = {m: select_k(base[m], list(cfg.clustering.ks_obscare), "pam", ms, seed)[0] for m in METHODS if m != "rff_mmd"}
    khat["rff_mmd"] = khat["mmd"]
    lab0 = {m: _labels_for(base[m], khat[m], ms, seed) for m in METHODS}
    peers0 = {m: peers_from_labels(lab0[m]) for m in METHODS}
    b0, _ = bench_with_peers(P.ctx, P.risk, peers0)
    rows = []
    exact = {"energy": P.pt.D["energy"], "mmd": P.pt.D["mmd"], "sliced": P.pt.D["sliced"], "marginal": P.pt.D["marginal"], "agg": P.pt.D["agg"], "robson": P.pt.D["robson"]}
    for m in METHODS:
        if m in exact:
            rows.append(dict(setting="obscare", method=m, eps="coarsening_only", ari_vs_nonprivate=ag.ari(lab0[m], P.pt.labels[{"energy": "energy", "mmd": "mmd", "sliced": "sliced", "marginal": "marginal", "agg": "agg", "robson": "robson"}[m]]),
                             spearman_D=ag.spearman_upper(base[m], exact[m]), flag_changes=int((b0[m]["flag"] != P.pt.bench[{"energy": "E-PAM", "mmd": "MMD-PAM", "sliced": "SW-PAM", "marginal": "M-PAM", "agg": "Agg-PAM", "robson": "R-PAM"}[m]]["flag"]).sum()),
                             draws=1, k=khat[m]))
    for eps in eps_list:
        if np.isinf(eps):
            continue
        acc = {m: [] for m in METHODS}
        for d in range(ndraw):
            Dn = distances_private(dpc, hc, n_h, Xh, eps, rng, cfg.dp.delta)
            labs = {m: _labels_for(Dn[m], khat[m], ms, seed) for m in METHODS}
            bn, _ = bench_with_peers(P.ctx, P.risk, {m: peers_from_labels(labs[m]) for m in METHODS})
            for m in METHODS:
                acc[m].append((ag.ari(labs[m], lab0[m]), ag.spearman_upper(Dn[m], base[m]), int((bn[m]["flag"] != b0[m]["flag"]).sum())))
        for m in METHODS:
            a = np.array(acc[m])
            rows.append(dict(setting="obscare", method=m, eps=eps, ari_vs_nonprivate=a[:, 0].mean(), ari_sd=a[:, 0].std(), spearman_D=np.nanmean(a[:, 1]),
                             flag_changes=a[:, 2].mean(), draws=ndraw, k=khat[m]))
        log.info("DP obscare eps=%s done", eps)
    return pd.DataFrame(rows)


def run_dp_semisynth(cfg, pool, ndraw, nreps, eps_list, scenarios=("LOC", "SHP")):
    """Semi-synthetic: ARI vs the planted truth under DP (H=45, G=4, kappa=0.2, n=1000)."""
    from . import semisynth as ss
    dpc = DPContext(pool.Xa.iloc[np.repeat(np.arange(pool.A), pool.m.astype(int))][CORE].reset_index(drop=True), cfg, None) if False else None
    Xpool = pool.Xa.iloc[np.random.default_rng(1).choice(pool.A, 20000, p=pool.m / pool.m.sum())][CORE].reset_index(drop=True)
    dpc = DPContext(Xpool, cfg, None)
    rows = []
    H, G = cfg.semisynth.H, cfg.semisynth.G
    for scen in scenarios:
        for rep in range(nreps):
            seq = np.random.SeedSequence([ss.MASTER_SEED, 6, 0 if scen == "LOC" else 1, rep]); r = [np.random.default_rng(s) for s in seq.spawn(6)]
            groups = np.repeat(np.arange(G), ss.group_sizes(H, G))
            protos = ss.make_prototypes(pool, scen, G, 0.20, r[0])
            counts = ss.sample_hospitals(pool, protos.W, groups, np.full(H, 1000), cfg.semisynth.tau, r[1], r[3])
            rows_df = ss.expand_counts(pool, counts)
            hosp = rows_df["hosp"].to_numpy(); X = rows_df[CORE]
            Xh = [X[hosp == h] for h in range(H)]
            hc = np.zeros((H, len(dpc.cells)))
            for h in range(H):
                hc[h], _ = dpc.hist(Xh[h])
            n_h = np.full(H, 1000.0)
            rng = r[4]
            base = distances_private(dpc, hc, n_h, Xh, np.inf, rng, cfg.dp.delta)
            labs0 = {m: _labels_for(base[m], G, 1, 0) for m in METHODS}
            for m in METHODS:
                rows.append(dict(setting=scen, rep=rep, method=m, eps="inf", ari_vs_truth=ag.ari(groups, labs0[m]), ari_vs_nonprivate=1.0, spearman_D=1.0))
            for eps in eps_list:
                if np.isinf(eps):
                    continue
                for d in range(ndraw):
                    Dn = distances_private(dpc, hc, n_h, Xh, eps, rng, cfg.dp.delta)
                    for m in METHODS:
                        lab = _labels_for(Dn[m], G, 1, 0)
                        rows.append(dict(setting=scen, rep=rep, method=m, eps=eps, ari_vs_truth=ag.ari(groups, lab),
                                         ari_vs_nonprivate=ag.ari(lab, labs0[m]), spearman_D=ag.spearman_upper(Dn[m], base[m])))
    d = pd.DataFrame(rows)
    return d.groupby(["setting", "method", "eps"], dropna=False)[["ari_vs_truth", "ari_vs_nonprivate", "spearman_D"]].mean().reset_index()
