"""F1-F4 drivers (methods_spec 13.7, 14): datasets, package building, references, evaluation loops."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sharing import comm, coordinator as co, fidelity as fid, gold, local, mechanisms as mech
from .sharing.codebook import Codebook, build_codebook, fit_external_risk_model
from .sharing.domain import CORE, core_domain, uci_domain
from .sharing.gold import Patients

log = logging.getLogger("peerbench")
PACKAGES = ["FULL", "MIN", "MARG", "RFF", "RFF_R"]
OBS_KPIS = ["K1", "K2", "K3", "K4"]


@dataclass
class Dataset:
    name: str
    P: Patients
    cb: Codebook
    kpis: list
    ks: tuple
    min_size: int
    nn1: bool = False
    eval_mask: np.ndarray | None = None      # boolean: evaluation half for RFF_R (the other half trains the external model)
    flags_abs: int = 1
    dq: np.ndarray | None = None             # per-hospital S_DQ values (H x V) or None
    info: dict = field(default_factory=dict)

    @property
    def H(self):
        return self.P.H

    def half(self) -> Patients:
        return self.P.subset(self.eval_mask)


def obscare_dataset(data, cfg, kpis=OBS_KPIS) -> Dataset:
    cm = data.cm
    K = cm.X[CORE].copy().reset_index(drop=True)
    K["preterm"] = (cm.extra["ga_delivery"].to_numpy() < 37).astype(int)
    P = Patients(K, cm.hosp_idx, len(cm.silos), {k: cm.kpi[k] for k in kpis})
    cb = build_codebook(core_domain(), K, cfg, cfg.seed)
    mask = fit_external_risk_model(cb, K, (cm.kpi["K1"] == 2).astype(int), P.hosp, cfg.seed)
    dq = np.array([[float(cm.core_missing[P.hosp == h].mean())] + [float(cm.X[c].to_numpy()[P.hosp == h].mean()) for c in
                    ("hta_any", "dm_any", "smoking", "cardiac", "rpm", "respiratory", "haematological")] for h in range(P.H)])
    return Dataset("obscare", P, cb, list(kpis), (2, 3, 4), cfg.clustering.min_size, False, mask, 1, dq)


def uci_dataset(df: pd.DataFrame, cfg) -> Dataset:
    from .uci import SITES, curated_frame
    X, hosp = curated_frame(df, cfg.seed)
    K = X[["age", "sex", "cp", "restecg"]].copy().reset_index(drop=True)
    K["age"] = K["age"].round()
    y = (df["num"] > 0).astype(int).to_numpy()
    P = Patients(K, hosp, 4, {"K1": 1 + y})
    cb = build_codebook(uci_domain(), K, cfg, cfg.seed, n_proj=100)
    mask = fit_external_risk_model(cb, K, y, hosp, cfg.seed)
    return Dataset("uci", P, cb, ["K1"], (), 1, True, mask, 1, None, dict(sites=SITES))


def build_packages(ds: Dataset, package: str, eps: float, rng, kpis=None, peer_frac=0.5, P: Patients | None = None,
                   suppress_k=None, coarse_nodp=False) -> list:
    P = P or ds.P
    kpis = kpis or ds.kpis
    out = []
    for h in range(P.H):
        m = P.hosp == h
        K = P.K[m].reset_index(drop=True)
        codes = {k: P.codes[k][m] for k in P.codes}
        eta = ds.cb.external_eta(K) if package == "RFF_R" else None
        dq = ds.dq[h] if ds.dq is not None else None
        out.append(local.local_package(K, codes, ds.cb, package, eps, rng, kpis, peer_frac, eta, dq, h, suppress_k=suppress_k,
                                       coarse_nodp=coarse_nodp))
    return out


def flatten(rows, **tags):
    return [dict(**tags, **r) for r in rows]


def eval_package(ds: Dataset, cfg, package: str, pkgs, refs: dict, P_ref: Patients | None = None, eng=None, **kw) -> tuple:
    """Benchmark `pkgs` at the coordinator and compare with each reference Out. Returns (Out, list of metric rows)."""
    rel = co.benchmark_packages(pkgs, ds.cb, package, ds.kpis, cfg, ds.ks, eng, ds.min_size, ds.nn1, **kw)
    rows = []
    for name, ref in refs.items():
        for r in fid.compare(rel, ref, ds.kpis, ds.ks, ds.nn1):
            r["reference"] = name
            r["equivalent"] = fid.equivalent([x for x in [r]], r["kpi"], ds.H, flags_abs=ds.flags_abs)
            rows.append(r)
    return rel, rows


def references(ds: Dataset, cfg, package: str, P: Patients | None = None):
    """G0 (primary gold) and G_m (same-method pooled reference) on the same patient set."""
    P = P or ds.P
    g0 = gold.gold_out(P, ds.cb, "energy", "model", ds.kpis, cfg, ds.ks, ds.min_size, ds.nn1)
    gm = g0 if package == "FULL" else gold.gold_for_package(P, ds.cb, package, ds.kpis, cfg, ks=ds.ks, min_size=ds.min_size, nn1=ds.nn1)
    return g0, gm


def run_f1_dataset(ds: Dataset, cfg, include_suppression=True) -> pd.DataFrame:
    """F1: every package non-DP vs G0 and vs G_m; PK-FULL with suppression on the full and the coarse lattice."""
    rows = []
    rng = np.random.default_rng(0)
    for package in PACKAGES:
        t = time.time()
        P = ds.half() if package == "RFF_R" else ds.P
        g0, gm = references(ds, cfg, package, P)
        pk = build_packages(ds, package, np.inf, rng, P=P)
        rel, r = eval_package(ds, cfg, package, pk, {"G0": g0, "Gm": gm})
        rows += flatten(r, dataset=ds.name, package=package, release="nondp")
        if package != "FULL":                       # estimand gap: same-method pooled reference vs the primary gold G0
            for r_ in fid.compare(gm, g0, ds.kpis, ds.ks, ds.nn1):
                r_["reference"] = "G0"; r_["equivalent"] = fid.equivalent([r_], r_["kpi"], ds.H, flags_abs=ds.flags_abs)
                rows.append(dict(dataset=ds.name, package=package, release="estimand_gap", **r_))
        log.info("F1 %s %s done (%.1fs)", ds.name, package, time.time() - t)
        if package == "FULL" and include_suppression and ds.name != "uci":
            for coarse in (False, True):
                for ks_ in cfg.sharing.suppression_k:
                    pk = build_packages(ds, "FULL", np.inf, rng, suppress_k=int(ks_), coarse_nodp=coarse)
                    tag = f"supp{ks_}_{'coarse' if coarse else 'full'}"
                    try:
                        rel, r = eval_package(ds, cfg, "FULL", pk, {"G0": g0})
                    except (ValueError, IndexError):          # no cell survives suppression: the benchmark cannot be computed
                        r = [dict(k=k_, kpi=kp, reference="G0", equivalent=False, failed=True) for k_ in ds.ks for kp in ds.kpis]
                    rows += flatten(r, dataset=ds.name, package="FULL", release=tag)
    return pd.DataFrame(rows)


# =========================================================================================================
# generator dataset (E2): Core features, planted groups; K1 only
# =========================================================================================================
def generator_dataset(pool, cfg, seed: int, H: int = 24, G: int = 4, n: int = 1000, kappa: float = 0.2, scenario: str = "LOC",
                      OR: float = 1.5, gamma_max: float = 0.3) -> Dataset:
    from . import semisynth as ss
    seq = np.random.SeedSequence([ss.MASTER_SEED, 91, seed]); r = [np.random.default_rng(s) for s in seq.spawn(6)]
    groups = np.repeat(np.arange(G), ss.group_sizes(H, G))
    protos = ss.make_prototypes(pool, scenario, G, kappa, r[0])
    counts = ss.sample_hospitals(pool, protos.W, groups, np.full(H, n), cfg.semisynth.tau, r[1], r[3])
    rows = ss.expand_counts(pool, counts)
    hosp = rows["hosp"].to_numpy()
    K = rows[CORE].copy().reset_index(drop=True)
    K["preterm"] = 0                       # the generator has no gestational age at delivery (DEVIATIONS)
    y, status = ss.simulate_outcome(pool.eta[rows["atom"].to_numpy()], hosp, groups, gamma_max, OR, r[4])
    P = Patients(K, hosp, H, {"K1": 1 + y})
    cb = build_codebook(core_domain(), K, cfg, seed, n_proj=100)
    mask = fit_external_risk_model(cb, K, y, hosp, seed)
    return Dataset(f"gen{seed}", P, cb, ["K1"], (2, 3, 4), 2, False, mask, max(1, int(0.05 * H)), None,
                   dict(groups=groups, status=status, G=G, H=H, n=n))


# =========================================================================================================
# F2: utility under DP
# =========================================================================================================
def _summ(rows):
    return rows


def run_f2(ds: Dataset, cfg, packages=PACKAGES, eps_grid=None, draws=None, kpi_counts=None, seed=0, planted=None) -> dict:
    eps_grid = list(cfg.sharing.eps_grid) if eps_grid is None else eps_grid
    draws = cfg.sharing.draws if draws is None else draws
    kpi_counts = list(cfg.sharing.kpi_counts) if kpi_counts is None else kpi_counts
    rng = np.random.default_rng([cfg.seed, seed, 2])
    main, nk, opub = [], [], []
    herr = {}
    refs = {}
    for package in packages:
        P = ds.half() if package == "RFF_R" else ds.P
        refs[package] = (P,) + references(ds, cfg, package, P)
    for package in packages:
        P, g0, gm = refs[package]
        eng = None
        for eps in eps_grid:
            for d in range(draws):
                pk = build_packages(ds, package, float(eps), rng, P=P)
                rel, r = eval_package(ds, cfg, package, pk, {"G0": g0, "Gm": gm})
                rows = flatten(r, dataset=ds.name, package=package, eps=float(eps), draw=d)
                if "k3" in rel.peers and "k3" in g0.kpi["K1"].by_def:
                    a = np.abs(rel.kpi["K1"].by_def["k3"]["logoe"] - g0.kpi["K1"].by_def["k3"]["logoe"])
                    herr.setdefault((package, float(eps)), []).append(a)
                if planted is not None:
                    from . import agreement as ag
                    for row in rows:
                        k = row["k"]
                        row["ari_truth"] = ag.ari(planted, rel.labels[k]) if k and rel.labels.get(k) is not None else np.nan
                main += rows
        log.info("F2 %s %s done", ds.name, package)
    # utility vs number of KPIs shared (FULL, default eps)
    e0 = float(cfg.sharing.eps_default)
    P, g0, gm = refs["FULL"] if "FULL" in refs else (None, None, None)
    if g0 is not None and len(ds.kpis) > 1:
        for nks in kpi_counts:
            kp = ds.kpis[:nks]
            ds2 = Dataset(**{**ds.__dict__, "kpis": kp})
            for d in range(draws):
                pk = build_packages(ds2, "FULL", e0, rng, kpis=kp)
                rel, r = eval_package(ds2, cfg, "FULL", pk, {"G0": g0})
                nk += flatten(r, dataset=ds.name, package="FULL", eps=e0, draw=d, n_kpis=nks)
    # O_h public sensitivity (FULL, K1 only): the outcome layer of S_TAB is projected to the exact O_h
    if g0 is not None:
        ds1 = Dataset(**{**ds.__dict__, "kpis": ["K1"]})
        Oh = {h: float((ds.P.codes["K1"][ds.P.hosp == h] == 2).sum()) for h in range(ds.H)}
        for eps in eps_grid:
            for d in range(draws):
                pk = build_packages(ds1, "FULL", float(eps), rng, kpis=["K1"])
                tb = co.unpack_tables(pk, ds.cb, o_public=Oh)
                for variant, kw in (("protected", {}), ("O_public", dict(tb_in=tb, o_public=Oh))):
                    rel = co.benchmark_packages(pk, ds.cb, "FULL", ["K1"], cfg, ds.ks, None, ds.min_size, ds.nn1, **kw) if not kw else \
                        co.benchmark_packages(pk, ds.cb, "FULL", ["K1"], cfg, ds.ks, None, ds.min_size, ds.nn1, tb_in=tb, o_public=Oh)
                    for k_ in fid.compare(rel, g0, ["K1"], ds.ks, ds.nn1):
                        opub.append(dict(dataset=ds.name, eps=float(eps), draw=d, variant=variant, reference="G0", **k_))
    names = ds.info.get("pseudo") or [f"H{h + 1}" for h in range(ds.H)]
    nh = np.bincount(ds.P.hosp, minlength=ds.H)
    hosp_rows = [dict(dataset=ds.name, package=pk_, eps=e_, hospital=names[h], n=int(nh[h]), abs_dlog_oe_k3_mean=float(np.nanmean(np.array(v)[:, h])),
                      abs_dlog_oe_k3_p95=float(np.nanpercentile(np.array(v)[:, h], 95)))
                 for (pk_, e_), v in herr.items() for h in range(ds.H)]
    return dict(main=pd.DataFrame(main), n_kpis=pd.DataFrame(nk), o_public=pd.DataFrame(opub), hospital=pd.DataFrame(hosp_rows))


# =========================================================================================================
# F3: disclosure
# =========================================================================================================
def run_f3(ds: Dataset, cfg, pseudo: list | None = None, seed: int = 0) -> dict:
    from .sharing import disclosure as dis
    from .sharing.suppression import differencing_attack, suppress
    dom, cb = ds.cb.domain, ds.cb
    rng = np.random.default_rng([cfg.seed, seed, 3])
    P = ds.P
    H = ds.H
    names = pseudo or [f"H{h + 1}" for h in range(H)]
    struct, tabs = [], []
    for h in range(H):
        m = P.hosp == h
        K = P.K[m].reset_index(drop=True); c = P.codes["K1"][m]
        ids = dom.encode(K); u, inv = np.unique(ids, return_inverse=True)
        c1 = np.bincount(inv, weights=(c == 2)); c0 = np.bincount(inv, weights=(c == 1))
        tabs.append((u, c0 + c1))
        cid = dom.coarse_fn(K); co_ = np.bincount(cid, minlength=dom.n_coarse)
        U = dis.uniqueness(c0 + c1, 10)
        A = dis.attribute_disclosure(c0, c1, 10)
        struct.append(dict(hospital=names[h], n=U["n"], n_cells_full=U["n_cells"], share_unique_full=U["share_unique"],
                           share_lt10_full=U["share_lt_k"], share_lt10_coarse=float(co_[(co_ > 0) & (co_ < 10)].sum() / co_.sum()),
                           share_homogeneous_small=A["share_homogeneous_small"]))
    struct = pd.DataFrame(struct)
    pooled = dict(pooled_unique_share=dis.pooled_uniqueness(tabs))
    # differencing: release 1 = random 70% of each hospital (cumulative table of an earlier period), release 2 = all
    diff = []
    for ks_ in cfg.sharing.suppression_k:
        rec_c = rec_p = tot = 0
        for h in range(H):
            m = np.flatnonzero(P.hosp == h)
            K = P.K.iloc[m].reset_index(drop=True)
            early = rng.random(len(K)) < 0.7
            def table(sel):
                ids = dom.encode(K[sel]); u, cnt = np.unique(ids, return_counts=True)
                return {int(a): int(b) for a, b in zip(u, cnt) if b >= ks_}
            res = differencing_attack(table(early), table(np.ones(len(K), bool)), int(ks_))
            rec_c += res["n_cells_recovered"]; rec_p += res["n_patients_recovered"]; tot += len(K)
        diff.append(dict(dataset=ds.name, k_s=int(ks_), cells_recovered=rec_c if rec_c >= 10 else np.nan,
                         patients_recovered=rec_p if rec_p >= 10 else np.nan, share_patients_recovered=rec_p / tot))
    diff = pd.DataFrame(diff)
    # membership inference (implementation audit), hospital = median size
    sizes = np.bincount(P.hosp, minlength=H); hm = int(np.argsort(sizes)[H // 2])
    m = P.hosp == hm
    K = P.K[m].reset_index(drop=True); c = P.codes["K1"][m]
    cid = dom.coarse_fn(K); lay = (c == 2).astype(int)
    T = np.zeros((dom.n_coarse, 2), np.int64); np.add.at(T, (cid, lay), 1)
    flat = T.ravel()
    nz = np.flatnonzero(flat > 0)
    star = int(nz[np.argmin(flat[nz])]); alt = int(nz[np.argmax(flat[nz])])      # rarest vs commonest cell
    base = flat.copy(); base[star] = max(base[star] - 1, 0)
    mia = []
    trials = int(cfg.sharing.mia_trials)
    frac = mech.budget_split("FULL", 1.0, ds.kpis[:1], cfg.sharing.peer_frac)
    for eps in [np.inf] + [float(e) for e in cfg.sharing.eps_grid]:
        e_tab = eps * frac["tab"] if np.isfinite(eps) else np.inf
        s_in, s_out = dis.mia_count_release(base, star, alt, e_tab, 2.0, trials if np.isfinite(eps) else 200, rng)
        a = dis.attack_metrics(s_in, s_out, seed=int(rng.integers(1 << 30)))
        mia.append(dict(dataset=ds.name, mechanism="S_TAB (discrete Laplace)", eps_total=eps, eps_part=e_tab, **a))
    # RFF mechanism
    Z = cb.emb.transform(K[dom.names]); Phi = cb.phi(Z)
    mu = Phi.mean(axis=0); i1, i2 = int(rng.integers(len(K))), int(rng.integers(len(K)))
    n_m = len(K)
    frac_r = mech.budget_split("RFF", 1.0, ds.kpis[:1], cfg.sharing.peer_frac)
    for eps in [np.inf] + [float(e) for e in cfg.sharing.eps_grid]:
        e_r = eps * frac_r["rff"] if np.isfinite(eps) else np.inf
        s_in, s_out = dis.mia_gaussian_release(mu, Phi[i1], Phi[i2], n_m, e_r, mech.DELTA, trials if np.isfinite(eps) else 200, rng)
        a = dis.attack_metrics(s_in, s_out, seed=int(rng.integers(1 << 30)))
        mia.append(dict(dataset=ds.name, mechanism="S_RFF (analytic Gaussian)", eps_total=eps, eps_part=e_r, **a))
    # suppression: typical unique patient and the boundary case (cell with k_s - 1 other patients)
    for ks_ in cfg.sharing.suppression_k:
        ks_ = int(ks_)
        for case, cnt in (("unique_patient", 0), ("boundary_cell", ks_ - 1)):
            sin = np.empty(400); sout = np.empty(400)
            for t in range(400):
                for arr, extra in ((sin, 1), (sout, 0)):
                    arr[t] = float((cnt + extra) >= ks_)             # visible count > 0 only when the cell reaches k_s
            sout = sout + 1e-9 * rng.random(400); sin = sin + 1e-9 * rng.random(400)
            mia.append(dict(dataset=ds.name, mechanism=f"suppression k_s={ks_} ({case})", eps_total=np.inf, eps_part=np.inf,
                            auc=dis.auc(sin, sout), eps_hat=np.nan, n_in=400, n_out=400))
    return dict(structure=struct, pooled=pd.DataFrame([dict(dataset=ds.name, **pooled)]), differencing=diff, mia=pd.DataFrame(mia))


# =========================================================================================================
# F4: communication
# =========================================================================================================
def run_f4(ds: Dataset, cfg, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng([cfg.seed, seed, 4])
    rows = []
    for package in PACKAGES:
        P = ds.half() if package == "RFF_R" else ds.P
        for rel, eps in (("nondp_sparse", np.inf), ("dp_dense", 1.0)):
            pk = build_packages(ds, package, eps, rng, P=P)
            sz = [comm.package_size(p) for p in pk]
            t0 = time.time()
            co.benchmark_packages(pk, ds.cb, package, ds.kpis, cfg, ds.ks, None, ds.min_size, ds.nn1)
            rows.append(dict(dataset=ds.name, package=package, release=rel, n_numbers_mean=float(np.mean([s["n_numbers"] for s in sz])),
                             n_numbers_max=int(np.max([s["n_numbers"] for s in sz])), bytes_raw_mean=float(np.mean([s["bytes_raw"] for s in sz])),
                             bytes_gzip_mean=float(np.mean([s["bytes_gzip"] for s in sz])), coordinator_s=time.time() - t0))
    return pd.DataFrame(rows)


def kpi_descriptives(ds: Dataset, pseudo: list | None = None) -> pd.DataFrame:
    """Per-hospital n, KPI denominators/events with Wilson 95% CI. Counts below 10 are suppressed."""
    from .benchmark import wilson
    names = pseudo or [f"H{h + 1}" for h in range(ds.H)]
    rows = []
    for h in range(ds.H):
        m = ds.P.hosp == h
        r = dict(hospital=names[h], n=int(m.sum()))
        for k in ds.kpis:
            c = ds.P.codes[k][m]; den = int((c > 0).sum()); ev = int((c == 2).sum())
            if den == 0:
                r.update({f"{k}_den": 0, f"{k}_events": np.nan, f"{k}_pct": np.nan, f"{k}_lo": np.nan, f"{k}_hi": np.nan})
                continue
            lo, hi = wilson(ev, den)
            r.update({f"{k}_den": den, f"{k}_events": ev if ev >= 10 else np.nan, f"{k}_pct": 100 * ev / den,
                      f"{k}_lo": 100 * lo, f"{k}_hi": 100 * hi})
        rows.append(r)
    d = pd.DataFrame(rows)
    tot = dict(hospital="All", n=int(d.n.sum()))
    for k in ds.kpis:
        c = ds.P.codes[k]; den = int((c > 0).sum()); ev = int((c == 2).sum()); lo, hi = wilson(ev, den)
        tot.update({f"{k}_den": den, f"{k}_events": ev, f"{k}_pct": 100 * ev / den, f"{k}_lo": 100 * lo, f"{k}_hi": 100 * hi})
    return pd.concat([d, pd.DataFrame([tot])], ignore_index=True)
