"""Semi-synthetic benchmark with planted peer groups (methods_spec Section 5, plus RARE from 12.2).

The pool lives in memory only (atom-level: distinct patterns with multiplicities). Sampling a virtual hospital by
row-resampling with tilted probabilities is identical to a multinomial draw over atoms with probabilities
proportional to multiplicity x tilt, which is what is implemented here."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from . import agreement as ag
from . import benchmark as bm
from .analysis import Ctx, build_generic_ctx, compute_distances
from .clustering import cluster, select_k, peers_from_labels, knn_peers
from .distances.energy import energy_from_sums
from .embedding import Embedder
from .features import CORE_NAMES, FLAG_NAMES

MASTER_SEED = 20261209
BASE_METHODS = ["energy", "mmd", "sliced", "marginal", "agg", "agg_smd", "ks", "hellinger", "tv", "meansd", "deciles"]
EXTRA_METHODS = ["energy_std", "mmd_std", "sliced_std", "mmd_ov0.5"]
BLOCK_IDS = {"E2a": 1, "E2b": 2, "E2c": 3, "E2d": 4, "E2e": 5}
NUMERIC_CORE = ["age", "ga", "gravidity", "parity", "prevcs"]


# --------------------------------------------------------------------------------------------------------------
# Pool
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Pool:
    ctx: Ctx
    m: np.ndarray            # multiplicities (A)
    U: np.ndarray            # embedded atoms (Gower)
    Xa: pd.DataFrame
    emb: Embedder
    feats: list
    eta: np.ndarray          # pooled-model linear predictor per atom (Core)
    zbar: np.ndarray
    coord_names: list
    cfg: object
    real_C: np.ndarray | None = None
    _keys: tuple = None

    @property
    def q(self):
        return self.U.shape[1]

    @property
    def A(self):
        return len(self.m)

    @classmethod
    def from_frame(cls, X: pd.DataFrame, feats, cfg, eta=None, hosp=None, y=None):
        hosp0 = np.zeros(len(X), int) if hosp is None else hosp
        H = int(hosp0.max()) + 1
        ctx = build_generic_ctx(X, hosp0, feats, cfg, H)
        m = ctx.at.C.sum(axis=0)
        eta_atom = np.zeros(ctx.at.A)
        if eta is not None:
            eta_atom = np.asarray(eta)[ctx.at.first_idx]
        p = cls(ctx, m, ctx.at.U, ctx.at.Xa, ctx.emb, feats, eta_atom, (m @ ctx.at.U) / m.sum(), ctx.emb.coord_names(), cfg,
                real_C=ctx.at.C if H > 1 else None)
        p._build_keys()
        return p

    # lookup of recorded rows in the pool atom space
    def _build_keys(self):
        names = [f.name for f in self.feats]
        self._levels = {n: np.unique(self.Xa[n].to_numpy(float)) for n in names}
        self._bases = []
        base = 1
        for n in names:
            self._bases.append(base); base *= len(self._levels[n]) + 1
        keys = self._rowkeys(self.Xa)
        o = np.argsort(keys)
        self._keys = (keys[o], o)

    def _rowkeys(self, X):
        k = np.zeros(len(X), dtype=np.int64)
        for n, b in zip(self._levels, self._bases):
            v = X[n].to_numpy(float)
            pos = np.searchsorted(self._levels[n], v)
            pos = np.clip(pos, 0, len(self._levels[n]) - 1)
            ok = self._levels[n][pos] == v
            k += np.where(ok, pos, len(self._levels[n])).astype(np.int64) * b
        return k

    def lookup(self, X: pd.DataFrame) -> np.ndarray:
        k = self._rowkeys(X)
        ks, o = self._keys
        pos = np.clip(np.searchsorted(ks, k), 0, len(ks) - 1)
        return np.where(ks[pos] == k, o[pos], -1)


# --------------------------------------------------------------------------------------------------------------
# entropy balancing
# --------------------------------------------------------------------------------------------------------------
def balance(m, base, F, target, tol=1e-11, maxit=100):
    """Weights w ∝ m exp(base + λ·F) with Σ w F = target (minimiser of the convex dual, Newton with backtracking)."""
    Fc = F - target
    lam = np.zeros(F.shape[1])

    def fval(l):
        t = base + Fc @ l
        a = t.max()
        return a + np.log((m * np.exp(t - a)).sum())

    f0 = fval(lam)
    for _ in range(maxit):
        t = base + Fc @ lam
        e = m * np.exp(t - t.max()); w = e / e.sum()
        g = w @ Fc
        if np.abs(g).max() < tol:
            break
        Hm = (Fc * w[:, None]).T @ Fc - np.outer(g, g) + 1e-12 * np.eye(len(lam))
        step = np.linalg.solve(Hm, g)
        s = 1.0
        while s > 1e-6:
            fn = fval(lam - s * step)
            if fn <= f0 - 1e-4 * s * (g @ step):
                break
            s *= 0.5
        lam = lam - s * step
        f0 = fval(lam)
    t = base + Fc @ lam
    e = m * np.exp(t - t.max()); w = e / e.sum()
    dev = float(np.abs(w @ F - target).max())
    return w, dev < 1e-6, dev


def _weights(m, logits):
    e = m * np.exp(logits - logits.max())
    return e / e.sum()


def weights_location(pool: Pool, u, delta):
    return _weights(pool.m, delta * (pool.U @ u))


def _std_cols(T, m):
    w = m / m.sum()
    mu = w @ T
    sd = np.sqrt(w @ (T - mu) ** 2)
    return (T - mu) / np.where(sd > 0, sd, 1.0)


def _coord(pool, name):
    return pool.U[:, pool.coord_names.index(name)]


def breech_indicator(pool):
    return (pool.Xa["presentation"].to_numpy(float) == 1).astype(float)


def shape_features(pool: Pool):
    z = {n: _coord(pool, n) for n in NUMERIC_CORE}
    w = pool.m / pool.m.sum()
    cols = [(z[n] ** 2 - w @ z[n] ** 2) for n in NUMERIC_CORE]
    five = {"age": z["age"], "ga": z["ga"], "parity": z["parity"], "prevcs": z["prevcs"], "breech": breech_indicator(pool)}
    ks = list(five)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            cols.append(five[ks[i]] * five[ks[j]])
    return _std_cols(np.column_stack(cols), pool.m)


def _merge_bins(values, counts, min_count, ordinal=True):
    bins = [[v] for v in values]
    cnt = list(counts)
    while len(bins) > 1 and min(cnt) < min_count:
        i = int(np.argmin(cnt))
        if ordinal:
            nb = [j for j in (i - 1, i + 1) if 0 <= j < len(bins)]
            j = min(nb, key=lambda j: cnt[j])
        else:
            j = min((j for j in range(len(bins)) if j != i), key=lambda j: cnt[j])
        a, b = (i, j) if i < j else (j, i)
        bins[a] = bins[a] + bins[b]; cnt[a] = cnt[a] + cnt[b]
        del bins[b]; del cnt[b]
    return bins, cnt


def joint_features(pool: Pool, min_count=200):
    """(t^x standardised, constraint indicator matrix B, b̄). Pooled tails so each constraint level has >= min_count pool rows."""
    z = {n: _coord(pool, n) for n in NUMERIC_CORE}
    br = breech_indicator(pool)
    vs = {**z, "breech": br}
    ks = list(vs)
    cols = [vs[ks[i]] * vs[ks[j]] for i in range(len(ks)) for j in range(i + 1, len(ks))]
    T = _std_cols(np.column_stack(cols), pool.m)
    Bcols = []
    for f in pool.feats:
        v = pool.Xa[f.name].to_numpy(float)
        lv = np.unique(v)
        cnt = np.array([pool.m[v == l].sum() for l in lv])
        bins, bc = _merge_bins(lv, cnt, min_count, ordinal=(f.kind == "num"))
        if len(bins) < 2:
            continue
        drop = int(np.argmax(bc))
        for i, b in enumerate(bins):
            if i != drop:
                Bcols.append(np.isin(v, b).astype(float))
    # also hold the numeric coordinate means (controls the within-tail-bin location of pooled tail levels)
    for n_ in NUMERIC_CORE:
        Bcols.append(_coord(pool, n_))
    B = np.column_stack(Bcols)
    w = pool.m / pool.m.sum()
    return T, B, w @ B


def weights_shape(pool, T, v, delta):
    return balance(pool.m, delta * (T @ v), pool.U, pool.zbar)


def weights_joint(pool, Tx, B, bbar, v, delta):
    return balance(pool.m, delta * (Tx @ v), B, bbar)


def tv(w1, w2):
    return 0.5 * np.abs(w1 - w2).sum()


def _median_pair_tv(W):
    G = len(W)
    return float(np.median([tv(W[i], W[j]) for i in range(G) for j in range(i + 1, G)]))


@dataclass
class Protos:
    W: np.ndarray
    delta: float
    achieved_tv: float
    scenario: str
    ok: bool = True
    notes: list = field(default_factory=list)
    feature_share: dict = field(default_factory=dict)


def _unit(rng, n, k=None):
    x = rng.normal(size=(k, n)) if k else rng.normal(size=n)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rare_setup(pool):
    br = breech_indicator(pool)
    pc = (pool.Xa["prevcs"].to_numpy(float) >= 1).astype(float)
    keep = [n for n in pool.coord_names if n in ("age", "ga", "gravidity", "parity", "presentation=2")]
    F = np.column_stack([_coord(pool, n) for n in keep])
    return br, pc, F


def make_prototypes(pool: Pool, scenario: str, G: int, kappa: float, rng, real_assign=None, hi=None) -> Protos:
    A = pool.A
    m = pool.m
    if scenario == "REAL":
        assert pool.real_C is not None
        Cn = pool.real_C / pool.real_C.sum(axis=1, keepdims=True)
        W = np.zeros((G, A))
        for g in range(G):
            mem = np.flatnonzero(real_assign == g)
            W[g] = Cn[mem].mean(axis=0)
        return Protos(W, 0.0, _median_pair_tv(W), "REAL")
    if scenario in ("SHP", "MIX"):
        T = shape_features(pool)
    if scenario == "JNT":
        Tx, B, bbar = joint_features(pool)
    if scenario == "RARE":
        br, pc, Fr = rare_setup(pool)
        trg = (m / m.sum()) @ Fr
    notes = []
    for attempt in range(20):
        if scenario in ("LOC", "MIX"):
            Ud = _unit(rng, pool.q, G)
        if scenario in ("SHP", "MIX"):
            Vd = _unit(rng, T.shape[1], G)
        if scenario == "JNT":
            Vd = _unit(rng, Tx.shape[1], G)
        if scenario == "RARE":
            Ad = _unit(rng, 2, G)

        def build(delta):
            ok = True
            W = np.zeros((G, A))
            for g in range(G):
                if scenario == "LOC":
                    W[g] = weights_location(pool, Ud[g], delta)
                elif scenario == "SHP":
                    W[g], o, _ = weights_shape(pool, T, Vd[g], delta); ok &= o
                elif scenario == "JNT":
                    W[g], o, _ = weights_joint(pool, Tx, B, bbar, Vd[g], delta); ok &= o
                elif scenario == "MIX":
                    dl = delta / np.sqrt(2)
                    mu_l = weights_location(pool, Ud[g], dl) @ pool.U
                    W[g], o, _ = balance(m, dl * (T @ Vd[g]), pool.U, mu_l); ok &= o
                elif scenario == "RARE":
                    W[g], o, _ = balance(m, delta * (Ad[g, 0] * br + Ad[g, 1] * pc), Fr, trg); ok &= o
            return W, ok

        top = hi or (8.0 if scenario == "RARE" else 5.0)
        W, ok = build(top)
        if _median_pair_tv(W) < kappa:
            # cannot reach the target: report at the ceiling and log it
            notes.append(f"target kappa not reachable (max {_median_pair_tv(W):.3f} at delta={top})")
            lo_d, hi_d = top, top
        else:
            lo_d, hi_d = 0.0, top
            for _ in range(40):
                mid = 0.5 * (lo_d + hi_d)
                Wm, okm = build(mid)
                t = _median_pair_tv(Wm)
                if abs(t - kappa) < 0.002:
                    lo_d = hi_d = mid; break
                if t < kappa:
                    lo_d = mid
                else:
                    hi_d = mid
        delta = 0.5 * (lo_d + hi_d)
        W, ok = build(delta)
        if ok:
            return Protos(W, delta, _median_pair_tv(W), scenario, True, notes, _feature_share(pool, scenario, locals()))
        notes.append(f"balance failed, redraw {attempt + 1}")
    return Protos(W, delta, _median_pair_tv(W), scenario, False, notes)


def _feature_share(pool, scenario, loc):
    """Planted signal share per original feature (for E5c ground truth), from the direction loadings."""
    names = [f.name for f in pool.feats]
    share = {n: 0.0 for n in names}
    cn = pool.coord_names
    def feat_of(c):
        return c.split("=")[0]
    if scenario in ("LOC", "MIX"):
        Ud = loc["Ud"]
        for j, c in enumerate(cn):
            share[feat_of(c)] += float((Ud[:, j] ** 2).mean())
    if scenario in ("SHP", "MIX"):
        Vd = loc["Vd"]; five = ["age", "ga", "parity", "prevcs", "presentation"]
        sq = NUMERIC_CORE
        for d in range(Vd.shape[1]):
            if d < 5:
                share[sq[d]] += float((Vd[:, d] ** 2).mean())
            else:
                k = d - 5; pairs = [(a, b) for i, a in enumerate(five) for b in five[i + 1:]]
                a, b = pairs[k]; w = float((Vd[:, d] ** 2).mean())
                share[a] += w / 2; share[b] += w / 2
    if scenario == "JNT":
        Vd = loc["Vd"]; six = NUMERIC_CORE + ["presentation"]
        pairs = [(a, b) for i, a in enumerate(six) for b in six[i + 1:]]
        for d, (a, b) in enumerate(pairs):
            w = float((Vd[:, d] ** 2).mean()); share[a] += w / 2; share[b] += w / 2
    if scenario == "RARE":
        share["presentation"] = 0.5; share["prevcs"] = 0.5
    s = sum(share.values())
    return {k: v / s for k, v in share.items()} if s > 0 else share


# --------------------------------------------------------------------------------------------------------------
# virtual hospitals, artefacts, outcomes
# --------------------------------------------------------------------------------------------------------------
def group_sizes(H, G):
    base, rem = divmod(H, G)
    return [base + (1 if g < rem else 0) for g in range(G)]


def sample_hospitals(pool: Pool, W, groups, sizes, tau, rng_jit, rng_samp):
    H = len(groups)
    counts = np.zeros((H, pool.A))
    for j in range(H):
        logw = np.log(np.maximum(W[groups[j]], 1e-300))
        if tau > 0:
            eta = rng_jit.normal(0, np.sqrt(1.0 / pool.q), pool.q)
            logw = logw + tau * (pool.U @ eta)
        w = np.exp(logw - logw.max()); w /= w.sum()
        counts[j] = rng_samp.multinomial(int(sizes[j]), w)
    return counts


def expand_counts(pool: Pool, counts: np.ndarray) -> pd.DataFrame:
    H, A = counts.shape
    ids = np.repeat(np.tile(np.arange(A), H), counts.ravel().astype(int))
    hosp = np.repeat(np.repeat(np.arange(H), A), counts.ravel().astype(int))
    X = pool.Xa.iloc[ids].reset_index(drop=True).copy()
    X["hosp"] = hosp
    X["atom"] = ids
    return X


@dataclass
class Recorded:
    X: pd.DataFrame
    na_parity: np.ndarray


def inject_artefacts(X: pd.DataFrame, kind: str, rho: float, rng, mask=None) -> Recorded:
    """Apply artefact `kind` (A1 age heaping, A2 flag under-documentation, A3 parity non-recording) to the rows in `mask`."""
    X = X.copy()
    n = len(X)
    mask = np.ones(n, bool) if mask is None else np.asarray(mask)
    na = np.zeros(n, bool)
    hit = (rng.random(n) < rho) & mask
    if kind == "A1":
        age = X["age"].to_numpy(float)
        X["age"] = np.where(hit, np.clip(5 * np.round(age / 5), 16, 46), age)
    elif kind == "A2":
        for f in FLAG_NAMES:
            if f in X:
                h2 = (rng.random(n) < rho) & mask & (X[f].to_numpy() == 1)
                X.loc[h2, f] = 0
    elif kind == "A3":
        multi = X["parity"].to_numpy(float) > 0
        h3 = hit & multi
        X.loc[h3, "parity"] = 0.0
        X.loc[h3, "prevcs"] = 0.0
        na = h3
    else:
        raise ValueError(kind)
    return Recorded(X, na)


def simulate_outcome(eta_rows, hosp, groups, gamma_max, OR, rng):
    H = len(groups); G = int(max(groups)) + 1
    gam = np.zeros(G) if G == 1 else np.linspace(-gamma_max, gamma_max, G)
    alpha = np.zeros(H); status = np.zeros(H, int)
    for g in range(G):
        mem = np.flatnonzero(np.asarray(groups) == g)
        k = max(1, int(round(0.1 * len(mem))))
        perm = rng.permutation(mem)
        alpha[perm[:k]] = np.log(OR); status[perm[:k]] = 1
        alpha[perm[k:2 * k]] = -np.log(OR); status[perm[k:2 * k]] = -1
    lin = eta_rows + gam[np.asarray(groups)[hosp]] + alpha[hosp]
    return (rng.random(len(eta_rows)) < expit(lin)).astype(int), status


# --------------------------------------------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------------------------------------------
def doc_matrix(rec_X, na_parity, hosp, H):
    """D_doc on the NA / artefact indicators of the recorded copy (age heaping flag, parity-not-recorded, any flag)."""
    cols = [(rec_X["age"].to_numpy() % 5 == 0).astype(float), na_parity.astype(float)]
    cols.append(np.zeros(len(rec_X)))
    R = np.column_stack(cols)
    from .distances.energy import energy_matrix
    uniq, inv = np.unique(R, axis=0, return_inverse=True)
    C = np.zeros((H, len(uniq))); np.add.at(C, (hosp, inv.ravel()), 1.0)
    return energy_matrix(uniq, C, dtype=np.float64)[0]


def true_proto_distance(pool: Pool, W, groups):
    ks = pool.ctx.engines["ks"]["energy"]
    S = ks.sums(W)
    n = np.ones(len(W))
    # population (V-type) energy between prototypes
    dg = np.diag(S)
    E = 2 * S - dg[:, None] - dg[None, :]
    Dg = np.sqrt(np.maximum(E, 0))
    groups = np.asarray(groups)
    return Dg[np.ix_(groups, groups)]


def _spearman_true(D, Dt):
    iu = np.triu_indices(D.shape[0], 1)
    if np.std(Dt[iu]) == 0 or np.std(D[iu]) == 0:
        return np.nan
    return float(spearmanr(D[iu], Dt[iu])[0])


def _outcome_metrics(label, peers, flags_true, flags_hi_lo, eta_cf, y, hosp, H):
    pass


def run_cell(cell: dict, rep: int, pool: Pool | None = None, pools: dict | None = None, drop_time=False) -> list[dict]:
    cfg = pool.cfg if pool is not None else pools["core"].cfg
    pool = pool or pools[cell["featset"]]
    t_run = time.time()
    seq = np.random.SeedSequence([MASTER_SEED, BLOCK_IDS.get(cell["block"], cell["block"]) if isinstance(cell["block"], str) else cell["block"], cell["cell"], rep])
    r_dir, r_jit, r_size, r_samp, r_art, r_out = [np.random.default_rng(s) for s in seq.spawn(6)]
    H, G, scen = cell["H"], cell["G"], cell["scenario"]
    gs = group_sizes(H, G)
    groups = np.repeat(np.arange(G), gs)
    # prototypes
    real_assign = None
    if scen == "REAL":
        h9 = pool.real_C.shape[0]
        sizes_g = group_sizes(h9, G)
        real_assign = np.repeat(np.arange(G), sizes_g)[r_dir.permutation(h9)]
    protos = make_prototypes(pool, scen, G, cell.get("kappa", 0.2), r_dir, real_assign)
    # sizes
    n = cell["n"]
    if n == "het":
        lo, hi = cfg.semisynth.size_het
        sizes = np.round(np.exp(r_size.uniform(np.log(lo), np.log(hi), H))).astype(int)
    else:
        sizes = np.full(H, int(n))
    counts = sample_hospitals(pool, protos.W, groups, sizes, cell.get("tau", cfg.semisynth.tau), r_jit, r_samp)
    # artefacts
    art_h = np.zeros(H, bool)
    rows = expand_counts(pool, counts)
    hosp = rows["hosp"].to_numpy()
    atom_true = rows["atom"].to_numpy()
    Xtrue = rows.drop(columns=["hosp", "atom"])
    na_par = np.zeros(len(rows), bool)
    Xrec = Xtrue
    if cell.get("artefact"):
        kind, rho = cell["artefact"]
        art_h = r_art.random(H) < cfg.semisynth.artefact_prob
        rec = inject_artefacts(Xtrue, kind, rho, r_art, mask=art_h[hosp])
        Xrec, na_par = rec.X, rec.na_parity
    # atoms of the recorded data
    ids = pool.lookup(Xrec)
    if (ids >= 0).all():
        ctx = pool.ctx
        C = np.zeros((H, pool.A)); np.add.at(C, (hosp, ids), 1.0)
    else:
        ctx = _run_ctx(pool, Xrec, hosp, H)
        C = ctx.at.C
    methods = BASE_METHODS + (EXTRA_METHODS if cell.get("extras") else [])
    D, rt = {}, {}
    for nm in methods:
        t = time.time(); D[nm] = compute_distances(ctx, C, None, [nm])[nm]; rt[nm] = time.time() - t
    if cell.get("artefact"):
        D["doc"] = doc_matrix(Xrec, na_par, hosp, H); rt["doc"] = 0.0
    Dt = true_proto_distance(pool, protos.W, groups)
    ks = list(cfg.clustering.ks_synth)
    ks = [k for k in ks if k < H]
    rows_out = []
    seed = int(seq.generate_state(1)[0])
    outcome = None
    if cell.get("outcome"):
        outcome = _outcome_setup(pool, cell, Xrec, atom_true, hosp, groups, H, r_out)
    for nm, M in D.items():
        lab_o = cluster(M, G, "pam", 1, seed)
        k_sel, _ = select_k(M, ks, "pam", 1, seed)
        lab_s = cluster(M, k_sel, "pam", 1, seed) if k_sel else lab_o
        row = dict(block=cell["block"], cell=cell["cell"], rep=rep, seed=seed, scenario=scen, kappa=cell.get("kappa"),
                   n=str(n), H=H, G=G, featset=cell["featset"], artefact=(cell["artefact"][0] if cell.get("artefact") else ""),
                   rho=(cell["artefact"][1] if cell.get("artefact") else np.nan), method=nm,
                   ari_oracle=ag.ari(groups, lab_o), ari_selected=ag.ari(groups, lab_s), k_selected=k_sel,
                   k_correct=int(k_sel == G), exact_oracle=int(ag.ari(groups, lab_o) > 1 - 1e-12),
                   artefact_capture=(ag.ari(art_h.astype(int), cluster(M, 2, "pam", 1, seed)) if cell.get("artefact") else np.nan),
                   spearman_true=_spearman_true(M, Dt), runtime_s=(None if drop_time else rt.get(nm, np.nan)),
                   delta=protos.delta, achieved_tv=protos.achieved_tv, proto_ok=protos.ok)
        if outcome is not None:
            row.update(_outcome_row(outcome, lab_o, lab_s, H))
        rows_out.append(row)
    if outcome is not None:
        for nm, lab in (("oracle_groups", groups), ("global", np.zeros(H, int))):
            rows_out.append(dict(block=cell["block"], cell=cell["cell"], rep=rep, seed=seed, scenario=scen,
                                 kappa=cell.get("kappa"), n=str(n), H=H, G=G, featset=cell["featset"], artefact="", rho=np.nan,
                                 method=nm, **_outcome_row(outcome, lab, lab, H)))
    if cell.get("lovo"):
        rows_out += _lovo_rows(pool, cell, ctx, C, D["energy"], protos, groups, rep, seed, H, G, n)
    return rows_out


def _run_ctx(pool, Xrec, hosp, H):
    """Run-level context (recorded atoms outside the pool): same embedder, fresh kernels."""
    from .analysis import Ctx, _build_engines
    from .atoms import AtomTable
    from .distances.marginal import build_feature_info
    at = AtomTable.from_frame(Xrec[[f.name for f in pool.feats]], hosp, pool.emb, H=H)
    ctx = Ctx(None, [f.name for f in pool.feats], Xrec, pool.emb, pool.emb.with_scaling("std"), at,
              pool.emb.with_scaling("std").transform(at.Xa), build_feature_info(at.Xa, pool.emb), H, pool.cfg, hosp)
    # engines: reuse the pool's kernel parameters (bandwidth, projections) so methods are comparable
    from .distances._sums import KernelSums
    ec = pool.cfg.distances.energy
    E = {"energy": KernelSums(at.U, "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms),
         "energy_std": KernelSums(ctx.U_std, "energy", chunk=ec.chunk, cache_max=ec.cache_max_atoms),
         "mmd": KernelSums(at.U, "gauss", pool.ctx.engines["sigma"], ec.chunk, ec.cache_max_atoms)}
    ctx.engines = dict(pool.ctx.engines); ctx.engines["ks"] = E
    from .distances.sliced import SlicedW1
    ctx.engines["sw"] = SlicedW1(at.U, pool.cfg.distances.sliced.n_proj, np.random.default_rng(pool.cfg.seed + 13))
    return ctx


def _outcome_setup(pool, cell, Xrec, atom_true, hosp, groups, H, rng):
    from .riskmodel import DesignSpec, crossfit_pooled, design_matrix
    eta_true = pool.eta[atom_true]
    gm = cell["outcome"]["gamma_max"]; OR = cell["outcome"]["OR"]
    y, status = simulate_outcome(eta_true, hosp, groups, gm, OR, rng)
    M, _ = design_matrix(Xrec[[c for c in Xrec.columns if c in CORE_NAMES]], DesignSpec())
    eta_cf, _ = crossfit_pooled(M, y, hosp, 5, int(rng.integers(1 << 30)), tol=1e-8, max_iter=500)
    O = np.bincount(hosp, weights=y, minlength=H)
    return dict(y=y, status=status, eta=eta_cf, hosp=hosp, H=H, O=O, groups=groups)


def _flags_for(out, peers):
    H = out["H"]; hosp = out["hosp"]; eta = out["eta"]
    E = np.zeros(H); V = np.zeros(H)
    cache = {}
    for h in range(H):
        P = [g for g in range(H) if g != h] if peers is None else peers[h]
        if not P:
            E[h] = np.nan; V[h] = np.nan; continue
        key = tuple(P)
        mp = np.isin(hosp, P)
        a = bm.solve_alpha(eta[mp], np.ones(mp.sum()), out["y"][mp].sum())
        p = expit(eta[hosp == h] + a)
        E[h] = p.sum(); V[h] = (p * (1 - p)).sum()
    O = out["O"]
    oe = O / E; s = np.sqrt(V) / E; z = (O - E) / np.sqrt(V)
    return oe, s, z


def _outcome_row(out, lab_o, lab_s, H):
    res = {}
    # tau2 on Global (patient-level engine)
    oe_g, s_g, z_g = _flags_for(out, None)
    tau2 = bm.overdispersion_tau2(z_g, s_g)
    for tag, lab in (("o", lab_o), ("s", lab_s)):
        peers = peers_from_labels(lab) if not (np.asarray(lab) == 0).all() else None
        if peers is not None and any(len(v) == 0 for v in peers.values()):
            peers = {h: (v if v else [g for g in range(H) if g != h]) for h, v in peers.items()}
        oe, s, z = _flags_for(out, peers)
        zr = bm.z_re(oe, s, tau2)
        st = out["status"]
        hi_t, lo_t, nul = st == 1, st == -1, st == 0
        det = np.concatenate([zr[hi_t] > 1.96, zr[lo_t] < -1.96])
        fpr = (np.abs(zr[nul]) > 1.96).mean() if nul.any() else np.nan
        res[f"sens_{tag}"] = float(det.mean()) if len(det) else np.nan
        res[f"fpr_{tag}"] = float(fpr)
    return res


def _lovo_rows(pool, cell, ctx, C, D_full, protos, groups, rep, seed, H, G, n):
    """Leave-one-variable-out energy importance under both categorical scalings (Gower and standardised)."""
    from .distances._sums import KernelSums
    from .distances.energy import energy_from_sums
    rows = []
    cache = pool.__dict__.setdefault("_lovo_ks", {})
    iu = np.triu_indices(H, 1)
    share = protos.feature_share or {}
    kinds = {f.name: ("numeric" if f.kind == "num" else "categorical") for f in pool.feats}
    for scaling in ("gower", "std"):
        emb = pool.emb.with_scaling(scaling)
        full_key = (scaling, None)
        if full_key not in cache:
            cache[full_key] = KernelSums(emb.transform(pool.Xa), "energy", cache_max=pool.cfg.distances.energy.cache_max_atoms)
        Dfull = energy_from_sums(cache[full_key].sums(C), C.sum(axis=1))[0]
        base = Dfull[iu].mean()
        imp = {}
        for f in pool.feats:
            key = (scaling, f.name)
            if key not in cache:
                cache[key] = KernelSums(emb.transform(pool.Xa, drop=(f.name,)), "energy", cache_max=pool.cfg.distances.energy.cache_max_atoms)
            Dj = energy_from_sums(cache[key].sums(C), C.sum(axis=1))[0]
            imp[f.name] = 1.0 - Dj[iu].mean() / base
        names = list(imp)
        rho = _spearman_vec([imp[k] for k in names], [share.get(k, np.nan) for k in names])
        top = max(imp, key=imp.get)
        for k in names:
            rows.append(dict(block=cell["block"], cell=cell["cell"], rep=rep, seed=seed, scenario=cell["scenario"], kappa=cell.get("kappa"),
                             n=str(n), H=H, G=G, featset=cell["featset"], method="lovo_energy", variable=k, kind=kinds[k],
                             cat_scaling=scaling, importance=imp[k], planted_share=share.get(k, np.nan),
                             rank=int(1 + sum(imp[j] > imp[k] for j in names)), spearman_planted=rho,
                             top_is_planted_top=int(top == max(share, key=share.get)) if share else np.nan))
    return rows


def _spearman_vec(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.isnan(b).any() or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])
