# W0: why the non-DP RE funnel false-flags 17.4 % at H = 9

> **POST HOC.** This analysis was done after the frozen Section 15 results (`tableG2_calibration.csv`) were seen. It is diagnostic and is not part of the pre-registered G2 criteria. The frozen code in `new-version-2026-12-09/code/` was imported read-only and not modified.

## Bottom line

- **There is no implementation bug.** The code does what the spec says. The spec's funnel is miscalibrated for two reasons:
  1. **It ignores the uncertainty of the peer reference.** With leave-one-out groups of 3, each hospital is compared with only 2 peers. Those peers carry their own random effects u_g and their own binomial noise, and neither enters the denominator.
  2. **τ̂² is biased low.** The winsorised Spiegelhalter estimator at H = 9 averages 0.70 × the true value.
- **Shapley decomposition of the excess 12.7 pp** (from 17.4 % to 4.6 % once all three are fixed, using the true τ0²):

  | Component | Share of the excess |
  | --- | --- |
  | Peers' own u_g (reference τ term) | 5.2 pp |
  | τ̂² underestimation | 5.3 pp |
  | Peers' binomial noise (reference sampling term) | 2.2 pp |
- **The generator's 7.2 % has one cause only: the reference sampling term.** That null has τ0 = 0 and 5 peers per hospital. The analytic FFR is 2Φ(−1.96/√1.2) = 7.4 %. I reproduced 7.1 %; the frozen run reports 7.06 %.
- **Recommended funnel for the new paper: the full-contrast-variance z.** Its τ² is DerSimonian-Laird on the logit scale, and its thresholds come from a **parametric bootstrap of the whole pipeline**.
  - At H = 9 on the plasmode: FFR **5.08 %** (95 % CI 4.79–5.37).
  - Flat across size terciles: 5.2 / 5.0 / 5.0 %.
  - Alarm rate at 3.09: 0.43 % with B = 500 and 0.28 % with B = 2,000 (nominal 0.2 %).
  - On the generator it is 4.7–5.5 % in all 12 configurations, with one exception: H = 9 with τ0 = 0 gives 4.2 %. That case is conservative because τ̂ is truncated upward.
- **A separate specification error (not a cause of the 17 %).** The plasmode's τ0² = 0.0039 is E1's τ̂², which is on the **O/E scale**, but `simulate_plasmode` uses it as the variance of u_h on the **logit scale**.
  - The plasmode therefore has about 3.5× less between-hospital variance than E1 estimated: 0.0011 on the O/E scale instead of 0.0039.
  - Rerun with the scale-matched value (τ0² = 0.0137 on the logit scale), the conclusions do not change: frozen 18.5 %, bootstrap fix 4.97 %.

## Setup

- **Outcomes.** The exact frozen G2 null draws were regenerated: `SeedSequence([20261209, 15, 2, 1001]).spawn(2000)`, i.e. run_g2 block 1 (ObsCare K1).
  - Each draw was checked against `simulate_plasmode`.
  - The frozen nonDP_RE result is reproduced **exactly**: FFR 0.173556 at 1.96 and 0.033 at 3.09.
- **Pairing.** Every variant is computed on the same 2,000 × 9 draws, so all comparisons are paired.
- **Data.** ObsCare was loaded in memory through peerbench. Only aggregates were written, with hospitals labelled H1–H9. Logs are in `~/.cache/obscare-bench/logs/w0_*.log`.
- **Analytic model.** Linearise O/E at α ≈ 0, with X_g = V_g u_g + e_g:

  Var(O/E_h^P − 1) ≈ s_h² + c_h² τ² (1 + q_h) + c_h² / V_P

  - c_h = V_h/E_h ≈ 0.53;
  - V_P = Σ_{g∈P(h)} V_g;
  - q_h = Σ_P V_g² / V_P² ≈ 0.5–0.6 with 2 peers.

  The frozen denominator is s_h² + τ̂²_OE, so the two reference terms are missing. The formula matches the Monte Carlo variance: the empirical/analytic ratio is 0.98 on average.

## Verdict per hypothesis

Tables for ObsCare are in `w0_obscare_*.csv`. FFR is at 1.96, nominal 5 %.

### H1: τ² underestimation. Partly confirmed (about 5 pp)

- **Frozen estimator** (winsorised Spiegelhalter, Global, O/E scale):
  - mean 0.00078 against a true 0.00111 (×0.70);
  - 6.2 % of replicates are truncated at 0;
  - 10th–90th percentile 0.0001–0.0016.
- **Cause.** With H = 9, the most extreme z at each end is winsorised. This removes exactly the variance being estimated.
- **The unbiased estimators are unbiased:** DL ×0.99 and REML ×0.98 on the logit scale, with ≤ 1 % of replicates at 0.
- **Plugging in the true τ0² alone is not enough:** FFR goes from 17.4 % to 10.9 %.
- **Two pitfalls:**
  - Plugging in the raw 0.0039 (logit-scale number on the O/E scale) gives 0.7 %. That is a scale error that hides the problem.
  - The *unwinsorised* Spiegelhalter estimator gives 6.2 %, but only by accident: Global z² absorbs the Global reference variance, so it overestimates τ² (×1.36). The result also has a size gradient: 7.4 / 7.3 / 3.8 % by tercile.

### H2: peer-reference self-inclusion. Premise false; the reference effect is real but runs the other way

- **The code excludes h from its own reference** (`peers_from_labels`, `alpha_taylor`): each hospital is compared with **2** peers.
- **Self-inclusion would make the funnel conservative, not anti-conservative.** It shrinks the contrast.

| Reference | Frozen τ̂ | True τ0² |
| --- | --- | --- |
| Peers, leave-one-out, 2 peers (frozen) | 17.4 % | 10.9 % |
| Group of 3 including self | 4.4 % | 1.8 % |
| Global leave-one-out, 8 others | 10.5 % | 6.5 % |
| National, all 9 including self | 7.6 % | 3.8 % |

- **What is missing is the reference's variance, not a self-inclusion artefact.** Adding the two reference terms with the true τ0² gives 4.6 % for peers leave-one-out and 4.8 % for Global leave-one-out.
- **This also explains the size gradient** (15 → 19 % by tercile). For large hospitals s_h² is small, so the fixed reference terms dominate.

### H3: is the null really null? The plasmode is a valid random-effects null, and the test is marginal

- **The two definitions agree.** The plasmode's u_h ~ N(0, τ0²) is exactly the random-effects funnel's "in control" definition: within τ², marginal over u.
- **The test is not conditional on the realised u_h, and should not be.** For the frozen funnel, FFR rises with |u_h − ū_P|: 3 % below 0.5 SD, 78 % above 2 SD. This is expected under a marginal null.
- **The plasmode's "null" is therefore fine.** The funnel's variance is wrong for the contrast it tests, u_h − ū_P, whose variance is τ0²(1 + q_h) and not τ0².
- **Analytic expected FFR,** with the true τ0², the n_h and E_h:

  | Denominator | Analytic | Empirical |
  | --- | --- | --- |
  | Frozen form s² + τ² | 11.3 % | 10.9 % |
  | Full contrast variance | 5.0 % (by construction) | 4.6 % |
  | Frozen form with the τ̂² distribution | 21.3 % | 17.4 % |

  The analytic value with the τ̂² distribution is too high because τ̂² is positively correlated with |deviation|. Per-hospital values are in `w0_obscare_hospital.csv`.

### H4: implementation bugs. None found

- **Taylor vs exact** (brentq α on peer patients, exact E_h), KAT-T6 style on 900 tests:
  - max |Δ log O/E| = 1.0e-5;
  - max |Δα| = 5.7e-5;
  - max relative Δs = 4.5e-4;
  - flag agreement 100 %.
- **Variance formula.** s = √V(α)/E(α) is the SE of O/E (not of log O/E), and it is used on the O/E scale consistently.
- **z sign and scale are correct.** Correlation of O/E − 1 with the true contrast is +0.88.
- **The external model is calibrated by construction** (outcomes are simulated from η_ext):
  - mean O/E − 1 = +0.0007 overall;
  - max per-hospital |mean| = 0.0017, which is the Jensen shift from u;
  - calibration-in-the-large is fine.
- **The defects are in the specification:**
  - §4.4 steps 4–5 and the 15.5 non-DP part omit the reference variance. The §4.3 claim "stable for peer groups of 1–3 hospitals" holds for α, not for its variance.
  - §4.4 step 2: winsorisation at H = 9.
  - §15.6.2: the τ0² scale mismatch.

### H5: few units. Not the cause of the excess; peer-group size is

Generator, LOC scenario, n = 1,000 per hospital, R = 2,000 per configuration; see `w0_gen_H5.csv`.

- **Groups of 3** (2 peers each). Frozen FFR does **not** fall as H grows:

  | H | τ0 = 0 | τ0² = 0.0039 |
  | --- | --- | --- |
  | 9 | 8.4 % | 12.4 % |
  | 24 | 10.9 % | 16.7 % |
  | 45 | 10.9 % | 17.2 % |

- **Three groups** (so the number of peers grows with H): 8.4 / 6.5 / 5.7 % at τ0 = 0. Analytic with τ̂ = 0: 11.0 / 6.7 / 5.8 %.
- **Frozen G2 configuration** (H = 24, G = 4, τ0 = 0): 7.1 %, against 7.4 % analytic.
- **The full contrast variance with the true τ0² gives 4.7–5.2 % in every configuration.**
- **Few units matter only for the *estimated*-τ version.** Full-variance DL with a normal 1.96 cut-off gives 2.1–3.0 % at H = 9 and 3.9–4.9 % at H = 45. At small H, τ̂ includes h's own deviation and inflates its denominator.
- **The bootstrap thresholds remove most of this:**
  - 4.2 % (4.0–4.5) at H = 9, τ0 = 0;
  - 5.1 % (4.8–5.4) at H = 9, τ0² = 0.0039;
  - 4.7–5.5 % for H ≥ 24.

  The bootstrap is slightly anti-conservative for H ≥ 24 with τ0 > 0 (5.2–5.5 %).

## Which funnel is calibrated at H = 9

ObsCare plasmode, FFR at 1.96 (overall and by size tercile, 95 % CI from a bootstrap over replicates):

| Variant | All | T1 / T2 / T3 | Alarm 3.09 |
| --- | --- | --- | --- |
| Frozen nonDP_RE | 17.4 (16.8–17.9) | 15.2 / 18.0 / 18.9 | 3.30 |
| Full variance, true τ0² (oracle, not feasible) | 4.6 (4.3–5.0) | 4.5 / 4.2 / 5.1 | 0.19 |
| Full variance, DL τ̂, normal cut-off | 3.7 (3.5–4.0) | 4.8 / 4.1 / 2.3 | 0.04 |
| Full variance, REML τ̂, normal cut-off | 3.8 (3.5–4.0) | 4.2 / 3.8 / 3.4 | 0.00 |
| Full variance, τ̂ estimated without h (DL) | 8.1 (7.8–8.4) | 6.9 / 8.5 / 8.9 | 1.25 |
| **Full variance, DL τ̂, parametric-bootstrap thresholds** | **5.1 (4.8–5.4)** | **5.2 / 5.0 / 5.0** | 0.43 |

- **Recommendation: the bootstrap variant.** It is calibrated overall and in every tercile, with both the frozen τ0² and the scale-matched τ0² (4.97 %).
  - With B = 2,000 the ObsCare rates are 5.08 % at 1.96 and 0.28 % at 3.09.
  - On the generator null it gives 4.2–5.5 %.
- **Limitations:**
  - The bootstrap is calibrated by construction under a correctly specified normal random-effects model. Robustness to heavy-tailed or skewed u_h is untested.
  - Power at matched FFR was not measured. The full-variance denominator is about 1.5–2× the frozen one, so power will be lower than in `tableG2_power.csv`.
- **A simpler fallback is REML with a 1.96 cut-off.** It is slightly conservative (3.8 %), flat across terciles, but has almost no alarm-level flags.

## Proposed fix

New code is in `funnel_w0.py`; the frozen code is untouched.

- **`z_contrast(X, E, V, W, peers)`:**
  - computes z_h = (O/E_h^P − 1) / √(s_h² + c_h² τ̂²_DL (1 + q_h) + c_h²/V_P);
  - τ̂²_DL is DerSimonian-Laird on u_h = X_h/V_h, over all H hospitals.
- **`flags_contrast_boot(..., B=500)`:**
  - computes per-hospital thresholds at 95 % and 99.8 % from a parametric bootstrap: X* = V u* + N(0, V), with α, O/E and τ̂² recomputed in every draw.
- **Both use only the α-free sums X, E, V, W of 15.3.7.** They are therefore post-processing and add no privacy cost.
- **To use them in G2,** replace `fn.z_na(oe, s, tau2, 0)` in the nonDP_RE block of `g2.one_replicate` with these functions.
- **The DP funnels need the same change.** In the frozen G2 they share the same denominator and the same omission: NoiseAware FFR is 17.4 % at ε = 10 and 15.9 % at ε = 1.
  - The non-DP baseline already fails at 17.4 %, so DP is not the primary cause of the G2-P1 failure.
  - The noise-aware variant needs σ²_DP added to the same denominator, and the bootstrap needs to draw DP noise as well.
  - This DP extension has **not been implemented or tested** here.

## Files and runtime

- **Scripts:**
  - `run_w0_obscare.py`: H1–H4, the decomposition and per-hospital results;
  - `run_w0_boot.py`: bootstrap calibration (`W0_B=2000` writes `*_B2000.csv`);
  - `run_w0_gen.py`: H5, with the bootstrap variant included;
  - `_common.py` and `funnel_w0.py`: shared setup and the funnel functions.
  - Setting `W0_TAU0=0.01373` writes the `*_tau0matched.csv` sensitivity versions.
- **Runtime:** about 1 min per script on 1 core, of which about 52 s is loading the ObsCare context. About 5 min wall-clock for everything.
