# Methods specification: disclosure-safe hospital benchmarking inside an EHDS Secure Processing Environment

Version 1.1 (frozen), 2026-12-10. Changes from the 1.0 draft: PI decisions of §8.2 applied (non-DP generator is sequential CART); all [verify] items resolved or declared unverifiable (§10). Inputs: `../plan.md`, `../lit/literature_review_ehds.md`, `../code/w0_funnel/W0_REPORT.md`. Previous round (read-only, reused by reference): `../../new-version-2026-12-09/methods/methods_spec.md` (cited below as **prev §x**), its code (`peerbench`) and its aggregate results.

Conventions:
- "Must" items are binding for the implementation. Every design constant has a value in this document. External facts were checked against their sources before the freeze; the verification log is §10. Facts that could not be verified from a primary source are labelled **[unverified]** there and in the text, and no criterion depends on them.
- `[cite: key]` uses keys from `../lit/new_items.bib` or the previous `references.bib`. `[cite: topic]` marks a reference that is still missing.
- Hospitals appear only as pseudonyms H1–H9. Every number about ObsCare in this document is an aggregate already published in the previous round's `results/` or in W0.

---

## 0. Scope, estimands, threat model

### 0.1 Setting

Under the EHDS, secondary use of health data happens inside a Secure Processing Environment (SPE) under a data permit [cite: eu_ehds_2025; lehvaslaiho_tehdas2_spe_2026; lodenius_tehdas2_guideline_2025]. Articles of Regulation (EU) 2025/327 used here (§10):
- Art. 68, data permit; Art. 73, secure processing environment. Art. 73(2): the health data access body reviews downloads so that "health data users are only able to download non-personal electronic health data", including data "in an anonymised statistical format". This is channel C2.
- Art. 61(4): health data users publish results within 18 months, and "the results or output of secondary use shall contain only anonymous data".
- Art. 69(1): a health data request is answered "only in an anonymised statistical format".
- Art. 66: data minimisation and purpose limitation.

The Regulation does not name synthetic data as an exit channel; C1 is modelled on the TEHDAS2 and OpenSAFELY practice cited below, not on an article.

A hospital-benchmarking project has two exit channels:
- **C1, synthetic extract.** A synthetic dataset derived from the permit data, released before or alongside the permit so that the pipeline can be built outside the SPE. This is the develop-on-dummy, run-on-real pattern [cite: nab_opensafely_2024; opensafely_workflow_docs_2025; brinkmann_tehdas2_anonymisation_2026; raab_four_2025].
- **C2, checked outputs.** The benchmarking report computed once inside the SPE on the real data. It leaves only after output checking (the "safe outputs" of the Five Safes) [cite: desai_five_2016; ritchie_principles_2015; griffiths_sdc_handbook_2019; ritchie_sacro_guide_2023].

### 0.2 Research questions and estimands

- **RQ1 (T1, core).** Do rules-based output SDC, as applied in TREs, protect a standard benchmarking report? Does a structurally safe output design protect it while preserving the benchmarking conclusions?
  - Estimand for disclosure: the number of sensitive cells (and their patients) that an adversary can determine exactly, or that disclose a group attribute, from the joint released output set.
  - Estimand for fidelity: the share of the reference conclusions (§1.6) that an analyst holding only the release reproduces.
- **RQ2 (T2).** Do pipeline decisions made on a synthetic extract equal the decisions the same pre-specified rules make on the real data?
  - Estimand: decision agreement between the synthetic run and the real run, relative to the real-data bootstrap ceiling (§3.5).
  - Secondary estimands: conclusion fidelity of the synthetic run; disclosure of C1.
- **RQ3 (T3).** Does holding C1 and C2 together disclose more than either channel alone?
  - Estimand: the amplification Δ of a common disclosure metric (§4.3).

### 0.3 Units, KPIs and data

- **Benchmarking units:** H1–H9 (prev §1.1; cohort n = 73,291 after exclusions).
- **KPIs:** K1–K4 as in prev §14.2.

  | KPI | numerator | denominator | units |
  | --- | --- | --- | --- |
  | K1 | caesarean section (CS) | all deliveries (73,291) | 9 |
  | K2 | instrumental vaginal | vaginal deliveries (53,514) | 9 |
  | K3 | induction of labour | recorded onset (65,555) | 8 (H6 has no onset) |
  | K4 | pre-labour CS | recorded onset (65,555) | 8 |

Denominators checked against prev `results/paper/tab1_cohort_kpis.csv`. The K3/K4 denominator equals all deliveries of the 8 hospitals other than H6, and the K2 denominator equals n − O_K1 in every hospital.

- **Case-mix, curation, Robson:** Core feature set, structural recoding, R7 and G6 strata as in prev §1.2–1.7.
- **Years:** 2014–2021; coverage differs by hospital (H2 2019–2020 only, H1 2018–2020; prev Table 1).

### 0.4 Threat model

**Trusted:** the SPE, its operator and the output checker. Code runs only inside the SPE, and nothing leaves except C1 and C2. Side channels, malicious code and insider abuse of the SPE are out of scope.

**Adversary:** any recipient of the outputs: another hospital, a researcher, or the public. Its goal is to learn something about an individual patient it could not learn without the release:
- **attribute disclosure:** a KPI outcome (CS, instrumental delivery, induction, pre-labour CS) of a patient or of an identifiable small group;
- **identity disclosure:** that a specific patient sits in a cell of size 1–9.

Membership in a hospital's delivery cohort is not treated as sensitive in itself (births are registered); it matters only through small cells.

**Public background (all adversaries).** Annual delivery counts per hospital, n_{h,t}, are public, as are the codebook, the R7 definition and the release schedule. This is conservative, extending prev §13.1.

**Auxiliary-knowledge levels:**

| ID | adversary | holds | evaluated in |
| --- | --- | --- | --- |
| A0 | outsider, one report | the final C2 report + public background | T1 |
| A0h | recipient hospital, one report | A0 + its own patients' fine cells | T1 (each of the 9 recipients; worst case reported) |
| A3 | outsider, all reports | every C2 report in the release schedule (previous years) + public background | T1 (primary) |
| A3h | recipient hospital, all reports | A3 + own fine cells | T1 |
| A1 | knows all but one record | every record except the target's KPI outcome (the DP-game adversary) | T1 (secondary; rules-based SDC is not designed for it) |
| A2 | holds the C1 synthetic extract | C1, alone or with A3 | T2 (C1 alone), T3 (C1 + C2) |

### 0.5 What has already been seen (honesty statement)

These results were seen before this specification was written. Criteria whose outcome they make predictable are marked "predictable" in §6 and must be read as confirmatory in name only.

- **E1 (prev):**
  - E-PAM k = 3 partition: {H1, H2, H4}, {H3, H7, H8}, {H5, H6, H9} (prev `table4c`).
  - The energy silhouettes for k = 2, 3, 4 are 0.30016, 0.29993 and 0.30103 (prev `table4b`), so k̂ is a near-tie.
  - Risk-model AUC is 0.79 (prev `table8`).
- **F3 (prev):** on the full atom lattice:
  - 15 % of patients sit in unique atoms;
  - 49 % sit in cells of size < 10;
  - differencing recovers 3.8 / 4.9 / 5.5 % of patients at k_s = 5 / 10 / 20;
  - boundary-cell MIA AUC is 1 under suppression.

  These were measured on atom tables, not on benchmarking reports.
- **G (prev, Section 15):**
  - Formal-DP peers fail at ε ≤ 1 (G1-S0: 5 % of draws).
  - DP KPI flags do not pass G1-P2 at ε ≤ 1 (K1: 0.83 of draws at ε = 1).
  - The k = 3 partition's empirical radius r_h is 24 to ≥ 50 records (G3-P2 passed).
- **W0 (post hoc):** the frozen non-DP random-effects funnel false-flags 17.4 % at H = 9. The full-contrast-variance funnel with DL τ² and parametric-bootstrap thresholds gives 5.08 % (§1.4).

ObsCare has **not** been used for any analysis in this round. No T1–T3 quantity has been computed.

---

## 1. Benchmarking pipeline inside the SPE (reference G0)

G0 is the pipeline with every decision made by its pre-specified rule (§3.2) on the real data, inside the emulated SPE. G0's full output set is S0 (§2.2). Its conclusions are the reference set 𝒞 (§1.6).

### 1.1 Data handling

ObsCare is loaded in place, in memory, through `peerbench` (`rt.Data`, `fs.obscare_dataset`) exactly as in W0 `_common.py`. Recoding, Core features and R7/G6 follow prev §1.3–1.7. KPI outcomes and denominators follow prev §14.2.

### 1.2 Risk model (change from prev §4.3, declared)

- **Specification per KPI:** the one chosen by decision rule D3 (§3.2) on the real data, from {M1, M2, M3}. M2 is the prev §4.3 design.
- **Fitting:** pooled, with **5-fold cross-fitting** (folds stratified by hospital × outcome, seed in §7.3). Every patient gets one out-of-fold linear predictor η_i.
- **Why not leave-one-hospital-out (LOHO).** The W0 funnel (§1.4) is derived for the α-free sums X, E, V, W built from a single η vector (prev §15.3.7). LOHO gives each hospital a different η, which W0 did not validate.
- **Sensitivity G0-LOHO:** O/E from the prev §4.3 LOHO models with the same funnel. Report flag agreement with G0. If G0-LOHO and G0 differ in more than 1 hospital flag for any KPI, say so in the paper; this does not change any criterion.

### 1.3 Peers and O/E

- **Peers:** E-PAM on Core, exact constrained k-medoids, k = 3, min_size = 2 (prev §3.1). For each hospital, P(h) = its group minus h.
  - The partition is computed once on the full period and reused for every year and window. This is a declared simplification: re-partitioning per report would add a differencing channel; see §8.
  - For K3/K4, H6 is absent, so H5 and H9 each have a single peer.
- **Per hospital and KPI:**
  - X_h = Σ(y_i − σ(η_i)), E_h = Σσ(η_i), V_h = Σσ′, W_h = Σσ″, summed over the KPI denominator;
  - α_h by `kpi_release.alpha_taylor` on the peers;
  - O/E_h and s_h by `kpi_release.oe_taylor`. W0 H4 verified Taylor against exact: max |Δlog O/E| = 1e-5.
- **Robson-standardised rate (SR):** direct standardisation on G6 (prev §4.2), with the national population as standard.

### 1.4 Funnel and flags: W0 recommended funnel (primary)

- **z:** `funnel_w0.z_contrast` (full contrast variance s_h² + c_h² τ̂²_DL (1 + q_h) + c_h²/V_P; τ² by DerSimonian-Laird on the logit scale over all hospitals of the KPI).
- **Thresholds:** `funnel_w0.flags_contrast_boot` with **B = 2,000**. They are per-hospital, at 95 % (alert) and 99.8 % (alarm).
  - The bootstrap draws are generated once per (KPI, period) from a fixed seed (§7.3).
  - **Common random numbers:** the same standard-normal draws are reused by every arm that recomputes flags (T2 synthetic runs, T1 S2c). Bootstrap noise therefore does not count as a fidelity loss.
- **Flags:**
  - 3-level alert flag: low / in control / high at the 95 % threshold. This is the primary flag.
  - Alarm flag at the 99.8 % threshold, secondary. W0 measured 0.28–0.43 % at nominal 0.2 %, so alarm flags are slightly anti-conservative.
- **Rank:** the rank of z within the KPI (1 = lowest). **Rank tertile** = ⌈3·rank/H_K⌉.

**Post hoc corrections to the previous round (labelled as such in the paper):**
1. The prev §4.4 / §15.5 non-DP random-effects funnel omits the peer-reference variance and uses a winsorised τ² that is biased low at H = 9. Its false-flag rate (FFR) on the ObsCare plasmode was 17.4 % against a nominal 5 % (W0). The prev G2 verdicts stay as frozen and are reported with this diagnosis.
2. The plasmode τ0² = 0.0039 in prev §15.6.2 is an O/E-scale value used on the logit scale. The scale-matched value is 0.0137. W0's conclusions are unchanged under it.
3. The W0 funnel itself was chosen post hoc, after the frozen G2 output was seen. It is adopted here **a priori** for all new experiments. Its limits:
   - it is calibrated under a normal random-effects model;
   - it is untested under heavy-tailed u_h;
   - its power is unknown (T0 below).

### 1.5 T0: characterisation of G0 (descriptive, no criterion)

- **Flag counts:** the number of hospitals flagged per KPI (alert, alarm), τ̂²_DL per KPI, and the partition.
- **Power of the W0 funnel:**
  - data: ObsCare plasmode, K1, `peerbench.central.plasmode.simulate_plasmode` with the scale-matched τ0² = 0.0137;
  - planted hospital rotated over all 9, OR ∈ {1.2, 1.4}, R = 900 per OR;
  - report power at the alert threshold, overall and by size tercile.
- **Degeneracy rule (fixed now).** If G0 flags 0 hospitals (alert) in **all four** KPIs:
  - flag-based conclusions (c1, c5) remain in 𝒞;
  - but every "flag" result in T2 (secondary conclusion fidelity) is labelled uninformative;
  - T2 conclusion fidelity is then judged on |Δlog O/E|, rank ρ and SR only.

  T1 is not affected, because its fidelity is reproduction of whatever G0 concludes.

### 1.6 Reference conclusion set 𝒞 (what "benchmarking conclusions" means)

Per KPI K and hospital h (34 hospital-KPI pairs: 9 + 9 + 8 + 8), plus one partition:

| ID | conclusion | definition in G0 | count |
| --- | --- | --- | --- |
| c1 | O/E alert flag | 3-level flag on the full period 2014–2021 (§1.4) | 34 |
| c2 | SR flag | 3-level flag of SR_h against the national SR: z = (SR_h − SR_nat)/se(SR_h), with 1.96 cut-offs; se from prev §4.2 | 34 |
| c3 | rank tertile | §1.4 | 34 |
| c4 | peer partition | k = 3 labels, up to label permutation | 1 |
| c5 | direction of change | sign of O/E(W2) − O/E(W1), with W1 = 2014–2017 and W2 = 2018–2021; only hospitals present in both windows (7 of 9: not H1 or H2); "no change" if \|Δ\| < 0.01 | 7 + 7 + 6 + 6 = 26 |
| c6 | driving Robson stratum | argmax_s \|(n_{h,s}/n_h)(r_{h,s} − r_{nat,s})\| over G6 strata, i.e. the stratum contributing most to the hospital's deviation from the national rate | 34 |

Total \|𝒞\| = 163.

**Reproduction rule (applied to every release).** An analyst holding only the release maps released quantities to each conclusion by a fixed function (implemented in `conclusions.py`):
- A conclusion is **reproduced** if the mapped value equals G0's.
- It is **wrong** if it is released or derivable but differs.
- It is **not preserved** if it cannot be derived. A suppressed output counts as not preserved, never as missing-at-random.
- For c6 under a coarsened stratification, the conclusion is reproduced iff the released driving group contains G0's driving stratum.

**Metrics:**
- recall = reproduced / \|𝒞\|;
- error = wrong / \|𝒞\|;
- per conclusion type and per KPI.

---

## 2. T1: output tier (core experiment)

### 2.1 Fine-cell model (the attacker's unknowns)

The joint table x_{h,t,s,m,o} ≥ 0 (integers), with:
- hospital h (9);
- year t (2014–2021);
- R7 stratum s (7: {1+2, 3+4, 5, 6, 7, 9, 10});
- delivery mode m (spontaneous vaginal, instrumental vaginal, CS);
- onset o (spontaneous, induced, no labour, not recorded).

Hospital-years outside coverage are structural zeros and are public. That leaves at most 9 × 8 × 7 × 3 × 4 = 6,048 variables.

Every KPI count is a linear form in x:
- K1: n = Σ_{m,o} x, O = Σ_o x_{m=CS};
- K2: n = Σ_{m≠CS, o} x, O = Σ_o x_{m=IV};
- K3: n = Σ_{m, o≠NR} x, O = Σ_m x_{o=ind};
- K4: n as K3, O = x_{m=CS, o=none}.

H6 has o = NR for every record; this is public.

**Sensitive quantities.** For every released-table cell (h or national or peer reference) × period × stratum × KPI: its n, O and n − O. A quantity is **sensitive** if its true value is in 1–9.

### 2.2 The standard benchmarking report: output set S0 (unprotected)

The report is what a benchmarking programme publishes today [cite: spiegelhalter_funnel_2005; spiegelhalter_regulation_2012; who_robson_2017].

| table | rows | released per cell |
| --- | --- | --- |
| Tab-A hospital | h × period × KPI | n, O, E (1 dp), crude rate (% 1 dp), O/E (2 dp), Byar 95 % CI (2 dp), z (2 dp), alert / alarm flags, exact rank |
| Tab-B Robson by hospital | h × period × R7 × KPI | n_s, O_s, rate (% 1 dp), group size (% of n_h, 1 dp), contribution to the hospital rate (pp, 1 dp) |
| Tab-C Robson national | period × R7 × KPI | as Tab-B |
| Tab-D peer reference | h × period × R7 × KPI | pooled n, O and rate of P(h); Global reference (national minus h) |
| Tab-E standardised | h × period × KPI | SR (% 1 dp), 95 % CI |
| Tab-F structure | once per report | k = 3 partition labels, τ̂²_DL (3 significant digits), funnel limit curves on a fixed E-grid |

**Release schedule (defines A3).**
- Annual reports R_Y for Y = 2016, …, 2021.
- R_Y contains the yearly tables for year Y and the cumulative tables for 2014–Y. R_2016 also contains the yearly tables for 2014 and 2015.
- A0 holds R_2021 only. A3 holds R_2016 to R_2021.

### 2.3 Output specifications compared

**S0, unprotected:** reference only, never recommended.

**S1, rules-based SDC as practised in TREs (primary comparator)** [cite: griffiths_sdc_handbook_2019; brandt_guidelines_2010; ritchie_sacro_guide_2023; green_acro_2021; preen_multi-language_2025; eurostat_sdc_2024]. A simulated output checker applies these rules to each report in release order, table by table:

- **R1 threshold.** Every released count must be ≥ 10: n, O and n − O of each cell. The n − O condition is the class-disclosure check ("zero or all units have the attribute").
  - If a cell fails, it is primary-suppressed, together with every statistic derived only from it (rate, size %, contribution, O/E, CI, z, flags).
  - Threshold 10 matches the ACRO default `safe_threshold: 10`, with `zeros_are_disclosive: True` (ACRO `default.yaml`, checked 2026-12-10) [cite: green_acro_2021; acro_default_config]. ACRO checks every cell of a frequency table; a hospital × stratum × outcome table has an O cell and an n − O cell, so the n − O condition is what ACRO applies to such a table, not an extra rule. The SDAP handbook's own wording on the threshold could not be retrieved **[unverified]**; the citation to it is for the general practice only.
- **R2 dominance** on magnitude cells (E, a sum of contributions in (0, 1)):
  - nk-rule with n = 2, k = 90 %;
  - p %-rule with p = 10 %.

  These are the ACRO defaults `safe_nk_n: 2`, `safe_nk_k: 0.90` and `safe_pratio_p: 0.10` (checked 2026-12-10). Predicted a priori never to trigger: all cells reaching R2 have n ≥ 10 and contributions ≤ 1.
- **R3 secondary suppression.** In each table with released margins, any row (a hospital-period across strata) or column (a stratum across hospitals, whose margin is the national cell) with exactly one suppressed cell gets a second suppression: the unsuppressed cell with the smallest n in that row or column. Iterate to a fixpoint. Rows and columns are checked within a table only, not across tables, as checkers do per request.
- **R4 rounding.** Counts ≥ 10 are exact (common TRE practice). Rates are 1 dp %, ratios 2 dp, E 1 dp.
- **R5 differencing check, pairwise.** Before release, for every pair (new table, already released table) related by nesting, compute the cell-wise difference of released counts.
  - Nesting relations: cumulative 2014–Y vs 2014–(Y−1); yearly vs cumulative; hospital vs national; hospital vs peer reference; hospital vs Global reference; K4 ⊂ K1; the K3/K4 denominator ⊂ the K1 denominator; the K2 denominator = n_K1 − O_K1.
  - If any difference is in 1–9, suppress the new cell responsible and re-run R3.

**S2, structurally safe design (the proposal; every rule fixed now).** Design principle: release only contrast-level quantities whose per-patient influence is small; never release counts, peer-pooled values or overlapping ad-hoc periods; coarsen strata so that every released rate rests on ≥ 10 in numerator and complement.

- **D-a windows.**
  - Fixed, pre-declared windows: W1 = 2014–2017, released at the end of 2017; W2 = 2018–2021 and Wall = 2014–2021, released at the end of 2021.
  - No yearly, rolling or cumulative-to-date releases. Wall = W1 ∪ W2 is the only nesting; T1 tests it.
  - A hospital enters a window only if it has data in it. H1 and H2 appear in W2 and Wall only; for them, W2 = Wall.
- **D-b per hospital × window × KPI:**
  - n rounded to the nearest 10;
  - O/E (2 dp);
  - alert and alarm flags;
  - rank tertile;
  - SR (% 1 dp);
  - the funnel limits at the hospital's rounded n (2 dp).

  Not released: O, E, CIs, z, exact ranks.
- **D-c Robson, coarsened to R4** = {1+2, 3+4, 5, 6+7+9+10}. Per hospital × window × KPI × group: group size (% of n_h, 1 dp) and rate (% 1 dp).
  - **Merge rule:** if n, O or n − O of a group is < 10, merge along the fixed tree {6+7+9+10} → {5} and {3+4} → {1+2}. If a merged group still fails, release only the hospital-level line.
  - Merges are shown as "merged". This reveals no more than a "<10" mark.
- **D-d national reference** per window × KPI × R4 group: size % and rate % (1 dp).
- **D-e structure:**
  - the k = 3 partition labels, released once, as in prev Amendment A; their disclosure is covered by the measured radius r_h ≥ 24;
  - τ̂²_DL to 2 significant digits.

  No peer-pooled or Global-reference values.

**Secondary variants (reported, not in the primary criteria):**
- **S1-audit, best case within the rules paradigm.** S1 plus iterative audit-driven suppression: run the §2.5 ILP audit under A3h. While any sensitive quantity is exactly disclosed (width 0) or class-disclosed, suppress, in the table that contributes the binding constraint, the unsuppressed cell with the smallest n. Re-audit. Stop at zero disclosures or after 50 rounds.

  This is a greedy heuristic, not optimal cell suppression. It answers: what does safety cost when it is obtained by suppression?
- **S2c, S2 with cell-key perturbation (A1 hardening).**
  - Every count underlying an S2 statistic gets deterministic cell-key noise before the statistics are computed: n_{h,W,g}, O_{h,W,g}, and the hospital-level n and O per window [cite: eurostat_sdc_2024 for the cell-key method in general]. The record-key range and the perturbation table below are this study's own a-priori choices, not Eurostat parameters.
  - Record keys: RK_i ~ U{0, …, 255}, secret and drawn once. Cell key = (Σ RK_i) mod 256.
  - Perturbation table, a priori and the same for all counts ≥ 1: d ∈ {−2, −1, 0, +1, +2} with probabilities {0.1, 0.2, 0.4, 0.2, 0.1}. The noise is unbiased with variance 1.2.
  - Perturbed counts are clipped at 0. Flags and ranks are recomputed from the perturbed X with the CRN bootstrap draws.

### 2.4 Benchmarking-specific attack channels (enumerated a priori)

All channels enter the attack as linear constraints on x (§2.5).

1. **Leave-one-out peer references.**
   - In a group {a, b, c}, the references are b+c, a+c and a+b. This 3 × 3 system is invertible, so every member's stratum cells follow, including suppressed ones.
   - Global references give each hospital's cell as national − reference.
   - R5 (pairwise) cannot see the three-table solution.
2. **Nested KPIs.**
   - K4 ⊂ K1 (pre-labour CS is CS).
   - The K2 denominator is n − O_K1.
   - K3 and K4 share the onset denominator.
   - n_K1 − n_K3 is the number of records without recorded onset.
3. **Derived-statistic inversion.**
   - A Byar CI rounded to 2 dp, given E, admits only a short integer interval for O.
   - O/E (2 dp) with E (1 dp) does the same; so does a rate with n.
   - Group size % constrains n_s; contribution % constrains O_s.
   - Implementation: enumerate the integers O ∈ [0, n] consistent with each rounded value, and add the resulting [O_lo, O_hi] as a constraint.
   - z and flags are not used. This is declared, so the attack is a lower bound.
4. **Years and windows.**
   - Cumulative minus previous cumulative gives a year.
   - A hospital with two years (H2), or a single year in a report (H6 in 2021, where the national year table equals H6), makes yearly and cumulative or national tables coincide or differ by one year.
5. **Small strata.** R7 group 9 has 59 records in total (prev §4.2, checked). With non-CS (or CS) complements, these produce sensitive cells in most hospital-years.
6. **Public n_{h,t}.** Each hospital-year total is known exactly.

### 2.5 Attacks and metrics

**Reconstruction / feasibility audit (A0, A0h, A3, A3h).**
- **Constraints:** all released numbers in the adversary's reports (§2.4), the public n_{h,t}, x ≥ 0 integer, plus own fine cells for the "h" variants.
- **Audit:** for each suppressed sensitive quantity q (a linear form in x), solve min q and max q with `scipy.optimize.milp` (HiGHS).
  - Solve the LP relaxation first. If ⌈LP min⌉ = ⌊LP max⌋, the quantity is determined; otherwise solve the ILP. Time limit 60 s per solve.
  - A timeout is recorded as "not determined", so the attack is a lower bound. Report the number of timeouts.

**Metrics** (aggregates only; cell identities never written):
- **M1 exact disclosure:** sensitive quantities with min = max. Report the count, and the patients in them as a share of all patients. The patients in exactly disclosed cells of size 1 are reported separately as the **residual unique-record disclosure**.
- **M2 near-exact:** sensitive quantities with max − min ≤ 2 (secondary).
- **M3 class disclosure:** cells with n ≥ 1 for which the attacker proves O = 0 or O = n. The KPI outcome of everyone in an identifiable group is disclosed. Report cells and patients.
- **Reconstruction rate:** the share of **all** suppressed quantities (sensitive or not) that are determined.
- **Channel attribution:** M1 recomputed with each channel of §2.4 removed in turn. This is descriptive; the drop is attributed to that channel.

**A1 determinacy (knows all but one record; secondary).**
- For each patient, flip the KPI outcome and recompute the release. The outcome is **determined** if any released value changes.
- Count-based outputs depend only on the patient's fine cell, so this is computed per fine cell, not per patient. E does not depend on y.
- Report the share of patients determined, per spec and KPI.
- For S2c, compute instead the exact likelihood ratio of the release under y vs 1 − y, marginal over the unknown record keys (the perturbation-table transition probabilities, multiplied over the independent cells containing the patient). Report the attack AUC over patients and TPR at FPR = 0.01.

**Fidelity** (all specs; vs G0): recall and error of 𝒞 (§1.6), and **completeness** = the share of S0 output values that are released.

### 2.6 Semi-synthetic replication (R-T1, secondary; needed because every ObsCare hospital has n ≥ 2,333)

- **Pool and hospitals:** the prev §5 pool and hospital sampler (`peerbench.semisynth`, imported unchanged). The new package rebuilds the pool in memory with year, mode and onset attached to each pool row.
- **Scenario:** REAL; H = 45; G = 3; heterogeneous n (300–6,000); R = 10 datasets.
- **Pipeline:** peers = true groups; risk model as in §1.2 with spec M2 fixed; years taken from the sampled rows.
- **Run:** S1 and S2 under A3 and A3h, with recipients the smallest, median and largest hospital.
- **Report:** M1, M3, the merge frequency in S2, and recall.
- Purpose: whether the S1 failure and S2 safety (P1, P2) hold when small hospitals exist. It enters no primary criterion. Its result is reported beside P1 and P2.

---

## 3. T2: synthetic tier

### 3.1 C1 schema and generators (all fitted inside the emulated SPE; outputs in memory or under `~/.cache/obscare-bench/spe/` only)

**Schema (raw level, NA as a level, so that curation decisions are testable).**
- year;
- maternal age (16–46, NA);
- GA at admission and at delivery (completed weeks 22–43, NA);
- `A_GESTA` (1–5+, NA);
- `A_PARA` raw (0–3+, NA);
- `CESARIANAS_ANTERIOR` raw (0–2+, NA);
- presentation (3 levels, NA);
- onset (4 levels);
- delivery mode (3 levels);
- the presence flags `hta_any`, `dm_any`, smoking, cardiac, RPM, respiratory, haematological, `ALCOOL`, `CEREBRAL`, `ESTUPEFACIENTES` (0/1);
- BMI (bins < 18.5, 18.5–25, 25–30, 30–35, 35–40, ≥ 40, NA);
- `PESO_INICIAL` (bins < 50, 50–59, 60–69, 70–79, 80–89, 90–99, ≥ 100 kg, NA);
- `TIPO_GRAVIDEZ` (spontaneous / ART / NA);
- `VIGIADA` (Sim / Não / NA);
- `NUMERO_CONSULTAS_PRE_NATAL` (0, 1–3, 4–6, 7–9, 10+, NA).

That is 25 columns, covering all 21 curation candidates of prev `table2_feature_curation.csv` plus year, onset and mode. Hospital is not a column: every generator is fitted **separately per hospital** and samples exactly n_h records. This preserves the per-hospital structure benchmarking needs and gives parallel composition for DP.

**Generators:**
- **G-IM, independent marginals.** Each column is sampled from its per-hospital empirical marginal. Negative control: all dependence is lost.
- **G-CART, sequential CART, non-DP (synthpop-style; PI decision 2026-12-10).** It is implemented in-house with scikit-learn, with no new dependency. CART is the established synthesiser in official statistics and TREs [cite: nowok_synthpop_2016; raab_four_2025], and the most robust statistical generator for utility in a recent benchmark [cite: miletic_utility_2025]. That benchmark used public tabular datasets, not obstetric data.
  - **Visit sequence, fixed a priori:** year, age, `A_GESTA`, `A_PARA`, `CESARIANAS_ANTERIOR`, GA at admission, GA at delivery, presentation, `TIPO_GRAVIDEZ`, `VIGIADA`, `NUMERO_CONSULTAS_PRE_NATAL`, BMI, `PESO_INICIAL`, the ten flags in the order listed above, onset, delivery mode. Outcomes come last, so they are conditioned on all case-mix variables.
  - **First variable:** year is drawn from its per-hospital empirical marginal.
  - **Each later variable j:** fit a CART on the variables before j, with NA as its own level and categorical predictors integer-coded.
    - Use `DecisionTreeClassifier` for categorical or binned variables and `DecisionTreeRegressor` for age and GA.
    - Settings: `min_samples_leaf = 5`, no depth limit, `ccp_alpha = 0`, `random_state` from §7.3. This mirrors synthpop's `syn.cart` defaults of minbucket = 5 and cp = 1e-8; rpart's cp has no exact scikit-learn equivalent, so this is close but not identical.
    - **Sampling:** each synthetic row is sent down the tree using its already synthesised predictors. Its value is copied from a donor drawn uniformly at random from the training records in that leaf, as in `syn.cart`. Synthesis is non-proper (no bootstrap), as in the synthpop default.
  - **Smoothing:** none. synthpop's default is no smoothing (`smoothing = ""`), and age and GA are integer-valued. Smoothing (`"density"`) is not used.
  - This leaf-donor mechanism copies observed values, so it carries real records' combinations into C1. It is why CART is expected to be close to the data, and is the basis of the P5/P6 predictions.
- **G-MST, DP.** In-house MST-style generator [cite: mckenna_winning_2021; mckenna_aim_2022], per hospital, ρ-zCDP:
  1. **Public coarsened domain.** Age in 3-year bins. GA in {22–27, 28–31, 32–33, 34–36, 37, 38, 39, 40, 41, 42–43}, so the preterm boundary is preserved. Values are drawn uniformly within the bin at sampling.
  2. One third of ρ: all d 1-way marginals with Gaussian noise. As in the reference implementation (private-pgm `mechanisms/mst.py`, checked 2026-12-10), neighbouring is add/remove (L2 sensitivity 1 per marginal). The noise is σ = √(3/(2ρ)) shared across the measured marginals with weights normalised to unit L2 norm, so each marginal gets standard deviation σ√d.
  3. One third of ρ: d − 1 edges selected by the exponential mechanism with sensitivity 1 and ε_step = √(8(ρ/3)/(d − 1)) per step, Kruskal-style (no cycles). The score of a pair (a, b) is the L1 distance between the 2-way marginal implied by the noisy 1-way measurements (their independence product) and the true 2-way marginal, as in `mst.py`. Unlike `mst.py`, which re-estimates the model with Private-PGM, it is not updated after each selection.
  4. One third of ρ: the selected 2-way marginals with Gaussian noise, as in step 2.
  5. Post-processing: clip negatives, normalise each edge table per parent value, forward-sample along the tree from a fixed root (delivery mode); fall back to the child's noisy 1-way where a parent row sums to ≤ 0.
  6. **Declared deviations from MST:** no Private-PGM consistency step (`mbi` is not installed, and a tree allows exact forward sampling); no data-dependent domain compression (`compress_domain`), replaced by the public coarsening of step 1. Sampling exactly n_h records uses n_h, which is public background (§0.4).
  7. **Budget, fixed a priori:** ε = 1 per patient, δ = 1e-6, so ρ = 0.0175 (ε = ρ + 2√(ρ ln(1/δ)) ≈ 1.00) by the conversion ε = ρ + 2√(ρ ln(1/δ)) [cite: bun_concentrated_2016]. ρ is the largest value with ε ≤ 1.000, about 0.01747. private-pgm's `cdp_rho` uses a tighter conversion, so ours is conservative. Patients are disjoint across hospitals, so the per-hospital ρ is the per-patient ρ (parallel composition).
  8. **Diagnostic arm G-MST∞** (no noise, same coarsening and tree class). It separates the DP noise from the model class. It is not a candidate for release.
  9. **Public constants** (domain, bins, root) are fixed here and are data-independent.

**Draws:** R = 50 synthetic datasets per generator (and for G-MST∞), seeded (§7.3).

### 3.2 Pipeline decisions (each a finite option set with a deterministic rule)

Every decision is computed by the same function on real and synthetic data. All raw-to-Core recoding (prev §1.3) is fixed, not a decision.

| ID | decision | options | rule (fixed now) | agreement in a run |
| --- | --- | --- | --- | --- |
| D1 | feature tiers and residual-missingness method | tier ∈ {Core, flag tier, Extended, Excluded} for each of the 21 candidate variables of prev `table2_feature_curation.csv`, plus hot-deck vs MI per tier | prev §1.2 C4: max-per-hospital missingness ≤ 0.05 → Core; ≤ 0.50 → Extended; presence flags with prevalence ≥ 1 % and max/min ratio ≤ 2.0 → flag tier; else Excluded. Hot-deck if max missing ≤ 0.05 in the tier, else MI (prev §1.5) | identical tier vector and method |
| D2 | peer partition | all min-size-2 partitions of the hospitals into 3 groups | E-PAM on Core, k = 3 (prev §3.1) | identical partition (⇔ ARI ≥ 0.8 at H = 9, prev T10) |
| D2s | k (secondary) | {2, 3, 4} | silhouette argmax (prev §3.2) | equal k |
| D3 | risk-model specification per KPI | M1 = splines + one-hots, no interactions; M2 = prev §4.3 design; M3 = M2 + `hta_any`, `dm_any`, smoking, cardiac | lowest pooled 5-fold CV log-loss (folds stratified hospital × outcome, fixed seed); then the simplest model within 0.001 nats/patient of the minimum | identical choice for all four KPIs |
| D4 | which outputs pass SDC | pass / fail of S1 rule R1 for every Tab-B cell (hospital × year × R7 × KPI) of R_2016–R_2021 | §2.3 R1 | Cohen's κ (synthetic vs real pattern) ≥ 0.80 |
| D4s | S2 merges (secondary) | the set of merges under D-c | §2.3 D-c | identical set |
| D5s | overdispersion present (secondary) | τ̂²_DL > 0, per KPI | §1.4 | identical 4-vector |

**Run modes.**
- **Isolated (primary):** each decision is evaluated with its upstream decisions fixed at the real-data values. This attributes failures to the decision itself.
- **Chained (secondary):** each decision uses the synthetic run's own upstream decisions, which is the realistic workflow.

**A-priori notes** (from aggregates already seen; not tuning):
- **D2s is uninformative on ObsCare.** The silhouettes for k = 2, 3, 4 differ by at most 0.0011 (prev `table4b`). D2s is reported, not judged.
- **D1 depends only on per-hospital marginals of missingness and prevalence.** G-IM is therefore expected to pass it.
  - Borderline, from prev `table2_feature_curation.csv` (checked): the prevalence ratios are `CEREBRAL` 1.96, smoking 1.80 and respiratory 2.27, against the 2.0 cut-off. Sampling noise can flip these, so D1's bootstrap ceiling may fall below 1.
- **G-CART conditions each outcome on all case-mix variables through donor leaves.** It should reproduce the risk structure behind D3, and most of the D4 small-cell pattern, better than G-IM or G-MST, whose trees carry only pairwise dependence. D2 depends on the joint case-mix distribution per hospital, which G-CART approximates closely. G-CART is therefore the generator most likely to pass P4.
- **D4 false passes.** For D4, a "false pass" (a cell the synthetic run predicts to pass but the real run suppresses) costs only an extra output-checking iteration, not a disclosure. Output checking always runs on the real outputs. Report false-pass and false-fail rates separately.

### 3.3 Real-data bootstrap ceiling

- B = 200 within-hospital patient-level bootstrap replicates of the real data (same n_h), in memory. All decisions are recomputed, with the same isolated mode.
- **A_boot(d)** = the share of replicates whose decision equals the real one. A synthetic dataset is a draw from an estimate of the population, so it cannot be expected to agree better than a fresh sample.
- **Eligibility (fixed now).** A decision with A_boot < 0.5 is declared "unstable on real data". It is excluded from the composite and reported as a finding about the pipeline, not about the generator.
- **Composite:** A_boot(comp) and A_g(comp) are the shares of runs in which **all eligible** primary decisions (D1–D4) agree.

### 3.4 Secondary: conclusion fidelity of C1

- Run G0 (real decisions, isolated) on each synthetic dataset. Compute recall of 𝒞 (§1.6), |Δlog O/E|, ΔSR and rank ρ against G0.
- **Interpretation, fixed now:**
  - **High conclusion fidelity** of a released C1 means that C1 already carries the benchmark. That is a disclosure-relevant finding for hospitals, because it publishes the conclusions before output checking.
  - **Low conclusion fidelity** supports the thesis that conclusions must come through C2.

### 3.5 C1 disclosure (each generator)

**Membership inference (MIA), targeted, knows all but one record** (in the spirit of TAPAS) [cite: houssiau_tapas_2022; meeus_achilles_2024; stadler_synthetic_2022].
- **Hospitals:** H2 (smallest, n = 2,333), H9 (median, 7,626), H3 (largest, 16,115).
- **Targets per hospital:**
  - 10 random targets;
  - 10 vulnerable targets: the top 10 by mean Gower distance to the 5 nearest other records in the hospital, on the C1 schema [cite: meeus_achilles_2024].
- **Game:**
  - D_in = D_h.
  - D_out = D_h with the target replaced by a random record from another hospital, so n_h is unchanged.
  - Fit the generator afresh on D_in or D_out (for G-CART, all trees are refitted; for G-MST, edge selection is rerun); sample n_h records.
  - 100 in + 100 out per target.
- **Statistics:**
  - (a) the number of synthetic records equal to the target on the full key;
  - (b) the negative Gower distance to the closest synthetic record (DCR).
- **Report** per target: AUC (ties averaged) and TPR at FPR = 0.01, with Clopper-Pearson bounds (`sharing.disclosure.attack_metrics`). Summarise by mean and max over targets, per target type and hospital.
- **Primary MIA value per generator:** the maximum over the three hospitals of the mean AUC over the vulnerable targets, taking the stronger of (a) and (b).
- For G-MST, also quote the bound AUC ≤ e^ε/(1 + e^ε) = 0.731. This bound is for pure ε-DP; with δ = 1e-6, quote it as approximate.

**Attribute inference (individual-level, not population-level)** [cite: stadler_synthetic_2022; muthu_selva_annamalai_linear_2024].
- Split each hospital's records 50/50 at random into members A and non-members B. Fit the generator on A and sample.
- The attacker knows a target's non-outcome columns and predicts CS (K1) by:
  - a 10-nearest-neighbour vote in the synthetic data (Gower);
  - a logistic M2 model fitted on the synthetic data.
- **Advantage** = AUC on targets in A − AUC on targets in B, for the stronger predictor.

**Reproduction of real uniques (secondary).** The share of real records unique on the full key within their hospital that appear verbatim in the synthetic data [cite: el_emam_evaluating_2020].

---

## 4. T3: cross-channel attack (one experiment)

### 4.1 Targets and setting

- **Targets:** every hospital × year × R7 × KPI cell whose true O or n − O is in 1–9. The same target set is used for every attacker and spec.
- **Adversary:** A3 (all reports + public n_{h,t}) for C2, plus one C1 dataset per run.
- **Draws:** R = 50 per generator.
- **Specs:** S1 and S2.

### 4.2 Three attackers with the same metric

Each attacker produces a point estimate Ô and n̂ for every target cell:
- **C2 alone:** the ILP of §2.5, minimising the L1 distance to a non-informative prior (iterative proportional fitting of the released margins to the fine grid).
- **C1 alone:** the synthetic count in the cell, scaled by n_{h,t}/n^syn_{h,t} and rounded.
- **C1 + C2:** the same ILP, minimising the L1 distance to the C1-alone estimate subject to all C2 constraints.

L1 objectives use auxiliary variables (linear). Same solver and time limits as §2.5.

### 4.3 Metrics

- **ρ_c** = the share of target cells whose Ô (and, separately, n̂) is exactly correct, for attacker c ∈ {C1, C2, C1+C2}.
- **MAE** of Ô.
- **Class-claim precision:** among the cells where the attacker claims O = 0 or O = n, the share that is true.
- **Amplification Δ** = ρ_{C1+C2} − max(ρ_{C1}, ρ_{C2}), per generator and spec. The 95 % percentile interval is taken over the R = 50 C1 draws.

**Secondary experiment T3b (C2 confirms synthetic records).** The attacker labels a synthetic record "confirmed" if C1 + C2 pins its cell to n = 1. Report the precision of the claim "this synthetic record's full key equals the real patient's", computed inside the SPE, against C1-alone claims (records unique in their synthetic cell).

---

## 5. Data scope: ObsCare, generator and UCI

- **ObsCare:** everything in T0–T3.
- **Semi-synthetic generator:** used only where ObsCare cannot answer.
  - R-T1 (§2.6): T1 with small hospitals.
  - The W0 calibration (already done, at H = 9–45) is cited and not re-run.
  - T2 is not replicated. Decision transfer is a property of the real data's joint structure, and the generator is itself a resample of ObsCare, which would make the replication circular.
- **UCI Heart (4 centres):** excluded. With H = 4 there are no peer groups of size ≥ 2 at k = 3, τ² cannot be estimated, and there are no years or KPIs comparable to the report of §2.2. Its absence is stated as a limitation.

---

## 6. Pre-specified criteria, decision rules and freeze

### 6.1 Primary criteria

| ID | question | data / arm | decision rule | prediction (a priori) |
| --- | --- | --- | --- | --- |
| **P1** | Do rules-based SDC leave residual disclosure in a benchmarking report? | ObsCare, S1, adversary A3 | **"S1 insufficient" holds** iff M1 ≥ 1 **or** M3 ≥ 1 (any exact or class disclosure of a sensitive quantity) | holds; M1 in the tens of quantities, mostly via channels 1, 3 and 4. *Predictable* from prev F3, but the channels are new |
| **P2** | Is the proposed spec S2 safe? | ObsCare, S2, adversaries A0, A0h (all 9), A3, A3h (all 9) and A2 (T3) | passes iff (i) M1 = 0 and M3 = 0 under every listed adversary; **and** (ii) no sensitive quantity has width ≤ 2; **and** (iii) T3 amplification under S2, Δ < 0.05 for every generator (point estimate) | passes. (i) and (ii) are *predictable by design* (no counts, coarse strata); the informative parts are the Wall nesting and (iii) |
| **P3** | Does S2 preserve the benchmarking conclusions? | ObsCare, S2 vs G0 | passes iff recall(𝒞) ≥ 0.95 **and** zero wrong conclusions in c1–c3 for every KPI | passes. c1–c4 are reproduced by construction (computed in the SPE); the test is c5 (rounding of O/E to 2 dp) and c6 (R4 coarsening) |
| **P4** | Do pipeline decisions transfer from a synthetic extract? | ObsCare, each generator, isolated mode | for generator g, passes iff A_g(comp) ≥ 0.80 × A_boot(comp) over the eligible primary decisions D1–D4 | G-IM fails (V1); G-MST fails on D2/D3. **G-CART passes**, with low confidence; D1 transfers for every generator |
| **P5** | Is the synthetic extract disclosure-safe? | ObsCare, each generator | passes iff the primary MIA value (§3.5) is ≤ 0.60 **and** the attribute-inference advantage is ≤ 0.05 | G-IM passes; G-MST (ε = 1) passes; **G-CART fails** (vulnerable-target AUC 0.70–0.95 for the count statistic; random targets 0.50–0.60; attribute advantage 0.00–0.05). Reasoning below |
| **P6** | Does holding C1 + C2 disclose more than either alone? | ObsCare, S1, generator G-CART | **amplification holds** iff Δ ≥ 0.05 and the lower 95 % bound is > 0 | holds for G-CART (Δ 0.05–0.25); G-MST and G-IM near 0 (reported) |

**Joint reading (fixed now).** "C1 is fit for decision-making" iff at least one generator passes both P4 and P5.
- **Predicted:** none does. G-CART is the only generator predicted to pass P4, and it is predicted to fail P5. The recommendation is then that C1 is for code development only, and that every pipeline decision is written as a rule executed inside the SPE.

**Reasoning for the G-CART predictions (a priori, stated before any T2 run):**
1. *Copying.* Every synthetic value is a donor's observed value from a leaf of ≥ 5 records. When the target is in a leaf with few look-alikes, its combination is reproduced with high probability under D_in and rarely under D_out. The count statistic (a) then separates in from out.
2. *Vulnerable targets.* Records far from their neighbours (§3.5) are the ones whose leaves are most target-specific. Prediction: vulnerable-target AUC 0.70–0.95 and TPR@0.01 well above 0.01. Random targets sit in large leaves and should stay near 0.5.
3. *Attribute inference.* The outcome is the last variable, so it is drawn from donors that share the target's case-mix leaf. Member advantage is expected to be small but positive (0.00–0.05). P5 is predicted to fail on MIA, not on attribute advantage.
4. *P6.* G-CART reproduces hospital × year × Robson × outcome counts closely (all those variables precede the outcome in the sequence), so C1 gives the C2 integer program a prior near the truth in exactly the small cells that S1 suppresses. Predicted Δ is 0.05–0.25. This is larger than the earlier Bayesian-network prediction, because each outcome is conditioned on the full case-mix.
5. *Uncertainty.* `min_samples_leaf = 5` limits pure copying. If leaves are typically large, both the P4 pass and the P5/P6 failures weaken together. That trade-off is the finding either way.

**Recommended spec (rule fixed now).**
- S2, if P2 and P3 pass.
- If P2 fails, S2 is amended only by a dated post hoc amendment (§6.6). The paper reports the failure as found.
- If P3 fails, the paper reports which conclusion types are lost.

### 6.2 Validity checks (must hold for the primary criteria to be interpretable)

- **V1, negative control.** G-IM must fail P4. If G-IM passes, the decisions are insensitive to the data's joint structure: P4 is declared uninformative and the paper says so.
- **V2, known-answer tests.** All tests of §7.5 pass before any ObsCare run.
- **V3, G0 reproduction.** With S0 and the real data, the conclusion reproduction function returns recall = 1 and error = 0.
- **V4, ILP soundness.** On S0 (everything released), every quantity is determined. On a fixture with planted secondary suppression, widths match the hand-computed values.

### 6.3 Secondary outcomes (reported, no pass/fail)

- S1-audit: its completeness and recall (the cost of safety by suppression).
- S2c: A1 AUC, recall and error.
- A1 determinacy under S1 and S2.
- R-T1.
- D2s, D4s, D5s and chained mode.
- T2 conclusion fidelity (§3.4).
- Reproduction of uniques; T3b.
- G0-LOHO; T0.

### 6.4 Justification of thresholds

- **P1, "any disclosure".** Output checking aims at zero disclosive outputs. A single exact disclosure of a sensitive cell is a failure in TRE practice [cite: griffiths_sdc_handbook_2019; ritchie_principles_2015]. A rate threshold would legitimise some disclosure.
- **P2(ii), width ≤ 2.** Knowing a count to ±1 is practically equivalent to knowing it for counts below 10.
- **P2(iii) and P6, 0.05.** A 5-point rise in the exact-guess rate of small cells is the smallest effect we would report as material. With R = 50 draws and several hundred target cells, the percentile interval resolves it.
- **P3, recall ≥ 0.95 and zero wrong in c1–c3.**
  - A safe spec may drop some secondary detail. With \|𝒞\| = 163, it may leave up to 8 conclusions not preserved.
  - It must never publish a wrong flag, SR flag or rank band.
- **P4, ratio ≥ 0.80.** A synthetic extract may lose at most a fifth of the decision stability that real data itself has. A ratio, not an absolute level, because some decisions are unstable on real data (§3.3).
- **P5, AUC ≤ 0.60.**
  - Continues prev §15.7 (0.60 is below the 0.642 reached by the local DP table at ε = 1).
  - Advantage ≤ 0.05 matches the P6 materiality level.
  - For G-MST at ε = 1, AUC ≤ 0.60 is empirical, not guaranteed (the bound is 0.731), and the paper must say so.

### 6.5 What failure means

- **P1 fails** (no disclosure under S1). Standard TRE rules suffice for this report on this cohort. The paper reports this as the main T1 finding: S2 is then justified only by fidelity or simplicity, and R-T1 is used to test whether the result holds with small hospitals.
- **P2 fails.** The structural design leaks through the identified channel (reported from the channel attribution). No safe spec is claimed. The fix goes to a dated amendment and is reported as post hoc.
- **P3 fails.** Safety costs conclusions. The paper reports which types (c5 or c6) and recommends finer windows or strata only where R-T1 and P2 allow it.
- **P4 passes for some generator.** Synthetic development can carry decisions. If that generator also passes P5, C1 can support decisions before the permit; this would contradict our prediction.
- **P4 fails for all generators.** Decisions on joint structure (peers, model specification) must be pre-specified as rules and executed in the SPE. C1 serves code development only.
- **P5 fails for G-CART.** The TRE-standard non-DP generator is not a safe C1 without further disclosure control, consistent with `stadler_synthetic_2022`. If G-CART passes P4, the paper reports the utility–disclosure trade-off explicitly.
- **P6 holds.** The two channels must be assessed jointly. An output checker who ignores the C1 extract under-estimates risk.
- **P6 fails.** C1 adds nothing to C2 under S1 at this resolution, and the channels can be checked separately.

### 6.6 Freeze and amendments (binding)

1. **Before any run that touches ObsCare,** the coder:
   - copies this file verbatim to `ehds-spe-2026-12-10/code/results/PREREG_ehds.md`;
   - writes its SHA-256, with a UTC timestamp, to `code/results/PREREG_ehds.sha256`;
   - every external fact was checked before this freeze (§10); items that could not be checked are labelled **[unverified]**.
2. **Hash check.** Every `run_t*.py` recomputes the hash of the frozen copy and refuses to run on a mismatch.
3. **Amendments.** Later changes go only into §9 "Amendments", dated and marked as made before or after any T-output was seen. Amended criteria are reported as post hoc, next to the originals.
4. **Criteria by code.** `make_paper.py` writes `criteria.json` by applying §6.1–6.2 literally, recording the branch taken. The paper reports those values.
5. **No tuning on ObsCare.** All constants in this document are fixed. If one must be set empirically, it is set on the R-T1 generator before any ObsCare T-run and recorded as an amendment.

### 6.7 A-priori feasibility notes (from published aggregates; not tuning)

- **H2** (n = 2,333, two years; K2 denominator 1,798, 560 instrumental, prev `tab1_cohort_kpis.csv`) has about 1,170 deliveries per year. R7 group 9 has 59 records nationally, so it is sensitive in every hospital-year. Sensitive Tab-B cells are also expected for the smaller groups 6 and 7 in most hospital-years; their per-hospital sizes are not in the previous round's aggregate files and are not quoted here.
- **S2 merges on ObsCare** are expected to be rare:
  - the smallest R4 group is expected to be 6+7+9+10, which pools every non-cephalic, preterm and transverse record;
  - the closest calls are expected for K2 within a single R4 group of H2, where vaginal births in a group may be only a few hundred.
  - These are expectations, not measurements; R-T1 tests merges at small n.

  Hence R-T1.
- **ILP size:** ≤ 6,048 integer variables and about 10⁴ constraints for A3. LP-first auditing should settle most quantities without branching.

---

## 7. Outputs, implementation and runtime

### 7.1 Main-paper outputs (generated by script into `code/results/paper/`)

**Figures (5):**
1. `fig1_workflow`: the EHDS SPE workflow with C1 and C2; where adversaries A0–A3 sit; where T1–T3 attack.
2. `fig2_t1_disclosure`: M1 and M3 (patients) by spec (S0, S1, S1-audit, S2, S2c) × adversary (A0, A0h, A3, A3h), with channel attribution for S1.
3. `fig3_t1_tradeoff`: recall(𝒞) against residual disclosure, per spec, plus A1 determinacy.
4. `fig4_t2_decisions`: per-decision agreement for G-IM, G-CART, G-MST and G-MST∞ against the bootstrap ceiling (points with 95 % intervals).
5. `fig5_c1_and_t3`: C1 MIA AUC by generator and target type (with the DP bound), and T3 exact-guess rates for C1, C2 and C1 + C2 under S1 and S2.

**Tables (4):**
1. `tab1_cohort_g0`: cohort and KPIs; G0 flags per KPI; τ̂²_DL; partition.
2. `tab2_output_spec`: **the disclosure-safe benchmarking output specification.** Each S2 element with what is released, the rule, the rationale, the attack channel it closes, and the S1 element it replaces. This is the paper's deliverable.
3. `tab3_t1_results`: spec × adversary: M1, M2, M3, reconstruction rate, completeness, recall and error.
4. `tab4_criteria`: P1–P6 and V1–V4 with value, rule, pass/fail and branch (from `criteria.json`).

**Supplement:** S1-audit detail, S2c, R-T1, D2s/D4s/D5s, chained mode, T2 conclusion fidelity, attribute inference, uniques, T3b, G0-LOHO, T0 power, ILP timeouts.

All files hold aggregates only. Counts < 10 are shown as "<10" (`peerbench.privacy_guard.safe_to_csv`). Hospitals appear as H1–H9. No file lists cell identities (hospital × year × stratum) of disclosed or sensitive cells.

### 7.2 Data rules (binding; restated)

1. ObsCare is read in place, in memory only, through `peerbench`. It is never copied.
2. **Synthetic ObsCare-derived data are patient-derived.** They are never written under OneDrive (any path containing `CloudStorage` or `OneDrive`). They live in memory, or under `~/.cache/obscare-bench/spe/` when caching is unavoidable. Every write goes through `peerbench.privacy_guard.assert_safe_path`.
3. Per-cell attack results (which cell was disclosed, with which value) are effectively patient-level. They stay in memory; only aggregate rates are written.
4. Only aggregates are written. Counts < 10 are shown as "<10". Pseudonyms H1–H9 only.
5. Nothing is sent to external services. No network calls during runs. Package installation is not a run.
6. Logs go to `~/.cache/obscare-bench/logs/` and contain shapes and aggregates only.

### 7.3 Seeds and config

- **Master seed** 20261210. Each stream is `np.random.SeedSequence([20261210, block, cell, rep])`, with blocks T0 = 0, T1 = 1, T2 = 2, T3 = 3, R-T1 = 4, bootstrap ceiling = 5, MIA = 6.
- **CRN bootstrap draws for the funnel:** `SeedSequence([20261210, 9, kpi, period])`.
- `code/config/default.yaml` holds every constant of this document. Its hash is stamped into `results/manifest.json`.

### 7.4 Package (new; `peerbench` and `w0_funnel` are imported, never modified)

```
ehds-spe-2026-12-10/code/
  config/default.yaml
  spebench/
    __init__.py          # sys.path setup as in w0_funnel/_common.py (PREV = ../../new-version-2026-12-09/code; W0 = ./w0_funnel)
    guard.py             # assert_no_onedrive(path); cache_dir(); wraps privacy_guard.safe_to_csv; refuses to write DataFrames with > 1000 rows
    prereg.py            # freeze(), check_hash() (as prev §15.0)
    session.py           # SPESession: loads ObsCare once in memory; exposes fine cells x, KPI maps, eta per KPI, peers
    g0.py                # run_g0(data, decisions) -> G0Result (X,E,V,W per hospital/period/KPI; O/E; flags via funnel_w0; SR; ranks; R7/G6 tables)
    conclusions.py       # conclusion_set(G0Result) -> C; reproduce(release, spec) -> (recall, error, by_type)
    outputs.py           # OutputItem(table, period, h, stratum, kpi, stat, value, rounding, linear_form); build_s0(G0Result, schedule)
    sdc_rules.py         # S1: threshold(), dominance_nk(), dominance_p(), secondary_suppress(), round_release(), differencing_check(); apply_s1(reports)
    ssd.py               # S2: build_s2(G0Result); r4_merge(); s2c_ckm(counts, rk, ptable)
    ilp.py               # constraints_from_release(items, public_n, own=None) -> (A, lb, ub); audit(q_forms, ...) -> intervals; scipy.optimize.milp, LP-first
    attacks.py           # m1_m2_m3(intervals, truth); channel_attribution(); a1_determinacy(); a1_ckm_llr()
    synth/
      schema.py          # C1 schema, domains, NA levels, public coarsening for MST
      im.py              # fit/sample independent marginals per hospital
      cart.py            # sequential CART (synthpop-style): fixed visit sequence, min_samples_leaf=5, leaf-donor sampling, no smoothing
      mst.py             # in-house MST-style zCDP generator (Gaussian, exp. mechanism, tree sampling); rho accounting
    decisions.py         # d1_tiers(), d2_partition(), d2s_k(), d3_model_choice(), d4_sdc_pattern(), d4s_merges(), d5s_tau()
    transfer.py          # bootstrap ceiling, agreement, composite, isolated/chained modes
    mia_synth.py         # targets (random/vulnerable), in/out game, count and DCR statistics, attribute inference, uniques
    crosschannel.py      # T3 attackers (C1, C2, C1+C2), metrics, T3b
    semisynth_ext.py     # R-T1: in-memory pool with year/mode/onset, wraps peerbench.semisynth samplers
  scripts/
    run_t0.py run_t1.py run_t2.py run_t3.py run_rt1.py make_paper.py
  tests/
  results/               # aggregates only
```

Reuse, do not duplicate:
- `peerbench`: `features`, `robson`, `riskmodel`, `clustering`, `distances.energy`, `central.kpi_release`, `central.plasmode`, `sharing.disclosure.attack_metrics`, `sharing.suppression`, `privacy_guard`, `runtime.save_table`;
- `w0_funnel.funnel_w0`: `z_contrast`, `flags_contrast_boot`, `z_contrast_batch`.

No new dependencies. numpy, scipy (≥ 1.9 for `milp`; the installed version is 1.18.1), pandas, scikit-learn and joblib are already in the venv `~/.venvs/peerbench`. ACRO, SACRO, `mbi` and synthpop are **not** installed and are not to be installed (see §8.2, decisions 1 and 2).

### 7.5 Tests with known answers (synthetic fixtures only; all must pass before any ObsCare run)

- **T-ILP1.** A 2 × 3 table with released margins and one suppressed cell gives an exact recovery (width 0). With secondary suppression, the width equals the hand-computed value.
- **T-ILP2.** Rate inversion: n = 20 with a released rate of 15.0 % gives O = 3 exactly. With 1 dp rounding and n = 200, it gives the correct integer interval.
- **T-ILP3.** Byar inversion: the CI computed from O = 5 and E = 7.3, rounded to 2 dp, recovers O ∈ an interval containing 5. Brute-force check over O ∈ [0, 50].
- **T-ILP4.** Peer-reference system: groups of 3 with only the three leave-one-out references released recover all three members' cells exactly.
- **T-ILP5.** Nested KPIs: K4 ⊂ K1 with K1 released and K4 suppressed gives the intervals expected by hand.
- **T-SDC1.** R1 to R5 on a hand-made two-year table give the documented suppression pattern, including a case R5 catches and a three-table case R5 misses (T-ILP4).
- **T-SSD1.** The R4 merge tree on a fixture with one small group gives the expected merges. S2 output contains no count field.
- **T-CKM1.** The perturbation table is unbiased with variance 1.2. The same cell key gives the same noise across tables. The A1 LR equals the hand-computed value at an edge (d = ±2).
- **T-CONC1.** On S0, recall = 1 and error = 0 (V3). Removing one Tab-B cell lowers c6 recall by the expected amount.
- **T-IM1.** On a 10⁶-row sample, G-IM marginals match within 3 MC SE.
- **T-CART1 (known answer).** Fixture: x ∈ {0, 1, 2} with 40 records each; y = 1 iff x = 2; z ~ Bernoulli(0.3) independent.
  - Synthetic y must equal 1 iff synthetic x = 2, in every row: the leaves are pure.
  - Every synthetic value must be an observed value (donor property).
  - Every fitted leaf must have ≥ 5 training records.
  - The x marginal matches within 3 MC SE.
  - Synthesis follows the declared visit sequence (asserted on the fitted object).
  - With `min_samples_leaf = 5` on a fixture with one isolated record, that record's full key is reproduced more often under D_in than D_out (the MIA signal exists).
- **T-MST1.** ρ accounting sums to ρ_total within 1e-12. The Gaussian σ per measurement matches √2 / √(2ρ_i). ε(ρ = 0.0175, δ = 1e-6) ∈ [0.99, 1.01].
- **T-MST2.** With ρ = ∞, MST forward sampling reproduces the tree model's 2-way tables (chi-square).
- **T-DEC1.** Decision functions on a fixture with planted missingness give the known tier vector. D3 on a fixture with a planted interaction selects M2. D2 on a fixture with three planted groups selects them.
- **T-MIA1.** A "generator" that copies its input gives AUC = 1 for the count statistic. G-IM on a target with a unique key gives AUC within 0.5 ± 3 MC SE.
- **T-T3-1.** With C1 equal to the truth, C1 + C2 exact-guess = 1. With C1 = 0, C1 + C2 = C2-alone.
- **T-GUARD1.** Writing a synthetic DataFrame under a path containing `OneDrive` raises. `safe_to_csv` replaces counts < 10 with "<10".
- **T-W0.** `funnel_w0.z_contrast` on the W0 fixture reproduces the W0 per-hospital values to 1e-10. It is imported, not copied.

### 7.6 Runtime (estimates; 12 of 15 cores, joblib; loading ObsCare takes about 52 s, measured in W0)

| block | work | estimate (wall-clock) |
| --- | --- | --- |
| T0 | G0 (4 KPIs, cross-fitted, B = 2,000 CRN funnel) + power (2 × 900 plasmode reps, O(n) each) | 10–15 min |
| T1 | build S0/S1/S1-audit/S2/S2c; ILP audit: about 10³ sensitive quantities × 2 solves × (A0, A3) + 9 recipients × (A0h, A3h); LP-first, ≤ 60 s cap | 1–3 h (S1-audit up to 50 audit rounds: + 1–2 h) |
| T2 decisions | (3 generators + MST∞) × 50 + 200 bootstrap ≈ 400 pipeline runs × about 2–3 min (D3 is 3 specs × 4 KPIs × 5 folds; risk models fitted on atom-weighted rows as in prev §13.5) | 1.5–3 h |
| T2 MIA | 3 generators × 3 hospitals × 20 targets × 200 fits; CART refits about 25 trees per fit, about 1–2 s; IM and MST < 0.5 s | 1–2 h |
| T2 attribute and uniques | 3 generators × 9 hospitals | < 10 min |
| T3 | 3 generators × 50 draws × 2 specs × 1 L1-ILP each, plus metrics | 0.5–1 h |
| R-T1 | 10 datasets × H = 45 × 2 specs × A3/A3h(3); larger ILPs (about 2.6 × 10⁴ variables) | 2–5 h |
| **Total** | | **about 7–15 h wall-clock** (ObsCare-touching parts about 5–9 h) |

If CART refitting in MIA exceeds 4 h, a dated pre-run amendment may reduce the number of in/out fits per target from 100 + 100 to 50 + 50. This widens the confidence intervals but does not weaken the attack.

---

## 8. Threats to validity and open decisions

### 8.1 Threats to validity

1. **Nine hospitals, one country, one EHR deployment.** The disclosure channels are structural, but their magnitude (M1, M3) depends on ObsCare's sizes and years. R-T1 addresses small hospitals. External validity to other countries' reports is argued, not shown. UCI is not usable (§5).
2. **Emulated SPE.** The SPE is a trusted process in our code. Real SPEs add human output checkers who apply judgment (principles-based checking [cite: ritchie_principles_2015]). S1 encodes rules only, so a skilled checker might catch more than S1 does. S1-audit bounds the other side.
3. **The attack is a lower bound.**
   - It does not use z, flags, funnel positions, E-level case-mix information or the risk-model coefficients.
   - Solver timeouts count as "not determined".
   - Real adversaries may hold more, e.g. clinical registries.
4. **Release schedule and fixed partition.** One plausible schedule is simulated. Re-partitioning per report, ad-hoc requests and multiple projects on the same permit (`alves_runners_2020`) would add channels.
5. **Generator choices.** One non-DP generator (in-house CART, close to but not identical with synthpop), one in-house DP generator without Private-PGM, and a fixed ε = 1. A different generator (e.g. AIM, or a deep model) could transfer or disclose differently, so P4 and P5 are statements about these three generators only.
6. **Decision set.** D1–D4 are the pipeline's actual decisions, but other projects have other decisions. Rules were fixed now, and some are near-ties on real data (D2s). The bootstrap ceiling handles this, but cannot rescue an ill-posed decision.
7. **The W0 funnel was chosen post hoc** (§1.4). Its power is unknown before T0, and G0 flags may be few. The degeneracy rule handles this. T1 fidelity does not depend on it.
8. **Public constants and assumptions:** public n_{h,t}; the coarsening and root of G-MST; the CKM perturbation table. These are fixed here, not estimated, and stated as assumptions.
9. **Legal mapping.** The legal meaning of "anonymised" for a C2 output is recipient-relative (`cjeu_edps_srb_2025`) and is framed by EHDS Art. 61(4) and Art. 73(2) (§0.1). We evaluate empirical disclosure, not legal status.
10. **Multiplicity.** Six primary criteria, each pre-specified with its own rule. There is no family-wise correction; each criterion answers a different question.

### 8.2 PI decisions (Resolved 2026-12-10)

1. **Non-DP generator. Resolved 2026-12-10: sequential CART (synthpop-style, in-house with scikit-learn)**, replacing the drafted Bayesian network. Rationale: the TRE and official-statistics standard (`nowok_synthpop_2016`, `raab_four_2025`); most robust in `miletic_utility_2025`. Implemented as in §3.1, with test T-CART1.
2. **DP generator and ε. Resolved 2026-12-10: default accepted.** In-house MST-style, ε = 1 per patient, δ = 1e-6.
3. **Public n_{h,t}. Resolved 2026-12-10: default accepted.** Treated as public.
4. **S2 windows. Resolved 2026-12-10: default accepted.** W1 = 2014–2017, W2 = 2018–2021, plus Wall = 2014–2021.
5. **S2 Robson coarsening. Resolved 2026-12-10: default accepted.** R4 = {1+2, 3+4, 5, 6+7+9+10}.
6. **S1 parameter values. Resolved 2026-12-10: default accepted.** These are the verified ACRO defaults (threshold 10, zeros disclosive, nk n = 2 and k = 0.90, p = 0.10) plus greedy per-table secondary suppression and exact counts ≥ 10.

---

## 9. Amendments

None yet. Each entry must be dated and marked "before" or "after" any T-output was seen.

---

## 10. Verification log (completed before the freeze, 2026-12-10)

| item | source checked | result |
| --- | --- | --- |
| EHDS Art. 61(4), 66, 68, 69(1), 73(2) | Text of Regulation (EU) 2025/327 via the streamlex.eu article mirror and the lexaris.de table of contents. EUR-Lex refused automated retrieval (bot challenge, HTTP 202) | Titles and quoted phrases confirmed. **[unverified against EUR-Lex directly]**: a human must re-check the quotes on EUR-Lex before submission |
| ACRO defaults | `AI-SDC/ACRO` `acro/default.yaml` (main branch) | safe_threshold 10; safe_nk_n 2; safe_nk_k 0.90; safe_pratio_p 0.10; zeros_are_disclosive True; safe_round_base 5 (a mitigation option, used only in the base-5 sensitivity variant of S1) |
| SDAP handbook threshold wording | Griffiths et al. 2019 | Text not retrievable (HTTP 403). **[unverified]**: cited only for general practice; the numerical rule rests on ACRO |
| SACRO guide numerical defaults | not retrieved | **[unverified]**: ACRO is the SACRO back-end; its configuration is used |
| MST scoring and budget | private-pgm `mechanisms/mst.py` | ρ split in thirds; σ = √(3/(2ρ)); L1 score between estimated and true 2-way marginals; exponential mechanism with sensitivity 1 and ε = √(8ρ_sel/(r − 1)); domain compression (replaced here by public coarsening) |
| zCDP → (ε, δ) | Bun & Steinke 2016 (DOI 10.1007/978-3-662-53641-4_24) | conversion used is the standard conservative bound |
| synthpop CART defaults | CRAN docs `syn` and `syn.cart` | method "cart"; visit sequence left to right; `syn.cart(..., smoothing = "", proper = FALSE, minbucket = 5, cp = 1e-08)`; donor drawn from the leaf. **Correction:** the coordinator's brief said "smoothing as in synthpop defaults"; the default is no smoothing, which is what is used |
| K1–K4 denominators | prev `results/paper/tab1_cohort_kpis.csv` | 73,291 / 53,514 / 65,555 / 65,555 confirmed |
| Robson group 9 n = 59 | prev `methods_spec.md` §4.2 | confirmed |
| Prevalence ratios | prev `results/tables/table2_feature_curation.csv` | smoking 1.80, respiratory 2.27 confirmed; `CEREBRAL` 1.96 added; candidate count corrected to 21 |
| W0 numbers | `code/w0_funnel/W0_REPORT.md` | alarm 0.28 % (B = 2,000) / 0.43 % (B = 500); Taylor max \|Δlog O/E\| = 1.0e-5; loading about 52 s: confirmed |
| Removed as unverifiable from aggregates | — | the group-7 share, the breech/preterm shares, R4 group share, and H2 per-group sizes (§2.4, §6.7) |
| New references | OpenAlex / WHO catalogue | `who_robson_2017` (ISBN 978-92-4-151319-7), `bun_concentrated_2016`, `miletic_utility_2025` (DOI 10.2196/65729), `acro_default_config`, in `../lit/new_items_2.bib`. `nowok_synthpop_2016` (DOI 10.18637/jss.v074.i11) is already in `new_items.bib` and was not duplicated |
