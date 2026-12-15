# Constructive non-disclosure result for the S2 output design

**Status: POST HOC.** Developed on 2026-12-11, after the T1 outputs were seen (AGENT_REPORT follow-ups 1–2; amendments A1 and A2). It is not a pre-specified criterion and does not change the verdict on P2 in `criteria.json`. The frozen specification (`methods_spec_ehds.md` v1.1, hash `ef942746…`) is not edited.

**Result in one line.** The result is **partial**. Two cases are fully proved:
- *Full release.* Every sensitive quantity defined on a single year, or on a cumulative period that cuts a window, is protected against the whole S2 release once a counting condition holds (Theorem 1). The condition needs enough "partner" records in the other years of the window.
- *Audited constraint model.* For the linear constraint system that was actually audited, the same holds for every quantity whose strata split an R4 group (Theorem 2).

Four cases fall outside the proof (§6):
- window-level quantities on whole R4 groups, which are sensitive only inside merged or suppressed lines;
- quantities already fixed by public coverage alone;
- small values with too little mass nearby;
- partner shortage in a tiny hospital-year (F3′, found by the ObsCare run).

**ObsCare check (§7), run 2026-12-11.** Under A3, 99.5 % of the 1,966 sensitive quantities are certified for the audited model and 69.2 % for the full release.
- **The prediction "the residual lies in F1–F3 only" is refuted by exactly one quantity**, so `proof_consistent = False`. It is an F3′ case that the §4 remark wrongly called impossible.
- No quantity was shown to be disclosed.

Theorem 2 does not extend to the published O/E and SR. Adversary A1 is not covered.

---

## 1. Setting and notation

**Fine cells.** Each delivery record has:
- a hospital $h \in \mathcal H = \{1,\dots,9\}$;
- a year $t \in \mathcal T = \{2014,\dots,2021\}$;
- an R7 stratum $s \in \mathcal S$, with $|\mathcal S| = 7$;
- a delivery mode $m \in \{\mathrm{SV}, \mathrm{IV}, \mathrm{CS}\}$;
- an onset $o \in \{\mathrm{sp}, \mathrm{ind}, \mathrm{none}, \mathrm{NR}\}$.

Write $a = (s,m,o)$ for a record type and $\mathcal A = \mathcal S \times \mathcal M \times \mathcal O$ for the set of types. The fine-cell vector is
$$x = (x_{h,t,a}) \in \mathbb Z_{\ge 0}^{V},$$
with one coordinate for each $(h,t)$ in the public coverage $\mathcal C = \{(h,t): n_{h,t} > 0\}$. Here $n_{h,t} = \sum_a x_{h,t,a}$ is public: it is background knowledge of every adversary (spec §0.4).

**Windows and groups.**
- $W_1 = \{2014,\dots,2017\}$, $W_2 = \{2018,\dots,2021\}$ and $W_{\mathrm{all}} = W_1 \cup W_2$. Write $w(t)$ for the window, $W_1$ or $W_2$, that contains year $t$.
- The R4 grouping is the map $\rho: \mathcal S \to \{1,\dots,4\}$, with $\rho^{-1}(4) = \{6,7,9,10\}$. Groups 1+2, 3+4 and 5 are single R7 strata.
- A stratum set $\Sigma \subseteq \mathcal S$ is **R4-closed** if $\Sigma = \rho^{-1}(\rho(\Sigma))$.

**KPI masks.** For each KPI $k$ there are a denominator indicator $\delta_k(m,o)$ and a numerator indicator $\nu_k(m,o) \le \delta_k(m,o)$. Both depend only on $(m,o)$:
- K1: $\delta = 1$, $\nu = [m = \mathrm{CS}]$;
- K2: $\delta = [m \ne \mathrm{CS}]$, $\nu = [m = \mathrm{IV}]$;
- K3: $\delta = [o \ne \mathrm{NR}]$, $\nu = [o = \mathrm{ind}]$;
- K4: $\delta = [o \ne \mathrm{NR}]$, $\nu = [m = \mathrm{CS},\, o = \mathrm{none}]$.

**Quantities.** A cell is $c = (S, T, \Sigma, k)$, with a hospital set $S$, a period $T \subseteq \mathcal T$, strata $\Sigma$ and a KPI $k$. Its three statistics are linear forms $q(x) = \sum_{h \in S} \sum_{t \in T} \sum_{a \in Q} x_{h,t,a}$, where the type set $Q$ is one of:
- $Q_n = \Sigma \times \{\delta_k = 1\}$, giving $n$;
- $Q_O = \Sigma \times \{\nu_k = 1\}$, giving $O$;
- $Q_{\bar O} = \Sigma \times \{\delta_k = 1, \nu_k = 0\}$, giving $n - O$.

The audit universe contains:
- every S0 cell of the six annual reports: hospital, national, peer reference and Global reference cells; yearly and cumulative periods; R7 strata;
- the S2 cells: hospital or national × window × R4 group.

A quantity is **sensitive** if $1 \le q(x) \le 9$ (DEVIATIONS 8).

**The S2 release.** $\mathcal R(D)$ is the full S2 output of a dataset $D$ (spec §2.3, D-a to D-e), released once for $W_1$ (A3 only) and once for $W_2$ and $W_{\mathrm{all}}$. Per hospital × window × KPI it contains:
- $n$ rounded to 10;
- O/E (2 dp), alert and alarm flags, rank tertile, SR (1 dp), funnel limits;
- R4 lines (size %, rate %, 1 dp) after the merge rule;
- national R4 lines;
- the $k = 3$ partition and $\hat\tau^2_{DL}$.

**The audited constraint system.** $\mathcal P_{A3}$ is the set of $x' \in \mathbb Z^V_{\ge 0}$ that satisfy all of:
1. the public rows $\sum_a x'_{h,t,a} = n_{h,t}$ for every $(h,t) \in \mathcal C$;
2. for each released hospital line, $|n_{h,W,k}(x') - \hat n| \le 5$;
3. for each released line $\ell$ (hospital or national) with strata $\Sigma_\ell$, both rounded ratios:
$$(r - 0.0005)\, \mathrm{den}(x') \le \mathrm{num}(x') \le (r + 0.0005)\, \mathrm{den}(x').$$

This is exactly the system of `spebench/reports.py::add_s2_constraints` plus `add_public`. Every $\Sigma_\ell$ is R4-closed: it is a single R4 group, a union along the merge tree, or all strata. The A0 system, built from the 2021 release alone, is a subset of these rows. So every point of $\mathcal P_{A3}$ also lies in $\mathcal P_{A0}$.

**Recipient variants.** In A0h and A3h, recipient $r$ also knows its own fine cells, $x'_{r,\cdot,\cdot} = x_{r,\cdot,\cdot}$. Quantities with $S = \{r\}$ are excluded, and $S' := S \setminus \{r\}$. For A0 and A3, $S' = S$.

**Protection.** A quantity $q$ is **protected** against a feasible set $\mathcal F \ni x$ if there exist $x^-, x^+ \in \mathcal F$ with $q(x^+) - q(x^-) \ge 3$. Then $q$ is neither determined (width 0) nor narrow (width $\le 2$). This is the complement of the audit's M1/M2 events, and it is what the witness certificate (DEVIATIONS 23b) tested on a sample.

## 2. Two families of exchange moves

**Year move.** Take $h$, years $t \ne t'$ with $w(t) = w(t')$ and $(h,t), (h,t') \in \mathcal C$, and types $a, b \in \mathcal A$. The move $Y_{h,t,t',a,b}$ is
$$x_{h,t,a} \mathrel{-}= 1,\quad x_{h,t',a} \mathrel{+}= 1,\quad x_{h,t',b} \mathrel{-}= 1,\quad x_{h,t,b} \mathrel{+}= 1.$$
It is admissible if $x_{h,t,a} \ge 1$ and $x_{h,t',b} \ge 1$. At the record level, it swaps the year labels of one record of type $a$ (year $t$) and one record of type $b$ (year $t'$) in the same hospital and window.

**Stratum move.** Take $h$ and $t$ with $(h,t) \in \mathcal C$, a type $(m,o)$, and strata $s \ne s'$ with $\rho(s) = \rho(s')$. The move $S_{h,t,s\to s',m,o}$ is
$$x_{h,t,(s,m,o)} \mathrel{-}= 1,\quad x_{h,t,(s',m,o)} \mathrel{+}= 1,$$
and is admissible if $x_{h,t,(s,m,o)} \ge 1$.

**Lemma 1 (year moves preserve the audited system).** If $x \in \mathcal P_{A3}$ and $Y$ is admissible, then $Y(x) \in \mathcal P_{A3}$. The same holds for $\mathcal P_{A0}$ and for the recipient variants whenever $h \ne r$.

*Proof.*
- Year move preserves $n_{h,t}$: it removes one record from $(h,t)$ and adds one. The same holds for $(h,t')$.
- Every other row is a linear form $\sum_{h'' \in H_\ell} \sum_{t'' \in W} \sum_{a \in Q_\ell} x_{h'',t'',a}$ with $W \in \{W_1, W_2, W_{\mathrm{all}}\}$. Since $w(t) = w(t')$, either both $t, t'$ lie in $W$ or neither does.
- If neither, the form is unchanged.
- If both, the form changes by $-[a \in Q_\ell] + [a \in Q_\ell] + ([b \in Q_\ell] - [b \in Q_\ell]) = 0$, and similarly for $b$.
- Non-negativity is kept by admissibility. The recipient's coordinates are untouched when $h \ne r$. $\square$

**Lemma 2 (year moves preserve the whole S2 release).** Let $D'$ be obtained from $D$ by the record-level year swap that realises an admissible $Y_{h,t,t',a,b}$. Assume:
- (i) year is not a covariate of the risk model;
- (ii) cross-fitting folds are assigned from row order and hospital × outcome strata, not from year;
- (iii) the peer partition is computed from full-period Core features;
- (iv) the funnel's bootstrap draws are seeded per (KPI, period).

Then $\mathcal R(D') = \mathcal R(D)$ exactly. Assumptions (i)–(iv) hold in the implementation:
- (i) `decisions.Prepared.design` uses Core and flag features only;
- (ii) `peerbench.riskmodel.crossfit_pooled` uses `StratifiedKFold` on hospital × outcome in row order, and the swap changes neither;
- (iii) is spec §1.3;
- (iv) is `g0.crn_rng`.

*Proof.* The swap leaves unchanged:
- the pooled multiset of (covariates, outcomes) and the row order. By (i) and (ii), every linear predictor $\eta_i$ is unchanged.
- for every hospital $h''$ and window $W$, the multiset of records of $h''$ in $W$, because both swapped records stay in $w(t)$.

Every S2 item is a deterministic function of these window multisets, of $\eta$, of the partition (unchanged by (iii)) and of seeds fixed by (iv). This covers:
- the rounded $n$, X, E, V and W sums;
- O/E, $\hat\tau^2_{DL}$, $z$, flags, tertiles and funnel limits;
- SR, which standardises over G6 within the window against the national window standard;
- the R4 lines, the merge decisions and the national lines.

Hence every item is identical. $\square$

So no adversary whose knowledge is (S2 release) + (public coverage) + (anything invariant under such swaps) can tell $D$ from $D'$. This holds even if the adversary uses O/E, flags or SR, which the MILP audit ignored.

**Lemma 3 (stratum moves preserve the audited system).** If $x \in \mathcal P_{A3}$ and $S_{h,t,s\to s',m,o}$ is admissible, then $S(x) \in \mathcal P_{A3}$. The same holds for $\mathcal P_{A0}$ and for the recipient variants when $h \ne r$.

*Proof.*
- $n_{h,t}$ is unchanged.
- Every S2 row has a stratum set that is R4-closed, so $s \in \Sigma_\ell \iff s' \in \Sigma_\ell$. The KPI masks depend only on $(m,o)$, which does not change. So every row's value is unchanged. $\square$

*Lemma 3 does not lift to the record level.* A stratum move changes a record's Robson-defining covariates (parity, presentation, gestational age). That changes the record's $\eta$, and so E and O/E. SR standardises over G6, which separates strata 6, 7 and 10, so a stratum move also changes the SR rates. The published O/E (2 dp) and SR (1 dp) are not in the audited system (spec §2.4 item 3; DEVIATIONS 9). Lemma 3 is therefore a statement about the audited model only.

## 3. Counting quantities

For a quantity $q$ with cell $(S, T, \Sigma, k)$ and type set $Q$, let
$$c_{h,t} := \sum_{a \in Q} x_{h,t,a}$$
be the count, in hospital-year $(h,t)$, of records counted by $q$'s type. Then $q(x) = \sum_{h \in S} \sum_{t \in T} c_{h,t}$.

**Year mobility.** For $h \in S'$ and $W \in \{W_1, W_2\}$, define:
- the counted mass that can leave the period, $d_{h,W} := \sum_{t \in T \cap W} c_{h,t}$;
- the counted mass that can enter it, $u_{h,W} := \sum_{t' \in W \setminus T} c_{h,t'}$;
- the partner capacities $\pi^{\mathrm{out}}_{h,W} := \sum_{t' \in W \setminus T} (n_{h,t'} - c_{h,t'})$ and $\pi^{\mathrm{in}}_{h,W} := \sum_{t \in T \cap W} (n_{h,t} - c_{h,t})$.

All sums run over $(h,\cdot) \in \mathcal C$. Then
$$D_Y := \sum_{h \in S'} \sum_{W} \min\{d_{h,W},\, \pi^{\mathrm{out}}_{h,W}\}, \qquad U_Y := \sum_{h \in S'} \sum_{W} \min\{u_{h,W},\, \pi^{\mathrm{in}}_{h,W}\}.$$

**Stratum mobility.** Let $\Sigma^\circ := \{s \in \Sigma : \rho^{-1}(\rho(s)) \not\subseteq \Sigma\}$, the strata of $\Sigma$ that have a sibling outside $\Sigma$, and $\Sigma^\partial := \rho^{-1}(\rho(\Sigma)) \setminus \Sigma$. Then
$$D_S := \sum_{h \in S'} \sum_{t \in T} \sum_{s \in \Sigma^\circ} c_{h,t,s}, \qquad U_S := \sum_{h \in S'} \sum_{t \in T} \sum_{s \in \Sigma^\partial} \sum_{(m,o): (s,m,o) \in \tilde Q} x_{h,t,(s,m,o)}.$$
Here $c_{h,t,s}$ is the stratum-$s$ part of $c_{h,t}$, and $\tilde Q$ is $Q$ with its stratum condition dropped: the same $(m,o)$ condition. If $\Sigma$ is R4-closed, then $D_S = U_S = 0$.

## 4. Results

**Theorem 1 (full release; A0, A3, A0h, A3h).** If $\min(D_Y, 3) + \min(U_Y, 3) \ge 3$, then $q$ is protected against the whole S2 release. That is, there are datasets with identical S2 releases (Lemma 2) and identical public coverage whose values of $q$ differ by at least 3.

*Proof.*
- **Decreasing witness.** Apply $\min(D_Y, 3)$ year moves. Each takes a counted record ($a \in Q$) from some $t \in T \cap W$ of hospital $h \in S'$ to some $t' \in W \setminus T$. Its partner is an uncounted record ($b \notin Q$) from $t'$, which moves to $t$.
- **Effect on $q$.** For $t \in T$ and $t' \notin T$, the move changes $q$ by $-[a \in Q] + [b \in Q] = -1$.
- **Capacity.** $d_{h,W}$ counted records and $\pi^{\mathrm{out}}_{h,W}$ partners are available. Earlier moves only add counted records to $t'$ and remove partners one at a time, so the minimum in $D_Y$ is attainable.
- **Increasing witness.** Symmetric: $\min(U_Y, 3)$ moves of counted records from $W \setminus T$ into $T \cap W$.
- **Feasibility.** Both witnesses lie in $\mathcal P_{A3}$ and $\mathcal P_{A0}$ (Lemma 1), never touch hospital $r$, and have the same release as $D$ (Lemma 2). Their values of $q$ differ by $\min(D_Y,3) + \min(U_Y,3) \ge 3$. $\square$

**Corollary 1 (no data needed beyond public coverage).** Let $q$ be a sensitive quantity whose period $T$ is a single year, or is $2014$–$2016$. Suppose $q_{S'}(x) := \sum_{h \in S'} \sum_{t \in T} c_{h,t} \ge 3$, and that each hospital of $S'$ with $c_{h,t} > 0$ has a year $t' \in w(t) \setminus T$ with $n_{h,t'} - c_{h,t'} \ge 3$. Then $q$ is protected against the full release.

*Proof.* Then $T \subseteq W_1$ or $T = \{t\}$, so $D_Y \ge \min(q_{S'}, 3) = 3$. $\square$

The coverage condition holds structurally on ObsCare. By the public coverage (prev Table 1), every hospital has at least 2 active years in every window it appears in (W1: H3, H4–H9; W2: all nine), and every hospital with data in 2014–2016 also has 2017. The partner condition $n_{h,t'} - c_{h,t'} \ge 3$ needs the other years to hold three records outside $q$'s type. It fails when $q$'s type covers almost every record of the hospital-year.

*Correction after the ObsCare run.* An earlier version of this remark said this cannot happen for a sensitive $q$. That is false. A hospital-year with fewer than 10 records (public coverage) makes every quantity in it sensitive, including near-total types such as "recorded onset". The partner capacity then fails in both directions (F3′, §6).

**Theorem 2 (audited model; A0, A3, A0h, A3h).** If $\min(D_Y + D_S, 3) + \min(U_Y + U_S, 3) \ge 3$, then $q$ is protected against $\mathcal P_{A3}$, and hence against $\mathcal P_{A0}$ and the recipient variants.

*Proof.* As for Theorem 1, using Lemmas 1 and 3.
- A stratum move from $s \in \Sigma^\circ$ to a sibling $s' \notin \Sigma$ lowers $q$ by 1 and needs no partner.
- A move from $s' \in \Sigma^\partial$ into $\Sigma$, with the same $(m,o)$, raises $q$ by 1.
- Year moves and stratum moves act on disjoint unit counts when $D_Y$ and $D_S$ (and $U_Y$ and $U_S$) are counted over disjoint $(h,t,s)$ coordinates. Counting each coordinate in only one family gives a valid lower bound. $\square$

**Corollary 2.** Every sensitive quantity whose strata split an R4 group (for example, any single stratum 6, 7, 9 or 10, at any period, for any hospital set) and that has $q_{S'} \ge 3$ is protected against the audited model. Here $D_S = q_{S'} \ge 3$.

## 5. Adversary levels

| level | covered | by |
| --- | --- | --- |
| A0 (last report + coverage) | yes | Theorems 1–2, since $\mathcal P_{A3} \subseteq \mathcal P_{A0}$ |
| A3 (both S2 releases) | yes | Theorems 1–2. The S2 schedule has only two releases, and both are window-level |
| A0h, A3h (recipient knows own cells) | yes, with $S' = S \setminus \{r\}$ | moves avoid hospital $r$ |
| A2 (holds C1) | no | C1 is not a constraint set on $x$; it is a prior. Protection here is about feasibility, not posterior concentration (empirical T3: $\Delta < 0$) |
| A1 (knows all records but one) | **no** | A1 has at most one unknown unit, so widths ≤ 1 by construction. Every release that depends on the target's outcome narrows it. The argument needs ≥ 3 movable unknown records. Empirically, A1 determinacy under S2 is 0.69–0.85 (AGENT_REPORT). S2 makes no A1 claim |

## 6. Where the proof fails

- **F1. Window-level, R4-closed quantities.** If, for every hospital in $S'$, $T$ restricted to that hospital's coverage is a union of windows restricted to its coverage, and $\Sigma$ is R4-closed (or all strata), then $D_Y = U_Y = D_S = U_S = 0$. No move in either family changes $q$.
  - *Unmerged released lines.* For a released unmerged line, $n$, $O$ and $n - O$ are all $\ge 10$ by the merge rule, so such quantities are never sensitive. Peer, Global and national sums of unmerged lines are $\ge 10$ as well.
  - *Merged lines.* The exceptions are a child group inside a merged line (or a group of a hospital-only line), and sums that contain such a child. On ObsCare there is exactly one merged line (W1, K4; `t1_s2_merges.csv`).
  - *Why the obvious move fails.* For these, the natural move transfers a record between the two merged groups. It preserves the hospital's merged line, but changes the **national** R4 lines, which are never merged. It preserves them only if the national size and rate shares stay on the same side of their 0.05-pp rounding boundaries. That is a data-dependent slack condition, and it is not proved here.
- **F2. Quantities fixed by public coverage.** By amendment A1, under public information alone 2 sensitive quantities are determined and 7 are narrow (`t1_s2_public_baseline.csv`). No output design can protect them. The claim "beyond what public information alone determines" excludes them by definition.
- **F3. Small values with little mass nearby.** If $q_{S'} \in \{1, 2\}$ and the same type is rare in the other years of the window (Theorem 1), or in the sibling strata (Theorem 2), the counting condition can fail. This is a data condition, not a proof gap. Such quantities are not shown to be disclosed; they are only not certified.
- **F3′. Partner shortage in a tiny hospital-year (found on ObsCare, not predicted).** Here $q$ has value ≥ 3, but Theorem 1's partner capacities $\pi^{\mathrm{out}}$ and $\pi^{\mathrm{in}}$ are both below 3, and stratum moves cannot help because $\Sigma$ is all strata.
  - On ObsCare this is exactly one quantity: the K3 denominator (deliveries with recorded onset) of H5 in 2015. H5's 2015 coverage has fewer than 10 deliveries, which is public, and almost all of them, and almost all of H5's other W1 records, have recorded onset.
  - Under public information alone its interval already has width equal to the public $n_{H5,2015}$, so the publication of coverage already shows it is tiny.
  - Whether the S2 release narrows it further is **not proved** either way: the witness search found no move, and absence of a witness is not disclosure.
- **FR (full-release gap). Window-level, sub-R4 quantities against the full release.** These are R7 cells of strata 6, 7, 9 or 10 over a full window, including cumulative 2014–2017 and 2014–2021. Only stratum moves change them, and those change O/E and SR (§2). Protection is proved against the audited model only. The published O/E (2 dp) and SR (1 dp) could, in principle, narrow these quantities. This is not shown either way.
- **F5. Cumulative periods 2014–Y for Y ∈ {2018, 2019, 2020}.** Only the W2 part of the period is year-mobile, so $D_Y$ can be below $q$. For every hospital without 2021 data (all except H6), 2014–2020 equals its W1 ∪ W2 coverage, so its cells there behave as window-level (F1 or FR). Theorem 2 still applies through stratum moves when $\Sigma$ is not R4-closed.
- **F6. Scope.** The result covers the S2 schedule as specified: two window releases and no ad-hoc yearly or rolling outputs. Any additional release cutting a window invalidates Lemma 1. It is a feasibility (non-determination) result, not a differential-privacy guarantee.

## 7. Coverage on ObsCare

**Run.** `code/scripts/check_s2_proof.py` was run on ObsCare inside the emulated SPE on 2026-12-11: prereg hash verified, in memory, aggregates only. Outputs:
- `results/supplementary/t1_s2_proof_check.csv` (coverage);
- `results/supplementary/t1_s2_proof_classes.csv` (exact classification of every uncertified quantity; 1–9 shown as "<10", 0 as 0).

For every sensitive quantity, under A3 and under A3h for each of the nine recipients, the script:
- builds explicit witnesses $x^-, x^+$, first from year moves only (Theorem 1 class) and then from year plus stratum moves (Theorem 2 class);
- verifies each witness numerically against every row of $\mathcal P_{A3}$, with the recipient's cells fixed;
- classifies every uncertified quantity in memory:
  - F1: window-level on the hospital's coverage, R4-closed, cutting a merged or hospital-only line;
  - F2: width ≤ 2 under the public rows alone, exact LP (the public polytope is totally unimodular);
  - F3: value on the non-recipient hospitals ≤ 2;
  - F4: anything else.

The A3 certificates also hold for A0, because $\mathcal P_{A3} \subseteq \mathcal P_{A0}$.

**Coverage.**

| view | sensitive | certified, full release (Thm 1) | certified, audited model (Thm 1–2) | uncertified |
| --- | --- | --- | --- | --- |
| A3 (and A0) | 1,966 | 1,360 (69.2 %) | 1,957 (99.5 %) | <10 |
| A3h, nine recipients | 1,842–1,925 | 64.6–69.6 % | 99.2–99.6 % | <10 to 15 (H3: 15, H9: 11) |

**Classification of the uncertified (`t1_s2_proof_classes.csv`).**
- Under A3, all uncertified quantities are F1 or F2 except one F4. There are no F3 quantities.
- In the recipient views, F3 appears only for H6 and H9.
- **F4 = 0 only for recipient H5, whose own hospital contains the single F4 quantity.** That quantity is the F3′ case of §6: H5, 2015, K3 denominator. A structural diagnosis printed only cell descriptors, never values.
- **Verdict:** `proof_consistent = False` in every view except H5. The stated prediction (§7 of the earlier version: residual only F1, F2 and a small F3 tail) is **refuted by one quantity**. The cause is identified: partner shortage in a public tiny hospital-year, a case the earlier version wrongly said could not occur. It is not a disclosure: the quantity is uncertified, not determined.

**What is established on ObsCare.**
1. **Audited model.** Every sensitive quantity outside F1, F2 and that single F3′ quantity is protected (width ≥ 3) under A0, A3 and every recipient view.
2. **Full release, including O/E, flags and SR.** 69.2 % of sensitive quantities are protected under A3; the rest lie in classes the proof does not reach for the full release (window-level sub-R4 quantities, FR in §6).
3. **Not proved.** F1 (the merged-line children), F3′ (one quantity), and the full-release status of window-level sub-R4 quantities (FR).

(The script's class F4, "anything else", is not the same as §6's FR.)

**Self-test on a synthetic cohort** (same coverage pattern; illustrative only; `--synthetic` writes nothing). Under A3, 1,705 of 1,724 (98.9 %) were certified for the audited model and 1,126 (65 %) for the full release. The classes were F1, F3 and F4 = 0. The synthetic cohort had no hospital-year below 10 deliveries, which is why F3′ did not appear there.
