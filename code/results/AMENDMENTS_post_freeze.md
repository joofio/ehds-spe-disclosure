# Post-freeze amendments
Each entry is dated and marked "made before" or "made after" any T-output was seen. Frozen files are not edited.


## A1 (2026-12-10, made AFTER outputs were seen)
Observation: under S2 the full-universe LP relaxation shows 2 of 1,966 sensitive quantities determined and 7 with width <= 2 (A0 and A3). All 7 have identical intervals when only public information (public coverage n_{h,t}) is used, i.e. S2 contributes nothing to them. criteria.json applies the P2 rule LITERALLY (so P2 is reported as failing on (i)/(ii) at the literal level) and reports the public-baseline decomposition next to it. No change to the frozen rule is made; a "public-information-adjusted" reading is offered for the paper only as a descriptive annotation.

## A2 (2026-12-10, made AFTER outputs were seen)
PI-approved post-hoc re-run of the pre-specified S2 exact (MILP) audit with a longer per-solve limit; no criterion or rule changes. Status: pilot only (24 quantities, 300 s): 24/24 timed out; extrapolated 33 h for the 8 audits, over the 10 h threshold, so the full run is on hold pending a decision on scope.

## A2 continuation (2026-12-11, AFTER outputs were seen)
The long MILP re-run was replaced (coordinator decision) by a feasible-witness certificate of non-disclosure (see DEVIATIONS 23b). No criterion or rule changed. Results are in results/supplementary/t1_s2_witness_certificate.csv; undecided quantities are not counted as disclosed.
