# AGENT_REPORT (2026-12-10)
Spec v1.1 hash ef942746e6fd verified by every script. Tests: 31 passed (V2 holds). Runtime: about 8.5 h compute (T0 13:57 to make_paper 22:28), under the 15 h cap.
Criteria (literal rules, from results/paper/criteria.json):
- P1 holds: S1/A3 M1=1269 (0.87% of patients), M3=852 of 1966 sensitive quantities; A0 only M1=42. Prediction "holds, M1 in the tens" confirmed for A0, refuted for A3 (hundreds to a thousand). Channel removal: ch4 (yearly/cumulative tables) brings M1 to 42; ch1 224; ch2 359; ch6 no effect.
- P2 fails (literal): 2 sensitive quantities determined and 7 with width <= 2 under S2, all identical under public information alone (amendment A1). Sampled MILP audit: M1=M3=0 but all quantities undecided (timeouts). Prediction "passes" refuted at the literal level.
- P3 passes: S2 recall 1.0, 0 wrong in c1-c3. S2 completeness 0.0056. Confirms prediction.
- P4: IM fail, CART pass (A=0.60 vs ceiling 0.565), MST fail, MSTinf fail. Confirms IM and MST fail; CART pass matches the low-confidence prediction. V1 holds.
- P5: MIA IM 0.513, CART 0.666, MST 0.514; attribute advantage max IM 0.052, CART 0.042, MST 0.047. IM fails by 0.002 on attribute inference, CART fails MIA, MST passes. Prediction IM passes: refuted (marginally).
- P6 fails: CART/S1 delta -0.018 (95% interval -0.048 to 0.012); all delta negative. Prediction "holds" refuted. C2 alone under S1 already gives 0.927 exact-guess rate.
- Joint reading: no generator passes P4 and P5 (confirms prediction).
- V1, V2, V3, V4 hold.
Secondary: S1-audit (8-round cap, not converged) residual M1=172, M3=48, recall 0.074; A1 determinacy S1 ~1.0, S2 0.69-0.85; G0-LOHO: 1 flag differs for each of K1 and K3.
Not run or reduced (all in DEVIATIONS.md 13, 18-22): S2c ILP audit, chained mode, S2 audits sampled (300 quantities, 3 recipients, 15 s MILP), R-T1 R=3 LP-only (S1 inconclusive), S1-audit capped at 8 rounds.
Amendments: A1 (after outputs seen). Silo-name scan: 8 silo strings checked, 0 matches in results/ and logs.

## Follow-up: S2 MILP re-run (post-hoc, amendment A2, deviation 23)
Pilot at 300 s per solve, 24 of 300 sampled quantities: 24/24 timeout, 0 decided, wall 1,204 s. Extrapolation: about 4.2 h per audit at 300 s (8.3 h at 600 s); 8 audits about 33 h (67 h at 600 s), above the 10 h threshold, so the full run was not started. M1/M3 among decided: none decided. P2 unchanged (literal fail from public-information-determined quantities). Options: A0 only at 300 s (about 4.2 h), or restrict to sensitive quantities with narrow LP intervals.

## Follow-up 2: S2 witness certificate (post hoc, amendment A2 continuation, deviation 23b)
Certified = inner interval from verified feasible integer witnesses has width > 2 (so not determined, not narrow). Sample: 300 quantities (200 sensitive).
- A0, box +/-6: 23 certified (18 sensitive), 277 undecided. Box +/-20: 37 (32). Box +/-60: 41 (36), 259 undecided (164 sensitive).
- A3, box +/-6: 1 certified (0 sensitive), 299 undecided. A3 +/-20 interrupted at the 6 h limit, +/-60 not run. Recipient audits not run.
- LP outer width of the undecided (A0, +/-60): 2 with width <= 2, 7 with 3-20, 250 with > 20 (median 462). The 2 LP-narrow ones are the public-coverage quantities (interval identical under public information alone). So the undecided are almost all LP-wide (hard to solve), not at risk; no quantity is shown disclosed. P2 unchanged (literal fail from the public-information quantities).
