# Modeling Phase 1.1 Confirmatory and Domain-Shift Validation Report

Best LOEO primary-target result: **B / M3a_stress_ECSA1000**, MAE=0.0667, RMSE=0.0856, R2=0.8722.

## Core Findings

1. LOEO interpolation: early-ECSA models remain predictive within the observed design space, but LOEO is not an unseen-condition test.
2. Unseen stress-combination holdout: results are in `stress_combination_holdout_predictions.csv` and group summaries. Performance is less stable and group R2 is fragile because test groups are small.
3. Supplier holdout: results are in `supplier_holdout_predictions.csv`; supplier is confounded with material/design family and must not be interpreted as a pure supplier effect.
4. Early ECSA added value: paired comparisons in `paired_model_comparisons.csv` compare early-ECSA Ridge against stress-only and static material models on matched experiments.
5. Future 1000-to-30000 degradation targets are included in LOEO summaries; they should be treated as harder prognostic targets.
6. Static material models can perform well under LOEO, but their coefficients are not causal because the experimental design is non-factorial.
7. GPR boundary report rows: 228. GPR was bounded with fixed kernels; see `runtime_reductions_and_limitations.md`.
8. Cell 22/35 sensitivity uses explicit `metric_A`, `metric_B`, and difference columns in `variant_A_B_sensitivity.csv`.
9. Valid refit permutation tests completed for: {('A', 'M1_stress_pls'): 100, ('A', 'M3_early_ridge'): 100, ('B', 'M1_stress_pls'): 100, ('B', 'M3_early_ridge'): 100}. GPR/nested permutation tests are not claimed complete.
10. The phrase "unseen condition" is defensible only for stress-combination and supplier/family holdouts, not LOEO.
11. Confirmatory: predefined LOEO/domain-shift/paired tests. Exploratory/sensitivity: heuristic family holdout and bounded GPR kernels.
12. Defensible scientific conclusion: first-1000-cycle ECSA information provides prognostic signal for 30k ECSA retention inside the measured PEMFC degradation design, but domain-shift generalization is weaker and should be stated cautiously.

## Runtime Caveat

Random-label refits were limited to 100 per model (stress-only PLS and four-input Ridge) for runtime reasons. Completed counts are reported exactly.
