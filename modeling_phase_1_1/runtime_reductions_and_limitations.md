# Runtime Reductions and Limitations

- Work was split into checkpointed scripts `01_prepare_data.py` through `08_build_report.py`.
- GPR uses standard `GaussianProcessRegressor`, but with `optimizer=None` and three fixed kernel candidates selected by inner CV.
- Kernel hyperparameters were not continuously optimized, to keep the runtime of the nested LOEO loops bounded.
- Valid refit permutations were completed for `M1_stress_pls` and `M3_early_ridge`: {('A', 'M1_stress_pls'): 100, ('A', 'M3_early_ridge'): 100, ('B', 'M1_stress_pls'): 100, ('B', 'M3_early_ridge'): 100}.
- GPR and nested selector permutation batches were not completed in this bounded run.
- Permutation p-value resolution is determined by the actual completed count, not reported as 1000 permutations.
- Experimental-family holdout uses heuristic family labels reconstructed from V2.1 columns and is a sensitivity analysis.
- Bootstrap confidence intervals are experiment-level resampling of saved OOF predictions and do not fully include model-selection uncertainty.
