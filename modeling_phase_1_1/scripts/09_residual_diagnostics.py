"""Residual diagnostics for the primary four-input Ridge model (manuscript Section 9.4, Table 10).

Reads the saved LOEO out-of-fold predictions and writes:
  residual_diagnostics_by_group.csv   - bias / MAE / RMSE by UPL-RH group and by supplier
  residual_diagnostics_summary.csv    - Spearman correlation of residuals with predicted and observed retention
Residual = observed - predicted.
"""
from phase11_lib import *

ensure()
pred = pd.read_csv(OUT / 'loeo_predictions.csv')
d = pred[(pred.target == 'ECSA_retention_30000') & (pred.model_block == 'M3_early_ridge')].copy()
d['residual'] = d.observed - d.predicted
d['stress_group'] = d.upl_v.map(lambda v: f'{v:.2f} V') + ' / ' + d.ast_rh_percent.map(lambda v: f'{v:.0f}% RH')

rows = []
for variant, dv in d.groupby('variant'):
    for kind, col in [('stress_group', 'stress_group'), ('supplier', 'supplier')]:
        for g, x in dv.groupby(col):
            r = x.residual.to_numpy(float)
            rows.append({'variant': variant, 'grouping': kind, 'group': g, 'n': len(r),
                         'bias': float(np.mean(r)), 'mae': float(np.mean(np.abs(r))),
                         'rmse': float(np.sqrt(np.mean(r ** 2)))})
pd.DataFrame(rows).to_csv(OUT / 'residual_diagnostics_by_group.csv', index=False, encoding='utf-8-sig')

summ = []
for variant, dv in d.groupby('variant'):
    summ.append({'variant': variant, 'n': len(dv),
                 'spearman_residual_vs_predicted': float(spearmanr(dv.residual, dv.predicted).correlation),
                 'spearman_residual_vs_observed': float(spearmanr(dv.residual, dv.observed).correlation)})
pd.DataFrame(summ).to_csv(OUT / 'residual_diagnostics_summary.csv', index=False, encoding='utf-8-sig')
print('09_residual_diagnostics complete')
