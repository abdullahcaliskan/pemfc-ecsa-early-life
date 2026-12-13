
from phase11_lib import *
import matplotlib.pyplot as plt
ensure()
loeo=pd.read_csv(OUT/'loeo_predictions.csv'); stress=pd.read_csv(OUT/'stress_combination_holdout_predictions.csv'); res=pd.read_csv(OUT/'confirmatory_model_results.csv'); paired=pd.read_csv(OUT/'paired_model_comparisons.csv'); varsen=pd.read_csv(OUT/'variant_A_B_sensitivity.csv'); gpr=pd.read_csv(OUT/'gpr_uncertainty_results.csv')
# LOEO observed vs predicted
for model,name in [('M3_early_ridge','loeo_observed_vs_predicted.png'),('M3_early_gpr','loeo_observed_vs_predicted_gpr.png')]:
 d=loeo[(loeo.variant=='A')&(loeo.target=='ECSA_retention_30000')&(loeo.model_block==model)]
 fig,ax=plt.subplots(); ax.scatter(d.observed,d.predicted); lim=[min(d.observed.min(),d.predicted.min()),max(d.observed.max(),d.predicted.max())]; ax.plot(lim,lim,'k--'); ax.set_xlabel('Observed ECSA retention 30k'); ax.set_ylabel('Predicted'); ax.set_title(f'LOEO observed vs predicted: {model}'); fig.tight_layout(); fig.savefig(FIG/name,dpi=180); plt.close(fig)
# Stress holdout observed vs predicted
s=stress[(stress.variant=='A')&(stress.target=='ECSA_retention_30000')&(stress.model_block=='M3_early_ridge')]
fig,ax=plt.subplots(); ax.scatter(s.observed,s.predicted); ax.plot([s.observed.min(),s.observed.max()],[s.observed.min(),s.observed.max()],'k--'); ax.set_xlabel('Observed'); ax.set_ylabel('Predicted'); ax.set_title('Stress-combination holdout observed vs predicted'); fig.tight_layout(); fig.savefig(FIG/'stress_combination_holdout_observed_vs_predicted.png',dpi=180); plt.close(fig)
# MAE with CI (bootstrap not full model refit)
r=res[(res.variant=='A')&(res.target=='ECSA_retention_30000')&(res.protocol=='LOEO')].sort_values('mae')
fig,ax=plt.subplots(figsize=(9,5)); ax.errorbar(r.mae,range(len(r)),xerr=[r.mae-r.get('mae_ci_low',r.mae),r.get('mae_ci_high',r.mae)-r.mae],fmt='o'); ax.set_yticks(range(len(r))); ax.set_yticklabels(r.model_block,fontsize=7); ax.set_xlabel('MAE'); ax.set_title('Model MAE with available confidence intervals'); fig.tight_layout(); fig.savefig(FIG/'model_mae_confidence_intervals.png',dpi=180); plt.close(fig)
# Paired diff
p=paired[paired.comparison=='Early ECSA vs stress-only']
fig,ax=plt.subplots(); ax.bar(p.variant.astype(str),p.mean_abs_error_diff_A_minus_B); ax.axhline(0,color='k'); ax.set_ylabel('MAE diff Early - Stress'); ax.set_title('Early ECSA versus stress-only paired error differences'); fig.tight_layout(); fig.savefig(FIG/'early_ecsa_vs_stress_paired_error_diff.png',dpi=180); plt.close(fig)
# GPR intervals
d=gpr[(gpr.variant=='A')&(gpr.target=='ECSA_retention_30000')&(gpr.protocol=='LOEO')&(gpr.model_block=='M3_early_gpr')].sort_values('observed')
fig,ax=plt.subplots(figsize=(8,4)); x=range(len(d)); ax.errorbar(list(x),d.predicted,yerr=1.96*d.pred_std,fmt='o',label='GPR mean +/-95% PI'); ax.scatter(list(x),d.observed,c='k',s=15,label='Observed'); ax.legend(); ax.set_title('GPR prediction intervals'); ax.set_xlabel('Experiment sorted by observed target'); ax.set_ylabel('ECSA retention'); fig.tight_layout(); fig.savefig(FIG/'gpr_prediction_intervals.png',dpi=180); plt.close(fig)
# Variant differences
v=varsen[(varsen.target=='ECSA_retention_30000')&(varsen.metric=='mae')]
fig,ax=plt.subplots(figsize=(9,4)); ax.bar(v.model_block,v.absolute_difference); ax.axhline(0,color='k'); ax.tick_params(axis='x',rotation=90); ax.set_ylabel('MAE_B - MAE_A'); ax.set_title('Variant A versus Variant B MAE differences'); fig.tight_layout(); fig.savefig(FIG/'variant_A_B_metric_differences.png',dpi=180); plt.close(fig)
# stress group distributions
fig,ax=plt.subplots(figsize=(8,4)); s.boxplot(column='predicted',by='outer_group',ax=ax); plt.suptitle(''); ax.set_title('Predicted distribution by stress holdout group'); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); fig.savefig(FIG/'stress_holdout_group_distributions.png',dpi=180); plt.close(fig)
status_update(figures_complete=True)
print('07_generate_figures complete')
