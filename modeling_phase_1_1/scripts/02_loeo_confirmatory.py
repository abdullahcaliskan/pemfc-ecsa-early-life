
from phase11_lib import *
ensure(); allp=[]; allb=[]; choices=[]
blocks=['B0_mean','B1_persistence','B1_log_extrapolation','M1_stress_pls','M2_static_pls','M3_early_ridge','M3_early_pls','M3_early_gpr','M3a_stress','M3a_stress_ECSA0','M3a_stress_ECSA1000','M3a_stress_ECSA0_ECSA1000']
for v in ['A','B']:
    df=pd.read_csv(OUT/f'prepared_variant_{v}.csv') if (OUT/f'prepared_variant_{v}.csv').exists() else load(v)
    for target in TARGETS:
        for b in blocks:
            if b.startswith('B1') and target!='ECSA_retention_30000': continue
            p,bd=run_model(df,v,target,b,'LOEO'); allp.append(p); allb.append(bd)
        if target=='ECSA_retention_30000':
            ns,ch=nested(df,v,target,'LOEO'); allp.append(ns); choices.append(ch)
pred=pd.concat(allp,ignore_index=True); pred.to_csv(OUT/'loeo_predictions.csv',index=False,encoding='utf-8-sig')
if choices: pd.concat(choices,ignore_index=True).to_csv(OUT/'nested_selector_choices.csv',index=False,encoding='utf-8-sig')
pred[pred.model_block=='nested_selector'].to_csv(OUT/'nested_selector_predictions.csv',index=False,encoding='utf-8-sig')
bounds=[x for x in allb if len(x)]
(pd.concat(bounds,ignore_index=True) if bounds else pd.DataFrame()).to_csv(OUT/'hyperparameter_boundary_report.csv',index=False,encoding='utf-8-sig')
summarize(pred).to_csv(OUT/'confirmatory_model_results.csv',index=False,encoding='utf-8-sig')
status_update(loeo_variant_A_complete=True,loeo_variant_B_complete=True,gpr_uncertainty_complete=True)
print('02_loeo_confirmatory complete', len(pred))
