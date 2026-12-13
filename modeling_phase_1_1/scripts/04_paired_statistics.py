
from phase11_lib import *
ensure(); pred=pd.read_csv(OUT/'loeo_predictions.csv')
rows=[]; d=pred[pred.target=='ECSA_retention_30000']
pairs=[('M3_early_ridge','M1_stress_pls','Early ECSA vs stress-only'),('M3_early_ridge','M2_static_pls','Early ECSA vs static material + stress'),('nested_selector','M1_stress_pls','Nested selector vs stress-only')]
for variant in sorted(d.variant.unique()):
    for a,b,label in pairs:
        A=d[(d.variant==variant)&(d.model_block==a)][['physical_experiment_id','observed','predicted']].rename(columns={'predicted':'pred_a'})
        B=d[(d.variant==variant)&(d.model_block==b)][['physical_experiment_id','predicted']].rename(columns={'predicted':'pred_b'})
        m=A.merge(B,on='physical_experiment_id')
        if len(m)<3: continue
        diff=(m.observed-m.pred_a).abs()-(m.observed-m.pred_b).abs()
        boots=[float(np.mean(diff.iloc[RNG.integers(0,len(diff),len(diff))])) for _ in range(BOOT)]
        flips=[float(np.mean(diff*np.where(RNG.random(len(diff))<0.5,-1,1))) for _ in range(BOOT)]
        p=float((np.sum(np.abs(flips)>=abs(np.mean(diff)))+1)/(BOOT+1))
        rows.append({'variant':variant,'comparison':label,'model_a':a,'model_b':b,'n':len(diff),'mean_abs_error_diff_A_minus_B':float(np.mean(diff)),'median_abs_error_diff_A_minus_B':float(np.median(diff)),'bootstrap_ci_low':float(np.percentile(boots,2.5)),'bootstrap_ci_high':float(np.percentile(boots,97.5)),'sign_flip_p_value':p})
# Variant A vs B
for mb in sorted(d.model_block.unique()):
    A=d[(d.variant=='A')&(d.model_block==mb)][['physical_experiment_id','observed','predicted']].rename(columns={'predicted':'pred_A'})
    B=d[(d.variant=='B')&(d.model_block==mb)][['physical_experiment_id','predicted']].rename(columns={'predicted':'pred_B'})
    m=A.merge(B,on='physical_experiment_id')
    if len(m)<3: continue
    diff=(m.observed-m.pred_A).abs()-(m.observed-m.pred_B).abs()
    boots=[float(np.mean(diff.iloc[RNG.integers(0,len(diff),len(diff))])) for _ in range(BOOT)]
    rows.append({'variant':'A_vs_B','comparison':'Variant A vs Variant B','model_a':mb,'model_b':mb,'n':len(diff),'mean_abs_error_diff_A_minus_B':float(np.mean(diff)),'median_abs_error_diff_A_minus_B':float(np.median(diff)),'bootstrap_ci_low':float(np.percentile(boots,2.5)),'bootstrap_ci_high':float(np.percentile(boots,97.5)),'sign_flip_p_value':np.nan})
pd.DataFrame(rows).to_csv(OUT/'paired_model_comparisons.csv',index=False,encoding='utf-8-sig')
res=pd.read_csv(OUT/'confirmatory_model_results.csv')
lo=res[res.protocol=='LOEO']; out=[]
for (target,mb),ga in lo[lo.variant=='A'].groupby(['target','model_block']):
    gb=lo[(lo.variant=='B')&(lo.target==target)&(lo.model_block==mb)]
    if gb.empty: continue
    for met in ['mae','rmse','r2']:
        va=float(ga[met].iloc[0]); vb=float(gb[met].iloc[0]); out.append({'target':target,'model_block':mb,'metric':met,'metric_A':va,'metric_B':vb,'absolute_difference':vb-va,'relative_difference':(vb-va)/abs(va) if va!=0 and np.isfinite(va) else np.nan})
pd.DataFrame(out).to_csv(OUT/'variant_A_B_sensitivity.csv',index=False,encoding='utf-8-sig')
gpr=pred[pred.model_block.str.contains('gpr',case=False,na=False)].copy(); gpr.to_csv(OUT/'gpr_uncertainty_results.csv',index=False,encoding='utf-8-sig')
status_update(paired_statistics_complete=True,gpr_uncertainty_complete=True)
print('04_paired_statistics complete', len(rows))
