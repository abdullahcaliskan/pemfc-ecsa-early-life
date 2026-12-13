
from phase11_lib import *
ensure(); stress=[]; supplier=[]; fam=[]; bounds=[]
for v in ['A','B']:
    df=pd.read_csv(OUT/f'prepared_variant_{v}.csv') if (OUT/f'prepared_variant_{v}.csv').exists() else load(v)
    target='ECSA_retention_30000'
    stress_groups=df.upl_v.astype(str)+'V_'+df.ast_rh_percent.astype(str)+'RH'
    for b in ['M1_stress_pls','M2_static_pls','M3_early_ridge','M3_early_gpr']:
        p,bd=run_model(df,v,target,b,'stress_combination_holdout',stress_groups); stress.append(p); bounds.append(bd)
        p,bd=run_model(df,v,target,b,'supplier_holdout',df.supplier); supplier.append(p); bounds.append(bd)
    # Experimental family holdout is heuristic; produce predictions but report grouping caveat.
    fam_groups=family_groups(df)
    for b in ['M1_stress_pls','M2_static_pls','M3_early_ridge']:
        p,bd=run_model(df,v,target,b,'experimental_family_holdout',fam_groups); fam.append(p); bounds.append(bd)
pstress=pd.concat(stress,ignore_index=True); psupp=pd.concat(supplier,ignore_index=True); pfam=pd.concat(fam,ignore_index=True)
pstress.to_csv(OUT/'stress_combination_holdout_predictions.csv',index=False,encoding='utf-8-sig')
psupp.to_csv(OUT/'supplier_holdout_predictions.csv',index=False,encoding='utf-8-sig')
pfam.to_csv(OUT/'experimental_family_holdout_predictions.csv',index=False,encoding='utf-8-sig')
group_summary(pstress).to_csv(OUT/'stress_combination_holdout_group_summary.csv',index=False,encoding='utf-8-sig')
group_summary(psupp).to_csv(OUT/'supplier_holdout_group_summary.csv',index=False,encoding='utf-8-sig')
group_summary(pfam).to_csv(OUT/'experimental_family_holdout_group_summary.csv',index=False,encoding='utf-8-sig')
old=pd.read_csv(OUT/'hyperparameter_boundary_report.csv') if (OUT/'hyperparameter_boundary_report.csv').exists() else pd.DataFrame()
new=pd.concat([x for x in bounds if len(x)],ignore_index=True) if any(len(x) for x in bounds) else pd.DataFrame()
pd.concat([old,new],ignore_index=True).to_csv(OUT/'hyperparameter_boundary_report.csv',index=False,encoding='utf-8-sig')
# append summaries to confirmatory results
base=pd.read_csv(OUT/'confirmatory_model_results.csv') if (OUT/'confirmatory_model_results.csv').exists() else pd.DataFrame()
res=pd.concat([base,summarize(pstress),summarize(psupp),summarize(pfam)],ignore_index=True)
res.to_csv(OUT/'confirmatory_model_results.csv',index=False,encoding='utf-8-sig')
(OUT/'experimental_family_holdout_status.md').write_text('Experimental-family groups were reconstructed heuristically from V2.1 modeling columns. Because reference/stress cells overlap article comparison families, these results are sensitivity analyses, not definitive domain-shift validation.\n',encoding='utf-8')
status_update(stress_holdout_complete=True,supplier_holdout_complete=True,experimental_family_holdout_complete=True)
print('03_domain_shift_holdouts complete', len(pstress), len(psupp), len(pfam))
