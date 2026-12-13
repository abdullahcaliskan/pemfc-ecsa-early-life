
import argparse
import hashlib
from phase11_lib import *
ensure()

def permutation_for(variant, permutation_index, values):
    variant_code = 0 if variant == 'A' else 1
    perm_rng = np.random.default_rng(np.random.SeedSequence([SEED, variant_code, int(permutation_index)]))
    return perm_rng.permutation(np.asarray(values, dtype=float))

def fingerprint(values):
    arr = np.asarray(values, dtype='<f8')
    return hashlib.sha256(arr.tobytes()).hexdigest()

def aggregate_results():
    allb = sorted(BDIR.glob('batch_*.csv'))
    agg = pd.concat([pd.read_csv(p) for p in allb], ignore_index=True) if allb else pd.DataFrame()
    if agg.empty:
        pd.DataFrame().to_csv(OUT/'valid_permutation_test_results.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame().to_csv(OUT/'permutation_uniqueness_validation.csv', index=False, encoding='utf-8-sig')
        return []
    res=[]
    for keys,g in agg.groupby(['variant','target','model_block']):
        obs=float(g.observed_mae.iloc[0]); vals=g.permuted_mae_vs_true.to_numpy(float); pval=float((sum(vals<=obs)+1)/(len(vals)+1))
        res.append(dict(zip(['variant','target','model_block'],keys), observed_metric='mae', observed_value=obs, null_mean=float(np.nanmean(vals)), null_std=float(np.nanstd(vals)), empirical_p_value=pval, permutation_count=int(len(vals)), random_seed=SEED, p_value_resolution=f'1/{len(vals)+1}'))
    pd.DataFrame(res).to_csv(OUT/'valid_permutation_test_results.csv', index=False, encoding='utf-8-sig')
    val_rows=[]
    for (variant, perm), g in agg.groupby(['variant','permutation_index']):
        fps=sorted(g.permutation_fingerprint.unique())
        val_rows.append({'variant':variant,'permutation_index':int(perm),'model_count':int(g.model_block.nunique()),'unique_fingerprint_count':len(fps),'same_permutation_models_share_fingerprint':len(fps)==1,'permutation_fingerprint':fps[0] if fps else ''})
    val=pd.DataFrame(val_rows)
    if not val.empty:
        val['fingerprint_unique_within_variant'] = val.groupby('variant')['permutation_fingerprint'].transform(lambda s: ~s.duplicated(keep=False))
    val.to_csv(OUT/'permutation_uniqueness_validation.csv', index=False, encoding='utf-8-sig')
    status_update(permutation_count_by_model={f'{r["variant"]}_{r["model_block"]}':int(r['permutation_count']) for r in res})
    return res

ap=argparse.ArgumentParser()
ap.add_argument('--start',type=int,default=1)
ap.add_argument('--count',type=int,default=25)
ap.add_argument('--models',default='M1_stress_pls,M3_early_ridge')
args=ap.parse_args(); models=[m for m in args.models.split(',') if m]; target='ECSA_retention_30000'
name=f"batch_{args.start:03d}_{args.start+args.count-1:03d}.csv"; batch_path=BDIR/name
if batch_path.exists():
    print('05_permutation_batch skipped_existing', name)
    aggregate_results()
    raise SystemExit(0)
loeo=pd.read_csv(OUT/'loeo_predictions.csv')
rows=[]
for v in ['A','B']:
    df=pd.read_csv(OUT/f'prepared_variant_{v}.csv') if (OUT/f'prepared_variant_{v}.csv').exists() else load(v)
    true=df[['physical_experiment_id',target]].copy().set_index('physical_experiment_id')[target]
    original_target=df[target].to_numpy(float)
    observed_by_model={}
    for mb in models:
        sub=loeo[(loeo.variant==v)&(loeo.target==target)&(loeo.model_block==mb)]
        observed_by_model[mb]=metrics(sub.observed, sub.predicted)['mae']
    for perm in range(args.start,args.start+args.count):
        permuted_target=permutation_for(v, perm, original_target)
        fp=fingerprint(permuted_target)
        for mb in models:
            dp=df.copy(); dp[target]=permuted_target
            if mb=='nested_selector':
                pr,_=nested(dp,v,target,'LOEO')
            else:
                pr,_=run_model(dp,v,target,mb,'LOEO')
            pr['observed_true']=pr.physical_experiment_id.map(true)
            mae=metrics(pr.observed_true,pr.predicted)['mae']
            rows.append({'variant':v,'target':target,'model_block':mb,'permutation_index':int(perm),'permutation_fingerprint':fp,'permuted_mae_vs_true':mae,'observed_mae':observed_by_model[mb],'random_seed':SEED,'seed_sequence':f'[{SEED},{0 if v=="A" else 1},{int(perm)}]'})
out=pd.DataFrame(rows); out.to_csv(batch_path,index=False,encoding='utf-8-sig')
aggregate_results()
print('05_permutation_batch complete', name, len(out))
