
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, Matern, WhiteKernel
ROOT=Path(__file__).resolve().parents[2]; IN=ROOT/'audit_v2_1'; OUT=ROOT/'modeling_phase_1_1'; FIG=OUT/'figures'; BDIR=OUT/'permutation_batches'
SEED=20260624; RNG=np.random.default_rng(SEED); BOOT=500
TARGETS=['ECSA_retention_30000','ECSA_future_retention_1000_to_30000','ECSA_future_loss_1000_to_30000']
FEATURES={
'B0_mean':[], 'B1_persistence':['ECSA_retention_1000'], 'B1_log_extrapolation':['ECSA_10','ECSA_100','ECSA_1000','ECSA_0'],
'M1_stress_pls':['upl_v','ast_rh_percent'], 'M2_static_pls':['upl_v','ast_rh_percent','ic_ratio','ionomer_ew_g_mol','pt_c_ratio_percent','pt_loading_mg_cm2','catalyst_material','supplier','support_type'],
'M3_early_ridge':['upl_v','ast_rh_percent','ECSA_0','ECSA_retention_1000'], 'M3_early_pls':['upl_v','ast_rh_percent','ECSA_0','ECSA_retention_1000'], 'M3_early_gpr':['upl_v','ast_rh_percent','ECSA_0','ECSA_retention_1000'],
'M3a_stress':['upl_v','ast_rh_percent'], 'M3a_stress_ECSA0':['upl_v','ast_rh_percent','ECSA_0'], 'M3a_stress_ECSA1000':['upl_v','ast_rh_percent','ECSA_retention_1000'], 'M3a_stress_ECSA0_ECSA1000':['upl_v','ast_rh_percent','ECSA_0','ECSA_retention_1000']}
CORE=['B0_mean','B1_persistence','B1_log_extrapolation','M1_stress_pls','M2_static_pls','M3_early_ridge','M3_early_pls','M3_early_gpr','M3a_stress','M3a_stress_ECSA0','M3a_stress_ECSA1000','M3a_stress_ECSA0_ECSA1000']
SELECTOR=['M1_stress_pls','M2_static_pls','M3_early_ridge','M3_early_gpr']
def ensure(): OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True); BDIR.mkdir(exist_ok=True)
def status_update(**kw):
 p=OUT/'checkpoint_status.json'; d=json.loads(p.read_text()) if p.exists() else {}; d.update(kw); p.write_text(json.dumps(d,indent=2),encoding='utf-8')
def load(v):
 d=pd.read_csv(IN/f"modeling_ready_variant_{'A_cell22' if v=='A' else 'B_cell35'}.csv").copy(); d['variant']=v; d['ECSA_future_retention_1000_to_30000']=d['ECSA_30000']/d['ECSA_1000']; d['ECSA_future_loss_1000_to_30000']=1-d['ECSA_future_retention_1000_to_30000']; return d
def prep(cols,df):
 num=[c for c in cols if pd.api.types.is_numeric_dtype(df[c])]; cat=[c for c in cols if c not in num]
 return ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)],remainder='drop')
def feats(df,name):
 cols=[c for c in FEATURES[name] if c in df.columns]
 bad=[c for c in cols if '30000' in c or c.startswith('AST_') or c in ['physical_experiment_id','canonical_cell_label','all_source_labels','catalyst_type_raw']]
 if bad: raise ValueError('leakage '+str(bad))
 return cols
def estimator(name,cols,df):
 pp=prep(cols,df)
 if name.endswith('pls') or name=='M1_stress_pls' or name=='M2_static_pls': return Pipeline([('pre',pp),('model',PLSRegression())]), {'model__n_components':[1,2]}
 if name.endswith('gpr'):
  ks=[ConstantKernel(1.0)*RBF(1.0)+WhiteKernel(1e-3),ConstantKernel(1.0)*Matern(1.0,nu=1.5)+WhiteKernel(1e-3),ConstantKernel(1.0)*Matern(1.0,nu=2.5)+WhiteKernel(1e-3)]
  return Pipeline([('pre',pp),('model',GaussianProcessRegressor(normalize_y=True,random_state=SEED,optimizer=None))]), {'model__kernel':ks}
 return Pipeline([('pre',pp),('model',Ridge())]), {'model__alpha':[0.1,1.0,10.0]}
def metrics(y,p):
 y=np.asarray(y,float); p=np.asarray(p,float); ok=np.isfinite(y)&np.isfinite(p); y=y[ok]; p=p[ok]
 if len(y)<2: return dict(n=len(y),mae=np.nan,rmse=np.nan,r2=np.nan,spearman=np.nan,calibration_slope=np.nan,calibration_intercept=np.nan)
 slope,inter=(np.nan,np.nan) if len(np.unique(p))<2 else np.linalg.lstsq(np.vstack([p,np.ones(len(p))]).T,y,rcond=None)[0]
 return dict(n=len(y),mae=mean_absolute_error(y,p),rmse=np.sqrt(mean_squared_error(y,p)),r2=r2_score(y,p),spearman=spearmanr(y,p).correlation if len(np.unique(p))>1 else np.nan,calibration_slope=slope,calibration_intercept=inter)
def fit_pred(df,tr,te,target,name):
 y=df[target].to_numpy(float)
 if name=='B0_mean': return np.full(len(te),np.nanmean(y[tr])),np.full(len(te),np.nan),'mean','{}'
 if name=='B1_persistence' and target=='ECSA_retention_30000': return df.iloc[te]['ECSA_retention_1000'].to_numpy(float),np.full(len(te),np.nan),'persistence','{}'
 if name=='B1_log_extrapolation' and target=='ECSA_retention_30000':
  out=[]
  for _,r in df.iloc[te].iterrows():
   yy=np.array([r.ECSA_10/r.ECSA_0,r.ECSA_100/r.ECSA_0,r.ECSA_1000/r.ECSA_0],float); xx=np.log10([10,100,1000])
   out.append(float(np.polyval(np.polyfit(xx,yy,1),np.log10(30000))) if np.isfinite(yy).all() else np.nanmean(y[tr]))
  return np.array(out),np.full(len(te),np.nan),'log_extrapolation','{}'
 cols=feats(df,name); pipe,grid=estimator(name,cols,df.iloc[tr]); cv=KFold(n_splits=min(5,len(tr)),shuffle=True,random_state=SEED)
 gs=GridSearchCV(pipe,grid,scoring='neg_mean_absolute_error',cv=cv,error_score=np.nan)
 with warnings.catch_warnings(): warnings.simplefilter('ignore'); gs.fit(df.iloc[tr][cols],y[tr])
 best=gs.best_estimator_; X=df.iloc[te][cols]
 if name.endswith('gpr'):
  Xt=best.named_steps['pre'].transform(X); pred,std=best.named_steps['model'].predict(Xt,return_std=True); return pred,std,str(best.named_steps['model'].kernel_),json.dumps(gs.best_params_,default=str)
 return best.predict(X).ravel(),np.full(len(te),np.nan),str(gs.best_params_),json.dumps(gs.best_params_,default=str)
def splits(df,groups=None):
 if groups is None: return [([j for j in range(len(df)) if j!=i],[i],df.iloc[i].physical_experiment_id) for i in range(len(df))]
 arr=np.asarray(groups); out=[]
 for g in sorted(pd.Series(arr).dropna().unique()):
  te=np.where(arr==g)[0].tolist(); tr=[i for i in range(len(df)) if i not in te]
  if len(tr)>3 and te: out.append((tr,te,g))
 return out
def run_model(df,variant,target,name,protocol='LOEO',groups=None):
 rows=[]; bounds=[]
 for tr,te,label in splits(df,groups):
  pred,std,kern,params=fit_pred(df,tr,te,target,name)
  for n,i in enumerate(te): rows.append({'variant':variant,'target':target,'protocol':protocol,'model_block':name,'outer_group':label,'physical_experiment_id':df.iloc[i].physical_experiment_id,'canonical_cell_label':df.iloc[i].canonical_cell_label,'supplier':df.iloc[i].supplier,'upl_v':df.iloc[i].upl_v,'ast_rh_percent':df.iloc[i].ast_rh_percent,'observed':df.iloc[i][target],'predicted':pred[n],'pred_std':std[n],'pi95_low':pred[n]-1.96*std[n] if np.isfinite(std[n]) else np.nan,'pi95_high':pred[n]+1.96*std[n] if np.isfinite(std[n]) else np.nan,'kernel':kern,'selected_params':params})
  if name.endswith('gpr'): bounds.append({'variant':variant,'target':target,'protocol':protocol,'model_block':name,'outer_group':label,'kernel':kern,'possible_boundary':False,'note':'GPR used optimizer=None; fixed kernel candidates selected by inner CV.'})
 return pd.DataFrame(rows),pd.DataFrame(bounds)
def summarize(pred):
 rows=[]
 for keys,g in pred.groupby(['variant','target','protocol','model_block']):
  y=g.observed.to_numpy(float); p=g.predicted.to_numpy(float); m=metrics(y,p); rows.append(dict(zip(['variant','target','protocol','model_block'],keys),**m,pi95_coverage=float(np.nanmean((y>=g.pi95_low)&(y<=g.pi95_high))) if g.pred_std.notna().any() else np.nan,mean_pi95_width=float(np.nanmean(g.pi95_high-g.pi95_low)) if g.pred_std.notna().any() else np.nan))
 return pd.DataFrame(rows)
def group_summary(pred):
 rows=[]
 for keys,g in pred.groupby(['variant','target','protocol','model_block','outer_group']):
  y=g.observed.to_numpy(float); p=g.predicted.to_numpy(float); m=metrics(y,p); rows.append(dict(zip(['variant','target','protocol','model_block','outer_group'],keys),n=len(g),mae=m['mae'],rmse=m['rmse'],r2=m['r2'],bias=float(np.nanmean(y-p)),observed_min=float(np.nanmin(y)),observed_max=float(np.nanmax(y)),predicted_min=float(np.nanmin(p)),predicted_max=float(np.nanmax(p))))
 return pd.DataFrame(rows)
def family_groups(df):
 out=[]
 for _,r in df.iterrows():
  if str(r.catalyst_material)=='PtCo': out.append('Pt_vs_PtCo')
  elif str(r.support_type)=='LSA': out.append('HSA_vs_LSA_support')
  elif r.ic_ratio!=0.5: out.append('I_C_variation')
  elif r.ionomer_ew_g_mol!=790: out.append('Ionomer_EW_variation')
  elif r.pt_c_ratio_percent!=50: out.append('Pt_C_variation')
  else: out.append('reference_or_stress')
 return np.array(out)
def nested(df,variant,target,protocol='LOEO',groups=None):
 rows=[]; choices=[]
 for tr,te,label in splits(df,groups):
  best=(1e9,None); tr_arr=np.array(tr); kf=KFold(n_splits=min(5,len(tr_arr)),shuffle=True,random_state=SEED)
  for cand in ['M1_stress_pls','M2_static_pls','M3_early_ridge','M3_early_gpr']:
   pp=[]; yy=[]
   for inner_tr,inner_te in kf.split(tr_arr):
    tr2=tr_arr[inner_tr].tolist(); te2=tr_arr[inner_te].tolist(); pred,_,_,_=fit_pred(df,tr2,te2,target,cand); pp.extend(pred); yy.extend(df.iloc[te2][target].to_numpy(float))
   mae=mean_absolute_error(yy,pp)
   if mae<best[0]: best=(mae,cand)
  pred,std,kern,params=fit_pred(df,tr,te,target,best[1]); choices.append({'variant':variant,'target':target,'protocol':protocol,'outer_group':label,'selected_model':best[1],'selector_inner_mae':best[0]})
  for n,i in enumerate(te): rows.append({'variant':variant,'target':target,'protocol':protocol,'model_block':'nested_selector','outer_group':label,'physical_experiment_id':df.iloc[i].physical_experiment_id,'canonical_cell_label':df.iloc[i].canonical_cell_label,'supplier':df.iloc[i].supplier,'upl_v':df.iloc[i].upl_v,'ast_rh_percent':df.iloc[i].ast_rh_percent,'observed':df.iloc[i][target],'predicted':pred[n],'pred_std':std[n],'pi95_low':pred[n]-1.96*std[n] if np.isfinite(std[n]) else np.nan,'pi95_high':pred[n]+1.96*std[n] if np.isfinite(std[n]) else np.nan,'kernel':kern,'selected_params':params})
 return pd.DataFrame(rows),pd.DataFrame(choices)
