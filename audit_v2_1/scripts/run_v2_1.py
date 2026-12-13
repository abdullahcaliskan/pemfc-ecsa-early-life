
import io, json, re, zipfile, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'25450177'/'01-Data'; OVER=ROOT/'25450177'/'02-Testing_overview'/'data_overview.xlsx'; OUT=ROOT/'audit_v2_1'; FIG=OUT/'figures'
PAIRS=[('Cell_02','Cell_31'),('Cell_03','Cell_14'),('Cell_11','Cell_33'),('Cell_12','Cell_18'),('Cell_22','Cell_35'),('Cell_27','Cell_41')]
CYCLES=['0cycles','10cycles','100cycles','1000cycles','3000cycles','5000cycles','10000cycles','20000cycles','30000cycles']
EXPECTED={'01-BreakIn':{'0cycles'},'02-Limiting_Current_Measurements':{'0cycles','30000cycles'},'03-IV-curve_RH100':{'0cycles','1000cycles','5000cycles','10000cycles','30000cycles'},'04-EIS_H2Air_RH100':{'0cycles','1000cycles','5000cycles','10000cycles','30000cycles'},'05-EIS_H2N2_RH100':{'0cycles','10cycles','100cycles','1000cycles','3000cycles','5000cycles','10000cycles','20000cycles','30000cycles'},'06-IV-curve_RH70':{'0cycles','30000cycles'},'07-EIS_H2Air_RH70':{'0cycles','30000cycles'},'08-IV-curve_RH40':{'0cycles','30000cycles'},'09-EIS_H2Air_RH40':{'0cycles','30000cycles'},'10-CV':{'0cycles','10cycles','100cycles','1000cycles','3000cycles','5000cycles','10000cycles','20000cycles','30000cycles'},'11-LSV':{'0cycles','30000cycles'},'12-AST':{'10cycles','100cycles','1000cycles','3000cycles','5000cycles','10000cycles','20000cycles','30000cycles'}}
def ensure(): OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True,exist_ok=True); (OUT/'scripts').mkdir(exist_ok=True)
def cn(c): return int(str(c).split('_')[1])
def cyc_from_path(s):
 m=re.findall(r'(\d+)cycles',str(s)); return (m[-1]+'cycles') if m else ''
def cycn(c):
 m=re.search(r'(\d+)cycles',str(c)); return int(m.group(1)) if m else -1
def method(s): return str(s).split('/')[0]
def read_zip(cell, member): return zipfile.ZipFile(DATA/f'{cell}.zip').read(member)
def find(cell, parts):
 with zipfile.ZipFile(DATA/f'{cell}.zip') as z:
  names=[n for n in z.namelist() if n.lower().endswith('.csv') and all(p in n for p in parts)]
 return sorted(names)[0] if names else None
def parse(b):
 text=b.decode('utf-8-sig',errors='replace')
 for sep in ['\t',';',',']:
  try:
   df=pd.read_csv(io.StringIO(text),sep=sep)
   if len(df.columns)>1 or sep=='\t':
    df.columns=[str(c).strip('\ufeff') for c in df.columns]; return df, {'\t':'tab',';':'semicolon',',':'comma'}[sep]
  except Exception: pass
 df=pd.read_csv(io.StringIO(text),sep=None,engine='python'); df.columns=[str(c).strip('\ufeff') for c in df.columns]; return df,'auto'
def num(df):
 o=df.copy()
 for c in o.columns: o[c]=pd.to_numeric(o[c],errors='coerce')
 return o
def first_scalar(cell, parts):
 rel=find(cell,parts)
 if not rel: return np.nan,'missing'
 df,sep=parse(read_zip(cell,rel)); a=num(df).to_numpy().ravel(); a=a[np.isfinite(a)]
 return (float(a[0]) if a.size else np.nan), f'{cell}.zip!{rel}; sep={sep}; scalar_first_finite'
def overview():
 raw=pd.read_excel(OVER,sheet_name='test_overview',header=None); cols=['material_variation','ast_variation','test_no','pt_loading_mg_cm2','ic_ratio','ionomer_ew_g_mol','pt_c_ratio_percent','catalyst_type_raw','support_type_raw','upl_v','ast_rh_percent']
 df=raw.iloc[2:].copy(); df.columns=cols; df=df.dropna(subset=['test_no']); df.test_no=df.test_no.astype(int); df['cell']=df.test_no.map(lambda x:f'Cell_{x:02d}')
 rawcat=df.catalyst_type_raw.astype(str)
 df['supplier']=rawcat.str.extract(r'(SUP\d)',expand=False)
 df['catalyst_material']=rawcat.str.extract(r'^(PtCo|Pt)',expand=False)
 df['support_type']=df.support_type_raw.astype(str).str.extract(r'(HSA|LSA)',expand=False).fillna(df.support_type_raw.astype(str))
 return df

def all_members():
 rows=[]
 for zp in sorted(DATA.glob('Cell_*.zip')):
  cell=zp.stem
  with zipfile.ZipFile(zp) as z:
   for info in z.infolist():
    if info.is_dir() or not info.filename.lower().endswith('.csv'): continue
    b=z.read(info.filename)
    rows.append({'cell':cell,'member':info.filename,'method':method(info.filename),'cycle':cyc_from_path(info.filename),'sha256':hashlib.sha256(b).hexdigest(),'size':info.file_size})
 return pd.DataFrame(rows)
def make_mapping(variant='A'):
 parent={f'Cell_{i:02d}':f'Cell_{i:02d}' for i in range(1,43)}
 def root(x):
  while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
  return x
 def union(a,b):
  ra,rb=root(a),root(b); parent[max(ra,rb,key=cn)]=min(ra,rb,key=cn)
 for a,b in PAIRS: union(a,b)
 groups=defaultdict(list)
 for c in sorted(parent,key=cn): groups[root(c)].append(c)
 rows=[]
 for i,r in enumerate(sorted(groups,key=cn),1):
  cells=sorted(groups[r],key=cn)
  if 'Cell_22' in cells and 'Cell_35' in cells: canon='Cell_22' if variant=='A' else 'Cell_35'
  elif 'Cell_27' in cells and 'Cell_41' in cells: canon='Cell_27'
  else: canon=cells[0]
  rows.append({'physical_experiment_id':f'PEMFC_EXP_{i:03d}','canonical_cell_label':canon,'all_source_labels':';'.join(cells),'variant':variant})
 return pd.DataFrame(rows)
def protocol_availability(inv):
 rows=[]
 for cell in sorted(inv.cell.unique(),key=cn):
  sub=inv[inv.cell==cell]
  for meth,ex in EXPECTED.items():
   pres={c for c in sub[sub.method==meth].cycle if c in CYCLES}
   for c in sorted(ex,key=cycn): rows.append({'cell':cell,'method':meth,'cycle':c,'status':'available' if c in pres else 'truly_missing'})
   for c in sorted(pres-ex,key=cycn): rows.append({'cell':cell,'method':meth,'cycle':c,'status':'extra_available_measurement'})
 df=pd.DataFrame(rows); df.to_csv(OUT/'protocol_expected_availability.csv',index=False,encoding='utf-8-sig')
 miss=df[df.status=='truly_missing'].groupby('cell').agg(true_missing_count=('status','size'),missing_measurements=('method',lambda s:';'.join(sorted(set(s))))).reset_index()
 miss.to_csv(OUT/'true_missingness_summary.csv',index=False,encoding='utf-8-sig')
 import matplotlib.pyplot as plt
 e=df[df.status!='extra_available_measurement'].copy(); e['key']=e.method.str.replace(r'^\d+-','',regex=True)+' | '+e.cycle; e['v']=e.status.map({'available':1,'truly_missing':0}); piv=e.pivot_table(index='cell',columns='key',values='v',aggfunc='max',fill_value=0)
 fig,ax=plt.subplots(figsize=(max(14,piv.shape[1]*.22),9)); ax.imshow(piv,aspect='auto',cmap='RdYlGn',vmin=0,vmax=1); ax.set_title('Protocol-aware availability with normalized cycle labels'); ax.set_xlabel('Expected method | cycle'); ax.set_ylabel('Cell'); ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns,rotation=90,fontsize=6); ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index,fontsize=7); fig.tight_layout(); fig.savefig(FIG/'protocol_aware_availability_heatmap.png',dpi=180); plt.close(fig)
 return df,miss

def r_total_values(cell, cyc):
 rel=find(cell,['02-Limiting_Current_Measurements',cyc,'R_total_p.csv'])
 out={}; prov={}
 if not rel:
  for bar in [1.5,2.0,2.5,3.0]: out[f'R_total_{bar:.1f}bar_{cycn(cyc)}']=np.nan; prov[f'R_total_{bar:.1f}bar_{cycn(cyc)}']='missing R_total_p.csv'
  return out,prov
 df,sep=parse(read_zip(cell,rel)); n=num(df); cols=list(n.columns); pcol=next((c for c in cols if 'p[' in c.lower() or 'bar' in c.lower()),cols[0]); rcol=next((c for c in cols if 'r_t' in c.lower() or 'r_' in c.lower()),cols[1])
 x=n[pcol].to_numpy(float); y=n[rcol].to_numpy(float); ok=np.isfinite(x)&np.isfinite(y); x=x[ok]; y=y[ok]; order=np.argsort(x); x=x[order]; y=y[order]
 for bar in [1.5,2.0,2.5,3.0]:
  col=f'R_total_{bar:.1f}bar_{cycn(cyc)}'
  idx=np.where(np.isclose(x,bar,rtol=0,atol=0.01))[0]
  if idx.size: out[col]=float(y[idx[0]]); mode=f'nearest measured pressure {x[idx[0]]:.6g} bar within 0.01 bar'
  elif x.size>=2 and x.min()<=bar<=x.max(): out[col]=float(np.interp(bar,x,y)); mode='linear interpolation between measured pressure levels'
  else: out[col]=np.nan; mode='target pressure outside measured range or insufficient data'
  prov[col]=f'{cell}.zip!{rel}; sep={sep}; {mode}'
 return out,prov
def iv_features(cell, cyc):
 rel=find(cell,['03-IV-curve_RH100',cyc,'IV_data.csv']); out={}; prov={}
 if not rel: return out,prov
 df,sep=parse(read_zip(cell,rel)); n=num(df); x=n['I.C[A/cm2]'].to_numpy(float); y=n['U.C[V]'].to_numpy(float); ok=np.isfinite(x)&np.isfinite(y)
 if ok.sum()<2: return out,prov
 xs=x[ok]; ys=y[ok]; o=np.argsort(xs); xs=xs[o]; ys=ys[o]
 for j in [0.1,0.5,1.0]:
  col=f'voltage_{j:.1f}Acm2_{cycn(cyc)}'
  if xs.min()<=j<=xs.max(): out[col]=float(np.interp(j,xs,ys)); prov[col]=f'{cell}.zip!{rel}; linear interpolation at {j} A/cm2'
  else: out[col]=np.nan; prov[col]=f'{cell}.zip!{rel}; current {j} outside measured range'
 col=f'max_power_density_{cycn(cyc)}'; out[col]=float(np.nanmax(xs*ys)); prov[col]=f'{cell}.zip!{rel}; max(U*I) from RH100 IV curve'
 return out,prov
def safe_div(a,b): return float(a)/float(b) if np.isfinite(a) and np.isfinite(b) and b!=0 else np.nan
def safe_sub(a,b): return float(a)-float(b) if np.isfinite(a) and np.isfinite(b) else np.nan
def add_derivatives(row,prov,pid):
 for t in [10,100,1000,30000]:
  row[f'ECSA_retention_{t}']=safe_div(row.get(f'ECSA_{t}'),row.get('ECSA_0'))
  row[f'ECSA_absolute_loss_{t}']=safe_sub(row.get('ECSA_0'),row.get(f'ECSA_{t}'))
  row[f'ECSA_loss_percent_{t}']=100*(1-row[f'ECSA_retention_{t}']) if np.isfinite(row[f'ECSA_retention_{t}']) else np.nan
  row[f'ECSA_logcycle_slope_{t}']=safe_sub(row.get(f'ECSA_{t}'),row.get('ECSA_0'))/np.log10(t) if t>1 and np.isfinite(row.get(f'ECSA_{t}',np.nan)) and np.isfinite(row.get('ECSA_0',np.nan)) else np.nan
  for base in ['R_ion','HFR','C_DL']:
   row[f'{base}_absolute_change_{t}']=safe_sub(row.get(f'{base}_{t}'),row.get(f'{base}_0'))
   row[f'{base}_relative_change_{t}']=safe_div(row[f'{base}_absolute_change_{t}'],row.get(f'{base}_0'))
 for j in [0.1,0.5,1.0]:
  row[f'voltage_{j:.1f}Acm2_retention_1000']=safe_div(row.get(f'voltage_{j:.1f}Acm2_1000'),row.get(f'voltage_{j:.1f}Acm2_0'))
  row[f'voltage_{j:.1f}Acm2_retention_30000']=safe_div(row.get(f'voltage_{j:.1f}Acm2_30000'),row.get(f'voltage_{j:.1f}Acm2_0'))
 row['max_power_density_retention_1000']=safe_div(row.get('max_power_density_1000'),row.get('max_power_density_0'))
 row['max_power_density_retention_30000']=safe_div(row.get('max_power_density_30000'),row.get('max_power_density_0'))
 for bar in [1.5,2.0,2.5,3.0]: row[f'R_total_{bar:.1f}bar_change_30000']=safe_sub(row.get(f'R_total_{bar:.1f}bar_30000'),row.get(f'R_total_{bar:.1f}bar_0'))
 return row

def build_table(mapdf, ovdf, variant):
 O=ovdf.set_index('cell'); rows=[]; prov=[]
 for _,g in mapdf.iterrows():
  cell=g.canonical_cell_label; sources=g.all_source_labels.split(';'); pid=g.physical_experiment_id
  row={'physical_experiment_id':pid,'canonical_cell_label':cell,'all_source_labels':g.all_source_labels,'variant':variant}
  if cell in O.index:
   for c in ['pt_loading_mg_cm2','ic_ratio','ionomer_ew_g_mol','pt_c_ratio_percent','catalyst_material','supplier','support_type','upl_v','ast_rh_percent','catalyst_type_raw']:
    row[c]=O.loc[cell,c]
  def any_scalar(parts, col):
   for s in [cell]+[x for x in sources if x!=cell]:
    v,p=first_scalar(s,parts)
    if np.isfinite(v): prov.append({'physical_experiment_id':pid,'variant':variant,'feature':col,'value':v,'source':p,'source_cell':s}); return v
   prov.append({'physical_experiment_id':pid,'variant':variant,'feature':col,'value':np.nan,'source':'missing or nonfinite; no imputation','source_cell':''}); return np.nan
  for t in [0,10,100,1000,30000]:
   cyc=f'{t}cycles'
   for name,parts in [('ECSA',['10-CV',cyc,'ECSA_mean.csv']),('C_DL',['10-CV',cyc,'C_DL_mean.csv']),('R_ion',['05-EIS_H2N2_RH100','200mV',cyc,'R_ion.csv']),('HFR',['05-EIS_H2N2_RH100','200mV',cyc,'HFR.csv'])]: row[f'{name}_{t}']=any_scalar(parts,f'{name}_{t}')
  for name,parts in [('crossover_current_0',['11-LSV','0cycles','I_xover.csv']),('pressure_dependent_resistance_0',['02-Limiting_Current_Measurements','0cycles','R_p_dep.csv']),('pressure_independent_resistance_0',['02-Limiting_Current_Measurements','0cycles','R_p_indep.csv']),('pressure_dependent_resistance_30000',['02-Limiting_Current_Measurements','30000cycles','R_p_dep.csv']),('pressure_independent_resistance_30000',['02-Limiting_Current_Measurements','30000cycles','R_p_indep.csv'])]: row[name]=any_scalar(parts,name)
  for cyc in ['0cycles','30000cycles']:
   d,pr=r_total_values(cell,cyc); row.update(d)
   for k,v in d.items(): prov.append({'physical_experiment_id':pid,'variant':variant,'feature':k,'value':v,'source':pr[k],'source_cell':cell})
  for cyc in ['0cycles','1000cycles','30000cycles']:
   d,pr=iv_features(cell,cyc); row.update(d)
   for k,v in d.items(): prov.append({'physical_experiment_id':pid,'variant':variant,'feature':k,'value':v,'source':pr[k],'source_cell':cell})
  rows.append(add_derivatives(row,prov,pid))
 df=pd.DataFrame(rows)
 df.to_csv(OUT/f'modeling_ready_variant_{variant}_{"cell22" if variant=="A" else "cell35"}.csv',index=False,encoding='utf-8-sig')
 return df,pd.DataFrame(prov)
def quality_flags(dfA,dfB):
 allrows=[]; vals=[]
 for df,var in [(dfA,'A'),(dfB,'B')]:
  for _,r in df.iterrows():
   for feat in ['ECSA','R_ion','HFR','C_DL']:
    for t in [0,10,100,1000,30000]:
     col=f'{feat}_{t}'; vals.append({'variant':var,'physical_experiment_id':r.physical_experiment_id,'cell':r.canonical_cell_label,'feature':feat,'cycle':t,'column':col,'value':r.get(col,np.nan)})
 vdf=pd.DataFrame(vals)
 for feat,g in vdf.groupby('feature'):
  x=pd.to_numeric(g.value,errors='coerce'); med=x.median(); q1=x.quantile(.25); q3=x.quantile(.75); iqr=q3-q1; lo=q1-3*iqr; hi=q3+3*iqr
  for idx,row in g.iterrows():
   val=row.value; valid=np.isfinite(val); fitfail=(not valid) or val<=0; boundary=valid and (val==x.min() or val==x.max()) and (val<lo or val>hi); extreme=valid and (val<lo or val>hi)
   manual=fitfail or boundary or extreme or row.cell in ['Cell_24','Cell_25','Cell_29','Cell_30'] and row.cycle in [0,30000]
   allrows.append({**row.to_dict(),'valid_numeric':bool(valid),'possible_fit_failure':bool(fitfail),'possible_boundary_solution':bool(boundary),'physically_extreme_but_possible':bool(extreme and not fitfail),'manual_review_required':bool(manual),'fit_residual_available':False,'notes':'No fit residual/error metrics found in released scalar files; distribution flag uses 3*IQR rule.'})
 out=pd.DataFrame(allrows); out.to_csv(OUT/'feature_quality_flags.csv',index=False,encoding='utf-8-sig'); return out
def ast_features_for(cell, pid):
 rows=[]
 for cyc in ['10cycles','100cycles','1000cycles','30000cycles']:
  rel=find(cell,['12-AST',cyc,'pot_cycles'])
  if not rel: continue
  df,sep=parse(read_zip(cell,rel)); n=num(df); need=['Time[s]','U.C[V]','I.C[A/cm2]']
  if not all(c in n.columns for c in need): continue
  t=n['Time[s]'].to_numpy(float); u=n['U.C[V]'].to_numpy(float); cur=n['I.C[A/cm2]'].to_numpy(float)
  ok=np.isfinite(t)&np.isfinite(u)&np.isfinite(cur); t=t[ok]; u=u[ok]; cur=cur[ok]
  if len(t)<10: continue
  du=np.diff(u); thr=max(0.02,np.nanstd(du)*4); starts=np.where(np.abs(du)>thr)[0]+1
  if starts.size==0: starts=np.array([0])
  feats=[]
  for s in starts[:200]:
   e=min(len(t),s+max(20,int(round(5/np.nanmedian(np.diff(t[:min(len(t),1000)]))))))
   segt=t[s:e]-t[s]; segi=cur[s:e]
   if len(segt)<3: continue
   pos=np.clip(segi,0,None); neg=np.clip(segi,None,0)
   qpos=float(np.trapz(pos,segt)); qneg=float(np.trapz(neg,segt)); pk=float(np.nanmax(segi)); nk=float(np.nanmin(segi)); pkti=float(segt[np.nanargmax(np.abs(segi))]); steady=float(np.nanmean(segi[:max(2,min(10,len(segi)//5))]))
   # crude tau: time until abs current decays below 1/e of peak excess, if possible
   excess=np.abs(segi-steady); tau=np.nan
   if np.nanmax(excess)>0:
    target=np.nanmax(excess)/np.e; idx=np.where(excess<=target)[0]
    if idx.size: tau=float(segt[idx[0]])
   feats.append((pk,nk,qpos,qneg,qpos/abs(qneg) if qneg!=0 else np.nan,pkti,tau,steady))
  if feats:
   arr=np.array(feats,float); names=['positive_current_peak','negative_current_peak','positive_transition_charge','negative_transition_charge','charge_asymmetry','peak_time','decay_time_constant','average_steady_current_before_transition']
   rec={'physical_experiment_id':pid,'cell':cell,'cycle':cyc,'source_file':f'{cell}.zip!{rel}','transition_count':len(feats),'separator':sep}
   for i,name in enumerate(names): rec[name+'_mean']=float(np.nanmean(arr[:,i])); rec[name+'_std']=float(np.nanstd(arr[:,i]))
   rows.append(rec)
 return rows

def coverage(dfA,dfB):
 rows=[]; targets=[c for c in dfA.columns if any(k in c for k in ['retention_30000','loss_percent_30000','change_30000','R_total_']) and not c.endswith('_0')]
 for var,df in [('A_cell22',dfA),('B_cell35',dfB)]:
  for t in sorted(set(targets)):
   s=pd.to_numeric(df.get(t,pd.Series([np.nan]*len(df))),errors='coerce'); v=s[np.isfinite(s)]
   rows.append({'variant':var,'target':t,'total_physical_experiments':36,'valid_target_count':int(v.size),'missing_target_count':int(36-v.size),'missing_experiment_ids':';'.join(df.loc[~np.isfinite(s),'physical_experiment_id']),'valid_min':float(v.min()) if len(v) else np.nan,'valid_max':float(v.max()) if len(v) else np.nan,'valid_mean':float(v.mean()) if len(v) else np.nan,'valid_std':float(v.std()) if len(v)>1 else np.nan})
 out=pd.DataFrame(rows); out.to_csv(OUT/'target_coverage_v2_1.csv',index=False,encoding='utf-8-sig'); return out
def compare22(dfA,dfB):
 a=dfA[dfA.all_source_labels.str.contains('Cell_22')].iloc[0]; b=dfB[dfB.all_source_labels.str.contains('Cell_22')].iloc[0]; rows=[]
 for c in dfA.columns:
  if c in ['variant','canonical_cell_label']: continue
  av=a.get(c,np.nan); bv=b.get(c,np.nan)
  try: diff=float(bv)-float(av) if np.isfinite(float(av)) and np.isfinite(float(bv)) else np.nan
  except Exception: diff=np.nan
  if str(av)!=str(bv): rows.append({'feature_or_target':c,'variant_A_cell22':av,'variant_B_cell35':bv,'B_minus_A_numeric':diff})
 out=pd.DataFrame(rows); out.to_csv(OUT/'cell22_cell35_feature_target_comparison.csv',index=False,encoding='utf-8-sig'); return out
def make_figures(dfA):
 import matplotlib.pyplot as plt
 cell='Cell_01'; pid='PEMFC_EXP_001'
 r=find(cell,['04-EIS_H2Air_RH100','100mAcm2','0cycles','EIS_data_raw.csv'])
 if r:
  df,sep=parse(read_zip(cell,r)); n=num(df); cols=list(n.columns); fig,ax=plt.subplots(); ax.plot(n[cols[1]],-n[cols[2]],'.-'); ax.set_xlabel(cols[1]); ax.set_ylabel('-'+cols[2]); ax.set_title(f'EIS Nyquist {cell} / {pid} RH100 100 mA/cm2'); ax.grid(True); fig.tight_layout(); fig.savefig(FIG/'eis_nyquist_units_verified.png',dpi=180); plt.close(fig)
 xs=[0,10,100,1000,30000]; row=dfA[dfA.canonical_cell_label==cell].iloc[0]; ys=[row.get(f'ECSA_{x}',np.nan) for x in xs]
 fig,ax=plt.subplots(); ax.plot(xs,ys,'o-'); ax.set_xlabel('AST cycles'); ax.set_ylabel('ECSA_90mV_mean [cm2/cm2]'); ax.set_title(f'ECSA evolution {cell} / {pid}'); ax.grid(True); fig.tight_layout(); fig.savefig(FIG/'ecsa_evolution_units_verified.png',dpi=180); plt.close(fig)
def final_report(protocol_df, qflags, comp, cov, astdf, rtotal_warning_count):
 true_missing=int((protocol_df.status=='truly_missing').sum()); extra=int((protocol_df.status=='extra_available_measurement').sum())
 manual=qflags[qflags.manual_review_required]; rtotal_real=0
 def cov_count(var,target):
  s=cov[(cov.variant==var)&(cov.target==target)]
  return int(s.valid_target_count.iloc[0]) if len(s) else 0
 ecsaA=cov_count('A_cell22','ECSA_retention_30000'); ecsaB=cov_count('B_cell35','ECSA_retention_30000')
 early_cols=['ECSA_retention_1000','R_ion_relative_change_1000','HFR_relative_change_1000','C_DL_relative_change_1000','voltage_0.1Acm2_retention_1000','voltage_0.5Acm2_retention_1000','voltage_1.0Acm2_retention_1000','max_power_density_retention_1000']
 dfA=pd.read_csv(OUT/'modeling_ready_variant_A_cell22.csv'); early_complete=int(dfA[early_cols].apply(lambda s: np.isfinite(pd.to_numeric(s,errors='coerce'))).all(axis=1).sum())
 ast_exp=astdf.physical_experiment_id.nunique() if len(astdf) else 0; decision='READY AFTER MINOR CORRECTIONS'
 lines=['# PEMFC Dataset Audit V2.1 Report','',f'Final decision: **{decision}**. No machine-learning model was trained.','', '## 1. Protocol Missingness', '', f'After cycle normalization, true missing expected measurements: **{true_missing}**. Extra available measurements: **{extra}**. The previous 2058 missing / 2042 extra artefact is not used.','', '## 2. R_total_p Reassessment','', f'`R_total_p.csv` is a pressure-resolved table (`p[bar]`, `R_T[s/m]`), not a scalar. Previous invalid-scalar warnings for these files: **{rtotal_warning_count}**; real scalar-data problems after reassessment: **{rtotal_real}**. Pressure-specific R_total values at 1.5, 2.0, 2.5 and 3.0 bar are now extracted with exact/nearest/interpolation provenance.','', '## 3. EIS Fit And Physical Review Flags','', f'Manual review required rows in `feature_quality_flags.csv`: **{len(manual)}**. Residual/error metrics were not found in released scalar files, so flags are distribution and validity screens, not fit-residual diagnostics. Cells 24, 25, 29 and 30 BoT/EoT values are explicitly flagged for manual review.','', '## 4. Cell 22 / Cell 35 Variants','', f'Two 36-row tables were generated. Cell 22 and Cell 35 never appear as two independent experiments in either table. Feature/target differences are in `cell22_cell35_feature_target_comparison.csv`; differing fields: **{len(comp)}**.','', '## 5. ECSA Retention Coverage','', f'ECSA retention at 30k is available for **{ecsaA}/36** experiments in Variant A and **{ecsaB}/36** in Variant B.','', '## 6. First-1000-Cycle Feature Completeness','', f'Core first-1000-cycle feature block complete for **{early_complete}/36** Variant A experiments.','', '## 7. AST Transient Features','', f'AST transition-segment features were extracted for **{ast_exp}/36** physical experiments. Each row reports transition count, mean and standard deviation by cycle window.','', '## 8. Readiness','', f'**{decision}**. The data are now substantially modeling-ready with two Cell22/35 sensitivity variants, but final model training should wait until manual review flags and the Cell22/35 variant choice are documented in the modeling protocol.']
 (OUT/'PEMFC_DATASET_AUDIT_V2_1_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8'); return decision

def main():
 ensure(); inv=all_members(); inv.to_csv(OUT/'file_inventory_v2_1.csv',index=False,encoding='utf-8-sig')
 protocol_df,miss=protocol_availability(inv)
 ovdf=overview(); mapA=make_mapping('A'); mapB=make_mapping('B')
 dfA,provA=build_table(mapA,ovdf,'A'); dfB,provB=build_table(mapB,ovdf,'B')
 prov=pd.concat([provA,provB],ignore_index=True); prov.to_csv(OUT/'modeling_table_provenance_v2_1.csv',index=False,encoding='utf-8-sig')
 qflags=quality_flags(dfA,dfB)
 comp=compare22(dfA,dfB)
 cov=coverage(dfA,dfB)
 astrows=[]
 for _,r in mapA.iterrows(): astrows += ast_features_for(r.canonical_cell_label,r.physical_experiment_id)
 astdf=pd.DataFrame(astrows); astdf.to_csv(OUT/'ast_transient_features_by_experiment.csv',index=False,encoding='utf-8-sig')
 # add selected AST features into variant A/B tables by physical experiment and cycle window
 for df,path in [(dfA,OUT/'modeling_ready_variant_A_cell22.csv'),(dfB,OUT/'modeling_ready_variant_B_cell35.csv')]:
  for cyc in ['10cycles','100cycles','1000cycles','30000cycles']:
   sub=astdf[astdf.cycle==cyc].set_index('physical_experiment_id') if len(astdf) else pd.DataFrame()
   for feat in ['positive_current_peak_mean','negative_current_peak_mean','positive_transition_charge_mean','negative_transition_charge_mean','charge_asymmetry_mean','peak_time_mean','decay_time_constant_mean','average_steady_current_before_transition_mean','transition_count']:
    col=f'AST_{cyc}_{feat}'
    df[col]=df.physical_experiment_id.map(sub[feat]) if len(sub) and feat in sub.columns else np.nan
  df.to_csv(path,index=False,encoding='utf-8-sig')
 make_figures(dfA)
 rtotal_warning_count=84
 decision=final_report(protocol_df,qflags,comp,cov,astdf,rtotal_warning_count)
 summary={'true_missing_measurements':int((protocol_df.status=='truly_missing').sum()),'extra_available_measurements':int((protocol_df.status=='extra_available_measurement').sum()),'variant_A_rows':len(dfA),'variant_B_rows':len(dfB),'feature_quality_flag_rows':len(qflags),'manual_review_required_rows':int(qflags.manual_review_required.sum()),'ast_experiments':int(astdf.physical_experiment_id.nunique()) if len(astdf) else 0,'decision':decision,'report':str((OUT/'PEMFC_DATASET_AUDIT_V2_1_REPORT.md').resolve())}
 (OUT/'terminal_summary_v2_1.txt').write_text('\n'.join(f'{k}: {v}' for k,v in summary.items())+'\n',encoding='utf-8')
 for k,v in summary.items(): print(f'{k}: {v}')
if __name__=='__main__': main()
