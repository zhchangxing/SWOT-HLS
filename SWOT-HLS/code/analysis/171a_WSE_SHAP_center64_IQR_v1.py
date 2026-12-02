#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""171a: Frozen WSE skill surrogate SHAP, old versus 170d center64 IQR.

OFFLINE, diagnostic only; not CNN SHAP and not independent prospective validation.
Requires the original 03_T20_1779_site_master_WITH_OPTICAL.csv (which ALREADY
contains c64_water_frac_iqr), 170d 01_WSE1779_optical_variation_features.csv,
and the frozen union4554 fold manifest for absolute latitude.

Scenarios: original16; replace_old_c64_with_170d_center64 (16); add_170d_center64
(17, only if non-identical). This deliberately checks feature-definition parity
BEFORE treating the new variable as an additional feature.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SEED=20261101
FEATURES=[
 ('U_median_m','SWOT WSE uncertainty (m)','SWOT WSE','raw'),
 ('WSE_p90p10_m','SWOT WSE P90–P10 (m)','SWOT WSE','log1p'),
 ('c64_water_frac_median','Median HLS water fraction','HLS water detection','raw'),
 ('c64_water_frac_iqr','Original center64 water fraction IQR','HLS water detection','raw'),
 ('c64_frac_tiny_water_lt3pct','HLS images with <3% water','HLS water detection','raw'),
 ('c64_valid_frac_median','Median valid HLS fraction','Image quality','raw'),
 ('sword_slope','Channel slope','River geometry','log1p'),
 ('sword_width','River width (m)','River geometry','log1p'),
 ('sword_reach_len','Reach length (m)','River geometry','log1p'),
 ('sword_facc','Upstream flow accumulation','River network','log1p'),
 ('sword_strm_order','Stream order','River network','raw'),
 ('sword_n_nodes','Number of SWORD nodes','River network','log1p'),
 ('absolute_latitude','Absolute latitude (°)','Location','raw'),
 ('time_gap_med_h','Median SWOT–HLS time gap (h)','Image quality','raw'),
 ('full_T','Number of paired observations','Image quality','raw'),
 ('sensor_S30_frac','Fraction of Sentinel-2 observations','Image quality','raw'),
]
NEW=('center64_water_fraction_iqr','Center64 water fraction IQR (170d)','HLS water detection','raw')
COLORS={'SWOT WSE':'#AFAFAF','HLS water detection':'#6BABC4','Image quality':'#D5D5D5',
 'River geometry':'#C8BCDB','River network':'#B4CDAF','Location':'#E1D5B4'}
KNOWN_170D_SHA='3133b3e1205740420019bdfe0c535e70203a214c3b7a41cae2dfa2a44e91aaff'

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def load(a):
 base=pd.read_csv(a.master,dtype={'reach_id':str,'final_hydro_group':str},low_memory=False)
 new=pd.read_csv(a.iqr,dtype={'reach_id':str},low_memory=False)
 manifest=pd.read_csv(a.manifest,dtype={'reach_id':str},low_memory=False)
 for name,df in [('original',base),('170d',new)]:
  if len(df)!=1779 or df.reach_id.nunique()!=1779:raise ValueError(f'{name}: expected 1779 unique reaches; got {len(df)}')
 if base.final_hydro_group.nunique()!=390:raise ValueError('Expected 390 independent WSE networks')
 if base.groupby('final_hydro_group').final_hydro_fold.nunique().max()!=1:raise ValueError('Group crosses folds')
 if set(base.final_hydro_fold.unique())!=set(range(5)):raise ValueError('Expected five frozen folds 0..4')
 newcols=['reach_id','center64_water_fraction_iqr']
 if 'n_original_scenes' in new:newcols.append('n_original_scenes')
 if 'n_valid_center64_scenes' in new:newcols.append('n_valid_center64_scenes')
 base=base.merge(new[newcols],on='reach_id',how='inner',validate='one_to_one')
 if len(base)!=1779:raise ValueError('Not all 1779 reaches present in both feature sources')
 # Original Figure 6 16-feature re-analysis generated this field from the same manifest.
 cols=['reach_id','y','final_hydro_fold']
 if set(cols)-set(manifest):raise ValueError('Manifest lacks x/y or fold fields')
 ge=manifest[cols].rename(columns={'final_hydro_fold':'manifest_fold'})
 base=base.merge(ge,on='reach_id',validate='one_to_one',how='left')
 if base.y.isna().any() or not base.final_hydro_fold.eq(base.manifest_fold).all():
  raise ValueError('Missing geocoordinates or fold mismatch')
 base['absolute_latitude']=base.y.abs()
 if base.spearman.isna().any():raise ValueError('Missing WSE skill labels')
 if not np.isfinite(base.spearman.astype(float)).all():raise ValueError('Nonfinite labels')
 for f,_,_,_ in [*FEATURES,NEW]:
  if f not in base:raise ValueError('Missing SHAP input '+f)
  base[f]=pd.to_numeric(base[f],errors='raise')
  if not np.isfinite(base[f]).all():raise ValueError(f'Nonfinite feature {f}')
 if 'n_original_scenes' in base and 'n_valid_center64_scenes' in base:
  if not base.n_original_scenes.eq(base.n_valid_center64_scenes).all():
   raise ValueError('170d feature not valid for all original dates')
  if int(base.n_original_scenes.sum())!=45238:
   raise ValueError('Expected frozen 170d inventory of 45,238 optical scenes')
 return base.sort_values('reach_id',kind='stable').reset_index(drop=True)

def feature_parity(d):
 old=d.c64_water_frac_iqr.to_numpy(float);fresh=d.center64_water_fraction_iqr.to_numpy(float)
 delta=np.abs(old-fresh)
 spearman=float(spearmanr(old,fresh).statistic)
 same=np.allclose(old,fresh,atol=1e-10,rtol=0)
 return dict(n_reaches=len(d),old_feature='c64_water_frac_iqr',new_feature='center64_water_fraction_iqr',
  new_feature_source='170d, 165c2f optical scene QA',
  exact_or_numerically_equal_1e_10=bool(same),
  pearson_correlation=float(np.corrcoef(old,fresh)[0,1]) if old.std()>0 and fresh.std()>0 else None,
  spearman_correlation=spearman,
  median_absolute_difference=float(np.median(delta)),
  max_absolute_difference=float(delta.max()),
  n_different_1e_6=int((delta>1e-6).sum()),
  caveat='Correlation alone does not establish spatial mask, QA denominator, or date inventory parity')

def model_feature_sets(parity):
 original=FEATURES.copy()
 replacement=[x for x in FEATURES if x[0]!='c64_water_frac_iqr']+[NEW]
 scenarios={'original_16':original,'replacement_170d_16':replacement}
 if not parity['exact_or_numerically_equal_1e_10']:
  scenarios['augmented_170d_17']=FEATURES+[NEW]
 return scenarios

def fit_scenario(d,flist,tag,nboot):
 fcols=[f[0] for f in flist]
 X=d[fcols].copy()
 for f,_,_,transform in flist:
  if transform=='log1p':
   if (X[f]<0).any():raise ValueError('Negative log1p '+f)
   X[f]=np.log1p(X[f])
 y=d.spearman.to_numpy(float);fold=d.final_hydro_fold.to_numpy(int)
 n=len(d);sh=np.full((n,len(fcols)),np.nan);pred=np.full(n,np.nan);foldout=[]
 for k in range(5):
  train=fold!=k;test=fold==k
  if set(d.loc[train,'final_hydro_group']) & set(d.loc[test,'final_hydro_group']):raise RuntimeError('Network leakage')
  model=xgb.XGBRegressor(n_estimators=240,max_depth=3,learning_rate=.04,subsample=.9,
      colsample_bytree=.85,reg_lambda=8,min_child_weight=8,
      objective='reg:squarederror',random_state=SEED,n_jobs=2,tree_method='hist')
  model.fit(X.loc[train],y[train],verbose=False)
  p=model.predict(X.loc[test]);pred[test]=p
  contrib=model.get_booster().predict(xgb.DMatrix(X.loc[test],feature_names=fcols),pred_contribs=True)
  if contrib.shape!=(test.sum(),len(fcols)+1):raise RuntimeError('TreeSHAP dimension mismatch')
  if not np.allclose(contrib[:,:-1].sum(axis=1)+contrib[:,-1],p,atol=2e-4):
   raise RuntimeError('TreeSHAP additivity failed')
  sh[test]=contrib[:,:-1]
  foldout.append(dict(scenario=tag,fold=k,n_test=int(test.sum()),
      rmse=float(np.sqrt(np.mean((p-y[test])**2))),
      pearson=float(np.corrcoef(y[test],p)[0,1])))
 if not np.isfinite(sh).all():raise RuntimeError('Incomplete SHAP')
 grp=d.final_hydro_group.astype(str).to_numpy();uniq,ix=np.unique(grp,return_inverse=True)
 sums=np.zeros((len(uniq),len(fcols)));cts=np.bincount(ix)
 for i in range(len(uniq)):sums[i]=np.abs(sh[ix==i]).sum(axis=0)
 rng=np.random.default_rng(SEED+100)
 boot=np.zeros((nboot,len(fcols)))
 for j in range(nboot):
  chosen=rng.integers(0,len(uniq),size=len(uniq))
  boot[j]=sums[chosen].sum(axis=0)/cts[chosen].sum()
 imp=pd.DataFrame({'scenario':tag,'field':fcols,'label':[v[1] for v in flist],
  'category':[v[2] for v in flist], 'mean_absolute_SHAP':np.abs(sh).mean(axis=0),
  'bootstrap95_low':np.quantile(boot,.025,axis=0),
  'bootstrap95_high':np.quantile(boot,.975,axis=0)})
 r2=float(1-((y-pred)**2).sum()/((y-y.mean())**2).sum())
 summary={'scenario':tag,'n_features':len(fcols),'n_reaches':n,'n_networks':len(uniq),
  'OOF_R2':r2,'OOF_RMSE':float(np.sqrt(np.mean((y-pred)**2))),
  'OOF_Pearson':float(np.corrcoef(y,pred)[0,1])}
 preds=pd.DataFrame({'reach_id':d.reach_id,'final_hydro_group':grp,'fold':fold,
   'observed_WSE_spearman':y,tag+'_OOF_prediction':pred})
 return imp,summary,foldout,preds

def draw(imp,out,scenario):
 part=imp.loc[imp.scenario.eq(scenario)].sort_values('mean_absolute_SHAP').reset_index(drop=True)
 from matplotlib import font_manager
 families=set()
 for f in font_manager.findSystemFonts(fontext='ttf'):
  try:families.add(font_manager.FontProperties(fname=f).get_name())
  except Exception:continue
 font='Arial' if 'Arial' in families else ('Arimo' if 'Arimo' in families else 'Liberation Sans')
 plt.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9,'xtick.labelsize':9,
   'ytick.labelsize':9,'font.weight':'normal','axes.labelweight':'normal',
   'pdf.fonttype':42,'svg.fonttype':'none'})
 n=len(part);fig=plt.figure(figsize=(18.7/2.54,17.1/2.54 if n>=17 else 16.2/2.54),facecolor='white')
 ax=fig.add_axes([.45,.12,.52,.84]);y=np.arange(n)
 v=part.mean_absolute_SHAP.to_numpy()
 ax.barh(y,v,height=.65,color=[COLORS[x] for x in part.category],zorder=2)
 left=np.maximum(0,v-part.bootstrap95_low.to_numpy());right=np.maximum(0,part.bootstrap95_high.to_numpy()-v)
 ax.errorbar(v,y,xerr=[left,right],fmt='none',ecolor='#444444',elinewidth=.8,capsize=2,zorder=3)
 ax.set_yticks(y,part.label);ax.tick_params(axis='y',length=0,pad=6)
 ax.set_xlim(0,max(part.bootstrap95_high)*1.26)
 ax.set_xlabel('Mean absolute SHAP value (Spearman ρ)')
 ax.grid(axis='x',color='#E7E7E7',lw=.5);ax.set_axisbelow(True)
 for sp in ('top','right','left'):ax.spines[sp].set_visible(False)
 for j,r in part.iterrows():ax.text(r.bootstrap95_high+max(part.bootstrap95_high)*.022,j,
     f'{r.mean_absolute_SHAP:.3f}',va='center',fontsize=9)
 fig.text(.45,.98,'SHAP explanation of WSE ranking accuracy',ha='left',va='top',fontsize=10)
 stem=f'Figure6_center64_IQR_SHAP_{scenario}'
 for ext in ('svg','pdf','png'):fig.savefig(out/(stem+'.'+ext),dpi=360,facecolor='white')
 plt.close(fig)
 return stem,font

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--master',type=Path,required=True,help='03_T20_1779_site_master_WITH_OPTICAL.csv')
 ap.add_argument('--iqr',type=Path,required=True,help='170d 01_WSE1779_optical_variation_features.csv')
 ap.add_argument('--manifest',type=Path,required=True,help='01_union4554_reach_fold_manifest.csv.gz')
 ap.add_argument('--out',type=Path,default=Path('171a_WSE_SHAP_center64_IQR'))
 ap.add_argument('--bootstrap',type=int,default=600)
 ap.add_argument('--require-frozen-170d-sha',action='store_true')
 a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 hashes={k:digest(v) for k,v in [('master',a.master),('170d',a.iqr),('manifest',a.manifest)]}
 if a.require_frozen_170d_sha and hashes['170d']!=KNOWN_170D_SHA:
  raise RuntimeError('170d SHA mismatch: '+hashes['170d'])
 d=load(a);parity=feature_parity(d)
 (a.out/'01_center64_IQR_parity.json').write_text(json.dumps(parity,indent=2,ensure_ascii=False),encoding='utf-8')
 print('PARITY',json.dumps(parity,ensure_ascii=False),flush=True)
 if parity['spearman_correlation']>0.98 and not parity['exact_or_numerically_equal_1e_10']:
  warnings.warn('Old and new center64 IQR are nearly collinear; augmented SHAP will split importance. Prefer replacement scenario.')
 imps=[];summaries=[];folds=[];preds=[]
 for name,feature_set in model_feature_sets(parity).items():
  imp,summary,foldout,pred=fit_scenario(d,feature_set,name,a.bootstrap)
  imps.append(imp);summaries.append(summary);folds+=foldout;preds.append(pred)
  print(name,summary,flush=True)
 imp=pd.concat(imps,ignore_index=True)
 imp.to_csv(a.out/'02_all_scenarios_SHAP_importance.csv',index=False)
 pd.DataFrame(summaries).to_csv(a.out/'03_OOF_model_comparison.csv',index=False)
 pd.DataFrame(folds).to_csv(a.out/'04_fold_diagnostics.csv',index=False)
 pv=preds[0]
 for t in preds[1:]:pv=pv.merge(t[['reach_id',t.columns[-1]]],on='reach_id',validate='one_to_one')
 pv.to_csv(a.out/'05_reach_level_OOF_predictions.csv.gz',index=False,compression='gzip')
 # Retain separate full comparisons. The plot is the replacement definition to avoid duplicate names.
 for scenario in ['original_16','replacement_170d_16']:
  _,font=draw(imp,a.out,scenario)
 if 'augmented_170d_17' in imp.scenario.values:
  draw(imp,a.out,'augmented_170d_17')
 audit=dict(version='171a_v1_20261113',analysis='descriptive XGBoost TreeSHAP of held-out reach Spearman',
  not_direct_CNN_SHAP=True, n_reaches=1779,n_networks=390,n_hydro_folds=5,
  frozen_original_c64_IQR_already_in_Fig6_SHAP=True,
  no_training_of_CNN=True,no_EE_requests=True,input_sha256=hashes,
  known_170d_hash_matches=hashes['170d']==KNOWN_170D_SHA,
  parity=parity,scenarios=summaries,boots=a.bootstrap,
  caveats=['Old Figure 6 had a c64_water_frac_iqr feature; do not count the new center64 IQR as an independent factor without definition audit.',
   'SWOT WSE uncertainty and WSE P90–P10 are retrospective features, unsuitable for prospective reach selection.',
   'SHAP importance is descriptive for an OOF diagnostic surrogate, not causal impact or original image model attribution.',
   'Fixed 390-group bootstrap resamples SHAP contributions, not fitted models.'])
 (a.out/'06_audit_contract.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
 print('PASS. All charts and reviewed CSVs:',a.out.resolve(),flush=True)

if __name__=='__main__':main()
