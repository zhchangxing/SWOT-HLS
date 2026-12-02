#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
160f_compare_fixed158a_vs_historical304_final_hydro5fold_v1.py

E-drive final shared-hydrologic-5fold comparison of TWO PRE-EXISTING static
routes. This is not a broad model search.

MODEL A: STATIC_CORE_88 + FIXED158A.
MODEL B: historical high-dimensional production route:
  mu    = BLEND50_PHYS_OLS_H15M10 on HYDRO_FULL_304
  sigma = HYDRO_FULL_304__RAW + frozen affine calibration
  z0    = historical modeled hurdle on STATIC_CORE_88

Both OOF branches are locked. This script does NOT declare the final absolute-Q
winner; both branches should later be propagated through the same fold-clean
image/state branch and the same event-level Q endpoint.
"""

from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
    f1_score, mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score)

VERSION = "final_static_dualmodel_hydro5fold_v1_20261006"
ROOT_DEFAULT = Path(__file__).resolve().parents[2]
PREP_REL = Path('outputs/final_static88_vs_full299_prep_v1')
PREP_TABLE = "02_q2467_core88_full299_with_fold.csv.gz"
FEATURE_FREEZE_REL = Path('outputs/drq_static_feature_population_freeze_v1/07_static_feature_population_freeze.json')
FULL_STATIC_REL = Path('outputs/sword_riveratlas_full_attrs_v1/10_sword_riveratlas_full_static.parquet')
CURRENT_CONTRACT_REL = Path('outputs/final_q_static_hls_support_v1/08_static_decoder_contract.json')
HIST_CONTRACT_REL = Path('outputs/absolute_q_production_bundle_v1/09_production_contract.json')
OUT_REL = Path('outputs/final_static_dualmodel_hydro5fold_v1')

EXPECTED_N = 2467
EXPECTED_FOLD_COUNTS = {0:482,1:488,2:496,3:487,4:514}
SECONDS_PER_YEAR = 365.25*24*3600
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261006
FORBIDDEN_EXACT = {"gqbf_qbf","ra_DIS_AV_CMS","ra_dis_m3_pyr","ra_dis_m3_pmn","ra_dis_m3_pmx"}
MODEL_A = "CURRENT_CORE88_FIXED158A"
MODEL_B = "HISTORICAL_HIGH_DIM_304"

A_PARAMS = dict(learning_rate=.05,max_iter=300,max_leaf_nodes=15,min_samples_leaf=20,
                l2_regularization=1.,early_stopping=False,random_state=20260925)
A_Z0_THRESHOLD=.16
B_MU_H15M10 = dict(learning_rate=.05,max_iter=300,max_leaf_nodes=15,min_samples_leaf=10,
                   l2_regularization=1.,early_stopping=False,random_state=20260925)
B_SIGMA_PARAMS = dict(learning_rate=.05,max_iter=300,max_leaf_nodes=7,min_samples_leaf=40,
                      l2_regularization=1.,early_stopping=False,random_state=20260925)
B_SIGMA_CAL_INTERCEPT=0.009722526772097229
B_SIGMA_CAL_SLOPE=0.9596155998264846
B_Z0_OCC_PARAMS = dict(learning_rate=.05,max_iter=300,max_leaf_nodes=15,min_samples_leaf=40,
                       l2_regularization=1.,early_stopping=False,random_state=20260925)
B_Z0_MAG_PARAMS = dict(learning_rate=.05,max_iter=300,max_leaf_nodes=7,min_samples_leaf=10,
                       l2_regularization=1.,early_stopping=False,random_state=20260925)
B_Z0_THRESHOLD=.16

def fail(x): raise RuntimeError(x)
def clean(v:Any)->str:
    if v is None: return ""
    try:
        if pd.isna(v): return ""
    except Exception: pass
    s=str(v).strip(); return "" if s.lower() in {"","nan","none","null","<na>"} else s

def norm_id(v):
    s=clean(v)
    return s[:-2] if s.endswith('.0') and s[:-2].isdigit() else s

def atomic_json(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8'); os.replace(tmp,path)

def sigmoid(x):
    x=np.asarray(x,float); return 1/(1+np.exp(-np.clip(x,-50,50)))

def logit_exact(p):
    p=np.asarray(p,float); bad=(~np.isfinite(p))|(p<=0)|(p>=1)
    if bad.any(): fail(f"positive z0 must satisfy 0<z0<1; examples={p[bad][:10].tolist()}")
    return np.log(p/(1-p))

def prep_tree_matrix(df,features):
    X=df[features].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    X[X==-9999.0]=np.nan
    return X

def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))
def spear(y,p):
    r=spearmanr(y,p,nan_policy='omit'); return float(r.statistic) if np.isfinite(r.statistic) else np.nan

def reg_metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return dict(n=len(y),rmse=rmse(y,p),mae=float(mean_absolute_error(y,p)),r2=float(r2_score(y,p)),
                spearman=spear(y,p),bias_mean_pred_minus_true=float(np.mean(p-y)))

def occ_metrics(y_z0,prob,thr):
    y=(np.asarray(y_z0,float)>0).astype(np.int8); prob=np.asarray(prob,float); pred=(prob>=thr).astype(np.int8)
    return dict(n=len(y),positive_n=int(y.sum()),positive_fraction=float(y.mean()),threshold=float(thr),
        average_precision=float(average_precision_score(y,prob)),roc_auc=float(roc_auc_score(y,prob)),
        f1=float(f1_score(y,pred,zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),balanced_accuracy=float(balanced_accuracy_score(y,pred)))

def load_feature_sets(path):
    cfg=json.loads(path.read_text(encoding='utf-8')); sets=cfg['feature_sets']
    core=list(sets['STATIC_CORE_88']['features']); full=list(sets['STATIC_FULL_299']['features']); hydro=list(sets['HYDRO_FULL_304']['features'])
    if (len(core),len(full),len(hydro))!=(88,299,304): fail(f"feature counts changed: {len(core)},{len(full)},{len(hydro)}")
    if not set(core)<=set(full) or not set(full)<=set(hydro): fail('feature-set nesting failed')
    extra5=[x for x in hydro if x not in set(full)]
    if len(extra5)!=5: fail(f"HYDRO extra count={len(extra5)}")
    bad=sorted(set(hydro)&FORBIDDEN_EXACT)
    if bad: fail(f"direct-Q/Qprior feature in HYDRO304: {bad}")
    return core,full,hydro,extra5

def attach_extra5(df,extra5,source):
    missing=[x for x in extra5 if x not in df.columns]
    if not missing: return df
    src=pd.read_parquet(source,columns=['reach_id']+missing); src['reach_id']=src['reach_id'].map(norm_id)
    if src['reach_id'].duplicated().any(): fail('duplicate reach_id in full static source')
    ids=set(df['reach_id']); src=src[src['reach_id'].isin(ids)].copy()
    if src['reach_id'].nunique()!=len(df): fail(f"extra5 source covers {src['reach_id'].nunique()}/{len(df)}")
    return df.merge(src,on='reach_id',how='left',validate='one_to_one')

def physical_anchor_raw(df):
    a=pd.to_numeric(df['ra_UPLAND_SKM'],errors='coerce').to_numpy(float)
    r=pd.to_numeric(df['ra_run_mm_cyr'],errors='coerce').to_numpy(float)
    bad=(~np.isfinite(a))|(~np.isfinite(r))|(a<=0)|(r<=0)|(a==-9999)|(r==-9999)
    q=a*r*1000./SECONDS_PER_YEAR; z=np.full(len(df),np.nan); good=(~bad)&np.isfinite(q)&(q>0)
    z[good]=np.log10(q[good]); return z

def fit_a(df,core,fold):
    tr=df.final_hydro_fold.ne(fold).to_numpy(); va=~tr; X=prep_tree_matrix(df,core); Xtr,Xva=X[tr],X[va]
    ym=df.target_mu_pos.to_numpy(float); ys=df.target_sigma_pos.to_numpy(float); yz=df.target_z0.to_numpy(float)
    mu=HistGradientBoostingRegressor(**A_PARAMS).fit(Xtr,ym[tr]); pmu=mu.predict(Xva)
    sig=HistGradientBoostingRegressor(**A_PARAMS).fit(Xtr,np.log(ys[tr])); ps=np.exp(sig.predict(Xva))
    occ=HistGradientBoostingClassifier(**A_PARAMS).fit(Xtr,(yz[tr]>0).astype(np.int8)); po=occ.predict_proba(Xva)[:,1]
    pos=tr&(yz>0); mag=HistGradientBoostingRegressor(**A_PARAMS).fit(X[pos],logit_exact(yz[pos])); pm=sigmoid(mag.predict(Xva)); pz=np.where(po>=A_Z0_THRESHOLD,pm,0.)
    pred=pd.DataFrame({'_row':np.flatnonzero(va),'pred_mu':pmu,'pred_sigma':ps,'pred_z0':pz,'pred_z0_occ_prob':po,'pred_z0_positive_mag':pm})
    bundle=dict(model=MODEL_A,fold=fold,features=core,mu_model=mu,sigma_log_model=sig,z0_occ_model=occ,z0_mag_logit_model=mag,z0_threshold=A_Z0_THRESHOLD)
    audit=dict(model=MODEL_A,fold=fold,train_n=int(tr.sum()),heldout_n=int(va.sum()),feature_n_mu=88,feature_n_sigma=88,feature_n_z0=88,train_z0_positive_n=int(pos.sum()))
    return pred,bundle,audit

def fit_b(df,core,hydro,fold):
    tr=df.final_hydro_fold.ne(fold).to_numpy(); va=~tr
    Xh=prep_tree_matrix(df,hydro); Xc=prep_tree_matrix(df,core); Xht,Xhv=Xh[tr],Xh[va]; Xct,Xcv=Xc[tr],Xc[va]
    ym=df.target_mu_pos.to_numpy(float); ys=df.target_sigma_pos.to_numpy(float); yz=df.target_z0.to_numpy(float)
    direct=HistGradientBoostingRegressor(**B_MU_H15M10).fit(Xht,ym[tr]); pdir=direct.predict(Xhv)
    anchor=physical_anchor_raw(df); atr=anchor[tr]; med=float(np.median(atr[np.isfinite(atr)])); af=anchor.copy(); af[~np.isfinite(af)]=med
    ols=LinearRegression().fit(af[tr,None],ym[tr]); ols_tr=ols.predict(af[tr,None]); ols_va=ols.predict(af[va,None])
    resid=HistGradientBoostingRegressor(**B_MU_H15M10).fit(Xht,ym[tr]-ols_tr); pphys=ols_va+resid.predict(Xhv); pmu=.5*pdir+.5*pphys
    sig=HistGradientBoostingRegressor(**B_SIGMA_PARAMS).fit(Xht,ys[tr]); psraw=sig.predict(Xhv); ps=B_SIGMA_CAL_INTERCEPT+B_SIGMA_CAL_SLOPE*psraw
    occ=HistGradientBoostingClassifier(**B_Z0_OCC_PARAMS).fit(Xct,(yz[tr]>0).astype(np.int8)); po=occ.predict_proba(Xcv)[:,1]
    pos=tr&(yz>0); mag=HistGradientBoostingRegressor(**B_Z0_MAG_PARAMS).fit(Xc[pos],logit_exact(yz[pos])); pm=sigmoid(mag.predict(Xcv)); pz=np.where(po>=B_Z0_THRESHOLD,pm,0.)
    pred=pd.DataFrame({'_row':np.flatnonzero(va),'pred_mu':pmu,'pred_mu_direct':pdir,'pred_mu_phys_ols':pphys,'pred_sigma':ps,'pred_sigma_raw':psraw,'pred_z0':pz,'pred_z0_occ_prob':po,'pred_z0_positive_mag':pm})
    bundle=dict(model=MODEL_B,fold=fold,hydro_features=hydro,core_z0_features=core,mu_direct_model=direct,mu_anchor_median=med,mu_anchor_ols=ols,mu_residual_model=resid,mu_blend=(.5,.5),sigma_raw_model=sig,sigma_cal=(B_SIGMA_CAL_INTERCEPT,B_SIGMA_CAL_SLOPE),z0_occ_model=occ,z0_mag_logit_model=mag,z0_threshold=B_Z0_THRESHOLD)
    audit=dict(model=MODEL_B,fold=fold,train_n=int(tr.sum()),heldout_n=int(va.sum()),feature_n_mu=304,feature_n_sigma=304,feature_n_z0=88,train_z0_positive_n=int(pos.sum()),physical_anchor_train_missing_n=int((~np.isfinite(anchor[tr])).sum()),physical_anchor_train_median=med)
    return pred,bundle,audit

def cluster_boot_delta(y,pa,pb,groups,metric,reps):
    y=np.asarray(y,float); pa=np.asarray(pa,float); pb=np.asarray(pb,float); groups=np.asarray(groups).astype(str)
    ug=np.asarray(sorted(pd.unique(groups)),dtype=object); members={g:np.flatnonzero(groups==g) for g in ug}; rng=np.random.default_rng(BOOTSTRAP_SEED); vals=[]
    for _ in range(reps):
        sampled=rng.choice(ug,size=len(ug),replace=True); idx=np.concatenate([members[g] for g in sampled])
        if metric=='rmse': d=rmse(y[idx],pb[idx])-rmse(y[idx],pa[idx])
        elif metric=='mae': d=float(mean_absolute_error(y[idx],pb[idx])-mean_absolute_error(y[idx],pa[idx]))
        else: d=spear(y[idx],pb[idx])-spear(y[idx],pa[idx])
        if np.isfinite(d): vals.append(d)
    a=np.asarray(vals,float)
    return dict(metric=metric,reps_requested=reps,reps_finite=len(a),delta_mean=float(a.mean()),delta_median=float(np.median(a)),ci025=float(np.quantile(a,.025)),ci975=float(np.quantile(a,.975)),p_delta_gt0=float(np.mean(a>0)),p_delta_lt0=float(np.mean(a<0)))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT_DEFAULT); ap.add_argument('--bootstrap-reps',type=int,default=BOOTSTRAP_REPS); args=ap.parse_args()
    root=args.root.resolve(); prep=(root/PREP_REL/PREP_TABLE).resolve(); freeze=(root/FEATURE_FREEZE_REL).resolve(); fullstatic=(root/FULL_STATIC_REL).resolve(); curr=(root/CURRENT_CONTRACT_REL).resolve(); histp=(root/HIST_CONTRACT_REL).resolve(); out=(root/OUT_REL).resolve(); models=out/'models'; out.mkdir(parents=True,exist_ok=True); models.mkdir(parents=True,exist_ok=True)
    if (out/'10_COMPLETE.json').is_file(): print(f"160f already COMPLETE: {out/'10_COMPLETE.json'}\nNothing to rerun."); return
    print('='*136); print('160f — FINAL STATIC DUAL-MODEL SHARED-HYDRO5FOLD'); print('='*136)
    for k,p in [('root',root),('prepared table',prep),('feature freeze',freeze),('full static',fullstatic),('current contract',curr),('historical contract',histp),('output',out)]: print(f"{k:20s}= {p}")
    print('compute             = CPU / sklearn HistGradientBoosting')
    for p in [prep,freeze,fullstatic,curr,histp]:
        if not p.is_file(): fail(f"required input missing: {p}")
    current=json.loads(curr.read_text(encoding='utf-8')); hist=json.loads(histp.read_text(encoding='utf-8'))
    if current.get('status')!='PASS_READY_FOR_MODEL_TRAINING': fail('current FIXED158A contract not ready')
    if hist.get('sigma_selected_candidate')!='HYDRO_FULL_304__RAW': fail('historical sigma candidate mismatch')
    if abs(float(hist.get('z0_threshold'))-.16)>1e-12: fail('historical z0 threshold mismatch')
    core,full,hydro,extra5=load_feature_sets(freeze)
    df=pd.read_csv(prep,low_memory=False,dtype={'reach_id':'string'}); df['reach_id']=df['reach_id'].map(norm_id)
    if len(df)!=EXPECTED_N or df.reach_id.nunique()!=EXPECTED_N: fail(f"population mismatch rows={len(df)}, unique={df.reach_id.nunique()}")
    df['final_hydro_fold']=pd.to_numeric(df.final_hydro_fold,errors='raise').astype(int); fc=df.final_hydro_fold.value_counts().sort_index().to_dict()
    if fc!=EXPECTED_FOLD_COUNTS: fail(f"fold counts changed: {fc}")
    if 'final_hydro_group' not in df.columns: fail('final_hydro_group missing')
    df=attach_extra5(df,extra5,fullstatic)
    miss=[x for x in hydro if x not in df.columns]
    if miss: fail(f"HYDRO304 missing columns: {miss[:20]}")
    for t in ['target_mu_pos','target_sigma_pos','target_z0']:
        v=pd.to_numeric(df[t],errors='coerce').to_numpy(float)
        if (~np.isfinite(v)).any(): fail(f"nonfinite target {t}")
    if (df.target_sigma_pos.to_numpy(float)<=0).any(): fail('sigma target <=0')
    audit=[]
    for f in hydro:
        v=pd.to_numeric(df[f],errors='coerce').to_numpy(float); audit.append(dict(feature=f,in_CORE88=f in set(core),in_STATIC_FULL299=f in set(full),is_HYDRO_extra5=f in set(extra5),nonfinite_n_before_preprocess=int((~np.isfinite(v)).sum()),minus9999_n=int((v==-9999).sum()),minus99_n=int((v==-99).sum()),minus100_n=int((v==-100).sum())))
    pd.DataFrame(audit).to_csv(out/'07_feature_and_sentinel_audit.csv',index=False,encoding='utf-8-sig')
    print(f"\nCORE88={len(core)} FULL299={len(full)} HYDRO304={len(hydro)} extra5={extra5}")
    parts=[]; fits=[]; t0=time.perf_counter()
    for fold in range(5):
        print(f"\n--- fold{fold} heldout={EXPECTED_FOLD_COUNTS[fold]} ---")
        ta=time.perf_counter(); pa,ba,aa=fit_a(df,core,fold); aa['runtime_seconds']=time.perf_counter()-ta; pa['model']=MODEL_A; parts.append(pa); fits.append(aa); print(f"{MODEL_A}: {aa['runtime_seconds']:.1f}s")
        tb=time.perf_counter(); pb,bb,ab=fit_b(df,core,hydro,fold); ab['runtime_seconds']=time.perf_counter()-tb; pb['model']=MODEL_B; parts.append(pb); fits.append(ab); print(f"{MODEL_B}: {ab['runtime_seconds']:.1f}s")
        joblib.dump({'MODEL_A':ba,'MODEL_B':bb},models/f'fold{fold}.joblib',compress=3)
    pd.DataFrame(fits).to_csv(out/'08_fold_fit_audit.csv',index=False,encoding='utf-8-sig')
    pl=pd.concat(parts,ignore_index=True)
    if len(pl)!=EXPECTED_N*2 or pl.duplicated(['model','_row']).any(): fail('OOF prediction coverage invalid')
    oof=df[['reach_id','final_hydro_group','final_hydro_fold','target_mu_pos','target_sigma_pos','target_z0']].copy()
    for model in [MODEL_A,MODEL_B]:
        x=pl[pl.model.eq(model)].sort_values('_row').set_index('_row')
        if list(x.index)!=list(range(EXPECTED_N)): fail(f"{model}: row coverage invalid")
        for c in ['pred_mu','pred_sigma','pred_z0','pred_z0_occ_prob','pred_z0_positive_mag']: oof[f'{model}__{c}']=x[c].to_numpy()
        if model==MODEL_B:
            for c in ['pred_mu_direct','pred_mu_phys_ols','pred_sigma_raw']: oof[f'{model}__{c}']=x[c].to_numpy()
    for model in [MODEL_A,MODEL_B]:
        ps=oof[f'{model}__pred_sigma'].to_numpy(float); pz=oof[f'{model}__pred_z0'].to_numpy(float)
        if (~np.isfinite(ps)).any() or (ps<=0).any(): fail(f"{model}: invalid sigma")
        if (~np.isfinite(pz)).any() or (pz<0).any() or (pz>=1).any(): fail(f"{model}: invalid z0")
    oof.to_csv(out/'01_oof_predictions.csv.gz',index=False,compression='gzip',encoding='utf-8-sig')
    targets={'mu':'target_mu_pos','sigma':'target_sigma_pos','z0':'target_z0'}; grows=[]; frows=[]
    for model in [MODEL_A,MODEL_B]:
        for target,truth in targets.items():
            y=oof[truth].to_numpy(float); p=oof[f'{model}__pred_{target}'].to_numpy(float); grows.append(dict(model=model,target=target,**reg_metrics(y,p)))
            for fold in range(5):
                m=oof.final_hydro_fold.eq(fold).to_numpy(); frows.append(dict(model=model,fold=fold,target=target,**reg_metrics(y[m],p[m])))
    gd=pd.DataFrame(grows); fd=pd.DataFrame(frows); gd.to_csv(out/'02_global_metrics.csv',index=False,encoding='utf-8-sig'); fd.to_csv(out/'03_fold_metrics.csv',index=False,encoding='utf-8-sig')
    drows=[]
    for target in targets:
        a=gd[(gd.model==MODEL_A)&(gd.target==target)].iloc[0]; b=gd[(gd.model==MODEL_B)&(gd.target==target)].iloc[0]
        for met in ['rmse','mae','r2','spearman']: drows.append(dict(scope='GLOBAL',fold=-1,target=target,metric=met,MODEL_A=a[met],MODEL_B=b[met],delta_B_minus_A=float(b[met]-a[met])))
        for fold in range(5):
            a=fd[(fd.model==MODEL_A)&(fd.fold==fold)&(fd.target==target)].iloc[0]; b=fd[(fd.model==MODEL_B)&(fd.fold==fold)&(fd.target==target)].iloc[0]
            for met in ['rmse','mae','r2','spearman']: drows.append(dict(scope='FOLD',fold=fold,target=target,metric=met,MODEL_A=a[met],MODEL_B=b[met],delta_B_minus_A=float(b[met]-a[met])))
    dd=pd.DataFrame(drows); dd.to_csv(out/'04_paired_deltas.csv',index=False,encoding='utf-8-sig')
    brows=[]; groups=oof.final_hydro_group.astype(str).to_numpy()
    for target,truth in targets.items():
        y=oof[truth].to_numpy(float); pa=oof[f'{MODEL_A}__pred_{target}'].to_numpy(float); pb=oof[f'{MODEL_B}__pred_{target}'].to_numpy(float)
        for met in ['rmse','mae','spearman']: brows.append(dict(target=target,delta_definition='MODEL_B_minus_MODEL_A',**cluster_boot_delta(y,pa,pb,groups,met,args.bootstrap_reps)))
    pd.DataFrame(brows).to_csv(out/'05_cluster_bootstrap_deltas.csv',index=False,encoding='utf-8-sig')
    orows=[]; yz=oof.target_z0.to_numpy(float)
    for model,thr in [(MODEL_A,A_Z0_THRESHOLD),(MODEL_B,B_Z0_THRESHOLD)]:
        prob=oof[f'{model}__pred_z0_occ_prob'].to_numpy(float); orows.append(dict(model=model,scope='GLOBAL',fold=-1,**occ_metrics(yz,prob,thr)))
        for fold in range(5):
            m=oof.final_hydro_fold.eq(fold).to_numpy(); orows.append(dict(model=model,scope='FOLD',fold=fold,**occ_metrics(yz[m],prob[m],thr)))
    pd.DataFrame(orows).to_csv(out/'06_z0_occurrence_metrics.csv',index=False,encoding='utf-8-sig')
    def ml(model,target):
        r=gd[(gd.model==model)&(gd.target==target)].iloc[0]; return f"{target:6s} RMSE={r.rmse:.6f} | MAE={r.mae:.6f} | R2={r.r2:.4f} | Spearman={r.spearman:.4f}"
    def dv(target,met): return float(dd[(dd.scope=='GLOBAL')&(dd.target==target)&(dd.metric==met)].delta_B_minus_A.iloc[0])
    fw=dd[(dd.scope=='FOLD')&(dd.metric=='rmse')]; wins={t:int((fw[fw.target==t].delta_B_minus_A<0).sum()) for t in targets}
    summary=f'''160f — FINAL STATIC DUAL-MODEL SHARED-HYDRO5FOLD\n{'='*136}\nversion                                      = {VERSION}\npopulation                                   = {EXPECTED_N:,}\nfold counts                                  = {fc}\nQ hydrologic groups                          = {oof.final_hydro_group.nunique():,}\nruntime seconds                              = {time.perf_counter()-t0:.1f}\n\nMODEL A — CURRENT SIMPLE\n{'-'*136}\nname                                         = {MODEL_A}\nfeature set                                  = STATIC_CORE_88\ndecoder                                      = FIXED158A / HURDLE_LOGNORMAL3-U\n{ml(MODEL_A,'mu')}\n{ml(MODEL_A,'sigma')}\n{ml(MODEL_A,'z0')}\n\nMODEL B — HISTORICAL HIGH-DIMENSIONAL\n{'-'*136}\nname                                         = {MODEL_B}\nmu                                           = MU50 / BLEND50_PHYS_OLS_H15M10 / HYDRO_FULL_304\nsigma                                        = HYDRO_FULL_304__RAW + frozen affine calibration\nz0                                           = historical modeled hurdle / CORE88\nHYDRO_FULL_304                               = 304 features\nHYDRO extra5 over STATIC_FULL_299            = {extra5}\n{ml(MODEL_B,'mu')}\n{ml(MODEL_B,'sigma')}\n{ml(MODEL_B,'z0')}\n\nGLOBAL PAIRED DELTA — MODEL B minus MODEL A\n{'-'*136}\nmu     delta RMSE={dv('mu','rmse'):+.6f} | delta Spearman={dv('mu','spearman'):+.4f}\nsigma  delta RMSE={dv('sigma','rmse'):+.6f} | delta Spearman={dv('sigma','spearman'):+.4f}\nz0     delta RMSE={dv('z0','rmse'):+.6f} | delta Spearman={dv('z0','spearman'):+.4f}\n\nMODEL B FOLD-WISE RMSE WINS\n{'-'*136}\nmu                                           = {wins['mu']}/5\nsigma                                        = {wins['sigma']}/5\nz0                                           = {wins['z0']}/5\n\nINTERPRETATION CONTRACT\n{'-'*136}\n- Negative RMSE/MAE delta means MODEL B is better.\n- Positive Spearman delta means MODEL B is better.\n- These are two pre-existing routes; no broad model search occurred.\n- Do NOT declare the final absolute-Q winner from static-parameter metrics alone.\n- Lock both OOF branches and later propagate both through the SAME fold-clean HLS/WSE state branch and SAME event-level Q endpoint.\n- Final practical comparison must include end-to-end Q correlation, bias and NRMSE plus fold stability.\n\nSTATUS                                       = DUAL_STATIC_OOF_LOCKED\noutput                                       = {out}\n'''
    (out/'00_summary.txt').write_text(summary,encoding='utf-8')
    atomic_json(dict(version=VERSION,status='DUAL_STATIC_OOF_LOCKED',population_n=EXPECTED_N,fold_counts=fc,model_A=MODEL_A,model_B=MODEL_B,HYDRO_extra5=extra5,global_delta_B_minus_A={t:{'rmse':dv(t,'rmse'),'spearman':dv(t,'spearman')} for t in targets},model_B_foldwise_rmse_wins=wins,winner_declared_here=False,next='propagate both locked OOF static routes through identical end-to-end Q evaluation'),out/'00_summary.json')
    atomic_json(dict(version=VERSION,scientific_status='DUAL_STATIC_OOF_LOCKED',comparison=[MODEL_A,MODEL_B],model_A_contract={'features':'STATIC_CORE_88','params':A_PARAMS,'z0_threshold':A_Z0_THRESHOLD},model_B_contract={'mu':{'name':'BLEND50_PHYS_OLS_H15M10','features':'HYDRO_FULL_304','HGBR':B_MU_H15M10,'anchor':'log10(UPLAND_SKM*run_mm_cyr*1000/seconds_per_year)','residual_target':'mu - outer-train OLS anchor prediction','blend':'0.5*direct + 0.5*physics_OLS_residual'},'sigma':{'name':'HYDRO_FULL_304__RAW','HGBR':B_SIGMA_PARAMS,'cal_intercept':B_SIGMA_CAL_INTERCEPT,'cal_slope':B_SIGMA_CAL_SLOPE},'z0':{'features':'STATIC_CORE_88','occurrence':B_Z0_OCC_PARAMS,'magnitude':B_Z0_MAG_PARAMS,'threshold':B_Z0_THRESHOLD}},preprocessing={'-9999_to_nan':True,'-99_preserved':True,'-100_preserved':True},outer_cv={'fold':'final_hydro_fold','group':'final_hydro_group','k':5},firewall={'new_model_search':False,'new_feature_search':False,'Qprior':False,'HLS':False,'SWOT':False,'EE':False},decision_policy='No final absolute-Q winner declared in 160f; carry both OOF branches forward.'),out/'09_run_contract.json')
    atomic_json(dict(status='PASS',version=VERSION,both_static_OOF_branches_locked=True,winner_declared=False,ready_for_end_to_end_Q_after_image_OOF_and_endpoint_freeze=True),out/'10_COMPLETE.json')
    print('\n'+summary)

if __name__=='__main__': main()
