"""Shared feature preparation and fixed LightGBM functions from 189."""
import argparse
import sys
import threading
import datetime
import json
import time
import warnings
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

SEED = 186261118  # Q stages must reproduce 186
WSE_SEED = 18420261
BUDGETS=(0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50)
GATES=(None,0.90,0.75,0.50,0.30)
PRIMARY_BUDGET=0.15  # 186 prespecified primary; 30% is manuscript display choice
WSE6=['sword_width','sword_slope','sword_facc','water_fraction_median','tiny_water_lt003','water_fraction_IQR']
WSE_CORE=WSE6+['sword_reach_len','water_fraction_mean','valid_fraction_median','fmask_water_fraction_IQR']
Q_BASE=['sword_width','sword_slope','sword_facc','sword_reach_len','ra_pre_mm_cyr']
DROPS={'width','slope','facc','strm_order'}


def csv(path):
    d=pd.read_csv(path,dtype={'reach_id':'string'},low_memory=False)
    if 'reach_id' not in d: raise ValueError('reach_id missing in '+str(path))
    d.reach_id=d.reach_id.str.strip()
    if d.reach_id.isna().any() or d.reach_id.duplicated().any():
        raise ValueError('Missing/duplicated reach IDs in '+str(path))
    return d

def prep_features(data,cols):
    X=data[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf,-9999],np.nan)
    for col in ['sword_width','sword_strm_order','max_width']:
        if col in X: X.loc[X[col]<0,col]=np.nan
    return X

def build(args):
    w=csv(args.wse)
    if len(w)!=1779 or w.final_hydro_group.nunique()!=390:
        raise ValueError('WSE expected 1779 reaches, 390 groups')
    w=w.rename(columns={'final_hydro_group':'network','final_hydro_fold':'fold',
        'c64_water_frac_iqr':'water_fraction_IQR',
        'c64_water_frac_median':'water_fraction_median',
        'c64_water_frac_mean':'water_fraction_mean',
        'c64_frac_tiny_water_lt3pct':'tiny_water_lt003',
        'c64_valid_frac_median':'valid_fraction_median',
        'c64_fmask_water_frac_iqr':'fmask_water_fraction_IQR'})
    w['target']=w.spearman.ge(.6).astype(int)
    q=csv(args.q)
    if len(q)!=1686:raise ValueError('Q must have 1686 original reaches')
    q=q.dropna(subset=['spearman','kge']).copy()
    if len(q)!=1685 or q.candidate_hydro_group.nunique()!=282:
        raise ValueError('Q expected 1685 valid reaches, 282 groups')
    q=q.rename(columns={'candidate_hydro_group':'network','final_hydro_fold':'fold'})
    q['target']=(q.spearman.ge(.6)&q.kge.ge(0)).astype(int)
    oq=csv(args.q_optical).drop(columns=['final_hydro_fold'],errors='ignore')
    oq=oq.rename(columns={'center64_MNDWI_water_fraction_IQR':'water_fraction_IQR',
        'center64_MNDWI_water_fraction_median':'water_fraction_median',
        'center64_small_water_fraction_lt003':'tiny_water_lt003',
        'center64_MNDWI_water_fraction_mean':'water_fraction_mean',
        'center64_valid_fraction_median':'valid_fraction_median',
        'center64_Fmask_water_fraction_IQR':'fmask_water_fraction_IQR'})
    q=q.merge(oq[['reach_id']+[c for c in WSE_CORE if c in oq]],on='reach_id',how='left',validate='one_to_one')
    static=csv(args.static)
    audit=pd.read_csv(args.audit,low_memory=False)
    candidates=[c for c in audit.loc[audit.provisional_use_decision.eq('CANDIDATE'),'field'].tolist()
                if c not in DROPS and c in static.columns]
    # Each target population receives the SAME candidate static features.
    cols_static=list(dict.fromkeys(candidates))
    for pop_name,pop in [('WSE',w),('Q',q)]:
        needed=['reach_id']+[c for c in cols_static if c not in pop.columns]
        m=pop.merge(static[needed],on='reach_id',how='left',validate='one_to_one',indicator=True)
        if not m._merge.eq('both').all():
            raise ValueError(pop_name+' static merge incomplete')
        m=m.drop(columns='_merge')
        if pop_name=='WSE':w=m
        else:q=m
    for pop in [w,q]:
        pop.network=pop.network.astype('string').str.strip()
        pop.fold=pd.to_numeric(pop.fold,errors='raise').astype(int)
        if pop.groupby('network').fold.nunique().max()>1:
            raise ValueError('Hydro group leakage over outer folds')
        if set(pop.fold.unique())!=set(range(5)):
            raise ValueError('Expected outer fold ids 0...4')
    fset=list(dict.fromkeys(WSE_CORE+cols_static))
    # Strict common feature list; no unavailable WSE-only fields are silently imputed.
    fset=[c for c in fset if c in w.columns and c in q.columns]
    for col in fset:
        w[col]=pd.to_numeric(w[col],errors='coerce').replace([np.inf,-np.inf,-9999],np.nan)
        q[col]=pd.to_numeric(q[col],errors='coerce').replace([np.inf,-np.inf,-9999],np.nan)
    for df in (w,q):
        for c in ('sword_width','max_width'):
            if c in df:df.loc[df[c]<0,c]=np.nan
    fset=[c for c in fset if w[c].notna().sum()>1 and q[c].notna().sum()>1
          and w[c].nunique(dropna=True)>1 and q[c].nunique(dropna=True)>1]
    if len(fset)<200:raise ValueError('Not enough common candidates: '+str(len(fset)))
    for c in WSE6:
        if c not in fset:raise ValueError('Missing harmonized field '+c)
    qcols=list(dict.fromkeys(c for c in Q_BASE+cols_static if c in q))
    xq=prep_features(q,qcols)
    qcols=[c for c in qcols if xq[c].notna().sum()>1 and xq[c].nunique(dropna=True)>1]
    if len(qcols)<200:raise ValueError('Too few valid Q candidate features')
    xq=xq[qcols]
    diagnostics=[]
    for c in WSE_CORE:
        if c in fset:
            diagnostics.append({'feature':c,'n_WSE_valid':int(w[c].notna().sum()),
              'n_Q_valid':int(q[c].notna().sum()),'WSE_median':float(w[c].median()),
              'Q_median':float(q[c].median())})
    return w.reset_index(drop=True),q.reset_index(drop=True),xq.reset_index(drop=True),fset,qcols,pd.DataFrame(diagnostics)

def fold_selection(probs,inner_fold,ids,budget=.15):
    mask=np.zeros(len(ids),bool)
    for j in np.unique(inner_fold):
        i=np.flatnonzero(inner_fold==j)
        n=int(np.floor(len(i)*budget+.5))
        if n>0:
            order=np.lexsort((ids[i],-probs[i]))
            mask[i[order[:n]]]=True
    return mask

def fit_184_candidate(kind,xtr,ytr,xte,features,seed):
    if kind=='LGBM_all':
        fs=features
        model=LGBMClassifier(n_estimators=190,num_leaves=15,max_depth=5,learning_rate=.04,
          min_child_samples=20,reg_lambda=3.,colsample_bytree=.85,
          verbosity=-1,n_jobs=2,random_state=seed)
    else:raise ValueError(kind)
    p=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),model)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');p.fit(xtr[fs],ytr)
        score=p.predict_proba(xte[fs])[:,1]
    return score,fs

def transfer_predict(w,qdest,forbidden_networks,forbidden_reaches,cols,seed,audit=None):
    allowed=(~w.network.isin(forbidden_networks))&(~w.reach_id.isin(forbidden_reaches))
    ws=w.loc[allowed].reset_index(drop=True)
    if len(ws)<1000 or ws.target.nunique()!=2:raise ValueError('WSE source purge excessive')
    if ws.network.isin(forbidden_networks).any() or ws.reach_id.isin(forbidden_reaches).any():
        raise ValueError('WSE source leakage')
    if audit is not None:
        audit.update({'n_WSE_excluded':int((~allowed).sum()),'n_Q_scored':len(qdest)})
    return train_wse_184_selector(ws,qdest,cols,seed,audit)
