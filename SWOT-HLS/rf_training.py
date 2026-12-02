"""Original 186 RF training and input preparation, without historical WSE6 experiment."""
import numpy as np, pandas as pd, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
SEED=186261118
WSE6=['sword_width','sword_slope','sword_facc','water_fraction_median','tiny_water_lt003','water_fraction_IQR']
Q_BASE=['sword_width','sword_slope','sword_facc','sword_reach_len','ra_pre_mm_cyr']
DROPS={'width','slope','facc','strm_order'}
def csv(path):
    d = pd.read_csv(path, dtype={'reach_id':str}, low_memory=False)
    if 'reach_id' not in d: raise ValueError(f'reach_id not found: {path}')
    d.reach_id = d.reach_id.astype('string').str.strip()
    if d.reach_id.isna().any() or d.reach_id.duplicated().any():
        raise ValueError(f'Invalid reach_id in {path}')
    return d

def build(args):
    w = csv(args.wse)
    if len(w)!=1779 or w.final_hydro_group.nunique()!=390:
        raise ValueError('WSE source not the expected 1779 reaches/390 networks')
    w = w.rename(columns={'final_hydro_group':'network','final_hydro_fold':'fold',
        'c64_water_frac_iqr':'water_fraction_IQR',
        'c64_water_frac_median':'water_fraction_median',
        'c64_frac_tiny_water_lt3pct':'tiny_water_lt003'})
    w['target'] = w.spearman.ge(.6).astype(int)
    q = csv(args.q)
    if len(q)!=1686: raise ValueError('Expect 1686 input Q reaches before one invalid row removed')
    q = q.dropna(subset=['spearman','kge']).copy()
    if len(q)!=1685 or q.candidate_hydro_group.nunique()!=282:
        raise ValueError('Q population not 1685/282')
    q = q.rename(columns={'candidate_hydro_group':'network','final_hydro_fold':'fold'})
    q['target'] = (q.spearman.ge(.6)&q.kge.ge(0)).astype(int)
    oq = csv(args.q_optical).drop(columns=['final_hydro_fold'],errors='ignore')
    oq = oq.rename(columns={'center64_MNDWI_water_fraction_IQR':'water_fraction_IQR',
          'center64_MNDWI_water_fraction_median':'water_fraction_median',
          'center64_small_water_fraction_lt003':'tiny_water_lt003'})
    # optical features for WSE transfer ONLY, not Q classifier
    q=q.merge(oq[['reach_id','water_fraction_IQR','water_fraction_median','tiny_water_lt003']],
              on='reach_id',how='left',validate='one_to_one')
    static=csv(args.static)
    audit=pd.read_csv(args.audit,low_memory=False)
    candidates=[c for c in audit.loc[audit.provisional_use_decision.eq('CANDIDATE'),'field']
                if c not in DROPS and c in static.columns]
    needed=['reach_id']+[c for c in candidates if c not in q]
    q=q.merge(static[needed],on='reach_id',how='left',validate='one_to_one',indicator=True)
    if not q._merge.eq('both').all(): raise ValueError('Missing Q RiverATLAS static rows')
    q=q.drop(columns='_merge')
    qcols=list(dict.fromkeys([c for c in Q_BASE+candidates if c in q and pd.api.types.is_numeric_dtype(q[c])]))
    if len(qcols)<200:raise ValueError('Too few numeric Q columns')
    X=q[qcols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf,-9999],np.nan)
    for c in ('sword_width','sword_strm_order','max_width'):
        if c in X:X.loc[X[c]<0,c]=np.nan
    qcols=[c for c in qcols if X[c].notna().sum()>1 and X[c].nunique(dropna=True)>1]
    X=X[qcols]
    for d in (w,q):
        d.network=d.network.astype('string').str.strip()
        for c in WSE6:
            if c not in d:raise ValueError('Missing WSE6 field '+c)
            d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf,-9999],np.nan)
    if q.groupby('network').fold.nunique().max()!=1:raise ValueError('Q outer network folded twice')
    if w.groupby('network').fold.nunique().max()!=1:raise ValueError('WSE network folded twice')
    if set(q.fold.unique())!=set(range(5)):raise ValueError('Q folds must be 0...4')
    q=q.reset_index(drop=True);X=X.reset_index(drop=True)
    return w,q,X,qcols

def fit_score(xtr,ytr,xte,features,seed,ntrees):
    pipe=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
            RandomForestClassifier(n_estimators=ntrees,min_samples_leaf=4,
                class_weight='balanced_subsample',max_features='sqrt',
                random_state=seed,n_jobs=2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(xtr[features],ytr)
    return pipe.predict_proba(xte[features])[:,1]

def refit(args):
    _,q,X,cols=build(args)
    ids=q.reach_id.astype(str).to_numpy(); groups=q.network.astype(str).to_numpy(); y=q.target.to_numpy(int); folds=q.fold.to_numpy(int)
    if len(cols)!=285:raise ValueError('Q feature count drift')
    outer=np.full(len(q),np.nan); inner=[]
    for f in range(5):
        tr=np.flatnonzero(folds!=f); te=np.flatnonzero(folds==f)
        for j,(it,iv) in enumerate(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED+f).split(X.iloc[tr],y[tr],groups[tr])):
            ti=tr[it];vi=tr[iv]
            if set(groups[ti]) & (set(groups[vi])|set(groups[te])):raise ValueError('Group leakage')
            pred=fit_score(X.iloc[ti],y[ti],X.iloc[vi],cols,SEED+f*100+j+25,300)
            inner.extend(dict(outer_fold=f,inner_fold=j,reach_id=ids[i],Q_inner_probability=float(v)) for i,v in zip(vi,pred))
        outer[te]=fit_score(X.iloc[tr],y[tr],X.iloc[te],cols,SEED+f*1000+501,300)
        print('RF fold',f,'complete',flush=True)
    ref=q[['reach_id','fold','target']].copy();ref['Q_suitability_probability']=outer
    return ref,pd.DataFrame(inner),cols
