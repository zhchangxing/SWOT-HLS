#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""164j: Five-fold hydrologic-network-blocked OOF HLS finite-p -> long-term Q-FDC percentile bridge.

RETROSPECTIVE SUPERVISED development on 164i frozen 740-reach, 761-link, 17,024-event
exact-date data; does not provide a new independent test set. No TIFF, EE, WSE
training, hyperparameter tuning, held-out-fold calibration, or test-Q feature.
Run training on A machine (E:/work/SWOT). sklearn HistGradientBoostingRegressor runs on CPU; GTX1080 is not required.

Dependencies: numpy, pandas, scipy, scikit-learn, joblib.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = '164j_fivefold_topology_clean_calibration_A_CPU_v1_1_20261018_numpy_readonly_fix'
EPS = 1e-6
SEED = 16420261017
CIN = '03_exact17024_FDC_eval_events.csv.gz'
CAL = '02_calendar_population_807.csv'
QBL = '01_QBLIND_monthweighted_shared40_32280.csv.gz'
WEIGHTS = '00_QBLIND_WEIGHTS_LOCKED.json'
CONTRACT = '11_164I_REPORT_CONTRACT.json'
BASE_ARMS = ('T40_DIRECT', 'T80_DIRECT', 'T40_MONTH_EQUAL', 'T80_MONTH_EQUAL',
             'BENCH_T40_FROZEN_BRIDGE', 'BENCH_T40_FROZEN_BLEND025')
TRAIN_BASES = ('T40_MONTH_EQUAL', 'T80_MONTH_EQUAL')
ALL_REQUIRED = (CIN, CAL, QBL, WEIGHTS, CONTRACT)
CALS = ('n_months', 'entropy12', 'most_common_month_share', 'equal_effective_N')
HGB_CONFIG = {'loss': 'squared_error', 'learning_rate': 0.05, 'max_iter': 120,
              'max_leaf_nodes': 10, 'min_samples_leaf': 50, 'l2_regularization': 10.0,
              'early_stopping': False, 'random_state': SEED % (2**32),
              'monotonic_cst': [1,0,0,0,0,0,0]}


def die(s): raise RuntimeError(str(s))
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20), b''): h.update(block)
    return h.hexdigest()

def atomic_json(obj, p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

def atomic_csv(df,p,compress=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=Path(str(p)+'.part')
    df.to_csv(t,index=False,compression='gzip' if compress else None)
    t.replace(p)

def audit(a):
    in_dir=Path(a.input_dir)
    for name in ALL_REQUIRED:
        if not (in_dir/name).is_file(): die('MISSING INPUT '+str(in_dir/name))
    c=json.loads((in_dir/CONTRACT).read_text(encoding='utf-8'))
    w=json.loads((in_dir/WEIGHTS).read_text(encoding='utf-8'))
    if c.get('status')!='164I_CALENDAR_FDC_DIAGNOSTIC_COMPLETE_NOT_A_T80_FDC_BRIDGE':die('164i contract wrong')
    if w.get('status')!='164I_QBLIND_CALENDAR_WEIGHTS_FROZEN':die('164i Qblind contract wrong')
    if c['Qblind_first']['month_weighted_optical_sha256']!=w['optical_sha256']:die('164i Qblind hash contradiction')
    for name in (CIN,CAL,QBL,WEIGHTS):
        expected=c['output_sha256'][name]
        actual=digest(in_dir/name)
        if expected!=actual:die(f'164i input bytes changed: {name} actual={actual} expected={expected}')
    d=pd.read_csv(in_dir/CIN,dtype={'reach_id':str,'gauge_id':str,'logical_scene_key':str,'final_hydro_group':str},low_memory=False)
    m=pd.read_csv(in_dir/CAL,dtype={'reach_id':str},low_memory=False)
    o=pd.read_csv(in_dir/QBL,dtype={'reach_id':str,'logical_scene_key':str},low_memory=False)
    pop=c['cohort']
    if len(d)!=17024 or d.reach_id.nunique()!=740 or len(d[['reach_id','gauge_id']].drop_duplicates())!=761:
        die('Frozen Q population mismatch')
    if d.final_hydro_group.nunique()!=159 or set(d.final_hydro_fold)!=set(range(5)):
        die('Frozen hydrologic groups/folds mismatch')
    if len(m)!=807 or m.reach_id.nunique()!=807:die('Calendar 807 population mismatch')
    if len(o)!=32280 or o.reach_id.nunique()!=807 or o.duplicated(['reach_id','logical_scene_key']).any():
        die('Qblind nested40 population mismatch')
    for cols in (["reach_id", "gauge_id", "logical_scene_key"],):
        if d.duplicated(cols).any():die('Duplicate exact Q endpoint identity '+str(cols))
    for ckey in ['reach_id','gauge_id','final_hydro_group']:
        if d.groupby(ckey).final_hydro_fold.nunique().max()!=1:
            die('Crossfold leakage via '+ckey)
    if set(d.reach_id)-set(m.reach_id):die('Q reaches outside frozen optical cohort')
    for col in BASE_ARMS + ('p_true_long_q_fdc','B_mu','B_sigma','B_z0','q_obs'):
        if col not in d.columns or not np.isfinite(pd.to_numeric(d[col],errors='coerce')).all():
            die('Missing or nonfinite mandatory field '+col)
    for col in BASE_ARMS + ('p_true_long_q_fdc',):
        if not d[col].between(0,1).all():die('Outside [0,1] '+col)
    if not ((d.B_sigma>0).all() and d.B_z0.between(0,1,inclusive='left').all() and (d.q_obs>=0).all()):
        die('Invalid frozen Q decoder values')
    # Prove that frozen Q endpoints use EXACT same Q-blind image percentiles.
    key=['reach_id','logical_scene_key']
    merged=d.merge(o[key+list(TRAIN_BASES)+['T40_DIRECT','T80_DIRECT']],on=key,suffixes=('','_qblind'),validate='many_to_one',how='left')
    if len(merged)!=len(d) or merged['T40_DIRECT_qblind'].isna().any():die('Q endpoint -> optical identity join failed')
    for col in TRAIN_BASES+('T40_DIRECT','T80_DIRECT'):
        if not np.allclose(merged[col].to_numpy(float),merged[col+'_qblind'].to_numpy(float),atol=5e-11,rtol=0):
            die('Q endpoint p field differs from Q-blind frozen p: '+col)
    if d.groupby(['reach_id','gauge_id']).size().min()<5:die('Frozen gauge N5 rule violation')
    ev=pd.to_datetime(d.observation_date,errors='coerce')
    if ev.isna().any():die('Bad observation_date')
    for kind in ('T40','T80'):
        need=[f'{kind}_{name}' if name!='entropy12' else f'{kind}_calendar_entropy12' for name in ()] # no-op
        for col in (f'{kind}_n_months',f'{kind}_calendar_entropy12',
                    f'{kind}_most_common_month_share',f'{kind}_calendar_equal_effective_N'):
            if col not in m.columns:die('Calendar feature missing '+col)
    joined=d.merge(m,on='reach_id',how='left',validate='many_to_one',suffixes=('','_calendar'))
    if joined[['T40_n_months','T80_n_months']].isna().any().any():die('Calendar feature join incomplete')
    if (joined.final_hydro_fold!=joined.final_hydro_fold_calendar).any():die('Calendar fold identity changed')
    meta={'version':VERSION,'status':'164J_PREFLIGHT_PASS','reaches':740,'links':761,'events':17024,
          'groups':159,'fold_reaches':{str(k):int(v) for k,v in d[['reach_id','final_hydro_fold']].drop_duplicates().groupby('final_hydro_fold').size().items()},
          'fold_groups':{str(k):int(v) for k,v in d[['final_hydro_fold','final_hydro_group']].drop_duplicates().groupby('final_hydro_fold').size().items()},
          'input_sha256':{name:digest(in_dir/name) for name in ALL_REQUIRED},
          'no_training_in_preflight':True,'network_fold_test_Q_excluded_from_fit':True,
          'no_external_EE_TIFF_GPU_required':True,
          'p_true_is_supervised_TARGET_not_feature':True,
          'Q_static_B_used_for_Q_EVALUATION_only':True,
          'note':'Retrospective already-evaluated holdout; NOT untouched independent validation.'}
    return joined,meta


def feature_matrix(d, arm):
    kind='T40' if arm.startswith('T40') else 'T80'
    p=d[arm].to_numpy(dtype=np.float64)
    month=pd.to_datetime(d.observation_date).dt.month.to_numpy(float)
    cols=[p,
        np.sin(2*np.pi*(month-.5)/12),np.cos(2*np.pi*(month-.5)/12),
        d[f'{kind}_n_months'].to_numpy(float)/12,
        d[f'{kind}_calendar_entropy12'].to_numpy(float),
        d[f'{kind}_most_common_month_share'].to_numpy(float),
        np.log1p(d[f'{kind}_calendar_equal_effective_N'].to_numpy(float))/np.log1p(80)]
    x=np.stack(cols,axis=1).astype(np.float64)
    if x.shape!=(len(d),7) or not np.isfinite(x).all():die('Nonfinite calibration features')
    return x


def weights_by_reach_gauge(d):
    # Each reach total mass 1; within each reach each gauge contributes equally;
    # within each gauge each observed event contributes equally.
    g=d.groupby(['reach_id','gauge_id'],sort=False).size().rename('n_dates').reset_index()
    n=g.groupby('reach_id').size().rename('n_gauges')
    g=g.merge(n,on='reach_id',validate='many_to_one')
    g['mass']=1.0/(g.n_dates*g.n_gauges)
    joined=d[['reach_id','gauge_id']].merge(g[['reach_id','gauge_id','mass']],on=['reach_id','gauge_id'],validate='many_to_one',sort=False)
    # pandas 2.2/3.x Copy-on-Write can expose a READ-ONLY NumPy view.
    # Make an independent writable float64 array; never mutate DataFrame-backed memory.
    out=np.array(joined.mass.to_numpy(dtype=np.float64), dtype=np.float64, copy=True)
    out=out*(len(out)/out.sum()) # preserve exact original weight normalization
    if not np.isfinite(out).all() or not (out>0).all():die('Invalid training sample weights')
    return out


def decode_q(p,d):
    from scipy.stats import norm
    p=np.asarray(p,float);z=d.B_z0.to_numpy(float);mu=d.B_mu.to_numpy(float);sig=d.B_sigma.to_numpy(float)
    u=np.clip((np.clip(p,EPS,1-EPS)-z)/(1-z),EPS,1-EPS)
    y=np.power(10.,mu+sig*norm.ppf(u))
    y=np.where(p<=z,0.,y)
    if not np.isfinite(y).all():die('Nonfinite Q prediction')
    return y


def arm_metrics(d,cols):
    observations=d.q_obs.to_numpy(float)
    res=[]
    for (reach,gauge), idx in d.groupby(['reach_id','gauge_id'],sort=True).groups.items():
        g=d.loc[idx];y=g.q_obs.to_numpy(float);longp=g.p_true_long_q_fdc.to_numpy(float)
        fold=int(g.final_hydro_fold.iloc[0]);group=str(g.final_hydro_group.iloc[0]);mean_y=float(y.mean());std_y=float(y.std(ddof=0))
        for arm in cols:
            p=g[arm].to_numpy(float);q=g[arm+'_Q'].to_numpy(float)
            mse=float(np.mean((q-y)**2));mae=float(np.mean(np.abs(q-y)))
            # Frozen 164i Q normalization uses mean observed Q.
            res.append({'reach_id':reach,'gauge_id':gauge,'final_hydro_fold':fold,
                        'final_hydro_group':group,'arm':arm,'n':len(g),
                        'p_MAE':float(np.mean(np.abs(p-longp))),
                        'NMAE':mae/mean_y if mean_y>0 else float('nan'),
                        'NRMSE':math.sqrt(mse)/mean_y if mean_y>0 else float('nan'),
                        'NSE':1-mse/std_y**2 if std_y>0 else float('nan'),
                        'PBIAS_pct':100*float(np.sum(q-y))/float(np.sum(y)) if np.sum(y)>0 else float('nan')})
    gauges=pd.DataFrame(res)
    reaches=(gauges.groupby(['reach_id','final_hydro_fold','final_hydro_group','arm'],as_index=False)
             .agg({'p_MAE':'mean','NMAE':'mean','NRMSE':'mean','NSE':'mean','PBIAS_pct':'mean','gauge_id':'count'}))
    reaches=reaches.rename(columns={'gauge_id':'n_gauges'})
    reaches['abs_PBIAS_pct']=reaches.PBIAS_pct.abs()
    return gauges,reaches


def paired_bootstrap(reaches,baseline,candidate,metric,draws=1000):
    t=reaches[reaches.arm.isin((baseline,candidate))].pivot(index='reach_id',columns='arm',values=metric)
    grp=reaches[reaches.arm==baseline].set_index('reach_id').final_hydro_group
    t=t.join(grp).dropna(subset=[baseline,candidate])
    if t.empty:die('No paired reaches')
    diff=(t[candidate]-t[baseline]).to_numpy(float)
    groups=t.final_hydro_group.astype(str).to_numpy()
    unique=np.unique(groups)
    index_by_group=[np.where(groups==g)[0] for g in unique]
    rng=np.random.default_rng(SEED+sum(ord(c) for c in baseline+candidate+metric))
    bs_mean=[];bs_median=[]
    for _ in range(int(draws)):
        sample=rng.integers(0,len(unique),size=len(unique))
        ix=np.concatenate([index_by_group[k] for k in sample])
        v=diff[ix];bs_mean.append(np.mean(v));bs_median.append(np.median(v))
    return {'baseline':baseline,'candidate':candidate,'metric':metric,'reach_n':len(t),
            'topology_groups':len(unique),'delta_mean':float(np.mean(diff)),
            'delta_mean_ci025':float(np.quantile(bs_mean,.025)),
            'delta_mean_ci975':float(np.quantile(bs_mean,.975)),
            'delta_median':float(np.median(diff)),
            'delta_median_ci025':float(np.quantile(bs_median,.025)),
            'delta_median_ci975':float(np.quantile(bs_median,.975))}


def run_train(a):
    import joblib
    from sklearn.isotonic import IsotonicRegression
    from sklearn.ensemble import HistGradientBoostingRegressor
    d,meta=audit(a)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    contract=out/'00_PREFLIGHT.json'
    if not contract.is_file():die('First run --mode preflight, do NOT proceed to supervised training yet')
    prev=json.loads(contract.read_text(encoding='utf-8'))
    if prev.get('status')!='164J_PREFLIGHT_PASS' or prev.get('input_sha256')!=meta['input_sha256']:
        die('Preflight fingerprint differs from training inputs')
    if int(a.bootstrap)<200 or int(a.bootstrap)>10000:die('Bootstrap draws outside supported range 200..10000')
    from sklearn import __version__ as sklearn_version
    y=d.p_true_long_q_fdc.to_numpy(float)
    fold=d.final_hydro_fold.to_numpy(int)
    w=weights_by_reach_gauge(d)
    features={arm:feature_matrix(d,arm) for arm in TRAIN_BASES}
    preds={f'{arm}_ISOTONIC':np.full(len(d),np.nan,float) for arm in TRAIN_BASES}
    preds.update({f'{arm}_HGB':np.full(len(d),np.nan,float) for arm in TRAIN_BASES})
    evidence=[]
    models=out/'models';models.mkdir(exist_ok=True)
    for hold in range(5):
        test=(fold==hold);train=~test
        trgroups=set(d.loc[train,'final_hydro_group']);tegroups=set(d.loc[test,'final_hydro_group'])
        trgauge=set(d.loc[train,'gauge_id']);tegauge=set(d.loc[test,'gauge_id'])
        if trgroups&tegroups or trgauge&tegauge:die('Crossfold topology/gauge contamination')
        # Frozen weighting: train-only, no tuning on holdout.
        for arm in TRAIN_BASES:
            X=features[arm]
            iso=IsotonicRegression(y_min=EPS,y_max=1-EPS,increasing=True,out_of_bounds='clip')
            iso.fit(X[train,0],y[train],sample_weight=w[train])
            ip=np.clip(iso.predict(X[test,0]),EPS,1-EPS)
            hgb=HistGradientBoostingRegressor(**HGB_CONFIG)
            hgb.fit(X[train],y[train],sample_weight=w[train])
            hp=np.clip(hgb.predict(X[test]),EPS,1-EPS)
            preds[f'{arm}_ISOTONIC'][test]=ip
            preds[f'{arm}_HGB'][test]=hp
            joblib.dump(iso,models/f'fold{hold}_{arm}_isotonic.joblib',compress=2)
            joblib.dump(hgb,models/f'fold{hold}_{arm}_hgb.joblib',compress=2)
            evidence.append({'holdout_fold':hold,'arm':arm,'train_rows':int(train.sum()),
                             'test_rows':int(test.sum()),'train_reaches':int(d.loc[train,'reach_id'].nunique()),
                             'test_reaches':int(d.loc[test,'reach_id'].nunique()),
                             'train_groups':len(trgroups),'test_groups':len(tegroups),
                             'intersection_groups':len(trgroups&tegroups),'intersection_gauges':len(trgauge&tegauge),
                             'train_weights_mean':float(w[train].mean()),
                             'model_policy':'fixed 164j HGB hyperparams + train-reach balanced weights; no test fold fitting'})
            print(f'[164j FIT] fold={hold} {arm} train_rows={train.sum()} test_rows={test.sum()} groups={len(trgroups)}/{len(tegroups)}',flush=True)
    for k,v in preds.items():
        if not np.isfinite(v).all():die('Unfilled OOF calibration '+k)
        d[k]=v
    cols=list(BASE_ARMS)+list(preds)
    for k in cols:
        d[k+'_Q']=decode_q(d[k].to_numpy(float),d)
    # Double-check frozen T40 direct decoder reproduces 164i first-gauge from current frozen data.
    gauge,reach=arm_metrics(d,cols)
    m=np.asarray([reach.loc[reach.arm==arm,'p_MAE'].mean() for arm in ['T40_DIRECT','T80_DIRECT','T80_MONTH_EQUAL']])
    expected=np.asarray([.25067837781101576,.2571575834939676,.23748307426891696])
    if not np.allclose(m,expected,atol=1e-11,rtol=0):die('Frozen 164i p-MAE reproduction failed: '+str(m))
    for arm,val in [('T40_DIRECT',.6705591787268421),('T80_MONTH_EQUAL',.6825358798708565)]:
        cur=float(np.median(reach.loc[reach.arm==arm,'NMAE'].to_numpy()))
        if not np.isclose(cur,val,atol=2e-10,rtol=0):die('Frozen 164i Q-metric reproduction failed '+arm+' '+str(cur))
    summary=(reach.groupby('arm').agg(reaches=('reach_id','nunique'),
          mean_p_MAE=('p_MAE','mean'),median_NMAE=('NMAE','median'),median_NRMSE=('NRMSE','median'),
          median_NSE=('NSE','median'),median_abs_PBIAS_pct=('abs_PBIAS_pct','median')).reset_index()
          .sort_values('mean_p_MAE'))
    fold_summary=(reach.groupby(['arm','final_hydro_fold']).agg(reaches=('reach_id','nunique'),
          mean_p_MAE=('p_MAE','mean'),median_NMAE=('NMAE','median'),median_NSE=('NSE','median')).reset_index())
    comps=[]
    for candidate,base in [('T80_MONTH_EQUAL_ISOTONIC','T80_MONTH_EQUAL'),
                           ('T80_MONTH_EQUAL_HGB','T80_MONTH_EQUAL'),
                           ('T80_MONTH_EQUAL_HGB','T40_MONTH_EQUAL_HGB'),
                           ('T80_MONTH_EQUAL_HGB','T40_DIRECT'),
                           ('T80_MONTH_EQUAL_HGB','BENCH_T40_FROZEN_BLEND025'),
                           ('T80_MONTH_EQUAL_HGB','BENCH_T40_FROZEN_BRIDGE'),
                           ('T40_MONTH_EQUAL_HGB','T40_MONTH_EQUAL')]:
        for metric in ('p_MAE','NMAE','NSE','abs_PBIAS_pct'):
            comps.append(paired_bootstrap(reach,base,candidate,metric,draws=a.bootstrap))
    keep=['reach_id','gauge_id','final_hydro_fold','final_hydro_group','logical_scene_key','observation_date',
          'p_true_long_q_fdc','q_obs','B_mu','B_sigma','B_z0']
    for arm in cols: keep += [arm, arm+'_Q']
    atomic_csv(d[keep],out/'01_foldclean_OOF_Q_events17024.csv.gz',True)
    atomic_csv(pd.DataFrame(evidence),out/'02_fold_train_test_firewall.csv')
    atomic_csv(gauge,out/'03_gauge_link_arm_metrics.csv')
    atomic_csv(reach,out/'04_reach_balanced_arm_metrics.csv')
    atomic_csv(summary,out/'05_reachbalanced_arm_summary.csv')
    atomic_csv(fold_summary,out/'06_fold5_arm_summary.csv')
    atomic_csv(pd.DataFrame(comps),out/'07_network159_paired_bootstrap.csv')
    result={'version':VERSION,'status':'164J_FOLD_CLEAN_OOF_COMPLETE_RETROSPECTIVE',
            'source_input_sha256':meta['input_sha256'],'model_training':'A-machine sklearn HGB CPU; no CUDA/GPU needed',
            'fold_firewall':'fit on 4 folds only; evaluate held-out 5th; zero shared topology/gauge IDs',
            'target':'p_true_long_q_fdc (Q-derived)', 'feature_policy':
            'frozen optical p and Qblind optical calendar features plus event month; no observed Q, gauge ID, topology IDs, Q decoder static OOF, or fold ID as feature',
            'baseline_164i_reproduced':True,'hyperparameters_frozen_before_test':HGB_CONFIG,
            'n_fold_models':20,'reaches':740,'links':761,'Q_events':17024,
            'bootstrap_n':int(a.bootstrap),
            'output_sha256':{p.name:digest(p) for p in sorted(out.glob('*.csv*'))},
            'scientific_caveat':'All prior analyses inspected this 740-reach subset; this is exploratory OOF, not untouched independent validation. Do not tune hyperparameters from these results then claim same data fresh test.'}
    atomic_json(result,out/'08_FINAL_164J_FOLD_CLEAN_OOF_CONTRACT.json')
    print('[164j SUCCESS]',result['status'],flush=True)
    print(summary.to_string(index=False),flush=True)


def selftest():
    # No fitting or I/O. Confirm analytic Q reconstruction, simple identities.
    test=pd.DataFrame({'B_mu':[2.,1.],'B_sigma':[.4,.5],'B_z0':[.2,0.]})
    p=np.array([.2,.5]); q=decode_q(p,test)
    assert q[0]==0 and abs(q[1]-10.)<1e-10
    assert len(set(TRAIN_BASES))==2 and HGB_CONFIG['monotonic_cst'][0]==1
    # Regression test for the Windows pandas/NumPy read-only-array failure.
    fake=pd.DataFrame({'reach_id':['r1','r1','r1','r2','r2'],
                       'gauge_id':['g1','g1','g2','g3','g3']})
    sw=weights_by_reach_gauge(fake)
    assert sw.flags.writeable and np.isfinite(sw).all() and np.all(sw>0)
    assert np.isclose(sw.mean(),1.0)
    assert np.allclose([sw[:3].sum(),sw[3:].sum()],[2.5,2.5])
    print('[164j SELFTEST] PASS, no model fit, files, Q or EE accessed',flush=True)


def _default_input_dir(root, script_dir):
    """Reuse original 164i outputs on A, or bundled frozen_inputs without duplicating TIFFs."""
    candidates = [
        root/'outputs'/'164i_T40_T80_calendar_FDC_audit_v1',
        root/'data'/'164j_frozen_inputs_v1',
        script_dir/'frozen_inputs',
    ]
    for candidate in candidates:
        if all((candidate/name).is_file() for name in ALL_REQUIRED):
            return candidate
    die('164j cannot locate complete frozen inputs. Checked: '+
        '; '.join(str(x) for x in candidates)+
        '. Extract ZIP frozen_inputs/ to <PROJECT_ROOT>\\data\\164j_frozen_inputs_v1 '
        'or supply --input-dir PATH. Required: '+', '.join(ALL_REQUIRED))


def main():
    ap=argparse.ArgumentParser(description='164j A-PC: CPU-only, 5-fold topology-blocked Q-FDC bridge; frozen 164i inputs')
    ap.add_argument('--mode',required=True,choices=['selftest','preflight','train'])
    ap.add_argument('--root',default=str(Path(__file__).resolve().parents[2]),help='A-machine SWOT project root')
    ap.add_argument('--input-dir',default=None,help='164i frozen inputs folder; auto-detected on A if omitted')
    ap.add_argument('--out',default=None,help='A output folder (default root/outputs/164j_A_fivefold_FDC_bridge_v1)')
    ap.add_argument('--bootstrap',type=int,default=1000)
    a=ap.parse_args()
    if a.mode=='selftest': selftest();return
    root=Path(a.root)
    a.input_dir=str(Path(a.input_dir) if a.input_dir else _default_input_dir(root,Path(__file__).resolve().parent))
    a.out=str(Path(a.out) if a.out else root/'outputs'/'164j_A_fivefold_FDC_bridge_v1')
    print('[164j A] mode='+a.mode+' CPU-only, device=not_required',flush=True)
    print('[164j A] input_dir='+a.input_dir,flush=True)
    print('[164j A] output_dir='+a.out,flush=True)
    if a.mode=='preflight':
        d,j=audit(a);atomic_json(j,Path(a.out)/'00_PREFLIGHT.json')
        print('[164j PREFLIGHT]',j['status'],f"740 reaches; 761 links; 17024 endpoints; 159 network groups; fold_reaches={j['fold_reaches']}",flush=True)
        print('Read-only audit; Q target loaded but NO model fitted.',flush=True)
        return
    run_train(a)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('[164j FATAL]',str(e),file=sys.stderr,flush=True)
        raise
