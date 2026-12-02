#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
192 | Paired WSE-ranking vs auxiliary normalized-WSE under the same Guard75 RULE.

SCIENTIFIC IDENTITY
-------------------
* The two input states are frozen optical prediction heads (rank Hazen percentile
  versus auxiliary continuous normalized WSE). The auxiliary numerical values
  enter the p0 calibration DIRECTLY; they are NEVER first re-ranked.
* Two equal-architecture train-fold-only HGB models map each optical state to a
  *valid long-term Q percentile* p0. Two more equal-architecture HGB models
  predict a month-informed percentile p1. SAME input features, training rows,
  hyperparameters, FDC parameters and CV folds for both arms.
* Guard75 rule is EXACTLY w=0.75*clip((0.8-p0)/0.2,0,1); p=(1-w)*p0+w*p1.
* IMPORTANT: the p0 HGB here is an 11-feature matched refit, NOT the frozen
  production 314-feature bridge+0.75/0.25 blend. Consequently, this is a
  matched "Guard75-rule" EXPERIMENT, not literal frozen-Guard75 reproduction.
  The result MUST NOT replace the frozen ranking 572/1685 row without separate
  source-code/algorithm parity. The audit contract marks that distinction.
* Q labels are used only to fit calibators on TRAIN network folds. No test-fold
  gauge Q, SWOT WSE or discharge may enter features; FDC static parameters are
  frozen. No CNN training, no HLS downloads and no Earth Engine requests.

C machine (PowerShell, use Python from python):
  $py = 'python'
  $s = '<PROJECT_ROOT>\code\global\192_table1_guard75_matched_rank_aux_v1.py'
  & $py -u $s --mode selftest
  & $py -u $s --mode preflight
  & $py -u $s --mode run --bootstrap 600

If aux exports are missing, FIRST execute the frozen 168d --mode q-full
pipeline on C machine (requires A100 and the completed 168d pilot gate).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

VERSION = '192_matched_Guard75_rule_rank_numeric_aux_v1_1_20261121_calendar_full40'
ROOT = Path(__file__).resolve().parent
KEY = ['reach_id', 'logical_scene_key']
EXCLUDE = {'64271000091'}
SEED = 19220261121
EPS = 1e-6
MONTH_HGB = dict(loss='squared_error', learning_rate=.05, max_iter=120,
    max_leaf_nodes=10, min_samples_leaf=50, l2_regularization=10.0,
    early_stopping=False, random_state=16420261017 % (2**32),
    monotonic_cst=[1,0,0,0,0,0,0])
STATE_HGB = dict(loss='squared_error', learning_rate=.05, max_iter=300,
    max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
    early_stopping=False, random_state=20261109,
    monotonic_cst=[1,0,0,0,0,0,0,0,0,0,0])
STATE_COMMON = ['event_doy_sin','event_doy_cos','sequence_n_months',
    'sequence_year_span','sequence_calendar_resultant',
    'sequence_calendar_mean_sin','sequence_calendar_mean_cos',
    'B_mu','B_sigma','B_z0']
CAL_COMMON = ['T40_n_months','T40_calendar_entropy12',
    'T40_most_common_month_share','T40_calendar_equal_effective_N']


def stop(message):
    raise RuntimeError(str(message))


def hashed(path):
    obj = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            obj.update(block)
    return obj.hexdigest()


def put_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False,
        default=str) + '\n', encoding='utf-8')


def put_csv(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False, float_format='%.13g',
        compression='gzip' if path.name.endswith('.gz') else None)


def idstring(x):
    return x.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def as_boolean(x):
    if pd.api.types.is_bool_dtype(x): return x
    y = x.astype(str).str.strip().str.lower()
    if not y.isin(['true','false','1','0']).all():
        stop('PRIMARY_N5 values are not unambiguously Boolean')
    return y.isin(['true','1'])


def guard75(p0, p1):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    if not np.isfinite(p0).all() or not np.isfinite(p1).all(): stop('Nonfinite p0/p1')
    if np.any((p0<0) | (p0>1) | (p1<0) | (p1>1)):
        stop('A percentile is outside [0,1]')
    weight = .75*np.clip((.8-p0)/.2, 0, 1)
    p = (1-weight)*p0 + weight*p1
    return np.clip(p, EPS, 1-EPS), weight


def q_from_percentile(p, mu, sigma, z0):
    p=np.asarray(p,float);mu=np.asarray(mu,float)
    sigma=np.asarray(sigma,float);z0=np.asarray(z0,float)
    if not (np.isfinite(p).all() and np.isfinite(mu).all()
            and np.isfinite(sigma).all() and np.isfinite(z0).all()):
        stop('Nonfinite percentile or static regionalized FDC parameters')
    if not ((sigma>0).all() and (z0>=0).all() and (z0<1).all()):
        stop('Invalid frozen regionalized FDC parameters')
    u=np.clip((np.clip(p,EPS,1-EPS)-z0)/(1-z0),EPS,1-EPS)
    q=10.0**np.clip(mu+sigma*ndtri(u),-30,35)
    q=np.where(p<=z0,0.0,q)
    if not np.isfinite(q).all(): stop('Decoded Q not finite')
    return q


def month_equal(scores, dates):
    """Exact 167e-style optical full-T40 month weighting; use ALL 40 dates."""
    s=np.asarray(scores,float)
    dates=pd.to_datetime(pd.Series(dates),errors='raise')
    if len(s)!=40 or not np.isfinite(s).all() or dates.isna().any():
        stop('Month percentile requires exactly 40 finite optical scores/dates')
    months=dates.dt.month.to_numpy(np.int16)
    count=np.bincount(months,minlength=13).astype(float)
    weight=1/count[months]
    ix=np.argsort(s,kind='stable');sorted_values=s[ix];sorted_weight=weight[ix]
    cuts=np.r_[0,np.flatnonzero(np.diff(sorted_values)!=0)+1,len(s)]
    out=np.empty(40,float);cum=0.;tot=float(weight.sum())
    for i,j in zip(cuts[:-1],cuts[1:]):
        mass=float(sorted_weight[i:j].sum())
        out[ix[i:j]]=(cum+mass/2)/tot
        cum+=mass
    return out


def calendar_stats_full40(dates):
    """Exact 167e full-40 HLS-only calendar covariates, not matched-Q dates."""
    dates=pd.to_datetime(pd.Series(dates).reset_index(drop=True),errors='raise')
    if len(dates)!=40 or dates.isna().any() or dates.nunique()!=40:
        stop('Full40 calendar statistics require exactly 40 distinct HLS dates')
    months=dates.dt.month.to_numpy(np.int16)
    count=np.bincount(months,minlength=13).astype(float)
    weights=1.0/count[months]
    probs=count[1:]/40.
    nz=probs[probs>0]
    stats={
        'T40_n_months':int((count[1:]>0).sum()),
        'T40_calendar_entropy12':float(-np.sum(nz*np.log(nz))/np.log(12)),
        'T40_most_common_month_share':float(count[1:].max()/40.),
        'T40_calendar_equal_effective_N':float(weights.sum()**2/np.dot(weights,weights))
    }
    if not (1<=stats['T40_n_months']<=12
            and -1e-12<=stats['T40_calendar_entropy12']<=1+1e-12
            and 1<=stats['T40_calendar_equal_effective_N']<=40+1e-8):
        stop('Invalid full40 optical calendar statistics')
    return stats


def kge(obs, pred):
    x=np.asarray(obs,float);y=np.asarray(pred,float)
    if len(x)<3 or np.mean(x)<=0 or np.std(x)==0 or np.std(y)==0:
        return np.nan
    r=np.corrcoef(x,y)[0,1]
    if not np.isfinite(r):return np.nan
    return float(1-np.sqrt((r-1)**2+(np.std(y)/np.std(x)-1)**2
        +(np.mean(y)/np.mean(x)-1)**2))


def rho(obs,pred):
    x=np.asarray(obs,float);y=np.asarray(pred,float)
    if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result=spearmanr(x,y).statistic
    return float(result) if np.isfinite(result) else np.nan


def input_paths(args):
    base=Path(args.root)
    q=Path(args.events) if args.events else base/'outputs'/'167e_frozen164j_T40_full1686_v1'/'01_all39962_Q_HGB_and_frozen166h.csv.gz'
    aux=Path(args.aux_dir) if args.aux_dir else base/'outputs'/'168d_wse_firststage_Q_fair_ablation_v1'/'q_head_export'
    net=Path(args.network) if args.network else base/'code'/'global'/'00_Fig8_Q1686_frozen_reach_metrics.csv.gz'
    dest=Path(args.out) if args.out else base/'outputs'/'192_table1_guard75_matched_rank_aux_v1'
    return q,aux,net,dest


def preflight(args,load_aux=True):
    qpath,auxdir,npath,out=input_paths(args)
    out.mkdir(parents=True,exist_ok=True)
    exist={str(k):p.exists() for k,p in {'events':qpath,'aux_dir':auxdir,'network':npath}.items()}
    p=[]
    for required,path in [('events',qpath),('aux_dir',auxdir),('network',npath)]:
        if not path.exists():p.append(f'{required} MISSING: {path}')
    if p:
        contract={'version':VERSION,'status':'INPUTS_MISSING',
            'found':exist,'paths':{'events':str(qpath),'aux_dir':str(auxdir),'network':str(npath)},
            'errors':p,'cnn_retraining':False}
        put_json(out/'00_INPUT_PREFLIGHT.json',contract)
        stop('\n'.join(p)+'\n168d q_head_export needed; see README for q-full command.')
    d=pd.read_csv(qpath, dtype={'reach_id':str,'logical_scene_key':str,
                               'gauge_id':str},low_memory=False)
    if len(d)!=39962:stop(f'Expected 39,962 frozen event rows, found {len(d)}')
    req={'reach_id','gauge_id','logical_scene_key','PRIMARY_N5',
         'observation_date','final_hydro_fold','q_obs',
         'p_true_long_q_fdc','p_hls_finite_hazen',
         'B_mu','B_sigma','B_z0','T40_MONTH_EQUAL',*STATE_COMMON}
    if req-set(d.columns):stop('Missing original frozen Q columns: '+str(sorted(req-set(d.columns))))
    d['reach_id']=idstring(d.reach_id)
    d=d.loc[as_boolean(d.PRIMARY_N5)].copy().reset_index(drop=True)
    if len(d)!=39533 or d.reach_id.nunique()!=1686:
        stop(f'Expected PRIMARY_N5=39,533/1,686; found {len(d)}/{d.reach_id.nunique()}')
    if set(d.reach_id)&EXCLUDE:stop('Manually excluded coastal reach entered population')
    if d.duplicated(['reach_id','gauge_id','logical_scene_key']).any():
        stop('Duplicate gauge–reach–scene event')
    if sorted(d.final_hydro_fold.unique().tolist())!=list(range(5)):
        stop('Expected frozen folds 0..4')
    if d.groupby('reach_id').final_hydro_fold.nunique().max()!=1:
        stop('Fold changed within same reach')
    n=pd.read_csv(npath,dtype={'reach_id':str},low_memory=False)
    if len(n)!=1686 or n.reach_id.nunique()!=1686:
        stop('Network mapping must match exactly 1,686 reach population')
    if 'candidate_hydro_group' not in n.columns:
        stop('Network mapping lacks candidate_hydro_group')
    n['reach_id']=idstring(n.reach_id)
    d=d.merge(n[['reach_id','candidate_hydro_group']],on='reach_id',validate='many_to_one',how='left')
    if d.candidate_hydro_group.isna().any():stop('Missing independent network labels')
    if d.candidate_hydro_group.nunique()!=282:stop('Expected 282 independent hydrologic networks')
    if d.groupby('candidate_hydro_group').final_hydro_fold.nunique().max()!=1:
        stop('Hydrologic network crosses validation folds')
    for col in ['q_obs','p_true_long_q_fdc','p_hls_finite_hazen','B_mu','B_sigma','B_z0','T40_MONTH_EQUAL',*STATE_COMMON]:
        v=pd.to_numeric(d[col],errors='coerce').to_numpy(float)
        if not np.isfinite(v).all():stop('Nonfinite required Q field '+col)
    if (d.q_obs<0).any():stop('Negative observed Q')
    if not d.p_true_long_q_fdc.between(0,1).all():stop('Invalid held-out Q percentile target')
    if not d.p_hls_finite_hazen.between(0,1).all():stop('Invalid rank percentile')
    if d.q_obs.eq(0).all():stop('No positive gauge Q')
    # Materialize no Q in the auxiliary/optical stage. Read only the frozen
    # neural-network outputs and optical acquisition dates, independently.
    aux=[]
    full40_calendar=[]
    if load_aux:
        for f in range(5):
            rids=sorted(d.loc[d.final_hydro_fold.eq(f),'reach_id'].unique().tolist())
            for j,rid in enumerate(rids):
                path=auxdir/f'{rid}_fold{f}.csv.gz'
                if not path.is_file():
                    stop(f'Missing frozen auxiliary output: {path}\nRun 168d --mode q-full on A100.')
                z=pd.read_csv(path,dtype={'reach_id':str,'logical_scene_key':str})
                required={'reach_id','logical_scene_key','aux_head_numeric_01',
                          'aux_head_shape','frozen_raw_score','observation_date','final_hydro_fold'}
                if required-set(z.columns):stop(f'Corrupt auxiliary {path.name}: {required-set(z.columns)}')
                if len(z)!=40 or z.reach_id.nunique()!=1 or str(z.reach_id.iloc[0])!=rid:
                    stop('Not frozen full 40-scene auxiliary series: '+str(path))
                if z.logical_scene_key.duplicated().any():stop('Duplicate auxiliary scene '+str(path))
                if z.final_hydro_fold.nunique()!=1 or int(z.final_hydro_fold.iloc[0])!=f:
                    stop('Auxiliary fold mismatch '+str(path))
                if not z.aux_head_numeric_01.between(0,1).all():
                    stop('Auxiliary continuous value outside [0,1]')
                z=z.sort_values(['observation_date','logical_scene_key']).copy()
                full40_calendar.append({'reach_id':rid,**calendar_stats_full40(z.observation_date)})
                z['T40_MONTH_EQUAL_aux']=month_equal(z.aux_head_shape,z.observation_date)
                z['T40_MONTH_EQUAL_rank_replayed']=month_equal(z.frozen_raw_score,z.observation_date)
                aux.append(z[KEY+['aux_head_numeric_01','T40_MONTH_EQUAL_aux',
                                   'T40_MONTH_EQUAL_rank_replayed']])
            print(f'[AUX-READ] fold {f}: {len(rids)} reaches', flush=True)
        aux=pd.concat(aux,ignore_index=True)
        if len(aux)!=1686*40 or aux.duplicated(KEY).any():stop('Frozen 1686x40 auxiliary export mismatch')
        d=d.merge(aux,how='left',on=KEY,validate='many_to_one',indicator=True)
        if not d._merge.eq('both').all() or d[['aux_head_numeric_01','T40_MONTH_EQUAL_aux']].isna().any().any():
            stop('Exact optical-gauge date join failed for auxiliary output')
        d=d.drop(columns=['_merge'])
        max_rank_month_gap=float(np.max(np.abs(d.T40_MONTH_EQUAL.to_numpy(float)
                         -d.T40_MONTH_EQUAL_rank_replayed.to_numpy(float))))
        if max_rank_month_gap>1e-8:
            stop('Full40 rank-month percentile differs from frozen 167e (max gap '
                 +str(max_rank_month_gap)+'). Check 168d auxiliary/export match.')
        d=d.drop(columns=['T40_MONTH_EQUAL_rank_replayed'])
        cal=pd.DataFrame(full40_calendar)
        if len(cal)!=1686 or cal.reach_id.nunique()!=1686:
            stop('Expected full40 dates for exactly 1686 reaches')
        existing_cal=[c for c in CAL_COMMON if c in d.columns]
        d=d.merge(cal,on='reach_id',validate='many_to_one',how='left',suffixes=('','_opt40'))
        calendar_audit={}
        for c in CAL_COMMON:
            if c in existing_cal:
                v=pd.to_numeric(d[c],errors='coerce').to_numpy(float)
                reconstructed=d[c+'_opt40'].to_numpy(float)
                if not np.isfinite(v).all():stop('Bad existing calendar field '+c)
                gap=float(np.max(np.abs(v-reconstructed)))
                if gap>1e-8:stop('Frozen calendar metadata disagrees with all40 dates: '
                                +c+' max gap='+str(gap))
                d=d.drop(columns=[c+'_opt40'])
                calendar_audit[c]={'status':'EXISTING_MATCHED_FULL40','max_abs':gap}
            else:
                calendar_audit[c]={'status':'RECONSTRUCTED_FROM_FULL40_OPTICAL_DATES'}
            if not np.isfinite(d[c].to_numpy(float)).all():stop('Nonfinite calendar '+c)
        print('[CALENDAR-40 PASS] reconstructed:',[c for c in CAL_COMMON if c not in existing_cal],
              'rank parity max gap:',max_rank_month_gap,flush=True)
    else:
        if set(CAL_COMMON)-set(d.columns):stop('Calendar covariates need full40 auxiliary outputs')
    contract={'version':VERSION,'status':'PREFLIGHT_PASS' if load_aux else 'PARTIAL_NO_AUX',
        'source_paths':{'events':str(qpath),'aux':str(auxdir),'network':str(npath)},
        'source_hashes':{'events':hashed(qpath),'network':hashed(npath)},
        'calendar_source':'FULL 40 frozen optical HLS dates from 168d auxiliary files, not matched Q rows',
        'calendar_parity':calendar_audit if load_aux else {},
        'rank_month_percentile_max_parity_gap':max_rank_month_gap if load_aux else None,
        'n_events':len(d),'n_reaches':d.reach_id.nunique(),
        'n_networks':d.candidate_hydro_group.nunique(),
        'n_aux_scenes':1686*40 if load_aux else None,
        'fold_reaches':{str(k):int(v) for k,v in d[['reach_id','final_hydro_fold']].drop_duplicates().groupby('final_hydro_fold').size().items()},
        'study':'matched refit of state+monthly calibration under same Guard75 weight rule',
        'not_bit_identical_to_official_314_feature_p0':True,
        'model_training':'20 train-fold-only HGBRs; no CNN retraining',
        'test_q_as_feature':False}
    put_json(out/'00_INPUT_PREFLIGHT.json',contract)
    return d,contract,out


def fit_reach_gauge_weights(d):
    # Row-aligned train-fold weights: reach equal, gauges equal within reach,
    # events equal within gauge. Use transform to prohibit merge re-ordering.
    rg=d.groupby(['reach_id','gauge_id'],sort=False)['gauge_id'].transform('size')
    nr=d.groupby('reach_id',sort=False)['gauge_id'].transform('nunique')
    w=(1.0/(rg.to_numpy(float)*nr.to_numpy(float))).copy()
    w*=len(w)/w.sum()
    if not np.isfinite(w).all() or np.any(w<=0):stop('Train-fold weights invalid')
    return w


def monthly_matrix(d,col):
    m=pd.to_datetime(d.observation_date).dt.month.to_numpy(float)
    return np.column_stack([
       d[col].to_numpy(float),np.sin(2*np.pi*(m-.5)/12),
       np.cos(2*np.pi*(m-.5)/12),
       d.T40_n_months.to_numpy(float)/12,
       d.T40_calendar_entropy12.to_numpy(float),
       d.T40_most_common_month_share.to_numpy(float),
       np.log1p(d.T40_calendar_equal_effective_N.to_numpy(float))/np.log1p(80)])


def state_matrix(d,col):
    return np.column_stack([d[col].to_numpy(float),d[STATE_COMMON].to_numpy(float)])


def run(args):
    d,c,out=preflight(args,load_aux=True)
    pred={a:{'p0':np.full(len(d),np.nan),'p1':np.full(len(d),np.nan)}
          for a in ['rank','aux']}
    for fold in range(5):
        train=d.final_hydro_fold.ne(fold).to_numpy()
        test=~train
        overlap=set(d.loc[train,'candidate_hydro_group']) & set(d.loc[test,'candidate_hydro_group'])
        if overlap:stop('Cross-fold network leakage')
        w=fit_reach_gauge_weights(d.loc[train])
        y=d.loc[train,'p_true_long_q_fdc'].to_numpy(float)
        for arm,state_col,month_col in [
           ('rank','p_hls_finite_hazen','T40_MONTH_EQUAL'),
           ('aux','aux_head_numeric_01','T40_MONTH_EQUAL_aux')]:
            long_est=HistGradientBoostingRegressor(**STATE_HGB)
            xtr=state_matrix(d.loc[train],state_col);xte=state_matrix(d.loc[test],state_col)
            long_est.fit(xtr,y,sample_weight=w)
            pred[arm]['p0'][test]=np.clip(long_est.predict(xte),EPS,1-EPS)
            month_est=HistGradientBoostingRegressor(**MONTH_HGB)
            xtr2=monthly_matrix(d.loc[train],month_col)
            xte2=monthly_matrix(d.loc[test],month_col)
            month_est.fit(xtr2,y,sample_weight=w)
            pred[arm]['p1'][test]=np.clip(month_est.predict(xte2),EPS,1-EPS)
        print(f'[FIT] fold {fold} TRAIN {train.sum()} events, TEST {test.sum()} events',flush=True)
    for arm in ['rank','aux']:
        p0=pred[arm]['p0'];p1=pred[arm]['p1']
        if not np.isfinite(p0).all() or not np.isfinite(p1).all():stop('Missing fold-heldout p0/p1')
        pp,alpha=guard75(p0,p1)
        d[f'{arm}_p0']=p0
        d[f'{arm}_p1']=p1
        d[f'{arm}_guard_weight']=alpha
        d[f'{arm}_guard_p']=pp
        d[f'{arm}_qhat']=q_from_percentile(pp,d.B_mu,d.B_sigma,d.B_z0)
    # After fitting, inspect the TRUE real-world joint result by held-out river
    # (not grouped event-level pooling). Both arms have identical gauge dates.
    metrics=[]
    for rid,g in d.groupby('reach_id',sort=False):
        yy=g.q_obs.to_numpy(float)
        for arm in ['rank','aux']:
            pp=g[f'{arm}_qhat'].to_numpy(float)
            metrics.append({'reach_id':rid,'fold':int(g.final_hydro_fold.iloc[0]),
                'hydro_group':str(g.candidate_hydro_group.iloc[0]),
                'arm':arm,'n_events':len(g),
                'spearman':rho(yy,pp),'KGE':kge(yy,pp),
                'NMAE':float(np.mean(np.abs(pp-yy))/np.mean(yy)) if np.mean(yy)>0 else np.nan,
                'PBIAS_percent':float(100*np.sum(pp-yy)/np.sum(yy)) if np.sum(yy)>0 else np.nan})
    rm=pd.DataFrame(metrics)
    r0=rm.loc[rm.arm.eq('rank')].set_index('reach_id').sort_index()
    r1=rm.loc[rm.arm.eq('aux')].set_index('reach_id').sort_index()
    if not r0.index.equals(r1.index) or len(r0)!=1686:stop('Comparison reaches not paired')
    valid=r0[['spearman','KGE','NMAE']].notna().all(1)&r1[['spearman','KGE','NMAE']].notna().all(1)
    # Main table on identical finite rows; explicitly audit zero-KGE boundary.
    joint=pd.concat([r0.add_prefix('rank_'),r1.add_prefix('aux_')],axis=1)
    joint['paired_valid']=valid
    joint['rank_joint_gt0']=(joint.rank_spearman>=.6)&(joint.rank_KGE>0)
    joint['aux_joint_gt0']=(joint.aux_spearman>=.6)&(joint.aux_KGE>0)
    v=joint.loc[joint.paired_valid].copy()
    summary=[]
    for arm in ['rank','aux']:
        summary.append({'arm':arm,'n_paired_valid':len(v),
            'median_spearman':float(v[f'{arm}_spearman'].median()),
            'median_KGE':float(v[f'{arm}_KGE'].median()),
            'median_NMAE':float(v[f'{arm}_NMAE'].median()),
            'joint_Spearman_ge06_KGE_gt0':int(v[f'{arm}_joint_gt0'].sum()),
            'joint_percent':float(v[f'{arm}_joint_gt0'].mean()*100),
            'KGE_exactly_zero':int((v[f'{arm}_KGE']==0).sum())})
    summary=pd.DataFrame(summary)
    boot=network_bootstrap(v,int(args.bootstrap))
    put_csv(out/'01_matched_events.csv.gz',d[['reach_id','gauge_id','logical_scene_key',
        'final_hydro_fold','candidate_hydro_group','q_obs','rank_p0','rank_p1',
        'rank_guard_p','rank_qhat','aux_p0','aux_p1','aux_guard_p','aux_qhat']])
    put_csv(out/'02_reach_metrics.csv',rm)
    put_csv(out/'03_paired_reach_metrics.csv',v.reset_index())
    put_csv(out/'04_Table1_Spearman_KGE_NMAE.csv',summary)
    put_csv(out/'05_network_bootstrap.csv',boot)
    diag={'version':VERSION,'status':'MATCHED_GUARD75_RULE_COMPLETE_NOT_OFFICIAL_PARITY',
        'n_events':len(d),'n_reaches':1686,
        'n_paired_valid':len(v),'n_networks':282,
        'aux_numeric_not_replaced_by_rank':True,
        'same_Guard75_blend_rule':True,
        'identical_FDC_static_mu_sigma_z0':True,
        'same_fold_holdout':True,
        'p0_model':'same HGBR 11 features separately fit per representation; NOT 314-feature official frozen bridge',
        'p1_model':'same 164j-style 7-feature month HGBR separately fit per representation',
        'cnn_retraining':False,
        'model_calibrator_fits':20,
        'frozen_official_rank_guard75_unmodified':True,
        'not_a_new_independent_test_set':True,
        'note':'Do not replace the official frozen 0.607/0.027/0.629/572 row; the rank reference is refit.\n'
               'To produce official-parity Table 1, refit original 314-feature p0 for BOTH heads with same synthetic-training protocol or document parity.'}
    put_json(out/'06_RUN_CONTRACT.json',diag)
    print('[COMPLETE] paired table:',out/'04_Table1_Spearman_KGE_NMAE.csv')
    print(summary.to_string(index=False),flush=True)
    print('[LIMIT] Matched Guard75 *rule*; not bitwise frozen production Guard75 architecture',flush=True)


def network_bootstrap(v,reps):
    if reps<200:stop('For publication, bootstrap ≥200')
    groups=v.rank_hydro_group.astype(str).to_numpy()
    folds=v.rank_fold.to_numpy(int)
    keys=[]
    for f in range(5):
        keys.append(np.unique(groups[folds==f]))
    index={g:np.flatnonzero(groups==g) for g in np.unique(groups)}
    seed=SEED
    rng=np.random.default_rng(seed)
    draw_indices=[]
    for _ in range(reps):
        sampled=np.concatenate([rng.choice(k,size=len(k),replace=True) for k in keys])
        draw_indices.append(np.concatenate([index[g] for g in sampled]))
    out=[]
    for metric in ['spearman','KGE','NMAE','joint_gt0']:
        z=(v[f'rank_{metric}'].to_numpy(float)-v[f'aux_{metric}'].to_numpy(float))
        ok=np.isfinite(z)
        if not ok.all():stop('Unexpected missing paired metric')
        delta=float(np.mean(z)) if metric=='joint_gt0' else float(np.median(z))
        draws=np.asarray([
            np.mean(z[ix]) if metric=='joint_gt0' else np.median(z[ix])
            for ix in draw_indices],float)
        lo,hi=np.quantile(draws,[.025,.975])
        out.append({'metric':metric,'rank_minus_aux':delta,'ci95_low':float(lo),
            'ci95_high':float(hi),'bootstrap_network_groups':282,'n_draws':reps,
            'unit':'percentage points' if metric=='joint_gt0' else 'metric units'})
    ans=pd.DataFrame(out)
    j=ans.metric.eq('joint_gt0')
    ans.loc[j,['rank_minus_aux','ci95_low','ci95_high']]*=100
    return ans


def selftest():
    assert np.allclose(guard75([.2,.6,.8,.95],[.3,.7,.9,.8])[1],[.75,.75,0.,0.])
    pp,weight=guard75([.6],[.9])
    assert abs(pp[0]-(.25*.6+.75*.9))<1e-12
    m=pd.date_range('2022-01-01',periods=40,freq='8D')
    s=np.linspace(0,1,40)
    p=month_equal(s,m)
    assert len(p)==40 and np.all(np.diff(p)>=0)
    st=calendar_stats_full40(m)
    assert st['T40_n_months']==m.month.nunique()
    assert np.isclose(st['T40_most_common_month_share'],np.bincount(m.month,minlength=13)[1:].max()/40)
    assert 1<=st['T40_calendar_equal_effective_N']<=40
    assert st['T40_calendar_entropy12']>=0
    try:
        calendar_stats_full40(m[:39])
        raise AssertionError('Incomplete 40-scene metadata was accepted')
    except RuntimeError:pass
    q=q_from_percentile([.1,.5],[1,1],[.5,.5],[.2,.2])
    assert q[0]==0 and q[1]>0
    assert abs(rho([1,2,3],[1,2,3])-1)<1e-14
    assert abs(kge([1,2,3],[1,2,3])-1)<1e-12
    print('[SELFTEST PASS v1.1] Guard75 weights; full40 month features and CDF; FDC inverse; Spearman; KGE')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode',choices=['selftest','preflight','run'],required=True)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--events',type=Path)
    parser.add_argument('--aux-dir',type=Path)
    parser.add_argument('--network',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--bootstrap',type=int,default=600)
    args=parser.parse_args()
    if args.mode=='selftest':selftest();return
    if args.mode=='preflight':
        d,c,out=preflight(args,load_aux=True)
        print('[PREFLIGHT PASS]',json.dumps({'events':len(d),'reaches':d.reach_id.nunique(),
             'networks':d.candidate_hydro_group.nunique()},ensure_ascii=False))
        return
    run(args)

if __name__=='__main__':main()
