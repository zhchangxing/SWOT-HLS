#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
193 v1.4 | Paired 314-feature Guard75 real-Q refit; rank versus normalized WSE head.

Two *separate* questions / modes (never merge their statistics):

1) official-transfer
   - RECOVER the historical selected 314-feature bridge estimator and 178,264-row
     synthetic training corpus using the original 161e implementation.
   - FIT five models with the original synthetic-fold exclusion procedure, on
     exactly the ORIGINAL synthetic ranking-percentile training features.
   - REQUIRE near-exact replay of frozen rank p_BRIDGE_ALG and p_BLEND025.
   - Historical synthetic model refits can be non-identical; the original mode
     remains a strict diagnostic and is NOT required for matched-refit.
   - REUSE original frozen 164j 7-feature month HGB models for both WSE heads,
     asserting rank p_164j_HGB_T40 parity first.
   - For numeric auxiliary head, inject the dimensionless continuous 0..1
     aux_head_numeric_01 into the same frozen 314-feature bridge. The second
     Guard75 input receives aux month-equal percentile computed on the full
     40-scene optical sequence. Static FDC is identical and frozen.
   - This is an INPUT-SWAP / TRANSFER counterfactual, NOT an independently
     optimized numerical-WSE model. The synthetic bridge was designed for
     ranking percentiles; distribution shift limits causal comparison.

2) matched-refit
   - RECOVER the original 314-feature list and estimator HYPERPARAMETERS.
   - Refit two strictly matched 314-input bridges on the same four TRAIN folds
     of actual historical Q events, replacing ONLY the state input column.
   - Refit matched 164j-style month calibrators using those same train folds.
   - Keep 0.75*state+0.25*bridge (p0), Guard75, FDC and validation dates.
   - This mode runs INDEPENDENTLY of strict historical bridge parity,
     after source/calendar/input checks succeed. The official rank row is
     preserved separately, never replaced by refit statistics.
   - This is a controlled representation comparison but NOT original 161e
     178,264-row synthetic training protocol; therefore the rank row is NOT
     the frozen 0.607/0.027/0.629/572 official configuration.

Scientific firewalls:
  - Test-fold Q never enters fitted calibrator features/targets.
  - 282 independent hydrologic networks, 5 fixed folds, same 39,533 Q pairs.
  - No CNN retraining, no HLS downloads or Earth Engine.
  - Numeric WSE is dimensionless sequence-normalized auxiliary output,
    NOT measured WSE change in metres.
  - One optional official-transfer result plus one separate matched-refit result.
  - NEVER select a winner on this already inspected retrospective cohort.

A machine PowerShell:
  $py='<PROJECT_ROOT>\.venv\Scripts\python.exe'
  $s='<PROJECT_ROOT>\code\global\193_table1_original314_matched_v1_4.py'
  & $py -u $s --root '<PROJECT_ROOT>' --mode selftest
  & $py -u $s --root '<PROJECT_ROOT>' --mode preflight
  & $py -u $s --root '<PROJECT_ROOT>' --mode matched-refit --bootstrap 600
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor

VERSION = '193_original314_matched_v1_4_20261122_no_official_replay_gate'
SEED = 19320261122
KEYS = ['reach_id','gauge_id','logical_scene_key']
ROOT = Path(__file__).resolve().parent
EPS = 1e-6


def die(msg):
    raise RuntimeError(str(msg))


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()


def write_json(path,d):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.part')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf8')
    os.replace(tmp,path)


def write_csv(path,d):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.part')
    d.to_csv(tmp,index=False,float_format='%.14g',compression='gzip' if str(path).endswith('.gz') else None)
    os.replace(tmp,path)


def load_py(path,name):
    path=Path(path)
    if not path.exists():die('Required Python source missing: '+str(path))
    spec=importlib.util.spec_from_file_location(name,str(path))
    if not spec or not spec.loader:die('Cannot import '+str(path))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    try:spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name,None)
        raise
    return mod


def roots(args):
    root=Path(args.root)
    s193=Path(__file__).resolve()
    source192=Path(args.script192) if args.script192 else s193.parent/'192_table1_guard75_matched_rank_aux_v1_1.py'
    source161=Path(args.script161) if args.script161 else root/'code'/'global'/'161e_run_final_q_allroutes_a100_v1_3.py'
    qfold=Path(args.qfold) if args.qfold else root/'outputs'/'final_shared_hydro5fold_v1'/'03_Q2467_static_with_fold.csv.gz'
    hgb=Path(args.hgb_dir) if args.hgb_dir else root/'outputs'/'164j_A_fivefold_FDC_bridge_v1'/'models'
    out=Path(args.out) if args.out else root/'outputs'/'193_original314_Guard75_rank_aux_v1'
    return root,source192,source161,qfold,hgb,out


def bridge_fix_inmemory(legacy):
    """Apply the precisely documented 161e/166h reach_id-drop patch in RAM."""
    src=inspect.getsource(legacy.build_static_feature_bank)
    bad='            d=d.drop(columns=[rcol],errors="ignore")\n            d=d.drop_duplicates("reach_id")'
    good='            if rcol != "reach_id":\n                d=d.drop(columns=[rcol],errors="ignore")\n            d=d.drop_duplicates("reach_id")'
    if src.count(bad)!=1:
        die('Legacy 161e source differs from documented 166h bugfix; STOP. '\
            'Never silently substitute a different static feature implementation.')
    patched=src.replace(bad,good,1)
    ns={}
    exec(compile(patched,inspect.getsourcefile(legacy.build_static_feature_bank) or '<161e>','exec'),legacy.__dict__,ns)
    if not callable(ns.get('build_static_feature_bank')):
        die('Static bank in-memory fix failed')
    legacy.build_static_feature_bank=ns['build_static_feature_bank']
    return {'legacy_source_func_sha256':hashlib.sha256(src.encode('utf8')).hexdigest(),
            'patched_func_sha256':hashlib.sha256(patched.encode('utf8')).hexdigest(),
            'legacy_file_modified':False,
            'fix':'retain reach_id if original key is reach_id (166h source-matched correction)'}


def base_dataset(args,do_aux=True):
    root,s192,s161,qfold,hgb,out=roots(args)
    missing=[]
    for label,p in [('192 v1.1 code',s192),('161e original bridge code',s161),
                    ('2467 Q fold map',qfold),('164j frozen monthly models',hgb)]:
        if not p.exists():missing.append(f'{label}: {p}')
    for f in range(5):
        p=hgb/f'fold{f}_T40_MONTH_EQUAL_hgb.joblib'
        if not p.exists():missing.append(f'164j fold{f} model: {p}')
    if missing:
        write_json(out/'00_PREFLIGHT_193.json',{'version':VERSION,'status':'MISSING_INPUTS','missing':missing})
        die('Missing 193 dependencies:\n'+'\n'.join(missing))
    c192=load_py(s192,'_guard192_preflight_original')
    # 192 preflight itself verifies frozen 39,962/39,533 records, 1686 x 40 optical
    # dates, same 282 networks and rank month-CDF identity.
    ns=argparse.Namespace(root=root,events=args.events,aux_dir=args.aux_dir,
                          network=args.network,out=out/'_192_qa')
    d,contract,_=c192.preflight(ns,load_aux=do_aux)
    need={'p_BLEND025','p_164j_HGB_T40','p_hls_finite_hazen','T40_MONTH_EQUAL',
          'p_true_long_q_fdc','q_obs'}
    if need-set(d):die('Frozen 167e original Guard75 fields missing: '+str(sorted(need-set(d))))
    for col in need:
        if not np.isfinite(pd.to_numeric(d[col],errors='coerce').to_numpy(float)).all():
            die('Non-finite frozen field: '+col)
    if not d[['p_BLEND025','p_164j_HGB_T40']].apply(lambda c:c.between(0,1).all()).all():
        die('p0 or p1 outside percentile domain')
    if len(d)!=39533 or d.reach_id.nunique()!=1686 or d.candidate_hydro_group.nunique()!=282:
        die('Frozen cohort mismatch')
    if not d.groupby('candidate_hydro_group').final_hydro_fold.nunique().eq(1).all():
        die('Network crosses outer folds')
    if d[KEYS].duplicated().any():die('Duplicate Q event identity')
    return d,c192,root,s161,qfold,hgb,out,contract



# 193p independent replay (2026-11-22) established that the ORIGINAL 167e
# inference exactly matches the frozen five HGB models, and the 193/192-derived
# endpoint feature assembly does not. This helper reconstructs features on
# all 40 optical dates BEFORE joining gauge-Q dates, exactly as 167e did.
ORIGINAL_166G_OPTICAL_SHA='83fa10e280494f6b0bc045d2f43ec87afd01e874c2f5944ac684d889f79b8aa4'
ORIGINAL_164J_MODEL_SHA={
    0:'b5ecd36aa26b07acd46546eb96e17167bf17f6f47d3cde7eee284dd7f92011db',
    1:'72231ab433b8d0ab93a98499c9a2f935415f61fdd40cac74bb7de8013b6973b8',
    2:'870c62951a96e0a3b8c67102daaaca404cd5211768c3715488a1f45d7dd56e48',
    3:'320efee90393e24f28729a011dcc36dbdcca6a78c448b2c4711edf39eac43701',
    4:'a76f9b209a2c6768026f76a29d78eaab7e32ccef98813a3a7de512d6ec41d6f9',
}
ORIG_MONTH_META=['T40_n_months','T40_calendar_entropy12',
                 'T40_most_common_month_share','T40_calendar_equal_effective_N']

# Nine 314-feature synthetic-bridge calendar fields. These are NOT the four
# 164j month-HGB fields; 161e's build_bridge_X explicitly requires them in
# endpoint base. 166h constructed them from all 40 Q-blind optical dates,
# using the 155h synthetic bridge's day-of-year convention.
BRIDGE_155H_SEQ = ('sequence_T','sequence_n_unique_dates','sequence_n_months',
    'sequence_year_span','sequence_calendar_resultant',
    'sequence_calendar_mean_sin','sequence_calendar_mean_cos')
BRIDGE_155H_EVENT = ('event_doy_sin','event_doy_cos')
BRIDGE_155H_FIELDS = BRIDGE_155H_SEQ + BRIDGE_155H_EVENT
BRIDGE_155H_DOY_YEAR = 365.2425


def frozen_166h_full40_calendar(optical):
    """Independent, exact 166h/155h reconstruction, from full optical dates only.

    166h add_frozen40_bridge_calendar_features uses
       angle = 2*pi*dayofyear/365.2425
    and group-level means, not (dayofyear-1)/365.25 or matched-Q dates.
    Return nine uniquely named reference columns, one row per optical scene.
    """
    cols=['reach_id','logical_scene_key','observation_date']
    required=set(cols)|{'final_hydro_fold'}
    if required-set(optical.columns):die('Original optical lacks 155h calendar identity')
    a=optical[cols].copy()
    if a.duplicated(['reach_id','logical_scene_key']).any() or a.duplicated(['reach_id','observation_date']).any():
        die('Full40 155h calendar keys are not unique')
    dt=pd.to_datetime(a.observation_date,format='%Y-%m-%d',errors='raise')
    if dt.isna().any():die('Original full40 dates contain nulls')
    angle=(2.0*np.pi/BRIDGE_155H_DOY_YEAR)*dt.dt.dayofyear.to_numpy(np.float64)
    a['_sin']=np.sin(angle)
    a['_cos']=np.cos(angle)
    a['_month']=dt.dt.month.to_numpy(dtype=int)
    a['_year']=dt.dt.year.to_numpy(dtype=int)
    sequence=(a.groupby('reach_id',sort=False)
        .agg(sequence_T=('observation_date','size'),
             sequence_n_unique_dates=('observation_date','nunique'),
             sequence_n_months=('_month','nunique'),
             _year_min=('_year','min'),_year_max=('_year','max'),
             sequence_calendar_mean_sin=('_sin','mean'),
             sequence_calendar_mean_cos=('_cos','mean'))
        .reset_index())
    sequence['sequence_year_span']=sequence['_year_max']-sequence['_year_min']
    sequence['sequence_calendar_resultant']=np.hypot(
        sequence.sequence_calendar_mean_sin,sequence.sequence_calendar_mean_cos)
    if not sequence.sequence_T.eq(40).all() or not sequence.sequence_n_unique_dates.eq(40).all():
        die('Full40 original calendar unexpectedly uses fewer than 40 unique dates')
    if not sequence.sequence_n_months.between(1,12).all():
        die('Full40 month-count calendar invalid')
    if not sequence.sequence_year_span.ge(0).all():
        die('Full40 year-span calendar invalid')
    if not sequence.sequence_calendar_resultant.between(0,1+1e-12).all():
        die('Full40 circular calendar resultant invalid')
    a=a.merge(sequence[['reach_id',*BRIDGE_155H_SEQ]],on='reach_id',validate='many_to_one')
    a['event_doy_sin']=a.pop('_sin')
    a['event_doy_cos']=a.pop('_cos')
    refs={col:f'_orig166h_{col}' for col in BRIDGE_155H_FIELDS}
    return a[cols[:2]+list(BRIDGE_155H_FIELDS)].rename(columns=refs)


def verify_and_attach_155h_calendar(frame, audit_path):
    """Assert original frozen 166h columns equal recomputation on ALL 40 HLS dates.

    For historical fields absent from the endpoint, supply the exact
    Q-blind optical value. Existing 166h columns are never silently overwritten.
    """
    out=[]
    for col in BRIDGE_155H_FIELDS:
        ref='_orig166h_'+col
        if ref not in frame:die('Missing reconstructed original bridge field: '+ref)
        true=pd.to_numeric(frame[ref],errors='coerce').to_numpy(float)
        if not np.isfinite(true).all():die('Nonfinite computed calendar '+col)
        row={'feature':col,'status':'REBUILT_FROM_FULL40_OPTICAL_DATES',
             'n_rows':int(len(frame)),'min':float(true.min()),'max':float(true.max())}
        if col in frame:
            old=pd.to_numeric(frame[col],errors='coerce').to_numpy(float)
            if not np.isfinite(old).all():die('Nonfinite original calendar '+col)
            gap=float(np.max(abs(old-true)))
            row.update({'status':'FROZEN_166H_PARITY_PASS' if gap<=5e-11 else 'FROZEN_166H_PARITY_FAILED',
                        'max_abs_difference':gap})
            out.append(row)
            if gap>5e-11:
                write_json(audit_path,{'status':'FAILED','feature_checks':out,
                          'warning':'Do NOT overwrite mismatched frozen calendar covariates'})
                die(f'166h full40 feature {col} differs from frozen Q endpoint: max gap {gap:.9g}. '
                    f'See {audit_path}')
        else:
            frame[col]=true
            row['max_abs_difference']=None
            out.append(row)
    for col in BRIDGE_155H_FIELDS:
        if col not in frame:die('155h bridge event-feature fill failed for '+col)
    if not (frame.sequence_T.eq(40).all() and frame.sequence_n_unique_dates.eq(40).all()):
        die('Bridge sequence length calculated from Q subset, not 40 optical scenes')
    write_json(audit_path,{'version':VERSION,'status':'PASS',
       'definition':'Exact frozen 166h 155h sequence/event calendar features',
       'source':'73,200 frozen Q-blind optical records, before joining Q',
       'n_reaches':int(frame.reach_id.nunique()),
       'n_Q_paired_rows':int(len(frame)),
       'angle':'2*pi*dayofyear/365.2425 (not dayofyear-1/365.25)',
       'no_test_Q_as_feature':True,'feature_checks':out})
    return frame



def original_167e_month_features(frame,state='rank'):
    """Compute original 167e features in original 7-column order; Q-blind dates.

    Requires *_opt40 columns populated by original optical freeze (not Q dates).
    The auxiliary arm changes only the first feature (monthly CDF of aux head).
    """
    if state=='rank':p=frame['T40_MONTH_EQUAL_opt40'].to_numpy(float)
    elif state=='aux':p=frame['T40_MONTH_EQUAL_aux'].to_numpy(float)
    else:die('Unknown optical WSE branch '+str(state))
    month=pd.to_datetime(frame['observation_date_opt40'],errors='raise').dt.month.to_numpy(float)
    return np.stack([p,np.sin(2*np.pi*(month-.5)/12),
         np.cos(2*np.pi*(month-.5)/12),
         frame['T40_n_months_opt40'].to_numpy(float)/12,
         frame['T40_calendar_entropy12_opt40'].to_numpy(float),
         frame['T40_most_common_month_share_opt40'].to_numpy(float),
         np.log1p(frame['T40_calendar_equal_effective_N_opt40'].to_numpy(float))/np.log1p(80)],axis=1)


def reconstruct_original_167e_optical(args, d, root, out):
    """Build original optical features independently from 192 endpoint metadata.

    Read-only, whole 73,200 original optical scores/dates, SHA-checked.
    Original 167e month calculations use all 40 acquisition dates.
    Strict many-to-one join from the 39,533 gauge-Q events by exact optical scene.
    """
    optical=Path(args.optical) if args.optical else root/'code'/'global'/'05_frozen_p_hls_T40_QBLIND.csv.gz'
    if not optical.is_file():die('Original 166g optical freeze missing: '+str(optical))
    optical_sha=sha256(optical)
    if optical_sha != ORIGINAL_166G_OPTICAL_SHA:
        die('Original 166g optical SHA mismatch, cannot replay 167e. Found '+optical_sha)
    op=pd.read_csv(optical,dtype={'reach_id':str,'logical_scene_key':str},low_memory=False)
    required={'reach_id','logical_scene_key','final_hydro_fold','observation_date','score_aligned_primary'}
    if required-set(op.columns):die('Original 166g optical required columns absent '+repr(required-set(op.columns)))
    if len(op)!=73200 or op.reach_id.nunique()!=1830 or op.duplicated(['reach_id','logical_scene_key']).any():
        die('Original 166g optical population not frozen 1,830 x 40')
    # Original 166h -> 155h sequence/event features, independently rebuilt
    # from the entire 40-scene optical population, never Q-paired subsets.
    calendar_155h=frozen_166h_full40_calendar(op)
    op=op.merge(calendar_155h,on=['reach_id','logical_scene_key'],
                validate='one_to_one',how='left',sort=False)
    if op[[f'_orig166h_{f}' for f in BRIDGE_155H_FIELDS]].isna().any().any():
        die('Some 155h optical calendar fields failed to join frozen optical scenes')
    chunks=[]
    for rid,g in op.groupby('reach_id',sort=True):
        g=g.sort_values('observation_date',kind='stable').copy()
        if len(g)!=40 or g.observation_date.nunique()!=40 or g.final_hydro_fold.nunique()!=1:
            die('Original 166g optical cohort/time malformed reach '+rid)
        date=pd.to_datetime(g.observation_date,errors='raise')
        months=date.dt.month.to_numpy(np.int16)
        counts=np.bincount(months,minlength=13).astype(float)
        weight=1.0/counts[months]
        values=g.score_aligned_primary.to_numpy(float)
        if not np.isfinite(values).all():die('Nonfinite optical scores at '+rid)
        order=np.argsort(values,kind='stable');sorted_score=values[order];sorted_weight=weight[order]
        cuts=np.r_[0,np.flatnonzero(np.diff(sorted_score)!=0)+1,len(values)]
        p=np.empty(len(values),float);cum=0.;total=float(weight.sum())
        for i,j in zip(cuts[:-1],cuts[1:]):
            mass=float(sorted_weight[i:j].sum())
            p[order[i:j]]=(cum+mass/2)/total
            cum+=mass
        freq=counts[1:]/40.;nz=freq[freq>0]
        g['T40_MONTH_EQUAL_opt40']=p
        g['T40_n_months_opt40']=int((counts[1:]>0).sum())
        g['T40_calendar_entropy12_opt40']=float(-np.sum(nz*np.log(nz))/np.log(12))
        g['T40_most_common_month_share_opt40']=float(counts[1:].max()/40.)
        g['T40_calendar_equal_effective_N_opt40']=float(total*total/np.dot(weight,weight))
        chunks.append(g[['reach_id','logical_scene_key','final_hydro_fold','observation_date',
                         'T40_MONTH_EQUAL_opt40',
                         'T40_n_months_opt40','T40_calendar_entropy12_opt40',
                         'T40_most_common_month_share_opt40',
                         'T40_calendar_equal_effective_N_opt40',
                         *[f'_orig166h_{col}' for col in BRIDGE_155H_FIELDS]]])
    op=pd.concat(chunks,ignore_index=True).rename(columns={
        'final_hydro_fold':'final_hydro_fold_opt40',
        'observation_date':'observation_date_opt40'})
    d=d.merge(op,on=['reach_id','logical_scene_key'],how='left',validate='many_to_one',sort=False,indicator=True)
    if len(d)!=39533 or not d._merge.eq('both').all():die('Original optical scene-to-Q join failed')
    d=d.drop(columns=['_merge'])
    # Previously this preflight called original 161e.build_bridge_X on a
    # three-column endpoint, silently dropping 166h's seven sequence and two
    # event calendar covariates. Build them from all frozen optical dates and
    # carry them into BOTH training/evaluation branches.
    d=verify_and_attach_155h_calendar(d,out/'00_BRIDGE_155H_CALENDAR_AUDIT.json')
    if not d.final_hydro_fold.eq(d.final_hydro_fold_opt40).all():
        die('Original optical and gauge Q final_hydro_fold disagree')
    d['_date_Q_193']=pd.to_datetime(d.observation_date,errors='raise').dt.strftime('%Y-%m-%d')
    d['_date_opt_193']=pd.to_datetime(d.observation_date_opt40,errors='raise').dt.strftime('%Y-%m-%d')
    n_date_mismatch=int((d._date_Q_193!=d._date_opt_193).sum())
    rank_month_gap=float(np.max(abs(d.T40_MONTH_EQUAL.to_numpy(float)-d.T40_MONTH_EQUAL_opt40.to_numpy(float))))
    if rank_month_gap>3e-8:
        die('Original optical monthly percentile does not reproduce frozen Q month percentile: '+str(rank_month_gap))
    feature_checks=[]
    original_rank=original_167e_month_features(d,'rank')
    reconstructed_rank=np.asarray(
        [d.T40_MONTH_EQUAL.to_numpy(float),
         np.sin(2*np.pi*(pd.to_datetime(d.observation_date).dt.month.to_numpy(float)-.5)/12),
         np.cos(2*np.pi*(pd.to_datetime(d.observation_date).dt.month.to_numpy(float)-.5)/12),
         d.T40_n_months.to_numpy(float)/12,
         d.T40_calendar_entropy12.to_numpy(float),
         d.T40_most_common_month_share.to_numpy(float),
         np.log1p(d.T40_calendar_equal_effective_N.to_numpy(float))/np.log1p(80)]).T
    labels=['month_equal','sin_month','cos_month','n_months_12',
            'entropy12','most_common_month_share','log_effective_N']
    for j,label in enumerate(labels):
        err=np.abs(original_rank[:,j]-reconstructed_rank[:,j])
        feature_checks.append({'index':j,'feature':label,'max_abs_original_minus_192':float(err.max()),
             'n_diff_gt_1e_10':int((err>1e-10).sum()),
             'original_min':float(original_rank[:,j].min()),
             'original_max':float(original_rank[:,j].max()),
             'reconstructed_min':float(reconstructed_rank[:,j].min()),
             'reconstructed_max':float(reconstructed_rank[:,j].max())})
    audit={'status':'ORIGINAL_167E_OPTICAL_FEATURES_READY',
           'source_optical':str(optical),'source_sha256':optical_sha,
           'n_optical_rows':len(op),'n_matched_Q_rows':len(d),
           'rank_month_percentile_max_abs_gap':rank_month_gap,
           'n_scene_Qdate_vs_original_optical_date_mismatches':n_date_mismatch,
           'feature_comparison_original_versus_192_Q_subset':feature_checks,
           'strict_original_features_for_all_164j_inference':True}
    write_json(out/'00_MONTH_INPUT_FEATURE_AUDIT.json',audit)
    write_csv(out/'00_MONTH_INPUT_FEATURE_AUDIT.csv',pd.DataFrame(feature_checks))
    if n_date_mismatch:
        die(f'Original optical vs Q date mismatch in {n_date_mismatch} matched events. '
            'See 00_MONTH_INPUT_FEATURE_AUDIT.json. No model fitting allowed.')
    return d,audit

def check_snapshot(args):
    d,c192,root,s161,qfold,hgb,out,cont=base_dataset(args)
    import joblib
    # Q2467 fold map must be available, even if we later use only 1686 endpoints.
    qf=pd.read_csv(qfold,dtype={'reach_id':str},low_memory=False)
    if not {'reach_id','final_hydro_fold'} <= set(qf):
        die('Q fold map lacks reach_id/final_hydro_fold: '+str(qfold))
    if qf.reach_id.duplicated().any() or qf.reach_id.nunique()<2400:
        die('2467 Q fold map appears incomplete: '+str(qfold))
    m=d[['reach_id','final_hydro_fold']].drop_duplicates().merge(
        qf[['reach_id','final_hydro_fold']],on='reach_id',how='left',suffixes=('_events','_full'))
    if m.final_hydro_fold_full.isna().any() or not (m.final_hydro_fold_events==m.final_hydro_fold_full).all():
        die('Q2467 fold assignments differ from event folds')
    # The independent 193p diagnostic proved original 167e replay is EXACT.
    # Rebuild all 7 inputs from the full original 166g optical file, not
    # from the 192 recomputed Q-endpoint frame.
    d,optical_audit=reconstruct_original_167e_optical(args,d,root,out)
    p1=np.full(len(d),np.nan,float)
    models={}
    modelsha={}
    month_audit=[]
    for f in range(5):
        path=hgb/f'fold{f}_T40_MONTH_EQUAL_hgb.joblib'
        actual_model_sha=sha256(path)
        if actual_model_sha != ORIGINAL_164J_MODEL_SHA[f]:
            die('164j model SHA drift fold '+str(f)+': '+actual_model_sha)
        model=joblib.load(path)
        if getattr(model,'n_features_in_',None)!=7:die('164j model expects != 7 features')
        mask=d.final_hydro_fold.eq(f).to_numpy()
        Xorig=original_167e_month_features(d.loc[mask],'rank')
        raw=np.asarray(model.predict(Xorig),dtype=float)
        if not np.isfinite(raw).all():die(f'164j fold{f} raw output contains nonfinite scores')
        clipped=np.clip(raw,EPS,1-EPS)
        p1[mask]=clipped
        reference=d.loc[mask,'p_164j_HGB_T40'].to_numpy(float)
        month_audit.append({'fold':f,'n_events':int(mask.sum()),
            'raw_min':float(raw.min()),'raw_max':float(raw.max()),
            'n_raw_below_EPS':int((raw<EPS).sum()),
            'n_raw_above_1_minus_EPS':int((raw>1-EPS).sum()),
            'max_abs_clipped_vs_frozen':float(np.max(np.abs(clipped-reference))),
            'source_model':str(path),'model_sha256':actual_model_sha})
        models[f]=model;modelsha[str(f)]=actual_model_sha
    max1=float(np.max(np.abs(p1-d.p_164j_HGB_T40.to_numpy(float))))
    audit={'version':VERSION,'status':'PASS' if max1<=3e-8 else 'FAILED',
           'max_abs_original_optical_vs_frozen':max1,
           'clip_eps':EPS,
           'reference':'Original 167e full optical rank features (1,830 x 40) and frozen p_164j_HGB_T40',
           'fold_diagnostics':month_audit,
           'optical_feature_audit':optical_audit,
           'note':'Mismatch fails closed, without relaxing tolerance.'}
    write_json(out/'00_MONTH_PARITY_AUDIT.json',audit)
    if max1>3e-8:
        die(f'Original 167e rank-month model PARITY FAILED with exact optical features: '
            f'maximum absolute gap {max1:.9g}; STOP. See 00_MONTH_PARITY_AUDIT.json.')
    print('[164J MONTH PARITY PASS] exact 167e full-optical model outputs, max gap:',
          f'{max1:.3g}',flush=True)
    legacy=load_py(s161,'_original_161e_for_193')
    fix=bridge_fix_inmemory(legacy)
    # Verify that A machine actually has the historical 314-feature model,
    # its 178,264-row synthetic corpus and the static-feature sources BEFORE
    # launching five expensive fold fits. This avoids a late missing-file error.
    estimator, bridge_features, estimator_source=legacy.recover_bridge_estimator(root)
    synthetic, syn_rcol, synthetic_source=legacy.identify_synthetic_table(root,bridge_features)
    if len(synthetic)!=178264:
        die(f'Historical synthetic bridge corpus drift: expected 178,264, found {len(synthetic):,}')
    static_audit={'status':'FEATURE_NAMES_NOT_EXPLICIT_IN_ESTIMATOR; original 161e will recover from synthetic'}
    if bridge_features is not None:
        if len(bridge_features)!=314 or len(set(bridge_features))!=314:
            die('Recovered original bridge estimator does not have unique 314 feature names')
        needed=set(bridge_features)
        static_table,static_sources=legacy.build_static_feature_bank(root,needed)
        # The bridge's 314-column design must be buildable at all 5 fold endpoints.
        small=d.groupby('final_hydro_fold',sort=True).head(2)[
            ['reach_id','observation_date','p_hls_finite_hazen',*BRIDGE_155H_FIELDS]].copy()
        small['_sample_p']=small.p_hls_finite_hazen.to_numpy(float)
        small['_bridge_date']=small.observation_date.astype(str)
        verify=legacy.build_bridge_X(small[['reach_id','_sample_p','_bridge_date',*BRIDGE_155H_FIELDS]],
                bridge_features,static_table,'_sample_p','_bridge_date')
        if verify.shape!=(10,314) or not np.isfinite(verify.to_numpy(float)).all():
            die('Cannot create original 314-feature endpoint from A static sources')
        static_audit={'status':'314_ENDPOINT_BUILD_OK',
                      'sources':static_sources,'checked_endpoints':10}
    snapshot={'version':VERSION,'status':'PREFLIGHT_PASS',
              'n_events':len(d),'n_reaches':d.reach_id.nunique(),
              'n_networks':d.candidate_hydro_group.nunique(),
              'all40_aux_export':True,'rank_month_parity_max_abs':max1,
              'source_161e':str(s161),'source_161e_sha256':sha256(s161),
              'source_192':str(roots(args)[1]),'qfold':str(qfold),'164j_model_sha256':modelsha,
              'estimator_source':estimator_source,'synthetic_source':synthetic_source,
              'synthetic_event_rows':len(synthetic),'static_feature_audit':static_audit,
              'reference_Q_csv_sha256':cont['source_hashes']['events'],
              'synthetic_bridge_training_needed':True,
              'bridge_155h_calendar_status':'PASS',
              'bridge_155h_calendar_source':'full40_optical_only',
              'bridge_155h_calendar_audit':str(out/'00_BRIDGE_155H_CALENDAR_AUDIT.json'),
              'static_bank_runtime_fix':fix,
              'scope':'193 official source replay plus separately matched 314 refit; no new CNN/EE'}
    write_json(out/'00_PREFLIGHT_193.json',snapshot)
    print('[193 PREFLIGHT PASS] frozen Q dates + all40 aux + 282 networks + 164j rank parity')
    return d,c192,legacy,qf,models,root,out,snapshot


def make_minimal_endpoint(d,states):
    parts=[]
    for name,s in states.items():
        z=d[['reach_id','final_hydro_fold','observation_date',*BRIDGE_155H_FIELDS]].copy()
        z['p_long']=np.asarray(s,float)
        z['_branch']=name
        z['_row']=np.arange(len(d))
        parts.append(z)
    return pd.concat(parts,ignore_index=True)


def original_bridge_refit(args,d,legacy,qf,root):
    states={'rank':d.p_hls_finite_hazen.to_numpy(float),
            'aux':d.aux_head_numeric_01.to_numpy(float)}
    endpoint=make_minimal_endpoint(d,states)
    if not all(np.isfinite(s).all() and np.min(s)>=0 and np.max(s)<=1 for s in states.values()):
        die('Optical state input invalid')
    # One original set of 5 synthetic-trained models predicts BOTH branches.
    # The original 161e helper discovers exactly 314 features & fits only on
    # synthetic training reaches outside each held-out final fold.
    p,details=legacy.fit_predict_bridge_final_folds(root,endpoint,qf)
    if len(p)!=2*len(d):die('Original bridge returned wrong number of predictions')
    pb={'rank':np.clip(p[:len(d)],EPS,1-EPS),
        'aux':np.clip(p[len(d):],EPS,1-EPS)}
    if int(details.get('features',-1))!=314:
        die('Original bridge did not recover 314 features')
    expected_train=[143373,156143,139208,137550,136782]
    train_stats=details.get('fold_stats',[])
    if [int(x['train_synthetic_events']) for x in train_stats]!=expected_train:
        die('Original synthetic TRAIN-fold event counts differ from frozen 166h contract; STOP. '
            'Expected '+repr(expected_train)+'; observed '+
            repr([x.get('train_synthetic_events') for x in train_stats]))
    # Frozen reference has rank p_BLEND025; compare bridge component and blended p0.
    if 'p_BRIDGE_ALG' not in d:
        die('Frozen Q table lacks p_BRIDGE_ALG; cannot establish source parity')
    bridge_gap=float(np.max(np.abs(pb['rank']-d.p_BRIDGE_ALG.to_numpy(float))))
    blend_ref=.75*states['rank']+.25*pb['rank']
    blend_gap=float(np.max(np.abs(blend_ref-d.p_BLEND025.to_numpy(float))))
    return states,pb,details,bridge_gap,blend_gap


def calc_metrics(d,c192,pred):
    # All arms share EXACT Q and reach/date keys, never mix nonidentical dates.
    rr=[]
    for rid,g in d.groupby('reach_id',sort=False):
        obs=g.q_obs.to_numpy(float)
        for name in pred:
            yy=pred[name][g.index.to_numpy()]
            rr.append({'reach_id':rid,'fold':int(g.final_hydro_fold.iloc[0]),
                'hydro_group':str(g.candidate_hydro_group.iloc[0]),
                'arm':name,'n_events':len(g),'spearman':c192.rho(obs,yy),
                'KGE':c192.kge(obs,yy),
                'NMAE':float(np.mean(np.abs(yy-obs))/np.mean(obs)) if np.mean(obs)>0 else np.nan})
    rm=pd.DataFrame(rr)
    if rm[['reach_id','arm']].duplicated().any():die('Metric pair duplication')
    return rm


def summarize(rm,arms):
    a,b=arms
    xr=rm.loc[rm.arm.eq(a)].set_index('reach_id').sort_index()
    yr=rm.loc[rm.arm.eq(b)].set_index('reach_id').sort_index()
    if not xr.index.equals(yr.index):die('Arm reach mismatch')
    wide=pd.concat([xr.add_prefix('rank_'),yr.add_prefix('aux_')],axis=1)
    valid=wide[['rank_spearman','rank_KGE','rank_NMAE',
                'aux_spearman','aux_KGE','aux_NMAE']].notna().all(1)
    wide['paired_valid']=valid
    wide['rank_joint_gt0']=(wide.rank_spearman>=.6)&(wide.rank_KGE>0)
    wide['aux_joint_gt0']=(wide.aux_spearman>=.6)&(wide.aux_KGE>0)
    v=wide.loc[valid].copy()
    out=[]
    for key,label in [('rank',a),('aux',b)]:
        out.append({'arm':label,'n_common_valid':len(v),
                    'median_Spearman':float(v[f'{key}_spearman'].median()),
                    'median_KGE':float(v[f'{key}_KGE'].median()),
                    'median_NMAE':float(v[f'{key}_NMAE'].median()),
                    'joint_Spearman_ge06_KGE_gt0':int(v[f'{key}_joint_gt0'].sum()),
                    'joint_pct':float(100*v[f'{key}_joint_gt0'].mean()),
                    'KGE_exact_zero':int((v[f'{key}_KGE']==0).sum())})
    return rm,v,pd.DataFrame(out)


def boot(v,c192,reps):
    # Reuse 192's documented *whole-network stratified* bootstrap and paired medians.
    if reps<200:die('Bootstrap draws must be >=200')
    return c192.network_bootstrap(v,reps)


def get_all_predictions(d,c192,p0rank,p0aux,p1rank,p1aux):
    out={}
    for arm,p0,p1 in [('rank',p0rank,p1rank),('aux',p0aux,p1aux)]:
        pc,w=c192.guard75(p0,p1)
        qhat=c192.q_from_percentile(pc,d.B_mu,d.B_sigma,d.B_z0)
        out[arm]={'p0':np.asarray(p0,float),'p1':np.asarray(p1,float),
                  'p_final':pc,'weight':w,'qhat':qhat}
    return out


def add_predictions_output(d,p):
    z=d[KEYS+['final_hydro_fold','candidate_hydro_group','q_obs']].copy()
    for arm in ['rank','aux']:
        for k,val in p[arm].items():z[f'{arm}_{k}']=val
    return z


def run_official(args):
    d,c192,legacy,qf,models,root,out,pref=check_snapshot(args)
    if 'p_BRIDGE_ALG' not in d:
        die('Frozen Q lacks p_BRIDGE_ALG, cannot establish official 314 parity')
    states,bridge,bd,gap_bridge,gap_blend=original_bridge_refit(args,d,legacy,qf,root)
    parity={'bridge_max_abs':gap_bridge,'p0_blend_max_abs':gap_blend,
            'threshold':float(args.parity_tolerance),'bridge':bd,
            'original_rank_p0_from_frozen':True,'original_rank_p1_from_frozen':True}
    write_json(out/'01_OFFICIAL_BRIDGE_PARITY.json',parity)
    if max(gap_bridge,gap_blend)>args.parity_tolerance:
        die('Original 314 rank replay does not reproduce frozen p_BRIDGE_ALG / p_BLEND025; '
            'see 01_OFFICIAL_BRIDGE_PARITY.json. Do NOT use numeric result as official match.')
    # Numeric p0 preserves its amplitude information: NO reranking here.
    p0rank=d.p_BLEND025.to_numpy(float)
    p0aux=.75*states['aux']+.25*bridge['aux']
    p1rank=d.p_164j_HGB_T40.to_numpy(float)
    p1aux=np.full(len(d),np.nan,float)
    for f,model in models.items():
        mask=d.final_hydro_fold.eq(f).to_numpy()
        # 164j month equal = within-40-scene month-weighted CDF.
        # The aux numeric p0 above remains genuinely continuous.
        xx=original_167e_month_features(d.loc[mask],'aux')
        p1aux[mask]=np.clip(model.predict(xx),EPS,1-EPS)
    if not np.isfinite(p1aux).all():die('Numeric frozen 164j monthly inference incomplete')
    p=get_all_predictions(d,c192,p0rank,p0aux,p1rank,p1aux)
    for arm in ('rank','aux'):
        if not np.isfinite(p[arm]['qhat']).all():die('Nonfinite absolute Q prediction: '+arm)
    pdict={'rank':p['rank']['qhat'],'aux':p['aux']['qhat']}
    rm=calc_metrics(d,c192,pdict)
    rm,v,tab=summarize(rm,('rank','aux'))
    bs=boot(v,c192,int(args.bootstrap))
    write_csv(out/'02_OFFICIAL_TRANSFER_Q_EVENTS.csv.gz',add_predictions_output(d,p))
    write_csv(out/'03_OFFICIAL_TRANSFER_REACH_METRICS.csv',rm)
    write_csv(out/'04_OFFICIAL_TRANSFER_TABLE1.csv',tab)
    write_csv(out/'05_OFFICIAL_TRANSFER_BOOTSTRAP.csv',bs)
    write_csv(out/'06_OFFICIAL_TRANSFER_PAIRED_REACH.csv',v.reset_index())
    rank_all=rm.loc[rm.arm.eq('rank')]
    rank_valid=rank_all[['spearman','KGE','NMAE']].notna().all(1)
    pure_rank=rank_all.loc[rank_valid]
    pure_n=int(len(pure_rank));pure_success=int(((pure_rank.spearman>=.6)&(pure_rank.KGE>0)).sum())
    report={'version':VERSION,'status':'OFFICIAL_314_INPUT_TRANSFER_COMPLETE',
            'n_reaches':d.reach_id.nunique(),'n_events':len(d),
            'n_paired_valid':len(v),'bridge_replay_max_abs':gap_bridge,
            'blend_replay_max_abs':gap_blend,
            'rank_full_valid':pure_n,'rank_full_joint_gt0':pure_success,
            'rank_full_medians':{'spearman':float(pure_rank.spearman.median()),
                'KGE':float(pure_rank.KGE.median()),'NMAE':float(pure_rank.NMAE.median())},
            'reference_published_rank_valid':1685,
            'reference_published_rank_joint_KGE_ge0':572,
            'published_population_replay_ok':bool(pure_n==1685 and pure_success==572),
            'rank_p0_p1':'frozen formal 166h+164j scores',
            'aux_p0_p1':'numerical head swapped into original synthetic-trained 314 bridge and frozen 164j monthly models',
            'main_caveat':'The synthetic 314-feature bridge was trained for ranking percentile. Numeric auxiliary swap is a frozen-model domain-shift counterfactual, not a separately optimized numeric-WSE calibrator.',
            'bootstrap_draws':int(args.bootstrap),'Q_labels_used_to_train_models_in_this_run':False,
            'historical_synthetic_training':'Original 161e train-fold-only refit',
            'not_independent_test_set':True,
            'source_file_sha':pref['source_161e_sha256']}
    write_json(out/'07_OFFICIAL_TRANSFER_CONTRACT.json',report)
    print('[193 OFFICIAL TRANSFER COMPLETE] bridge source parity PASS; output:',out)
    print(tab.to_string(index=False),flush=True)
    print('[CHECK] Frozen whole-population guard75 rank (valid,success)=',pure_n,pure_success,
          '; expected (1685,572)',flush=True)
    if not report['published_population_replay_ok']:
        print('[WARN] Published 1685/572 metric replay differs; do not submit Table 1 until reconciled.',flush=True)
    print('[LIMIT] Numeric head is not retrained for original synthetic rank-oriented decoder.',flush=True)


def reconstruct_314_design(d,legacy,root):
    est,feats,source=legacy.recover_bridge_estimator(root)
    if feats is None or len(feats)!=314 or len(set(feats))!=314:
        die('Cannot recover unique 314 ordered bridge feature names from original estimator. STOP.')
    cand=[f for f in feats if (('sample' in f.lower() and
             ('p' in f.lower() or 'percent' in f.lower())) or
            f.lower() in {'p','sample_p','sample_hazen_p','p_hls','p_finite'})]
    # Source bridge_X may use any feature originally in source base. To avoid Q
    # leaking, provide endpoint WITHOUT Q records or target columns.
    if len(cand)!=1:
        die('Expected exactly one 314 bridge percentile-state field; found '+repr(cand)+
            '. Cannot guarantee single-factor controlled design.')
    static,ss=legacy.build_static_feature_bank(root,set(feats))
    base=d[['reach_id','observation_date',*BRIDGE_155H_FIELDS]].copy()
    base['_sample_p']=d.p_hls_finite_hazen.to_numpy(float)
    base['_bridge_date']=d.observation_date.astype(str)
    xr=legacy.build_bridge_X(base,feats,static,'_sample_p','_bridge_date')
    base['_sample_p']=d.aux_head_numeric_01.to_numpy(float)
    xa=legacy.build_bridge_X(base,feats,static,'_sample_p','_bridge_date')
    if xr.shape!=(len(d),314) or xa.shape!=xr.shape:die('Unexpected matched 314 design size')
    changed=[f for f in feats if not np.array_equal(xr[f].to_numpy(),xa[f].to_numpy())]
    if changed!=cand:
        die('Feature isolation failed: changed columns='+repr(changed)+'; target='+repr(cand))
    for frame in (xr,xa):
        if frame.isna().any().any() or not np.isfinite(frame.to_numpy(float)).all():
            die('314-feature design has missing or nonfinite values')
    return est,feats,source,ss,xr,xa,cand[0]


def run_matched_refit(args):
    # SCIENCE: Exact October 166h rank bridge replay is NOT necessary for a
    # same-fold, same-architecture independent *real-Q matched refit*. The
    # original synthetic-trained model was re-fitted on A and drifted by
    # 0.009590776; requiring bit-identical parity made a genuinely controlled
    # new ablation impossible. Keep a visible signed audit and never imply
    # equivalence with the frozen official 166h/167h rank row.
    if not (0 <= int(args.seed) < 2**32):
        die('seed must be in [0, 2**32-1] for sklearn RNG')
    d,c192,legacy,qf,models,root,out,pref=check_snapshot(args)
    historic=out/'01_OFFICIAL_BRIDGE_PARITY.json'
    hist_audit=json.loads(historic.read_text(encoding='utf8')) if historic.is_file() else None
    est,feats,source,static_sources,xr,xa,state_col=reconstruct_314_design(d,legacy,root)
    estimator_base_params=est.get_params(deep=False) if hasattr(est,'get_params') else {}
    original_random_state=estimator_base_params.get('random_state','__UNAVAILABLE__')
    # The scikit-learn histogram estimator can randomly subsample training
    # rows to determine bins when random_state=None. Pin an explicit seed in
    # BOTH state branches for reproducible paired comparisons. Other params
    # remain the recovered 314-feature historical estimator defaults.
    seed_is_pinned=('random_state' in estimator_base_params)
    run_audit={
        'version':VERSION,
        'scope':'314-INPUT REAL-Q TRAIN-FOLD-ONLY MATCHED REPRESENTATION ABLATION',
        'strict_official_synthetic_replay_required':False,
        'replay_audit_exists':hist_audit is not None,
        'historical_synthetic_replay_bridge_max_abs':hist_audit.get('bridge_max_abs') if hist_audit else None,
        'historical_synthetic_replay_p0_max_abs':hist_audit.get('p0_blend_max_abs') if hist_audit else None,
        'official_rank_frozen_preserved':True,
        'same_314_bridge_architecture_for_two_arms':True,
        'estimator_type':type(est).__name__,
        'estimator_original_random_state':str(original_random_state),
        'estimator_paired_refit_random_state':int(args.seed) if seed_is_pinned else None,
        'recovered_feature_count':len(feats),
        'single_changed_feature':state_col,
        'source_161e_sha256':pref['source_161e_sha256'],
        'training_uses_real_Q_not_synthetic':True,
        'test_fold_Q_used_to_fit':False,
        'not_an_original_166h_exact_replay':True,
        'not_an_independent_external_test':True,
        'output_is_not_frozen_official_Table1':True,
    }
    write_json(out/'00_MATCHED314_REPRODUCIBILITY_AUDIT.json',run_audit)
    print('[193 MATCHED314] strict historical replay was not exact; performing independent paired real-Q fivefold refit. Do NOT relabel as original frozen Guard75.',flush=True)
    y=d.p_true_long_q_fdc.to_numpy(float)
    folds=d.final_hydro_fold.to_numpy(int)
    states={'rank':d.p_hls_finite_hazen.to_numpy(float),
            'aux':d.aux_head_numeric_01.to_numpy(float)}
    preds={k:{'bridge':np.full(len(d),np.nan,float),
              'p1':np.full(len(d),np.nan,float)} for k in states}
    modelinfo=[]
    for fold in range(5):
        tr=folds!=fold;te=~tr
        if not tr.any() or not te.any():die('Empty Q training/test split')
        tn=set(d.loc[tr,'candidate_hydro_group'])
        vn=set(d.loc[te,'candidate_hydro_group'])
        if tn&vn:die('TRAIN and TEST hydrologic network overlap')
        w=c192.fit_reach_gauge_weights(d.loc[tr])
        for name,X in [('rank',xr),('aux',xa)]:
            model=clone(est)
            if seed_is_pinned:
                model.set_params(random_state=int(args.seed))
            if not callable(getattr(model,'fit',None)) or not callable(getattr(model,'predict',None)):
                die('Recovered original bridge estimator is not cloneable')
            try:model.fit(X.loc[tr],y[tr],sample_weight=w)
            except TypeError:model.fit(X.loc[tr],y[tr])
            preds[name]['bridge'][te]=np.clip(model.predict(X.loc[te]),EPS,1-EPS)
            mcol='T40_MONTH_EQUAL' if name=='rank' else 'T40_MONTH_EQUAL_aux'
            cal=HistGradientBoostingRegressor(**c192.MONTH_HGB)
            mstate='rank' if name=='rank' else 'aux'
            cal.fit(original_167e_month_features(d.loc[tr],mstate),y[tr],sample_weight=w)
            preds[name]['p1'][te]=np.clip(cal.predict(original_167e_month_features(d.loc[te],mstate)),EPS,1-EPS)
            modelinfo.append({'fold':fold,'branch':name,'train_events':int(tr.sum()),
                              'test_events':int(te.sum()),'train_reaches':d.loc[tr,'reach_id'].nunique(),
                              'test_reaches':d.loc[te,'reach_id'].nunique()})
        print('[193 MATCHED314] fold',fold,'finished (two 314-feature bridge fits + two 164j month fits)',flush=True)
    pp={}
    for name in ('rank','aux'):
        p0=.75*states[name]+.25*preds[name]['bridge']
        p1=preds[name]['p1']
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):die('Incomplete CV matched percentile')
        pc,w=c192.guard75(p0,p1)
        qq=c192.q_from_percentile(pc,d.B_mu,d.B_sigma,d.B_z0)
        pp[name]={'p0':p0,'p1':p1,'bridge':preds[name]['bridge'],
                  'p_final':pc,'weight':w,'qhat':qq}
    rm=calc_metrics(d,c192,{key:pp[key]['qhat'] for key in pp})
    rm,v,tab=summarize(rm,('rank','aux'))
    bs=boot(v,c192,int(args.bootstrap))
    write_csv(out/'08_MATCHED314_REFIT_EVENTS.csv.gz',add_predictions_output(d,pp))
    write_csv(out/'09_MATCHED314_REFIT_REACH_METRICS.csv',rm)
    write_csv(out/'10_MATCHED314_REFIT_TABLE1.csv',tab)
    write_csv(out/'11_MATCHED314_REFIT_BOOTSTRAP.csv',bs)
    write_csv(out/'12_MATCHED314_REFIT_PAIRED_REACH.csv',v.reset_index())
    # Separate read-only anchor: official 166h rank p0 and 167e rank p1,
    # never replaced with either refitted branch. This uses exactly the SAME
    # 193 gauge-event-pooled reach scorer; its number need not match the older
    # published gauge-first aggregation, and is not merged with matched rows.
    frozen_p0=d.p_BLEND025.to_numpy(float)
    frozen_p1=d.p_164j_HGB_T40.to_numpy(float)
    frozen_guard,_=c192.guard75(frozen_p0,frozen_p1)
    frozen_q=c192.q_from_percentile(frozen_guard,d.B_mu,d.B_sigma,d.B_z0)
    frozen_reach=calc_metrics(d,c192,{'frozen_rank_readonly':frozen_q})
    write_csv(out/'14_FROZEN_RANK_READONLY_REACH_AUDIT.csv',frozen_reach)
    valid_frozen=frozen_reach.dropna(subset=['spearman','KGE','NMAE'])
    official_anchor={'status':'FROZEN_P0_P1_FDC_READONLY_REPLAY_WITH_193_REACH_SCORER',
       'n_valid':int(len(valid_frozen)),
       'n_success_spearman_ge06_kge_gt0':int(((valid_frozen.spearman>=0.6)&(valid_frozen.KGE>0)).sum()),
       'median_spearman':float(valid_frozen.spearman.median()),
       'median_kge':float(valid_frozen.KGE.median()),
       'median_nmae':float(valid_frozen.NMAE.median()),
       'evaluation_unit':'per reach, all matched gauge events pooled as in 193',
       'published_167h_gauge_first_scorer_bit_parity_claimed':False,
       'synthetic_314_refit_pass_required':False,
       'rank_sources':'unchanged p_BLEND025 and p_164j_HGB_T40, frozen static B'}
    write_json(out/'15_FROZEN_RANK_READONLY_ANCHOR_AUDIT.json',official_anchor)
    contract={'version':VERSION,'status':'MATCHED_314_REAL_Q_REFIT_COMPLETE_NOT_OFFICIAL_SYNTHETIC_PARITY',
              'n_events':len(d),'n_reaches':d.reach_id.nunique(),
              'n_paired_valid':len(v),'n_network_groups':282,
              'features':len(feats),'changed_feature':state_col,
              'feature_order':feats,'bridge_estimator_source':source,
              'original_161e_sha':pref['source_161e_sha256'],
              'static_feature_sources':static_sources,
              'calibration':'Two 314-feature bridge refits + two 7-feature month refits per fold, trained only on TRAIN real-Q events',
              'p0':'0.75*optical_state + 0.25*314-feature calibrated percentile; original blending structure preserved',
              'p1':'164j-style 7-feature month calibration refitted on TRAIN real-Q events',
              'Guard75_rule':'weight = 0.75*clip((0.8-p0)/0.2,0,1)',
              'frozen_static_FDC_for_both_heads':True,
              'training_protocol_identical_to_original_161e':False,
              'rank_cannot_claim_published_572_parity':True,
              'original_synthetic_replay_max_abs':run_audit['historical_synthetic_replay_bridge_max_abs'],
              'same_random_state_pinned_both_branches':seed_is_pinned,
              'random_state_used':int(args.seed) if seed_is_pinned else None,
              'scientific_validity':'Within-fold matched real-Q retrospective ablation only; separate from frozen official rank and not independent test',
              'Q_target_train_only':True,'no_CNN_retraining':True,
              'not_a_new_independent_test_set':True,
              'official_frozen_rank_anchor':official_anchor,
              'model_info':modelinfo}
    write_json(out/'13_MATCHED314_REFIT_CONTRACT.json',contract)
    print('[193 MATCHED314 COMPLETE] same 314 estimator and features for both WSE heads (test fold excluded)')
    print(tab.to_string(index=False),flush=True)
    print('[LIMIT] Real-Q refit is a different training protocol from official synthetic 161e.',flush=True)


def selftest():
    a=np.array([0.1,.6,.8,.99]);b=np.array([.3,.7,.5,.4])
    z=.75*np.clip((.8-a)/.2,0,1)
    assert np.allclose(z,[.75,.75,0,0])
    p=(1-z)*a+z*b
    assert np.allclose(p,[.25,.675,.8,.99])
    # 167e official frozen 164j percentile is a CLIPPED HGB prediction.
    # The original 193 v1 parity check missed this required postprocessing.
    hgb_raw=np.array([-.0169759584, 0.36, 1.0042, .74],dtype=float)
    hgb_frozen=np.clip(hgb_raw,EPS,1-EPS)
    assert np.max(np.abs(hgb_raw-hgb_frozen))>0.016
    assert np.max(np.abs(np.clip(hgb_raw,EPS,1-EPS)-hgb_frozen))==0
    # Original p0 formula must include 0.75*state + 0.25*bridge.
    assert np.allclose(.75*np.array([.4,.8])+.25*np.array([.2,.6]),[.35,.75])
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        test=pd.DataFrame({'reach_id':['42','43'],'final_hydro_fold':[0,1],
                           'observation_date':['2024-01-01','2024-01-02']})
        for col in BRIDGE_155H_FIELDS:
            test[col]=40 if col in ('sequence_T','sequence_n_unique_dates') else 0.25
        e=make_minimal_endpoint(test,{'rank':[.1,.2],'aux':[.3,.4]})
        assert e.shape[0]==4 and e['_branch'].tolist()==['rank','rank','aux','aux']
        assert np.allclose(e.p_long,[.1,.2,.3,.4])
    # Exact original monthly matrix must use optical month metadata, not Q dates.
    demo=pd.DataFrame({'observation_date_opt40':['2023-03-15','2024-05-02'],
         'T40_MONTH_EQUAL_opt40':[.2,.8], 'T40_MONTH_EQUAL_aux':[.1,.9],
         'T40_n_months_opt40':[6,6], 'T40_calendar_entropy12_opt40':[.7,.7],
         'T40_most_common_month_share_opt40':[.4,.4],
         'T40_calendar_equal_effective_N_opt40':[32.,32.]})
    xr=original_167e_month_features(demo,'rank')
    xa=original_167e_month_features(demo,'aux')
    assert xr.shape==(2,7) and xa.shape==(2,7)
    assert np.array_equal(xr[:,1:],xa[:,1:]) and np.allclose(xr[:,0],[.2,.8])
    assert np.allclose(xa[:,0],[.1,.9])
    # Regression for v1.2 unresolved 7/314 bridge features: derive all NINE
    # 155h fields from all 40 Q-blind optical dates and preserve in both arms.
    import tempfile
    opt=pd.DataFrame({'reach_id':['101']*40,'logical_scene_key':[str(j) for j in range(40)],
        'observation_date':pd.date_range('2024-01-01',periods=40,freq='8D').strftime('%Y-%m-%d'),
        'final_hydro_fold':[0]*40})
    cal=frozen_166h_full40_calendar(opt)
    assert len(cal)==40 and set('_orig166h_'+f for f in BRIDGE_155H_FIELDS)<=set(cal)
    assert (cal['_orig166h_sequence_T']==40).all()
    assert (cal['_orig166h_sequence_n_unique_dates']==40).all()
    angle=(2*np.pi/365.2425)*pd.Timestamp('2024-01-01').dayofyear
    assert abs(cal['_orig166h_event_doy_sin'].iloc[0]-np.sin(angle))<1e-14
    probe=opt.head(2).merge(cal,on=['reach_id','logical_scene_key'],validate='one_to_one')
    with tempfile.TemporaryDirectory() as tmp:
        probe=verify_and_attach_155h_calendar(probe,Path(tmp)/'calendar.json')
        assert set(BRIDGE_155H_FIELDS)<=set(probe.columns)
        endpoint=make_minimal_endpoint(probe,{'rank':np.array([.1,.2]),
                                              'aux':np.array([.3,.4])})
        assert set(BRIDGE_155H_FIELDS)<=set(endpoint.columns) and len(endpoint)==4
        assert endpoint['sequence_T'].eq(40).all()
    print('[193 v1.4 SELFTEST PASS] 167e optical exact 7-feature parity; 166h/155h original 9 calendar fields; Guard75')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode',choices=['selftest','preflight','official-transfer','matched-refit'],required=True)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--script192',type=Path)
    ap.add_argument('--script161',type=Path)
    ap.add_argument('--events',type=Path)
    ap.add_argument('--aux-dir',type=Path)
    ap.add_argument('--network',type=Path)
    ap.add_argument('--qfold',type=Path)
    ap.add_argument('--hgb-dir',type=Path)
    ap.add_argument('--optical',type=Path,help='Original 166g complete 73,200 optical observations')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--bootstrap',type=int,default=600)
    ap.add_argument('--seed',type=int,default=20261122,help='Fixed estimator RNG seed shared by rank and aux')
    ap.add_argument('--parity-tolerance',type=float,default=3e-8)
    a=ap.parse_args()
    if a.mode=='selftest':selftest();return
    if a.mode=='preflight':check_snapshot(a);return
    if a.mode=='official-transfer':run_official(a);return
    if a.mode=='matched-refit':run_matched_refit(a);return

if __name__=='__main__':main()
