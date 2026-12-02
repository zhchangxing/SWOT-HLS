#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""166h v1.3 — reuse frozen 166g T40 optical percentiles for six final Q routes.

NO new HLS download, no Earth Engine, no A100 WSE inference or retraining,
no new folds, no HLS-date reselection, and no use of Q prior to the locked
optical freeze. This is a narrow, fail-closed ADAPTER for the frozen legacy
161e_run_final_q_allroutes_a100_v1_3.py routines:

  optical T40 p_finite (166g 05 + frozen sha256)
    -> exact calendar Q (161c3 gauge locator + frozen historical Q stores)
    -> five-fold, held-out-network-excluded percentile bridge refit
    -> 3 percentiles {LONG_DIRECT, BRIDGE_ALG, BLEND025}
       x 2 static OOF branches {CORE88, HIGH_DIM_304}
    -> six paired absolute-Q series + gauge/reach/fold metrics.

CAUTION:
  161e names its input `p_long`, but here the input is **finite-sample HLS40
  Hazen percentile**, NOT the true long-term Q FDC percentile. The long-term
  correction is the BRIDGE_ALG candidate. The use of `p_long` internally is
  only to keep the frozen 161e function signatures compatible.

Run on C machine <PROJECT_ROOT> (Python environment with
pandas numpy scipy torch sklearn rasterio joblib):
  python -u ...\\166h_run_frozen40_Q_allroutes_v1_2.py --mode selftest
  python -u ...\\166h_run_frozen40_Q_allroutes_v1_2.py --mode preflight
  python -u ...\\166h_run_frozen40_Q_allroutes_v1_2.py --mode q-audit
  python -u ...\\166h_run_frozen40_Q_allroutes_v1_2.py --mode all

The Q-audit checkpoint is required before six-route run. For both q-audit/all,
Q is only read AFTER immutable 166g optical file/hash is checked. No scripted
imputation of missing Q dates, no relaxed nearest-date matching. Old 161e
bridge/artifact discovery MUST pass uniquely or fail — no silent fallbacks.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

VERSION='166h_T40_Q_frozen6route_adapter_v1_3_20261016'
ROOT=Path(__file__).resolve().parents[2]
OPT_DIR=Path('outputs/166g_frozen40_optical_oof_v1')
LEGACY=Path('code/global/161e_run_final_q_allroutes_a100_v1_3.py')
QFOLD=Path('outputs/final_shared_hydro5fold_v1/03_Q2467_static_with_fold.csv.gz')
STATIC=Path('outputs/final_static_dualmodel_hydro5fold_v1')
OUT=Path('outputs/166h_frozen40_Q_allroutes_v1')
N_REACH=1830
N_EVENTS=73200
N_QPOP=2467
N_WINDOWS=3660
FOLDS={0:362,1:332,2:361,3:361,4:414}
EXCLUDED={'64271000091','45100700061'}


def die(s):raise RuntimeError(str(s))
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(4<<20),b''):h.update(buf)
    return h.hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(str(path)+'.part')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf-8')
    os.replace(temp,path)
def csv_write(path,df,gz=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(str(path)+'.part')
    df.to_csv(temp,index=False,compression='gzip' if gz else None)
    os.replace(temp,path)
def normid(v):
    if pd.isna(v):return ''
    s=str(v).strip()
    return s[:-2] if s.endswith('.0') and s[:-2].isdigit() else s


def approved_optical_equivalent(a,b):
    """Compare whole approved optical identity after ONLY JSON key normalization.

    166h v1 preflight wrote the in-memory FOLDS dict with integer keys.
    JSON object keys are strings, so round-tripping to disk makes
    {0: 362} become {'0': 362}. Python dict equality then fails even
    when 166g files, hashes, statistics, and folds are unchanged.
    Serialize both using the identical JSON representation before comparing.
    The full dictionary is still checked; no missing/different value is allowed.
    """
    def canonical(x):
        return json.loads(json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True))
    return canonical(a)==canonical(b)



# 161e v1.3 static-bank adapter: exactly one in-memory, source-verified fix.
# Do not edit the frozen 161e file or change any model / target / features.
_BAD_REACH_DROP = (
    '            d=d.drop(columns=[rcol],errors="ignore")\n'
    '            d=d.drop_duplicates("reach_id")'
)
_GOOD_REACH_DROP = (
    '            if rcol != "reach_id":\n'
    '                d=d.drop(columns=[rcol],errors="ignore")\n'
    '            d=d.drop_duplicates("reach_id")'
)

def _correct_static_bank_source(source: str) -> str:
    '''Keep normalized reach_id if the source key itself is reach_id.'''
    if source.count(_BAD_REACH_DROP) != 1:
        die('161e static-bank implementation not the known v1.3 reach_id-drop bug; '
            'stop rather than silently patching a different algorithm')
    if source.count('d["reach_id"]=d[rcol].map(norm_id)') != 1:
        die('161e static-bank source key normalization unexpectedly changed')
    return source.replace(_BAD_REACH_DROP, _GOOD_REACH_DROP, 1)

def install_161e_reach_key_fix_in_memory(mod, original_path: Path) -> dict:
    '''Patch only the one erroneous reach_id deletion during this Python run.

    Original frozen 161e source on disk and its hash remain unchanged. All
    bridge-estimator recovery, fitting, fold exclusions, and evaluation remain
    the legacy implementation. Strict source-match gate prevents drift.
    '''
    fn=mod.build_static_feature_bank
    source=inspect.getsource(fn)
    corrected=_correct_static_bank_source(source)
    namespace={}
    exec(compile(corrected,str(original_path),'exec'), mod.__dict__,namespace)
    replacement=namespace.get('build_static_feature_bank')
    if replacement is None or not callable(replacement):
        die('Unable to install the limited in-memory static-bank fix')
    mod.build_static_feature_bank=replacement
    audit={
       'version':'166h_161e_static_reach_id_guard_v1_20261016',
       'original_file':str(original_path),
       'original_file_sha256':sha(original_path),
       'original_function_sha256':hashlib.sha256(source.encode('utf-8')).hexdigest(),
       'fixed_function_sha256':hashlib.sha256(corrected.encode('utf-8')).hexdigest(),
       'fix':'retain normalized reach_id when rcol == reach_id; drop source alias only when rcol != reach_id',
       'legacy_file_modified':False,
       'model_features_or_learning_changed':False,
       'frozen_q_and_optical_files_modified':False,
    }
    if sha(original_path)!=audit['original_file_sha256']:
        die('Legacy 161e code file mutated during in-memory patch')
    return audit


def test():
    # The Hazen transform and hurdle inverse are checked without importing
    # legacy 161e, reading observed Q, or accessing any local project data.
    x=np.array([3,4,2,1,5],float)
    ranks=pd.Series(x).rank(method='average').to_numpy()
    p=(ranks-.5)/len(x)
    assert np.allclose(np.sort(p),[.1,.3,.5,.7,.9])
    assert abs(p.mean()-.5)<1e-14
    assert (pd.Series(x).rank(method='average')==[3,4,2,1,5]).all()
    # Regression: JSON converts integer Fold keys to string keys, which made
    # v1 falsely reject an unchanged optical freeze after preflight.
    mem={'optical_sha256':'frozen-hash','fold_counts':{0:362,1:332},'n_events':73200}
    disk=json.loads(json.dumps(mem))
    assert mem!=disk and approved_optical_equivalent(mem,disk)
    changed=json.loads(json.dumps(mem));changed['optical_sha256']='tampered'
    assert not approved_optical_equivalent(mem,changed)
    changed_fold=json.loads(json.dumps(mem));changed_fold['fold_counts']['0']=361
    assert not approved_optical_equivalent(mem,changed_fold)
    # Regression: when rcol == 'reach_id' the old 161e removed its join key.
    # Ensure only this specific known pair of statements can be repaired.
    mock=(
        'def build_static_feature_bank(root,needed):\n'
        '    for item in root:\n'
        '        d["reach_id"]=d[rcol].map(norm_id)\n'
        + _BAD_REACH_DROP + '\n'
    )
    fixed=_correct_static_bank_source(mock)
    assert _GOOD_REACH_DROP in fixed and fixed.count('if rcol != "reach_id"')==1
    for source_key in ('reach_id','sword_reach_id'):
        d=pd.DataFrame({source_key:['10','10','20'],'demo':[1,1,2]})
        d['reach_id']=d[source_key].map(str)
        if source_key!='reach_id':d=d.drop(columns=[source_key],errors='ignore')
        d=d.drop_duplicates('reach_id')
        assert d['reach_id'].tolist()==['10','20'] and d.demo.tolist()==[1,2]
    # The seven missing 161e features + two event doy features must come
    # exclusively from all 40 frozen HLS dates, using the exact 155h formula.
    caldates=pd.date_range('2024-01-01',periods=40,freq='8D')
    opt=pd.DataFrame({'reach_id':['101']*40,'observation_date':caldates.strftime('%Y-%m-%d')})
    e=pd.DataFrame({'reach_id':['101','101','101'],
                    'observation_date':[opt.observation_date.iloc[0],
                                        opt.observation_date.iloc[0],
                                        opt.observation_date.iloc[12]],
                    'gauge_id':['g1','g2','g1'],
                    'q_obs':[999.,float('nan'),0.], 'date_T':[40]*3})
    updated,check=add_frozen40_bridge_calendar_features(opt,e)
    assert check['n_endpoint_rows']==3 and check['sequence_T_all_40']
    assert updated.sequence_T.eq(40).all()
    assert updated.sequence_n_unique_dates.eq(40).all()
    assert updated.sequence_n_months.iloc[0]==caldates.month.nunique()
    assert updated.sequence_year_span.iloc[0]==caldates.year.max()-caldates.year.min()
    expected_sin=np.sin(2*np.pi*caldates.dayofyear.to_numpy(float)/365.2425)
    expected_cos=np.cos(2*np.pi*caldates.dayofyear.to_numpy(float)/365.2425)
    assert np.allclose(updated.event_doy_sin.to_numpy(),
       [expected_sin[0],expected_sin[0],expected_sin[12]],atol=1e-13)
    assert np.isclose(updated.sequence_calendar_mean_sin.iloc[0],expected_sin.mean())
    assert np.isclose(updated.sequence_calendar_mean_cos.iloc[0],expected_cos.mean())
    assert np.isclose(updated.sequence_calendar_resultant.iloc[0],
        np.hypot(expected_sin.mean(),expected_cos.mean()))
    e_changed=e.copy();e_changed['q_obs']=[1e8,1.,9e7]
    adjusted,_=add_frozen40_bridge_calendar_features(opt,e_changed)
    assert np.allclose(updated[list(BRIDGE_CALENDAR_FEATURES)].to_numpy(),
                       adjusted[list(BRIDGE_CALENDAR_FEATURES)].to_numpy())
    try:
        bad=e.copy();bad.loc[0,'observation_date']='2020-12-31'
        add_frozen40_bridge_calendar_features(opt,bad)
        raise AssertionError('Invalid HLS date failed to trigger refusal')
    except RuntimeError: pass
    print('[166h SELFTEST] PASS JSON-key, static reach_id and 155h-exact 9 calendar bridge features, Qblind full40; no real Q read',flush=True)


# 161e v1.3 assumed its 7 calendar-sequence covariates already existed in
# the final-test table. But the 166h Q endpoint is an exact-date *subset* of
# the Q-blind 40-date archive: calculating sequence covariates from that subset
# would introduce Q availability into the features and violate the frozen
# optical contract. Always derive from *ALL* 40 frozen optical dates per reach.
# Definitions are verified against Script155h, `make_synthetic_events()`,
# particularly sin/cos(2*pi*dayofyear/365.2425), NOT 161e's generic 365.25
# (dayofyear-1) calendar fallback.
BRIDGE_SEQ_FEATURES=(
    'sequence_T','sequence_n_unique_dates','sequence_n_months',
    'sequence_year_span','sequence_calendar_resultant',
    'sequence_calendar_mean_sin','sequence_calendar_mean_cos',
)
BRIDGE_EVENT_FEATURES=('event_doy_sin','event_doy_cos')
BRIDGE_CALENDAR_FEATURES=BRIDGE_SEQ_FEATURES+BRIDGE_EVENT_FEATURES
BRIDGE_DOY_YEAR=365.2425  # EXACT Script155h train feature definition


def add_frozen40_bridge_calendar_features(optical, endpoint):
    """Attach 155h-exact sequence + event calendar features, from optical ONLY.

    Require the unique, frozen 40-date Q-blind reach/date census. The endpoint
    may contain many gauges per reach/date and many dates with missing observed
    Q; neither changes the sequence features. Never use matched-only dates.
    """
    src=optical[['reach_id','observation_date']].copy()
    src['reach_id']=src['reach_id'].map(normid)
    src['observation_date']=src['observation_date'].astype(str)
    if src.duplicated(['reach_id','observation_date']).any():
        die('QBLIND source dates not unique per reach; refuse calendar features')
    dates=pd.to_datetime(src['observation_date'],format='%Y-%m-%d',errors='raise')
    if dates.isna().any():die('Invalid QBLIND observation dates')
    angle=(2.0*np.pi/BRIDGE_DOY_YEAR)*dates.dt.dayofyear.to_numpy(np.float64)
    src['event_doy_sin']=np.sin(angle)
    src['event_doy_cos']=np.cos(angle)
    src['_month']=dates.dt.month.to_numpy(dtype=int)
    src['_year']=dates.dt.year.to_numpy(dtype=int)
    seq=(src.groupby('reach_id',sort=False)
          .agg(sequence_T=('observation_date','size'),
               sequence_n_unique_dates=('observation_date','nunique'),
               sequence_n_months=('_month','nunique'),
               min_year=('_year','min'),max_year=('_year','max'),
               sequence_calendar_mean_sin=('event_doy_sin','mean'),
               sequence_calendar_mean_cos=('event_doy_cos','mean'))
          .reset_index())
    seq['sequence_year_span']=seq['max_year']-seq['min_year']
    seq['sequence_calendar_resultant']=np.hypot(
        seq['sequence_calendar_mean_sin'],seq['sequence_calendar_mean_cos'])
    seq=seq[['reach_id',*BRIDGE_SEQ_FEATURES]]
    if (not seq.sequence_T.eq(40).all() or
        not seq.sequence_n_unique_dates.eq(40).all() or
        not seq.sequence_n_months.between(1,12).all() or
        not seq.sequence_year_span.ge(0).all() or
        not seq.sequence_calendar_resultant.between(0,1+1e-12).all()):
        die('QBLIND whole-sequence calendar constraints failed')
    if any(f in endpoint.columns for f in BRIDGE_CALENDAR_FEATURES):
        die('Bridge feature already present on endpoint: refuse silent overwrite')
    ep=endpoint.copy()
    ep['reach_id']=ep['reach_id'].map(normid)
    ep['observation_date']=ep['observation_date'].astype(str)
    if ep[['reach_id','observation_date']].isna().any().any():
        die('Endpoint reach/date missing before bridge calendar feature join')
    before=len(ep)
    ep=ep.merge(seq,on='reach_id',how='left',validate='many_to_one',sort=False)
    ep=ep.merge(src[['reach_id','observation_date',*BRIDGE_EVENT_FEATURES]],
                on=['reach_id','observation_date'],how='left',
                validate='many_to_one',sort=False)
    if len(ep)!=before or ep[list(BRIDGE_CALENDAR_FEATURES)].isna().any().any():
        die('Endpoint keys not subset of frozen optical reach/dates; no Q-driven imputation')
    numeric=ep[list(BRIDGE_CALENDAR_FEATURES)].to_numpy(np.float64)
    if not np.isfinite(numeric).all():die('Nonfinite bridge calendar feature')
    if not ep['sequence_T'].eq(40).all():
        die('Wrong bridge sequence_T: matched-Q count incorrectly used')
    if 'date_T' in ep.columns and not ep.date_T.eq(40).all():
        die('Q endpoint date_T not frozen40')
    # Other endpoint columns are preserved unchanged, including Q observations.
    audit={
        'version':'166h_155h_calendar_feature_parity_v1_20261016',
        'status':'FROZEN_OPTICAL_40DATE_CALENDAR_FEATURES_READY',
        'scientific_reference':'155h make_synthetic_events, actual available HLS dates',
        'source_policy':'FULL_QBLIND_HLS40_40_DATES_PER_REACH_NOT_MATCHED_Q_SUBSET',
        'n_frozen_optical_reaches':int(seq.reach_id.nunique()),
        'n_frozen_optical_dates':int(len(src)),
        'n_endpoint_rows':int(len(ep)),
        'n_endpoint_reaches':int(ep.reach_id.nunique()),
        'sequence_T_all_40':True,
        'features':list(BRIDGE_CALENDAR_FEATURES),
        'calendar_doy_angle':'2*pi*dayofyear/365.2425 (same as 155h)',
        'sequence_year_span':'max(calendar year)-min(calendar year)',
        'sequence_n_months':'nunique(calendar month) among ALL 40 HLS dates',
        'sequence_calendar_resultant':'hypot(mean(event_doy_sin),mean(event_doy_cos))',
        'sequence_months_min':int(seq.sequence_n_months.min()),
        'sequence_months_max':int(seq.sequence_n_months.max()),
        'sequence_year_span_min':int(seq.sequence_year_span.min()),
        'sequence_year_span_max':int(seq.sequence_year_span.max()),
        'q_magnitude_or_missingness_used_for_features':False,
        'gauge_Q_used_to_select_HLS_dates':False,
        'legacy_161e_bridge_or_160f_static_changed':False,
        'test_features_are_Qblind_even_if_all_routes_requires_Q_endpoint':True,
    }
    return ep,audit


def verify_locked_optical(root):
    d=root/OPT_DIR
    ps=d/'05_frozen_p_hls_T40_QBLIND.csv.gz'
    freeze=d/'07_QBLIND_OPTICAL_FROZEN.json'
    pref=d/'00_preflight.json'
    diag=d/'06_stitch_Qblind_diagnostics.csv'
    for p in (ps,freeze,pref,diag):
        if not p.is_file():die('Missing frozen optical prerequisite: '+str(p))
    f=read_json(freeze);c=read_json(pref)
    if (f.get('status')!='QBLIND_OPTICAL_T40_FROZEN_COMPLETE' or
        c.get('status')!='PREFLIGHT_FROZEN40_QBLIND_READY' or
        f.get('observed_Q_read') is not False or f.get('Q_used_for_selection') is not False or
        f.get('reaches')!=N_REACH or f.get('dated_optical_states')!=N_EVENTS or
        f.get('window_forward_passes')!=N_WINDOWS or
        c.get('frozen40_windows')!=N_WINDOWS):
        die('166g frozen population/security contract failed')
    if (f.get('frozen_prediction_sha256')!=sha(ps) or
        f.get('diagnostics_sha256')!=sha(diag) or
        f.get('preflight_sha256')!=sha(pref)):
        die('166g optical identity has CHANGED. Refuse Q reveal.')
    x=pd.read_csv(ps,dtype={'reach_id':str,'observation_date':str,'logical_scene_key':str},low_memory=False)
    required={'reach_id','final_hydro_fold','observation_date','logical_scene_key','T',
              'scene_order0','score_aligned_primary','rank01_40date','p_hls_finite_hazen'}
    if required-set(x.columns):die('166g optical columns missing '+str(sorted(required-set(x.columns))))
    if (len(x)!=N_EVENTS or x.reach_id.nunique()!=N_REACH or
        x[['reach_id','observation_date']].duplicated().any() or
        x.logical_scene_key.duplicated().any() or
        any(r in EXCLUDED for r in x.reach_id) or
        set(x.final_hydro_fold.astype(int))!=set(FOLDS)):
        die('166g optical table uniqueness/reach/folds failure')
    sizes=x.groupby('reach_id').size()
    if (not sizes.eq(40).all() or not x['T'].eq(40).all() or
        (x.groupby('reach_id').final_hydro_fold.nunique()>1).any() or
        x.groupby('final_hydro_fold').reach_id.nunique().to_dict()!=FOLDS or
        not x.observation_date.str.fullmatch(r'\d{4}-\d{2}-\d{2}').all()):
        die('166g optical frozen 40-date support/fold mismatch')
    p=pd.to_numeric(x.p_hls_finite_hazen,errors='raise').to_numpy(float)
    if not np.isfinite(p).all() or (p<=0).any() or (p>=1).any():die('Nonfinite/out-of-bounds optical percentile')
    if abs(float(x.p_hls_finite_hazen.mean())-.5)>1e-11:
        die('Global optical finite-Hazen mean drift')
    groups=x.groupby('reach_id',sort=False)
    if ((groups.p_hls_finite_hazen.mean()-.5).abs()>1e-11).any():
        die('Per-reach finite Hazen probability mean mismatch')
    # NOTE: faithfully preserve the pre-Q 166g frozen percentiles. Never rerank
    # uploaded score_aligned_primary: CSV serialization can collapse sub-ULP
    # numerical differences, changing two nearly-tied ranks upon reread.
    d=pd.read_csv(diag,dtype={'reach_id':str})
    if len(d)!=N_REACH or d.reach_id.nunique()!=N_REACH:die('166g stitch diagnostic count changed')
    joined=set(x.reach_id)==set(d.reach_id)
    if not joined:die('166g diagnostics reach ID set not equal frozen predictions')
    return x,dict(optical_sha256=sha(ps),optical_lock_sha256=sha(freeze),
                  preflight_sha256=sha(pref),diagnostic_sha256=sha(diag),
                  n_reaches=N_REACH,n_events=N_EVENTS,
                  fold_counts=FOLDS,shared_anchor_rho_median=float(d.shared_anchor_rho.median()),
                  shared_anchor_rho_min=float(d.shared_anchor_rho.min()),
                  shared_anchor_rho_below_0p9=int((d.shared_anchor_rho<.9).sum()))


def load_qfold(root):
    p=root/QFOLD
    if not p.is_file():die('Missing shared-network Q fold manifest: '+str(p))
    d=pd.read_csv(p,dtype={'reach_id':str},low_memory=False)
    if not {'reach_id','final_hydro_fold'}<=set(d.columns):die('Q manifest columns missing')
    if len(d)!=N_QPOP or d.reach_id.nunique()!=N_QPOP:die('Q manifest does not contain exactly 2467 reaches')
    d['reach_id']=d.reach_id.map(normid)
    if set(d.final_hydro_fold.astype(int))!=set(FOLDS):die('Q fold population invalid')
    return d


def load_legacy(root):
    p=root/LEGACY
    if not p.is_file():die('Missing frozen 161e helper code (must NOT modify): '+str(p))
    spec=importlib.util.spec_from_file_location('legacy_161e_v13',p)
    if spec is None or spec.loader is None:die('Cannot import frozen 161e module')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    if (getattr(mod,'ROUTES',None)!=('LONG_DIRECT','BRIDGE_ALG','BLEND025') or
        getattr(mod,'STATICS',None)!=('A','B')):
        die('Legacy 161e six-route contract changed')
    return mod,p


def get_paths(a):
    root=a.root.resolve()
    out=(a.output or root/OUT).resolve()
    if str(out).startswith(str((root/OPT_DIR).resolve())):
        die('Output must not be under existing 166g frozen optical path')
    return root,out


def preflight(a):
    root,out=get_paths(a)
    x,lock=verify_locked_optical(root)
    qf=load_qfold(root)
    m=x[['reach_id','final_hydro_fold']].drop_duplicates().merge(
        qf[['reach_id','final_hydro_fold']],on='reach_id',how='left',
        suffixes=('_optical','_q'),validate='one_to_one')
    if m.final_hydro_fold_q.isna().any() or (
        m.final_hydro_fold_optical.astype(int)!=m.final_hydro_fold_q.astype(int)).any():
        die('Optical/Q fold mismatch or missing Q reach')
    stat=root/STATIC/'01_oof_predictions.csv.gz'
    old=root/LEGACY
    if not stat.is_file():
        die('Frozen 160f static OOF missing: '+str(stat)+
            '\nPlease copy EXACT 01_oof_predictions.csv.gz to this path; no refit.')
    if not old.is_file():die('Frozen 161e helper missing: '+str(old))
    # Schema checks, not new Q observations and NOT observed target columns.
    ss=pd.read_csv(stat,nrows=0)
    static_need={f'{branch}__pred_{v}' for branch in ('CURRENT_CORE88_FIXED158A','HISTORICAL_HIGH_DIM_304')
                 for v in ('mu','sigma','z0')}
    if static_need-set(ss.columns):die('160f static OOF prediction columns missing')
    qdirs=[root/'outputs'/'drq_complete2033_historical_q_store_v1'/'q_store',
           root/'outputs'/'grdc_caravan_q_target_expansion_v1'/'q_store'/'by_gauge',
           root/'outputs'/'final_q_reach_gauge_locator_freeze_v1',
           root/'outputs'/'synthetic_calendar_transfer_fdc_bridge_v1']
    missing=[str(p) for p in qdirs if not p.is_dir()]
    if missing:die('Frozen original 161e Q/bridge/locator components not staged:\n'+'\n'.join(missing))
    report={'version':VERSION,'status':'PREFLIGHT_READY_FOR_FIRST_Q_REVEAL',
            'time_utc':now(),'source':'166g QBLIND T40, not old 161d 788-reach cohort',
            'note':'Finite HLS40 Hazen direct route; NOT long-term Q FDC',
            'same_5fold':True,'optical_before_Q':True,'q_read':False,
            'no_new_image_qa':True,'no_new_EE':True,'no_WSE_training':True,
            'approved_optical':lock,'qfold_sha256':sha(root/QFOLD),
            'static_oof_sha256':sha(stat),'legacy_161e_sha256':sha(old),
            'all_dependencies_present':True,
            'Q_date_matching_protocol':'exact calendar-date only; gauge-level N>=5; no nearest or interpolation'}
    out.mkdir(parents=True,exist_ok=True)
    path=out/'00_Qblind_to_Q_preflight.json'
    if path.exists():
        old=read_json(path)
        for key in ('approved_optical','qfold_sha256','static_oof_sha256','legacy_161e_sha256'):
            equal=(approved_optical_equivalent(old.get(key),report.get(key))
                   if key=='approved_optical' else old.get(key)==report.get(key))
            if not equal:die('Existing 166h preflight changed; stop: '+key)
        print('[166h PREFLIGHT] existing identical contract; preservation pass')
    else:save_json(path,report)
    print('[166h PREFLIGHT] PASS',report['approved_optical'])
    print('[166h PREFLIGHT] six frozen Q routes prepared, NO observed Q opened')
    return root,out,x,qf,report


def verify_preflight(a):
    root,out=get_paths(a)
    fp=out/'00_Qblind_to_Q_preflight.json'
    if not fp.is_file():die('Run --mode preflight first')
    pre=read_json(fp)
    if pre.get('status')!='PREFLIGHT_READY_FOR_FIRST_Q_REVEAL':die('166h Q preflight not passed')
    x,lock=verify_locked_optical(root)
    for p,k in [(root/QFOLD,'qfold_sha256'),
                (root/STATIC/'01_oof_predictions.csv.gz','static_oof_sha256'),
                (root/LEGACY,'legacy_161e_sha256')]:
        if not p.is_file() or sha(p)!=pre.get(k):die('Upstream 166h frozen file drift: '+str(p))
    if not approved_optical_equivalent(pre.get('approved_optical'),lock):
        die('166g optical lock changed since Q preflight (after JSON-key normalization)')
    qf=load_qfold(root)
    return root,out,x,qf,pre


def q_audit(a):
    root,out,x,qf,pre=verify_preflight(a)
    ep_path=out/'01_exactQ_matched_HLS40_revealed.csv.gz'
    ct_path=out/'03_exactQ_join_contract.json'
    if ep_path.exists() or ct_path.exists():
        if not ep_path.is_file() or not ct_path.is_file():die('Partial existing q-audit output; inspect')
        c=read_json(ct_path)
        if c.get('status')!='EXACT_Q_REVEAL_DONE' or c.get('endpoint_sha256')!=sha(ep_path):
            die('Already frozen Q endpoint changed; refuse overwrite')
        print('[166h Q AUDIT] existing output hash verified; preserved',ep_path)
        return
    mod,legacy=load_legacy(root)
    # NOTE: all Q stores are only opened AFTER verified 166g frozen SHA.
    loc,source,_,_=mod.load_locator(root)
    # Keep the Q-blind original HLS40 cohort (never preferentially select by Q).
    loc=loc.loc[loc.reach_id.isin(set(x.reach_id))].copy()
    if loc.reach_id.nunique()!=N_REACH:die('Locator missing optical HLS40 reach IDs')
    qhist,qstats=mod.load_q_histories(root,loc)
    cols=['reach_id','final_hydro_fold','observation_date','logical_scene_key','T',
          'scene_order0','p_hls_finite_hazen']
    dates=x[cols].copy()
    # Internal 161e compatibility alias ONLY. This is finite-sample p, not true FDC p.
    dates['p_long']=dates.p_hls_finite_hazen.astype(float)
    dates['date_T']=40
    rp=dates[['reach_id','date_T']].drop_duplicates()
    ep=mod.exact_q_endpoint(dates,rp,loc,qhist)
    if ep.reach_id.nunique()!=N_REACH or len(ep)<N_EVENTS:
        die('166h Q join illegally dropped an optical date; no Q-based selection allowed')
    ep['observation_date']=ep.observation_date.astype(str)
    m=ep.loc[ep.q_finite_nonnegative].copy()
    eligible=m.loc[m.PRIMARY_N5]
    counts=(ep.groupby(['reach_id','gauge_id','final_hydro_fold'],dropna=False)
            .agg(T_HLS=('date_T','max'),n_exact_Q=('q_finite_nonnegative','sum'),
                 n_Q_eligible=('PRIMARY_N5','max')).reset_index())
    counts['N5']=counts.n_exact_Q.ge(5)
    counts['N10']=counts.n_exact_Q.ge(10)
    counts['N20']=counts.n_exact_Q.ge(20)
    csv_write(ep_path,ep,gz=True)
    csv_write(out/'02_gauge_T40_exact_date_support.csv',counts)
    contract={'version':VERSION,'status':'EXACT_Q_REVEAL_DONE','time_utc':now(),
              'source_optical_sha256':pre['approved_optical']['optical_sha256'],
              'endpoint_sha256':sha(ep_path),'locator_path':source,'Q_stats':qstats,
              'n_optical_reaches':N_REACH,'n_optical_dates':N_EVENTS,
              'n_joined_rows':len(ep),'n_exact_Q_rows':len(m),
              'n_exact_Q_reaches':int(m.reach_id.nunique()),
              'n_scored_N5_reaches':int(eligible.reach_id.nunique()),
              'n_scored_N10_reaches':int(m.loc[m.SENS_N10].reach_id.nunique()),
              'n_scored_N5_gauges':int(eligible.gauge_id.nunique()),
              'n_scored_N5_events':int(len(eligible)),
              'no_nearest_date':True,'no_interpolation':True,'no_imputation':True,
              'primary_frozen':'T>=20 and matched finite nonnegative Q N>=5 PER GAUGE; all image reaches kept',
              'Q_used_for_optical_selection':False}
    save_json(ct_path,contract)
    print('[166h Q AUDIT] REAL MATCH COUNTS',json.dumps({k:v for k,v in contract.items() if k.startswith('n_')},indent=2))
    print('[166h Q AUDIT] Complete. Six-route Q validation can now run with --mode all.')


def all_routes(a):
    root,out,x,qfold,pre=verify_preflight(a)
    cp=out/'03_exactQ_join_contract.json'
    ep_path=out/'01_exactQ_matched_HLS40_revealed.csv.gz'
    if not cp.is_file() or not ep_path.is_file():die('Run --mode q-audit first; exact Q endpoint not frozen')
    ctr=read_json(cp)
    if (ctr.get('status')!='EXACT_Q_REVEAL_DONE' or
        ctr.get('endpoint_sha256')!=sha(ep_path) or
        ctr.get('source_optical_sha256')!=pre['approved_optical']['optical_sha256']):
        die('166h Q endpoint changed after Q reveal')
    dst=out/'14_COMPLETE.json'
    if dst.exists():die('Already completed; preserve frozen six-route result')
    ep=pd.read_csv(ep_path,dtype={'reach_id':str,'gauge_id':str,'observation_date':str},low_memory=False)
    if not {'q_obs','p_long','p_true_long_q_fdc','PRIMARY_N5','SENS_N10'}<=set(ep.columns):
        die('Saved frozen Q endpoint columns invalid')
    endpoint=ep.loc[ep.q_finite_nonnegative].copy().reset_index(drop=True)
    if len(endpoint)==0:die('No exact valid gauge Q to evaluate; do not relax date rules')
    if endpoint.reach_id.nunique()!=ctr['n_exact_Q_reaches']:
        die('Q matching endpoint identity changed')
    mod,legacy=load_legacy(root)
    # Compatibility of each optical fold with frozen static fold.
    fmap=qfold.set_index('reach_id').final_hydro_fold
    predicted=endpoint.reach_id.map(fmap).astype(int)
    if not (predicted.to_numpy()==endpoint.final_hydro_fold.astype(int).to_numpy()).all():
        die('Frozen static Q fold and optical fold mismatch')
    # Legacy 161e v1.3 bug: d['reach_id']=... followed by drop(columns=[rcol])
    # deletes the join key when rcol is literally 'reach_id', causing the
    # user's KeyError at build_static_feature_bank(). This *in-memory* fix
    # preserves original 161e source, static attributes and five-fold logic.
    fix_audit=install_161e_reach_key_fix_in_memory(mod,legacy)
    fix_file=out/'04b_static_bank_runtime_fix_audit.json'
    if fix_file.exists():
        past=read_json(fix_file)
        # Re-runs must have identical legacy source and identical repair.
        if {k:v for k,v in past.items() if k!='original_file'} != {k:v for k,v in fix_audit.items() if k!='original_file'}:
            die('Previously audited 161e in-memory fix source drifted')
    else:
        save_json(fix_file,fix_audit)
    print('[166h STATIC-BANK FIX] Legacy 161e reach_id column retained only when source key equals reach_id; original 161e file NOT modified',flush=True)
    # 155h model was trained with 9 calendar covariates including seven
    # SEQUENCE features. 161e v1.3 did not construct them for unseen Q dates.
    # Build all nine from the pre-Q 166g 40-date scene census (NOT matched Q).
    endpoint,calendar_audit=add_frozen40_bridge_calendar_features(x,endpoint)
    calendar_audit.update({
        'source_optical_sha256':pre['approved_optical']['optical_sha256'],
        'source_optical_lock_sha256':pre['approved_optical']['optical_lock_sha256'],
        'frozen_exact_Q_endpoint_sha256':sha(ep_path),
    })
    calendar_file=out/'04c_bridge_calendar_feature_parity.json'
    if calendar_file.is_file():
        old=read_json(calendar_file)
        if old!=calendar_audit:
            die('Previously approved 155h calendar bridge feature source drifted')
    else:save_json(calendar_file,calendar_audit)
    print('[166h BRIDGE X] 155h calendar parity, seven sequence features + two event features, derived from ALL original HLS40 dates; not Q-matched subset',flush=True)
    print('[166h ROUTES] fold-clean percentile bridge refit starts; NO new split',flush=True)
    bridge,bridge_meta=mod.fit_predict_bridge_final_folds(root,endpoint,qfold)
    endpoint['p_bridge_foldclean']=bridge
    csv_write(out/'04_exactQ_endpoint_with_bridge.csv.gz',endpoint,gz=True)
    static,static_source=mod.load_static_oof(root)
    # six 161e implementations, no custom decoder, no refit of static model
    comparison,reachm,fold=mod.evaluate_routes(endpoint,static,bridge,out)
    paired,paired_fold=mod.explicit_static_A_vs_B_contrast(reachm,out)
    prim=comparison.loc[comparison.analysis_set.eq('PRIMARY_N5')].copy()
    if len(prim)!=6:die('Exactly 3 percentile x 2 static primary results required; got '+str(len(prim)))
    prim.to_csv(out/'12_PRIMARY_all_six_routes.csv',index=False,encoding='utf-8-sig')
    contract={'version':VERSION,'status':'FINAL_T40_Q_SIX_ROUTES_COMPLETE',
      'time_utc':now(),'input_166g_Qblind_sha256':pre['approved_optical']['optical_sha256'],
      'exact_Q_endpoint_sha256':sha(ep_path),'source_161e_sha256':sha(legacy),
      'static_160f_source':static_source,'bridge_fold_clean':bridge_meta,
      'legacy_static_bank_runtime_fix':fix_audit,
      'bridge_calendar_features':calendar_audit,
      'percentile_semantics':'LONG_DIRECT = 40-date HLS finite Hazen; BRIDGE_ALG predicts long-term p; BLEND025 = 0.75 DIRECT + 0.25 BRIDGE',
      'Q_decoder':'161e HURDLE_LOGNORMAL3-U; static A CORE88; B HIGH_DIM_304',
      'same_reach_dates_all_routes':True,'no_Q_based_image_reselection':True,
      'no_hls_download':True,'no_WSE_retrain':True,'no_model_cherry_pick':True,
      'analysis_primary_N5_reaches':int(prim.reaches.iloc[0]),
      'analysis_PRIMARY_rows':int(len(prim)),
      'prediction_sha256':sha(out/'07_allroute_event_predictions.csv.gz'),
      'reach_metrics_sha256':sha(out/'09_reach_metrics.csv'),
      'primary_sha256':sha(out/'12_PRIMARY_all_six_routes.csv')}
    save_json(out/'13_run_contract.json',contract)
    save_json(dst,{'status':'PASS','version':VERSION,'no_unfrozen_route_tuning':True,
                   'primary_reaches':int(prim.reaches.iloc[0]),'all_six_routes':True})
    print('[166h ROUTES] FINAL ALL SIX ROUTES COMPLETE')
    keys=['route','static','reaches','median_NMAE','median_NRMSE','median_abs_PBIAS_pct','median_NSE','median_Spearman']
    print(prim[keys].to_string(index=False))
    print('Results:',out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--output',type=Path,default=None)
    ap.add_argument('--mode',choices=['selftest','preflight','q-audit','all'],required=True)
    args=ap.parse_args()
    if args.mode=='selftest':return test()
    if args.mode=='preflight':return preflight(args)
    if args.mode=='q-audit':return q_audit(args)
    if args.mode=='all':return all_routes(args)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('[166h FATAL]',exc,file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
