#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""164p+164q — apply EXACT frozen 164j fold-specific HGB to 236 group-disjoint
T40 reaches and their nested 21 T80 reaches. CPU only, NO MODEL FIT.

Two strict phases: preflight/predict open NO observed-Q; evaluate may read the
previously frozen 166h observed-Q archive only AFTER prediction SHA freeze.
Retrospective transfer validation (166h already evaluated these 236 reaches).

Usage (A-machine PowerShell):
  python -u 164p_A_frozen164j_groupout_T40_T80_Qblind_eval_v1.py --mode selftest
  python -u 164p_A_frozen164j_groupout_T40_T80_Qblind_eval_v1.py --mode preflight
  python -u 164p_A_frozen164j_groupout_T40_T80_Qblind_eval_v1.py --mode predict
  python -u 164p_A_frozen164j_groupout_T40_T80_Qblind_eval_v1.py --mode evaluate --bootstrap 1000
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,sys,traceback
from pathlib import Path
import numpy as np
import pandas as pd

VER='164p_groupout236_T40_and_164q_groupout21_T80_frozen164j_transfer_v1_20261019'
ROOT=Path(__file__).resolve().parents[2]
T40_SHA='83fa10e280494f6b0bc045d2f43ec87afd01e874c2f5944ac684d889f79b8aa4'
CAND_SHA='4110ad66a15c37e2c8e7eb2e8dd766af37045b3e3ea252d063a6ed0b20a03f11'
T80_SHA='de96961f6734ff57842ac18d46d5d07cf97ef797225d3955076f12e7c3b4720d'
Q_SHA='84def168e8939f1f429ca5ce186496cd0062371e3df99a96b7a9a222b26f5a65'
J_SHA='f934a64be93203f399ec95205bcd737769127c26015f210a3e361a188dcc5134'
EPS=1e-6

def die(x):raise RuntimeError(str(x))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for blk in iter(lambda:f.read(4<<20),b''):h.update(blk)
 return h.hexdigest()
def check_sha(p,expected,label):
 if not p.is_file():die(f'MISSING {label}: {p}')
 v=sha(p)
 if v!=expected:die(f'SHA256 mismatch {label}: {v} != {expected}')
 return v
def json_atomic(o,p):
 p.parent.mkdir(parents=True,exist_ok=True)
 t=Path(str(p)+'.part');t.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,p)
def csv_atomic(d,p,compression=False):
 p.parent.mkdir(parents=True,exist_ok=True)
 t=Path(str(p)+'.part')
 d.to_csv(t,index=False,compression='gzip' if compression else None)
 os.replace(t,p)
def locate(explicit,choices,label):
 if explicit:
  p=Path(explicit)
  if not p.is_file():die(f'Explicit {label} does not exist: {p}')
  return p
 for p in choices:
  if p.is_file():return p
 die(f'Missing {label}; looked in: '+', '.join(map(str,choices)))

def midcdf(scores,dates):
 # Frozen 164i weighted_mid_cdf, byte-independent reimplementation (exact formula).
 s=np.asarray(scores,dtype=float);dt=pd.to_datetime(pd.Series(dates),errors='raise')
 if len(s)<2 or not np.isfinite(s).all() or dt.isna().any():die('Invalid midCDF input')
 m=dt.dt.month.to_numpy(dtype=np.int16)
 n=np.bincount(m,minlength=13).astype(float);w=1.0/n[m]
 ix=np.argsort(s,kind='stable');ss=s[ix];ww=w[ix]
 cuts=np.r_[0,np.flatnonzero(np.diff(ss)!=0)+1,len(ss)]
 out=np.empty(len(ss),float);c=0.;tot=float(w.sum())
 for i,j in zip(cuts[:-1],cuts[1:]):
  mass=float(ww[i:j].sum());out[ix[i:j]]=(c+mass/2)/tot;c+=mass
 z=n[1:]/len(s);nz=z[z>0]
 stats={'n_months':int((n[1:]>0).sum()),'calendar_entropy12':float(-np.sum(nz*np.log(nz))/np.log(12)),
        'most_common_month_share':float(n[1:].max()/len(s)),
        'calendar_equal_effective_N':float(tot*tot/np.dot(w,w))}
 if not ((out>0)&(out<1)).all() or abs(c-tot)>1e-8:die('Bad midCDF')
 return out,stats

def feat(d,arm):
 kind='T40' if arm=='T40' else 'T80'
 month=pd.to_datetime(d.observation_date).dt.month.to_numpy(float)
 f=np.stack([d[f'{kind}_MONTH_EQUAL'].to_numpy(float),
  np.sin(2*np.pi*(month-.5)/12),np.cos(2*np.pi*(month-.5)/12),
  d[f'{kind}_n_months'].to_numpy(float)/12,
  d[f'{kind}_calendar_entropy12'].to_numpy(float),
  d[f'{kind}_most_common_month_share'].to_numpy(float),
  np.log1p(d[f'{kind}_calendar_equal_effective_N'].to_numpy(float))/np.log1p(80)],axis=1)
 if f.shape!=(len(d),7) or not np.isfinite(f).all():die('Invalid 164j input features')
 return f

def inputs(a,load=True):
 root=Path(a.root);here=Path(__file__).resolve().parent
 cand=locate(a.candidates,[root/'outputs'/'164o_T40_Q_group_exposure_audit_v1'/'02_candidate236_reaches.csv',here/'frozen_inputs'/'02_candidate236_reaches.csv',here/'02_candidate236_reaches.csv'], '236 frozen candidates')
 t40=locate(a.t40,[root/'code'/'global'/'05_frozen_p_hls_T40_QBLIND.csv.gz'], '166g frozen T40 optical')
 t80=locate(a.t80,[root/'outputs'/'164o3_A_incremental_T80_FP32_v1'/'05_CANDIDATE21_T80_QBLIND_FP32.csv.gz'], '164o3 candidate21 T80')
 jcontract=locate(a.jcontract,[root/'outputs'/'164j_A_fivefold_FDC_bridge_v1'/'08_FINAL_164J_FOLD_CLEAN_OOF_CONTRACT.json'], '164j frozen model contract')
 t80c=locate(a.t80_contract,[root/'outputs'/'164o3_A_incremental_T80_FP32_v1'/'08_CANDIDATE21_FREEZE_CONTRACT.json'], '164o3 T80 contract')
 for path,hashv,name in ((cand,CAND_SHA,'candidate236'),(t40,T40_SHA,'T40'),(t80,T80_SHA,'T80'),(jcontract,J_SHA,'164j contract')):
  check_sha(path,hashv,name)
 tj=json.loads(t80c.read_text(encoding='utf8'))
 if tj.get('status')!='CANDIDATE21_QBLIND_OPTICAL_FROZEN' or tj.get('optical_sha256')!=T80_SHA or tj.get('new_reaches')!=21:die('T80 contract not frozen/compatible')
 j=json.loads(jcontract.read_text(encoding='utf8'))
 if j.get('status')!='164J_FOLD_CLEAN_OOF_COMPLETE_RETROSPECTIVE' or j.get('n_fold_models')!=20:die('164j wrong training contract')
 dmodels=Path(a.models) if a.models else root/'outputs'/'164j_A_fivefold_FDC_bridge_v1'/'models'
 mp={}
 for f in range(5):
  for kind in ('T40','T80'):
   p=dmodels/f'fold{f}_{kind}_MONTH_EQUAL_hgb.joblib'
   if not p.is_file():die(f'Missing frozen 164j HGB model: {p} (NO retraining here)')
   mp[(f,kind)]=p
 if not load:return cand,t40,t80,t80c,jcontract,mp,None,None,None
 cd=pd.read_csv(cand,dtype={'reach_id':str,'final_hydro_group':str})
 a40=pd.read_csv(t40,dtype={'reach_id':str,'logical_scene_key':str})
 a80=pd.read_csv(t80,dtype={'reach_id':str,'logical_scene_key':str})
 if len(cd)!=236 or cd.reach_id.nunique()!=236 or cd.final_hydro_group.nunique()!=123:die('236 candidate identity drift')
 if not (cd['164j_164m_training_group_exposure'].astype(str).eq('NO')).all():die('Candidate trained-group exposure marker not NO')
 if not (cd['historical_166h_test_Q_exposure'].astype(str).eq('YES')).all():die('166h previous Q exposure marker missing')
 if cd.certified_untouched_independent_test.astype(str).str.lower().eq('true').any():die('Mislabelled untouched holdout')
 a40=a40[a40.reach_id.isin(cd.reach_id)].copy()
 if len(a40)!=9440 or a40.reach_id.nunique()!=236 or not a40.groupby('reach_id').size().eq(40).all():die('236 T40 optical population drift')
 if len(a80)!=1680 or a80.reach_id.nunique()!=21 or not a80.groupby('reach_id').size().eq(80).all():die('21 T80 population drift')
 if set(a80.reach_id)-set(cd.reach_id):die('21 outside group-disjoint236')
 if len(a80[a80.T40_original])!=840:die('21 original40 count incorrect')
 x=a80[a80.T40_original][['reach_id','logical_scene_key','final_hydro_fold']].merge(a40[['reach_id','logical_scene_key','final_hydro_fold']],on=['reach_id','logical_scene_key'],how='outer',indicator=True,suffixes=('_80','_40'))
 x=x[x.reach_id.isin(a80.reach_id)]
 if len(x)!=840 or not x._merge.eq('both').all() or not x.final_hydro_fold_80.eq(x.final_hydro_fold_40).all():die('21 T80 exact 40 original keys/folds mismatched')
 if a40.duplicated(['reach_id','logical_scene_key']).any() or a80.duplicated(['reach_id','logical_scene_key']).any():die('Duplicate optical keys')
 for d in (a40,a80):
  if d.groupby('reach_id').observation_date.nunique().min()!=d.groupby('reach_id').size().min():die('Repeated observation date in optical input')
  for v in ['reach_id','final_hydro_fold']:
   if not np.array_equal(d.groupby('reach_id')[v].nunique().to_numpy(),np.ones(d.reach_id.nunique())):die('Inconsistent '+v)
 return cand,t40,t80,t80c,jcontract,mp,cd,a40,a80

def create_features(d,kind):
 output=[]
 for rid,g in d.groupby('reach_id',sort=True):
  g=g.sort_values('observation_date',kind='stable').copy()
  p,stat=midcdf(g.score_aligned_primary,g.observation_date)
  g[f'{kind}_MONTH_EQUAL']=p
  for key,value in stat.items():g[f'{kind}_{key}']=value
  output.append(g)
 return pd.concat(output,ignore_index=True)

def digest_inputs(t):
 cand,t40,t80,t80c,jcontract,mp,*_=t
 return {k:sha(p) for k,p in [('candidate236',cand),('T40',t40),('T80',t80),('T80_contract',t80c),('164j_contract',jcontract)]} | {'model_sha256':{f'{fold}_{kind}':sha(p) for (fold,kind),p in mp.items()}}

def preflight(a):
 t=inputs(a);cand,t40,t80,t80c,jcontract,mp,cd,a40,a80=t
 model_sha=digest_inputs(t)
 pre={'version':VER,'status':'164P_QBLIND_PREFLIGHT_236_21_PASS','n236_reaches':236,'n236_T40_events':9440,
      'n21_reaches':21,'n21_T80_events':1680,'n21_original_T40_events':840,
      'n236_network_groups':123,'n21_network_groups':int(cd[cd.reach_id.isin(a80.reach_id)].final_hydro_group.nunique()),
      'byfold236':{str(i):int(n) for i,n in cd.final_hydro_fold.value_counts().sort_index().items()},
      'byfold21':{str(i):int(n) for i,n in a80[['reach_id','final_hydro_fold']].drop_duplicates().final_hydro_fold.value_counts().sort_index().items()},
      'inputs':model_sha,'Q_values_read':False,'model_fit':False,'EE_requests':0,
      'previous_Q_exposure':'ALL candidate236 in 166h; retrospective external-to-164j-training-groups, NOT untouched independent validation'}
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 json_atomic(pre,out/'00_164P_PREFLIGHT.json')
 print('[164p PREFLIGHT] PASS 236 T40 reaches, 21 nested T80 reaches, frozen 164j models, Q not read',flush=True)
 return t,pre

def predict(a):
 import joblib
 t,pre=preflight(a);_,_,_,_,_,mp,cd,a40,a80=t
 base40=create_features(a40,'T40')
 base80=create_features(a80,'T80')
 p40=np.full(len(base40),np.nan,float)
 p80=np.full(len(base80),np.nan,float)
 for fold in range(5):
  mod=joblib.load(mp[(fold,'T40')]); ix=np.flatnonzero(base40.final_hydro_fold.to_numpy(int)==fold)
  if getattr(mod,'n_features_in_',None)!=7:die('T40 164j checkpoint not 7-feature HGB')
  if len(ix):
   ff=feat(base40.iloc[ix],'T40');p40[ix]=np.clip(mod.predict(ff),EPS,1-EPS)
  mod80=joblib.load(mp[(fold,'T80')]);ii=np.flatnonzero(base80.final_hydro_fold.to_numpy(int)==fold)
  if getattr(mod80,'n_features_in_',None)!=7:die('T80 164j checkpoint not 7-feature HGB')
  if len(ii):p80[ii]=np.clip(mod80.predict(feat(base80.iloc[ii],'T80')),EPS,1-EPS)
  print(f'[164p FROZEN INFER] fold={fold}, T40 rows={len(ix)} T80 rows={len(ii)}',flush=True)
 if not np.isfinite(p40).all() or not np.isfinite(p80).all():die('Unfilled or NaN HGB outputs')
 base40['p_164j_HGB_T40']=p40
 base80['p_164j_HGB_T80']=p80
 common=['reach_id','logical_scene_key','final_hydro_fold','observation_date','score_aligned_primary']
 base40=base40[common+['p_hls_finite_hazen','T40_MONTH_EQUAL','T40_n_months','T40_calendar_entropy12','T40_most_common_month_share','T40_calendar_equal_effective_N','p_164j_HGB_T40']]
 base80=base80[common+['T40_original','p_hls_finite_hazen_T80','T80_MONTH_EQUAL','T80_n_months','T80_calendar_entropy12','T80_most_common_month_share','T80_calendar_equal_effective_N','p_164j_HGB_T80']]
 out=Path(a.out)
 csv_atomic(base40,out/'01_QBLIND_T40_236_frozen164j_HGB.csv.gz',True)
 csv_atomic(base80,out/'02_QBLIND_T80_21_frozen164j_HGB.csv.gz',True)
 pre_digest=sha(out/'00_164P_PREFLIGHT.json')
 contract={'version':VER,'status':'164P_QBLIND_FROZEN_P236_Q21_READY_FOR_RETROSPECTIVE_Q_EVALUATION',
           '236_T40_reaches':236,'T40_events':9440,'21_T80_reaches':21,'T80_events':1680,
           'freeze_scope':'P predictions only; Q not read; static Q not used',
           'preflight_sha256':pre_digest,'pred_T40_sha256':sha(out/'01_QBLIND_T40_236_frozen164j_HGB.csv.gz'),
           'pred_T80_sha256':sha(out/'02_QBLIND_T80_21_frozen164j_HGB.csv.gz'),
           'all_models_sha256':pre['inputs']['model_sha256'],'observed_Q_read':False,'new_model_training':False,
           'scientific_limit':'Model transfer to development-network-disjoint groups, all 236 were tested in 166h; NOT pristine external validation.'}
 json_atomic(contract,out/'03_QBLIND_PREDICTIONS_FROZEN.json')
 print('[164p QBLIND] FROZEN 236 T40 + 21 T80, NO Q READ; ready for --mode evaluate',flush=True)

def qstats(obs,pred):
 x=np.asarray(obs,float);y=np.asarray(pred,float);n=len(x)
 s=float(x.sum());mean=float(x.mean());se=float(((x-y)**2).sum());v=float(((x-mean)**2).sum())
 return {'NMAE':float(np.mean(np.abs(x-y))/mean) if mean>0 else np.nan,
         'NRMSE':float(np.sqrt(se/n)/mean) if mean>0 else np.nan,
         'NSE':float(1-se/v) if v>0 else np.nan,
         'PBIAS_pct':float(100*(y-x).sum()/s) if s>0 else np.nan,
         'abs_PBIAS_pct':float(abs(100*(y-x).sum()/s)) if s>0 else np.nan}

def qdecode(p,mu,sigma,z0):
 from scipy.special import ndtri
 p=np.asarray(p,float);mu=np.asarray(mu,float);sig=np.asarray(sigma,float);z0=np.asarray(z0,float)
 u=np.clip((np.clip(p,EPS,1-EPS)-z0)/(1-z0),EPS,1-EPS)
 return np.where(p<=z0,0.,np.power(10.,mu+sig*ndtri(u)))

def bootstrap(reach,policy,n,seed=20261019):
 rng=np.random.default_rng(seed)
 contrasts=[('T40_HGB','T40_166H_BLEND025'),('T40_HGB','T40_DIRECT')]
 if policy=='CANDIDATE21':contrasts.append(('T80_HGB','T40_HGB'))
 results=[]
 for current,baseline in contrasts:
  a=reach[reach.arm==baseline].set_index('reach_id').sort_index()
  b=reach[reach.arm==current].set_index('reach_id').sort_index().reindex(a.index)
  if len(a)!=len(b) or b.arm.isna().any():die('Paired bootstrap cohort drift')
  for metric in ('NMAE','NSE','abs_PBIAS_pct'):
   dif=(b[metric]-a[metric]).to_numpy(float);grp=a.final_hydro_group.to_numpy(str)
   ok=np.isfinite(dif);dif=dif[ok];grp=grp[ok]
   if not len(dif):continue
   clusters=np.unique(grp);listix=[np.flatnonzero(grp==g) for g in clusters]
   vals=[]
   for _ in range(n):
    sels=rng.integers(0,len(clusters),len(clusters));idx=np.concatenate([listix[k] for k in sels]);vals.append(np.median(dif[idx]))
   results.append({'cohort':policy,'comparison':f'{current}-minus-{baseline}','metric':metric,'n_reaches':len(dif),
                   'n_networks':len(clusters),'baseline_median':float(np.median(a[metric][ok])),
                   'candidate_median':float(np.median(b[metric][ok])),
                   'paired_delta_median':float(np.median(dif)),'bootstrap_median_ci_low':float(np.quantile(vals,.025)),
                   'bootstrap_median_ci_high':float(np.quantile(vals,.975)),
                   'caveat':'236 retrospective previously-Q-exposed; 21 has only 15 groups, interval exploratory'})
 return pd.DataFrame(results)

def evaluate(a):
 out=Path(a.out)
 freeze=out/'03_QBLIND_PREDICTIONS_FROZEN.json'
 if not freeze.is_file():die('FIRST --mode predict; never evaluate before frozen Q-blind p predictions')
 contract=json.loads(freeze.read_text(encoding='utf8'))
 if contract.get('status')!='164P_QBLIND_FROZEN_P236_Q21_READY_FOR_RETROSPECTIVE_Q_EVALUATION':die('Bad Qblind status')
 inp=[out/'01_QBLIND_T40_236_frozen164j_HGB.csv.gz',out/'02_QBLIND_T80_21_frozen164j_HGB.csv.gz',out/'00_164P_PREFLIGHT.json']
 for path,key in zip(inp,('pred_T40_sha256','pred_T80_sha256','preflight_sha256')):check_sha(path,contract[key],key)
 # INPUT CHECK MUST BE RECOMPUTED before opening Q, no altered model or optical input.
 t=inputs(a,load=False);fresh=digest_inputs(t)
 pre=json.loads(inp[2].read_text(encoding='utf8'))
 if pre.get('inputs')!=fresh:die('Post-freeze frozen input/model SHA drift')
 root=Path(a.root);here=Path(__file__).resolve().parent
 qpath=locate(a.q_events,[here/'frozen_inputs'/'07_allroute_event_predictions.csv.gz',here/'07_allroute_event_predictions.csv.gz',root/'code'/'global'/'07_allroute_event_predictions.csv.gz'], 'frozen 166h Q event archive')
 check_sha(qpath,Q_SHA,'166h Q events')
 print('[164p EVALUATE] Q archive FIRST OPENED NOW, AFTER Qblind predictions frozen',flush=True)
 cand=pd.read_csv(t[0],dtype={'reach_id':str,'final_hydro_group':str})
 q=pd.read_csv(qpath,dtype={'reach_id':str,'gauge_id':str,'logical_scene_key':str},low_memory=False)
 if not {'PRIMARY_N5','B_mu','B_sigma','B_z0','q_obs','p_true_long_q_fdc','qhat_LONG_DIRECT_B','qhat_BLEND025_B','p_hls_finite_hazen'}.issubset(q.columns):die('Q archive missing frozen columns')
 q=q[q.reach_id.isin(cand.reach_id)&q.PRIMARY_N5.eq(True)&q.q_obs.notna()].copy()
 q=q.merge(cand[['reach_id','final_hydro_group']],on='reach_id',validate='many_to_one')
 if len(q)!=5579 or q.reach_id.nunique()!=236 or q.final_hydro_group.nunique()!=123 or q[['reach_id','gauge_id']].drop_duplicates().shape[0]!=248:die('Group-disjoint 236 Q endpoints mismatch')
 if q.duplicated(['reach_id','gauge_id','logical_scene_key']).any():die('Duplicate Q identities')
 # Verify no group or gauge training leakage; READ ONLY keys from frozen 164j OOF index.
 trainpath=locate(a.train_oof,[root/'outputs'/'164j_A_fivefold_FDC_bridge_v1'/'01_foldclean_OOF_Q_events17024.csv.gz'], '164j training identity source')
 check_sha(trainpath,'2bfd10ade8e8b430890358d29dcd8c6cdbe62671edbb090e3b7dc2887d418422','164j OOF event-index source')
 ids=pd.read_csv(trainpath,usecols=['reach_id','gauge_id','final_hydro_group'],dtype=str)
 if set(ids.reach_id)&set(q.reach_id) or set(ids.gauge_id)&set(q.gauge_id) or set(ids.final_hydro_group)&set(q.final_hydro_group):die('DEVELOPMENT TRAIN NETWORK/GAUGE OVERLAP with candidate236')
 t40=pd.read_csv(inp[0],dtype={'reach_id':str,'logical_scene_key':str})
 t80=pd.read_csv(inp[1],dtype={'reach_id':str,'logical_scene_key':str})
 q=q.merge(t40[['reach_id','logical_scene_key','p_hls_finite_hazen','T40_MONTH_EQUAL','p_164j_HGB_T40']],on=['reach_id','logical_scene_key'],validate='many_to_one',suffixes=('','_t40'))
 if len(q)!=5579 or q.p_164j_HGB_T40.isna().any():die('Missing Q matches to T40 p')
 if not np.allclose(q.p_hls_finite_hazen,q.p_hls_finite_hazen_t40,atol=1e-12,rtol=0):die('166h T40 p != Qblind optical')
 m=t80[t80.T40_original.eq(True)][['reach_id','logical_scene_key','p_hls_finite_hazen_T80','T80_MONTH_EQUAL','p_164j_HGB_T80']]
 q=q.merge(m,on=['reach_id','logical_scene_key'],how='left',validate='many_to_one')
 if len(q)!=5579 or q.p_164j_HGB_T80.notna().sum()!=475:die('21 Q endpoints match failed')
 old=qdecode(q.p_hls_finite_hazen,q.B_mu,q.B_sigma,q.B_z0)
 if np.max(np.abs(old-q.qhat_LONG_DIRECT_B))>1e-7:die('166h original STATIC B decoder parity FAILED')
 for col,new in [('T40_HGB','p_164j_HGB_T40'),('T80_HGB','p_164j_HGB_T80')]:
  q['qhat_'+col]=np.nan
  ok=q[new].notna();q.loc[ok,'qhat_'+col]=qdecode(q.loc[ok,new],q.loc[ok,'B_mu'],q.loc[ok,'B_sigma'],q.loc[ok,'B_z0'])
 q['qhat_T40_DIRECT']=q.qhat_LONG_DIRECT_B
 q['qhat_T40_166H_BLEND025']=q.qhat_BLEND025_B
 policy={ 'GROUP236':q.copy(), 'CANDIDATE21':q[q.p_164j_HGB_T80.notna()].copy()}
 rows=[]
 for tag,x in policy.items():
  for (reach,gauge),v in x.groupby(['reach_id','gauge_id']):
   if len(v)<5:die('N5 gauge missing')
   arms=('T40_DIRECT','T40_166H_BLEND025','T40_HGB')+ (('T80_HGB',) if tag=='CANDIDATE21' else ())
   for arm in arms:
    stats=qstats(v.q_obs,v['qhat_'+arm]);rows.append({'cohort':tag,'reach_id':reach,'gauge_id':gauge,
      'final_hydro_fold':int(v.final_hydro_fold.iloc[0]),'final_hydro_group':v.final_hydro_group.iloc[0],
      'arm':arm,'n_Q':len(v),**stats})
 gauges=pd.DataFrame(rows)
 reach=gauges.groupby(['cohort','reach_id','final_hydro_fold','final_hydro_group','arm'],as_index=False)[['NMAE','NRMSE','NSE','PBIAS_pct','abs_PBIAS_pct']].mean()
 summaries=[]
 for (tag,arm),grp in reach.groupby(['cohort','arm']):
  summaries.append({'cohort':tag,'arm':arm,'reaches':len(grp),'n_groups':grp.final_hydro_group.nunique(),
   **{k+'_median':float(grp[k].median()) for k in ['NMAE','NRMSE','NSE','abs_PBIAS_pct']},
   'NSE_positive_fraction':float((grp.NSE>0).mean()),'NSE_below_neg5_fraction':float((grp.NSE< -5).mean())})
 summary=pd.DataFrame(summaries)
 boot=pd.concat([bootstrap(reach[reach.cohort==tag],tag,max(200,a.bootstrap)) for tag in policy])
 csv_atomic(q,out/'04_Q236_exact5579_paired_events.csv.gz',True)
 csv_atomic(gauges,out/'05_gauge_link_arm_metrics.csv')
 csv_atomic(reach,out/'06_reachbalanced_metrics.csv')
 csv_atomic(summary,out/'07_transfer_arm_summary.csv')
 csv_atomic(boot,out/'08_123groups_and_15groups_bootstrap.csv')
 results={'version':VER,'status':'164P_RETROSPECTIVE_TRANSFER236_AND_164Q_21_QEVAL_COMPLETE',
          'Q_endpoints236':5579,'Q_endpoints21':475,'Q236_groups':123,'Q21_groups':15,
          'group_overlap_with_164j_training':0,'gauge_overlap_with_164j_training':0,
          'Q_archive_sha256':sha(qpath),'frozen_p_SHA256':sha(freeze),
          'scope':'Prior 166h Q exposure; NOT pristine holdout; T80 pilot n21 fold4=0',
          'outputs_sha256':{p.name:sha(p) for p in [out/'04_Q236_exact5579_paired_events.csv.gz',out/'05_gauge_link_arm_metrics.csv',out/'06_reachbalanced_metrics.csv',out/'07_transfer_arm_summary.csv',out/'08_123groups_and_15groups_bootstrap.csv']}}
 json_atomic(results,out/'09_TRANSFER_Q_EVALUATION_CONTRACT.json')
 print(summary.to_string(index=False),flush=True)
 print('[164p EVALUATE] SUCCESS; 236 external-to-164j-training-groups, previously Q-exposed 166h',flush=True)

def selftest():
 s=[0.1,0.3,0.2,0.2];dates=['2021-01-01','2021-01-02','2021-06-12','2022-06-12']
 p,st=midcdf(s,dates)
 assert np.isclose(p[2],p[3]) and st['n_months']==2
 data=pd.DataFrame({'observation_date':dates,'T40_MONTH_EQUAL':p,'T40_n_months':[st['n_months']]*4,'T40_calendar_entropy12':[st['calendar_entropy12']]*4,'T40_most_common_month_share':[st['most_common_month_share']]*4,'T40_calendar_equal_effective_N':[st['calendar_equal_effective_N']]*4})
 assert feat(data,'T40').shape==(4,7)
 y=qdecode([0.3,0.7],[1.5,1.5],[0.5,0.5],[0.,0.])
 assert 0<y[0]<y[1]
 print('[164p SELFTEST] PASS; no user files/Q opened, no model fit',flush=True)

def main():
 ap=argparse.ArgumentParser(description='Frozen 164j external-to-training-groups 236 T40 / 21 T80: preflight-predict-freeze-evaluate')
 ap.add_argument('--mode',choices=['selftest','preflight','predict','evaluate'],required=True)
 ap.add_argument('--root',default=str(ROOT));ap.add_argument('--candidates');ap.add_argument('--t40');ap.add_argument('--t80');ap.add_argument('--t80-contract');ap.add_argument('--jcontract');ap.add_argument('--models');ap.add_argument('--q-events');ap.add_argument('--train-oof');ap.add_argument('--out');ap.add_argument('--bootstrap',type=int,default=1000)
 a=ap.parse_args()
 if a.out is None:a.out=str(Path(a.root)/'outputs'/'164p_frozen164j_groupout236_T40_T80_v1')
 if a.mode=='selftest':selftest()
 elif a.mode=='preflight':preflight(a)
 elif a.mode=='predict':predict(a)
 else:evaluate(a)

if __name__=='__main__':
 try:main()
 except Exception as e:
  print('[164p FATAL]',e,file=sys.stderr,flush=True);traceback.print_exc();sys.exit(2)
