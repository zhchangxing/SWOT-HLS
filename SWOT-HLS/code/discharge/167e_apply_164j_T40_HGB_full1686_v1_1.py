#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""167e: Frozen 164j T40 HGB on 166g full 40-date optical, compare 166h 1686.
Phases: preflight, infer, evaluate. ONLY read existing images-free CSVs / joblib.
Never compute percentile using Q-matched subset. Never train or tune a model.
"""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd

VERSION='167e_frozen_164j_T40_full1686_v1_1_20261019'
QA_SHA='84def168e8939f1f429ca5ce186496cd0062371e3df99a96b7a9a222b26f5a65'
OPTICAL_SHA='83fa10e280494f6b0bc045d2f43ec87afd01e874c2f5944ac684d889f79b8aa4'
REF236_SHA='a143035c8bd03f44c86af6760fb119a88ec232f47706390db1531010f01a40f3'
EPS=1e-6
KEY=['reach_id','logical_scene_key']

def die(m): raise RuntimeError(m)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def ck(p, expected, desc):
 if len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
  die('BUG: invalid embedded SHA256 for '+desc+' (must be 64 hexadecimal characters)')
 if not p.is_file():die('Missing '+desc+': '+str(p))
 got=sha(p)
 if got!=expected:die('SHA mismatch '+desc+': '+str(p)+' got='+got+' expected='+expected)
def writecsv(df,path):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=Path(str(path)+'.part')
 df.to_csv(tmp,index=False,compression='gzip' if str(path).endswith('.gz') else None)
 os.replace(tmp,path)
def writejson(d,path):
 path.parent.mkdir(parents=True,exist_ok=True)
 t=Path(str(path)+'.part');t.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,path)

def midcdf(scores,dates):
 s=np.asarray(scores,dtype=float);dt=pd.to_datetime(pd.Series(dates),errors='raise')
 if len(s)!=40 or not np.isfinite(s).all() or dt.isna().any():die('Need precisely 40 finite optical scores')
 m=dt.dt.month.to_numpy(dtype=np.int16)
 n=np.bincount(m,minlength=13).astype(float);w=1./n[m]
 ix=np.argsort(s,kind='stable');ss=s[ix];ww=w[ix]
 cuts=np.r_[0,np.flatnonzero(np.diff(ss)!=0)+1,len(ss)]
 out=np.empty(len(ss),float);c=0.;tot=float(w.sum())
 for i,j in zip(cuts[:-1],cuts[1:]):
  mass=float(ww[i:j].sum());out[ix[i:j]]=(c+mass/2)/tot;c+=mass
 z=n[1:]/len(s);nz=z[z>0]
 st={'T40_n_months':int((n[1:]>0).sum()),
 'T40_calendar_entropy12':float(-np.sum(nz*np.log(nz))/np.log(12)),
 'T40_most_common_month_share':float(n[1:].max()/len(s)),
 'T40_calendar_equal_effective_N':float(tot*tot/np.dot(w,w))}
 return out,st

def features(d):
 mo=pd.to_datetime(d.observation_date).dt.month.to_numpy(float)
 arr=np.stack([d.T40_MONTH_EQUAL.to_numpy(float),np.sin(2*np.pi*(mo-.5)/12),
 np.cos(2*np.pi*(mo-.5)/12),d.T40_n_months.to_numpy(float)/12,
 d.T40_calendar_entropy12.to_numpy(float),d.T40_most_common_month_share.to_numpy(float),
 np.log1p(d.T40_calendar_equal_effective_N.to_numpy(float))/np.log1p(80)],axis=1)
 if not np.isfinite(arr).all() or arr.shape[1]!=7:die('Bad feature matrix')
 return arr

def optical_features(d):
 if set(KEY+['final_hydro_fold','observation_date','score_aligned_primary'])-set(d):die('Missing optical fields')
 if d.duplicated(KEY).any():die('Duplicated optical scene keys')
 counts=d.groupby('reach_id').size()
 if not counts.eq(40).all():die('Each reach must contain exactly 40 dates; counts: '+str(counts.value_counts().to_dict()))
 if d.groupby('reach_id').observation_date.nunique().min()!=40:die('Repeated dates within a reach')
 if d.groupby('reach_id').final_hydro_fold.nunique().max()!=1:die('Fold changes inside a reach')
 chunks=[]
 for rid,g in d.groupby('reach_id',sort=True):
  g=g.sort_values('observation_date',kind='stable').copy()
  p,st=midcdf(g.score_aligned_primary,g.observation_date);g['T40_MONTH_EQUAL']=p
  for k,v in st.items():g[k]=v
  chunks.append(g)
 return pd.concat(chunks,ignore_index=True)

def decode(p,mu,sigma,z0):
 from scipy.special import ndtri
 p=np.clip(np.asarray(p,float),EPS,1-EPS)
 mu=np.asarray(mu,float);si=np.maximum(np.asarray(sigma,float),1e-6);z0=np.clip(np.asarray(z0,float),0,1-1e-6)
 u=np.clip((p-z0)/(1-z0),EPS,1-EPS)
 return np.where(p<=z0,0.,np.power(10.,np.clip(mu+si*ndtri(u),-30,35)))

def paths(a):
 root=Path(a.root)
 optical=Path(a.optical) if a.optical else root/'code'/'global'/'05_frozen_p_hls_T40_QBLIND.csv.gz'
 q=Path(a.q166h) if a.q166h else root/'outputs'/'166h_frozen40_Q_allroutes_v1'/'07_allroute_event_predictions.csv.gz'
 models=Path(a.models) if a.models else root/'outputs'/'164j_A_fivefold_FDC_bridge_v1'/'models'
 ref=Path(a.ref236) if a.ref236 else root/'outputs'/'164p_frozen164j_groupout236_T40_T80_v1'/'01_QBLIND_T40_236_frozen164j_HGB.csv.gz'
 out=Path(a.out) if a.out else root/'outputs'/'167e_frozen164j_T40_full1686_v1'
 return optical,q,models,ref,out

def preflight(a):
 optical,q,models,ref,out=paths(a)
 ck(optical,OPTICAL_SHA,'166g original full 73,200 T40 dates')
 ck(q,QA_SHA,'166h 39,962 frozen Q rows')
 ck(ref,REF236_SHA,'164p frozen 236 reach QBLIND predictions')
 contract=out.parent/'164j_A_fivefold_FDC_bridge_v1'/'08_FINAL_164J_FOLD_CLEAN_OOF_CONTRACT.json'
 if not contract.is_file(): die('Missing 164j training firewall contract: '+str(contract))
 c=json.loads(contract.read_text(encoding='utf8'))
 if c.get('status')!='164J_FOLD_CLEAN_OOF_COMPLETE_RETROSPECTIVE' or c.get('n_fold_models')!=20:die('Unexpected 164j model contract')
 ref_preflight=out.parent/'164p_frozen164j_groupout236_T40_T80_v1'/'00_164P_PREFLIGHT.json'
 if not ref_preflight.is_file():die('Missing 164p model SHA reference: '+str(ref_preflight))
 rcontract=json.loads(ref_preflight.read_text(encoding='utf8'))
 ms=[]
 for f in range(5):
  m=models/f'fold{f}_T40_MONTH_EQUAL_hgb.joblib'
  exp=rcontract['inputs']['model_sha256'][f'{f}_T40']
  ck(m,exp,f'164j frozen T40 HGB fold{f}')
  ms.append(m)
 report={'version':VERSION,'status':'PREFLIGHT_PASS','166g_sha':OPTICAL_SHA,'166h_sha':QA_SHA,
 '164p236_sha':REF236_SHA,'164j_training_contract':sha(contract),'model_sha':[sha(x) for x in ms],
 'models':[str(x) for x in ms],'model_training':False,'EE':False,'TIFF':False}
 writejson(report,out/'00_PREFLIGHT.json');return report

def infer(a):
 import joblib
 pre=preflight(a);optical,q,models,ref,out=paths(a)
 d=pd.read_csv(optical,dtype={'reach_id':str,'logical_scene_key':str},low_memory=False)
 if len(d)!=73200 or d.reach_id.nunique()!=1830:die('Unexpected 166g reach/date population')
 if (d.reach_id=='64271000091').any():die('Coastal reach excluded by contract')
 d=optical_features(d)
 p=np.full(len(d),np.nan)
 for f in range(5):
  ix=np.flatnonzero(d.final_hydro_fold.to_numpy(int)==f)
  if not len(ix):die('Empty held-out fold')
  mod=joblib.load(models/f'fold{f}_T40_MONTH_EQUAL_hgb.joblib')
  if getattr(mod,'n_features_in_',None)!=7:die('HGB model feature dimension drift')
  p[ix]=np.clip(mod.predict(features(d.iloc[ix])),EPS,1-EPS)
 if not np.isfinite(p).all():die('HGB prediction not finite')
 d['p_164j_HGB_T40']=p
 r=pd.read_csv(ref,dtype={'reach_id':str,'logical_scene_key':str})
 z=d.merge(r[KEY+['final_hydro_fold','p_164j_HGB_T40','T40_MONTH_EQUAL']],on=KEY,how='inner',suffixes=('','_ref'),validate='one_to_one')
 if len(z)!=9440 or z.reach_id.nunique()!=236:die('164p parity coverage failed 9440 dates: '+str(len(z)))
 if not (z.final_hydro_fold==z.final_hydro_fold_ref).all():die('164p fold mismatch')
 gaps={k:float(np.max(np.abs(z[k]-z[k+'_ref']))) for k in ('p_164j_HGB_T40','T40_MONTH_EQUAL')}
 if any(v>3e-10 for v in gaps.values()):die('164p original prediction exact-parity FAILED: '+str(gaps))
 qd=pd.read_csv(q,dtype={'reach_id':str,'logical_scene_key':str,'gauge_id':str},low_memory=False)
 if len(qd)!=39962:die('166h Q rows drift')
 qd=qd.merge(d[KEY+['final_hydro_fold','p_164j_HGB_T40','T40_MONTH_EQUAL']],on=KEY,how='left',validate='many_to_one',suffixes=('','_opt'))
 if qd.p_164j_HGB_T40.isna().any():die('Missing optical matching for Q endpoints')
 if not (qd.final_hydro_fold==qd.final_hydro_fold_opt).all():die('Fold misalignment between optical and Q events')
 qd['qhat_164j_T40_HGB_B']=decode(qd.p_164j_HGB_T40,qd.B_mu,qd.B_sigma,qd.B_z0)
 writecsv(qd,out/'01_all39962_Q_HGB_and_frozen166h.csv.gz')
 writejson({'version':VERSION,'status':'INFER_PASSED_236_PARITY','optical_reaches':1830,
 'optical_events':73200,'Q_events':len(qd),'164p_reference_reaches':236,
 '164p_reference_events':len(z),'164p_parity_max_abs':gaps,'Q_output_sha':sha(out/'01_all39962_Q_HGB_and_frozen166h.csv.gz'),
 'Q_not_used_as_features':True,'model_retrained':False},out/'02_INFER_CONTRACT.json')
 print('[167e INFER] PASS; 236 frozen parity',gaps,'Q rows',len(qd),flush=True)

def summarise(d):
 records=[]
 for (rid,gg),g in d.groupby(['reach_id','gauge_id'],sort=False):
  y=g.q_obs.to_numpy(float);ref=g.qhat_BLEND025_B.to_numpy(float);pred=g.qhat_164j_T40_HGB_B.to_numpy(float)
  if not np.isfinite(y).all() or (y<0).any():die('Invalid observed Q')
  avg=np.mean(y);var=np.mean((y-avg)**2)
  z={'reach_id':rid,'gauge_id':gg,'fold':int(g.final_hydro_fold.iloc[0]),'n':len(g)}
  for name,x in (('old',ref),('new',pred)):
   z[name+'_NMAE']=float(np.mean(np.abs(x-y))/avg) if avg>0 else float('nan')
   z[name+'_NRMSE']=float(np.sqrt(np.mean((x-y)**2))/avg) if avg>0 else float('nan')
   z[name+'_NSE']=float(1-np.mean((x-y)**2)/var) if var>0 else float('nan')
   z[name+'_PBIAS']=float(100*np.sum(x-y)/np.sum(y)) if np.sum(y)>0 else float('nan')
  records.append(z)
 g=pd.DataFrame(records)
 r=g.groupby(['reach_id','fold'],as_index=False).agg(n_gauges=('gauge_id','nunique'),n_events=('n','sum'),**{k:(k,'mean') for k in g.columns if k.startswith(('old_','new_'))})
 for k in ('NMAE','NRMSE','NSE'):
  r['delta_'+k]=r['new_'+k]-r['old_'+k]
 for side in ('old','new'):
  r[side+'_abs_PBIAS']=r[side+'_PBIAS'].abs()
 r['delta_abs_PBIAS']=r['new_abs_PBIAS']-r['old_abs_PBIAS']
 return g,r

def evaluate(a):
 optical,q,models,ref,out=paths(a)
 contract=out/'02_INFER_CONTRACT.json';csv=out/'01_all39962_Q_HGB_and_frozen166h.csv.gz'
 if not contract.is_file() or not csv.is_file():die('Run --mode infer first')
 cc=json.loads(contract.read_text(encoding='utf8'))
 ck(csv,cc['Q_output_sha'],'inference freeze')
 d=pd.read_csv(csv,dtype={'reach_id':str,'gauge_id':str,'logical_scene_key':str},low_memory=False)
 d=d[d.PRIMARY_N5.astype(bool)].copy()
 if len(d)!=39533 or d.reach_id.nunique()!=1686:die('PRIMARY population mismatch')
 gauges,reaches=summarise(d)
 writecsv(gauges,out/'03_gauge1753_paired.csv');writecsv(reaches,out/'04_reach1686_paired.csv')
 agg=lambda x:{m:float(np.nanmedian(x[m])) for m in ('old_NMAE','new_NMAE','old_NRMSE','new_NRMSE','old_NSE','new_NSE','old_PBIAS','new_PBIAS','old_abs_PBIAS','new_abs_PBIAS','delta_NMAE','delta_NRMSE','delta_NSE','delta_abs_PBIAS')}
 rows=[]
 for f,g in [('ALL',reaches)]+[(int(f),v) for f,v in reaches.groupby('fold')]:
  rows.append({'fold':f,'reaches':len(g),'events':int(g.n_events.sum()),**agg(g)})
 writecsv(pd.DataFrame(rows),out/'05_fivefold_and_overall_metrics.csv')
 writejson({'version':VERSION,'status':'FULL1686_RETROSPECTIVE_PAIRED_EVALUATION','reaches':len(reaches),
 'gauges':gauges.gauge_id.nunique(),'event_rows':len(d),
 'warning':'Models tuned/inspected on intersecting historical populations: retrospective OOF, not a fresh external test; NOT network bootstrap until complete reach->network group mapping verified.',
 'summaries':rows,'score_direction':{'NMAE':'lower','NRMSE':'lower','NSE':'higher','abs_PBIAS':'lower'}},out/'06_EVALUATION_CONTRACT.json')
 print('[167e EVAL] DONE',pd.DataFrame(rows).to_string(index=False),flush=True)

def selftest():
 assert len(OPTICAL_SHA)==len(QA_SHA)==len(REF236_SHA)==64, 'SHA256 constant must contain 64 chars'
 assert EPS==1e-6, '164j/164p frozen decoder uses EPS=1e-6'
 t=pd.date_range('2020-01-01',periods=40);s=np.arange(40,dtype=float)
 p,st=midcdf(s,t);assert len(p)==40 and np.all((p>0)&(p<1))
 print('[167e SELFTEST] PASS',flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['selftest','preflight','infer','evaluate','all'],required=True)
 p.add_argument('--root',default=str(Path(__file__).resolve().parents[2]));p.add_argument('--optical');p.add_argument('--q166h');p.add_argument('--models');p.add_argument('--ref236');p.add_argument('--out')
 a=p.parse_args()
 if a.mode=='selftest':selftest()
 if a.mode=='preflight':preflight(a);print('[167e PREFLIGHT] PASS',flush=True)
 if a.mode in ('infer','all'):infer(a)
 if a.mode in ('evaluate','all'):evaluate(a)
if __name__=='__main__':main()
