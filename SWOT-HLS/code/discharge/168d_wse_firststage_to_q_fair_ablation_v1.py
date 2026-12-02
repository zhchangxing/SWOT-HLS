#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""168d — frozen TWO-HEAD WSE first-stage audit and fold-held-out Q ablation.

Research question: On identical, frozen held-out river networks, do optical WSE
ranking scores or optical normalized-WSE predictions yield better discharge?

Modes:
  selftest       Pure synthetic numeric tests, no model, Q, or TIFF.
  preflight      Frozen SHA, split, Q/static contract and source validation.
  wse-pilot      25 predetermined WSE OOF reaches, true WSE accuracy diagnostics.
  q-pilot        25 predetermined Q reaches, real T40 images; first-head parity.
  pilot-report  Inspect paired first-head parity and first-stage WSE accuracy.
  wse-full       All 1,779 T>=20 WSE OOF reaches (requires --allow-full).
  q-full         All 1,686 Q primary reaches (requires --allow-full).
  compare-full   Four matched stage-representation Q methods, fold-held-out.

No WSE neural-network training, no new optical scenes, no Earth Engine. The
Q percentile calibration in compare-full fits NEW TRAIN-FOLD-ONLY HGBR models;
held-out Q records never enter its fitting/feature transforms. All models and
input sources are immutable. Existing frozen Q predictions are not replaced.

IMPORTANT:
  - rank head output is an arbitrary score, not WSE metres;
  - sigmoid(aux head) is a *dimensionless* within-selected-sequence min–max
    WSE target, not WSE [m] or a discharge percentile;
  - aux numerical values are directly used as a calibrated state feature only
    after training-fold percentile mapping; never treat them as FDC p directly;
  - the comparison is between two OUTPUT REPRESENTATIONS of ONE SHARED trained
    CNN–Transformer, not two separately optimized architectures;
  - WSE-stage OOF (SWOT dates) and Q-stage T40 (historical dates) have different
    populations. Do not falsely join them as if they share WSE/Q date labels.

C-machine PowerShell:
 $py='python'
 $s='<PROJECT_ROOT>\\code\\global\\168d_wse_firststage_to_q_fair_ablation_v1.py'
 & $py -u $s --mode selftest
 & $py -u $s --mode preflight
 & $py -u $s --mode wse-pilot
 & $py -u $s --mode q-pilot
 & $py -u $s --mode pilot-report
 After checking pilots, explicitly authorize full frozen inference:
 & $py -u $s --mode wse-full --allow-full
 & $py -u $s --mode q-full --allow-full
 & $py -u $s --mode compare-full
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, warnings
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd

VERSION='168d_frozen_wse_first_stage_vs_Q_representation_v1_20261109'
ROOT=Path(__file__).resolve().parents[2]
SHA={
 't40':'d9ee52e113a9d541b3ce421db627f1a3a3ea6ca181df25d37a0eb8d34247c5e4',
 'rank':'83fa10e280494f6b0bc045d2f43ec87afd01e874c2f5944ac684d889f79b8aa4',
 'model':'c1ba7c1fb7aecab2e58a6abb287b4cb3a3927f7d715d51667d749e142b9004c3',
 'ck':{0:'e0ef08826f2cde253d48480e4f3c7569c48eed6f5b850f43bf6b95fa8678857b',
       1:'b58cbdb4752a3928a9eb6e8f2fdd7fd0ad57450e35ad1c87214762399f5c5439',
       2:'08356dd1ac96d50ec6201fa94fbaafc6ee98a397a7f49728f82aea35eb6ed6c7',
       3:'546ddbc5bcc8f0e6d861ec35a53a70ce0d13e0a325b660aaee3b111eb6bd110c',
       4:'cc306a0320cb277e5cc0d305df2d84505a05ba8d09ebf7f7869d93089ff75ce1'},
 'norm':{0:'a47132650e56464e4d72ba9217c1c77c052b44332f59d0d52b7810f3e2c50e42',
         1:'73483e6d686609ba852ff31ffffbbc0a68f6a2541e6badf0c4f7d2beaa053f84',
         2:'3f4e6540a8d8ad98783a21ab345314e84808fe526bbf48401ee9def11d31b814',
         3:'afa93176bb8f8dcb7c2994a36cadb7f9d35647c137a1f86b7debf928caf5398f',
         4:'e507dcae33d1a3fcce49ea1cc218115d832221cb7435e55a2777a406eebcf546'}}


def die(msg): raise RuntimeError(str(msg))
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for blk in iter(lambda:f.read(4<<20),b''):h.update(blk)
 return h.hexdigest()
def normid(v):
 s=str(v).strip()
 return s[:-2] if s.endswith('.0') and s[:-2].isdigit() else s
def writejson(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf8')
 os.replace(tmp,p)
def writecsv(p,df):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp')
 # gzip in output name must be the explicit compression method for temp files.
 df.to_csv(tmp,index=False,compression='gzip' if p.name.endswith('.gz') else None)
 os.replace(tmp,p)
def readcsv(p,**kwargs):return pd.read_csv(p,low_memory=False,**kwargs)
def choose(root,explicit,paths,label,sha=None):
 cand=([explicit] if explicit else [root/x for x in paths]);cand=[Path(p) for p in cand]
 for p in cand:
  if p.is_file() and (sha is None or digest(p)==sha):return p
 die(f'Missing or changed {label}. Checked: '+repr([str(p) for p in cand]))
def mapwin(v,root):
 s=str(v).replace('/','\\'); low=s.lower(); token='\\swot\\'
 if token in low:
  tail=PureWindowsPath(s[low.index(token)+len(token):]).parts
  if '..' in tail:die('Unsafe model/source file path')
  return root.joinpath(*tail)
 return Path(s)

def rank_fraction(v):
 from scipy.stats import rankdata
 v=np.asarray(v,float)
 return (rankdata(v,method='average')-.5)/len(v)  # Hazen percentile, nonzero

def rank01(v):
 from scipy.stats import rankdata
 v=np.asarray(v,float)
 return (rankdata(v,method='average')-1)/max(1,len(v)-1)

def rho(x,y):
 from scipy.stats import spearmanr
 x=np.asarray(x,float);y=np.asarray(y,float)
 if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:return float('nan')
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  z=float(spearmanr(x,y).statistic)
 return z if np.isfinite(z) else float('nan')

def pairacc(pred,truth):
 pred=np.asarray(pred,float);truth=np.asarray(truth,float)
 dt=truth[:,None]-truth[None,:];dp=pred[:,None]-pred[None,:]
 ut=np.triu(np.ones(dt.shape,dtype=bool),1)&(abs(dt)>1e-9)
 if not ut.any():return float('nan')
 return float(np.mean((dt[ut]*dp[ut])>0)+.5*np.mean(dp[ut]==0))

def selected_ids(ids,n):
 ids=sorted(set(map(str,ids)))
 if n is None:return ids
 if n<1 or n>len(ids):die('Invalid pilot sample size')
 return [ids[k] for k in np.linspace(0,len(ids)-1,n,dtype=int)]

def robust_fit(x,y):
 """162d3/166g positive Theil–Sen on 20 shared optical dates."""
 x=np.asarray(x,float);y=np.asarray(y,float)
 if len(x)!=20 or len(y)!=20 or not np.isfinite(x).all() or not np.isfinite(y).all():die('Bad shared20 anchor')
 iqr=lambda t:float(np.percentile(t,75)-np.percentile(t,25))
 ix=iqr(x);iy=iqr(y)
 if min(ix,iy)<=1e-7:die('Degenerate overlap interquartile range')
 dx=x[:,None]-x[None,:];dy=y[:,None]-y[None,:]
 ok=np.triu(np.ones(dx.shape,bool),1)&(np.abs(dx)>=max(1e-7,.1*ix))
 slopes=(dy[ok]/dx[ok]); slopes=slopes[np.isfinite(slopes)]
 if len(slopes)<10:die('Too few robust slope pairs')
 s=float(np.median(slopes))
 if not np.isfinite(s) or s<=0:die('Non-positive rank bridge')
 return s,float(np.median(y-s*x))

def stitch(v0,v1):
 v0=np.asarray(v0,float);v1=np.asarray(v1,float)
 if v0.shape!=(30,) or v1.shape!=(30,):die('Bad window length')
 s,b=robust_fit(v1[:20],v0[10:30]);u=s*v1+b
 v=np.empty(40,float);v[:10]=v0[:10];v[10:30]=.5*(v0[10:30]+u[:20]);v[30:]=u[20:]
 return v,s,b

def readimg(path,mean,std):
 import rasterio
 from rasterio.windows import Window
 with rasterio.open(path) as ds:
  if (ds.width,ds.height,ds.count)!=(160,160,7):die(f'Source160 7-band TIFF expected: {path}')
  a=ds.read(indexes=[1,2,3,4,5,6],window=Window(16,16,128,128)).astype(np.float32,copy=False)
  nd=ds.nodata
 ok=np.isfinite(a).all(0)
 if nd is not None and np.isfinite(nd):ok&=(a!=float(nd)).all(0)
 if (~ok).mean()>.01+1e-12:die(f'Invalid centre128 fraction>1%: {path}')
 b=(a-mean[:,None,None])/std[:,None,None]
 if (~ok).any():b[:,~ok]=0
 if not np.isfinite(b).all():die(f'Nonfinite HLS normalized tensor: {path}')
 return b.astype(np.float32,copy=False)

def loadmodel(code,ck,device):
 import torch
 name='frozen_168d_'+SHA['model'][:16]
 if name in sys.modules:mod=sys.modules[name]
 else:
  spec=importlib.util.spec_from_file_location(name,code)
  if spec is None or spec.loader is None:die('Original model import failed')
  mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
  try:spec.loader.exec_module(mod)
  except Exception:
   sys.modules.pop(name,None);raise
 model=mod.build_model('s1_scratch_context')
 try:obj=torch.load(ck,map_location='cpu',weights_only=True)
 except Exception:obj=torch.load(ck,map_location='cpu',weights_only=False)
 if 'model_state_dict' not in obj:die('Frozen model_state_dict absent')
 model.load_state_dict(obj['model_state_dict'],strict=True)
 return model.to(device).eval()

def predict(model,x,device):
 import torch
 n=x.shape[0]
 if not 2<=n<=30:die('Sequence length outside 2..30')
 batch=torch.from_numpy(x).unsqueeze(0).to(device)
 mask=torch.ones((1,n),dtype=torch.bool,device=device)
 with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
  ans=model(batch,mask)
 if not isinstance(ans,(tuple,list)) or len(ans)!=2:die('Frozen model not two-head')
 a,b=ans
 if tuple(a.shape)!=(1,n) or tuple(b.shape)!=(1,n):die('Wrong two-head forward shape')
 raw=a.float().cpu().numpy().reshape(-1).astype(float)
 aux=torch.sigmoid(b.float()).cpu().numpy().reshape(-1).astype(float)
 if not np.isfinite(raw).all() or not np.isfinite(aux).all():die('Nonfinite model output')
 return raw,aux

def standardize(x):
 x=np.asarray(x,float);r=float(x.max()-x.min())
 if not np.isfinite(x).all() or r<=1e-8:return np.full_like(x,.5)
 return (x-x.min())/r


def preflight(a,include_wse=True):
 root=a.root;out=a.out or root/'outputs'/'168d_wse_firststage_Q_fair_ablation_v1'
 out.mkdir(parents=True,exist_ok=True)
 manifest=choose(root,a.t40,['code/global/01_exact_existing_T40_scenes.csv.gz'], '166g T40',SHA['t40'])
 rank=choose(root,a.rank,['code/global/05_frozen_p_hls_T40_QBLIND.csv.gz'], '166g rank',SHA['rank'])
 q=choose(root,a.q,['code/global/01_all39962_Q_HGB_and_frozen166h.csv.gz',
                  'outputs/167e_frozen164j_T40_full1686_v1/01_all39962_Q_HGB_and_frozen166h.csv.gz'], 'frozen Q')
 modelcode=choose(root,a.model_code,['code/22_train_s1_rank_amp_twohead_v1_1.py'], 'historical 22 model',SHA['model'])
 fmap=choose(root,a.fold_map,['outputs/final_wse_hydro5fold_scope_clean_oof_v1/04_fold_checkpoint_map_scope_clean.csv'],'five fold checkpoint map')
 wse_pred=choose(root,a.wse_oof,['outputs/final_wse_hydro5fold_scope_clean_oof_v1/01_oof_predictions_scope_clean.csv.gz'], '161g5 WSE OOF') if include_wse else None
 wse_idx=choose(root,a.wse_index,['outputs/final_shared_hydro5fold_scope_clean_v1/02_WSE2133_event_fold_index.csv.gz'], '161g5 WSE event index') if include_wse else None
 print('[SHA] 166g T40 manifest/rank and historical model verified')
 f=readcsv(fmap)
 if set(map(int,f.final_hydro_fold))!=set(range(5)) or len(f)!=5:die('Not five model folds')
 assets={}
 for row in f.itertuples(index=False):
  fold=int(row.final_hydro_fold)
  ck=mapwin(row.checkpoint,root);nm=mapwin(row.normalization,root)
  if not ck.is_file() or not nm.is_file():die(f'Missing fold model assets {fold}: {ck} {nm}')
  if digest(ck)!=SHA['ck'][fold] or digest(nm)!=SHA['norm'][fold]:die(f'Checkpoint/norm SHA mismatch fold {fold}')
  n=json.loads(nm.read_text(encoding='utf8'))
  mu=np.asarray(n['mean'],np.float32);sd=np.asarray(n['std'],np.float32)
  if mu.shape!=(6,) or sd.shape!=(6,) or np.any(sd<=0) or not np.isfinite(mu).all():die('Invalid fold normalization')
  assets[fold]=(ck,mu,sd)
 T=readcsv(manifest,dtype={'reach_id':str,'logical_scene_key':str})
 R=readcsv(rank,dtype={'reach_id':str,'logical_scene_key':str})
 Q=readcsv(q,dtype={'reach_id':str,'logical_scene_key':str,'gauge_id':str})
 for z in (T,R,Q):z['reach_id']=z.reach_id.map(normid)
 if len(T)!=73200 or len(R)!=73200 or T.reach_id.nunique()!=1830 or R.reach_id.nunique()!=1830:die('Not frozen 1830x40 T40')
 if len(Q)!=39962:die('Q complete 39,962 required')
 if T.duplicated(['reach_id','logical_scene_key']).any() or R.duplicated(['reach_id','logical_scene_key']).any():die('Duplicate T40 scenes')
 if not T.groupby('reach_id').scene_order0.nunique().eq(40).all():die('Incomplete T40 optical sequences')
 need={'reach_id','logical_scene_key','scene_order0','final_hydro_fold','score_aligned_primary','rank01_40date','p_hls_finite_hazen'}
 if need-set(R):die('Frozen rank columns missing '+str(need-set(R)))
 t=T.merge(R[list(need)],on=['reach_id','logical_scene_key'],validate='one_to_one',suffixes=('','_rank'),indicator=True)
 if len(t)!=73200 or not t._merge.eq('both').all():die('Original 166g manifest-score join failed')
 if not t.scene_order0.eq(t.scene_order0_rank).all() or not t.final_hydro_fold.eq(t.final_hydro_fold_rank).all():die('Frozen T40 fold/date order mismatch')
 t=t.drop(columns=['_merge','scene_order0_rank','final_hydro_fold_rank'])
 qpri=Q.loc[Q.PRIMARY_N5.astype(bool)].copy()
 if len(qpri)!=39533 or qpri.reach_id.nunique()!=1686:die('Frozen Q PRIMARY population mismatch')
 if (qpri.q_obs<0).any() or not np.isfinite(qpri.q_obs.to_numpy(float)).all():die('Q observations invalid')
 joined=qpri.merge(t[['reach_id','logical_scene_key','final_hydro_fold','p_hls_finite_hazen']],
                    on=['reach_id','logical_scene_key'],how='left',validate='many_to_one',suffixes=('','_t40'),indicator=True)
 if len(joined)!=39533 or not joined._merge.eq('both').all():die('Q event to T40 missing')
 if not joined.final_hydro_fold.eq(joined.final_hydro_fold_t40).all():die('Q T40 fold mismatch')
 if not np.allclose(joined.p_hls_finite_hazen,joined.p_hls_finite_hazen_t40,atol=1e-10,rtol=0):die('Q T40 rank percentile mismatch')
 joined=joined.drop(columns=['_merge','final_hydro_fold_t40','p_hls_finite_hazen_t40'])
 wse=None
 if include_wse:
  oo=readcsv(wse_pred,dtype={'reach_id':str,'swot_event_key':str})
  si=readcsv(wse_idx,dtype={'reach_id':str,'swot_event_key':str})
  for z in (oo,si):z['reach_id']=z.reach_id.map(normid)
  if len(oo)!=51779 or oo.reach_id.nunique()!=2133:die('WSE OOF events not 51,779/2,133')
  if len(si)!=53772 or si.reach_id.nunique()!=2133:die('WSE index not 53,772/2,133')
  if oo.swot_event_key.duplicated().any() or si.swot_event_key.duplicated().any():die('Duplicate WSE event key')
  req={'swot_event_key','reach_id','scope_clean_raw_rank_score','scope_clean_label_rank_pct','final_hydro_fold'}
  if req-set(oo):die('OOF missing '+repr(req-set(oo)))
  cols=['swot_event_key','reach_id','final_hydro_fold','sequence_index_time_0based',
        'group_wse_median_m_noice','model_local_source160_path','local_tif_path','final_hydro_group']
  miss=set(cols)-set(si)
  if miss:die('WSE index missing '+repr(miss))
  wse=oo.merge(si[cols],on='swot_event_key',how='left',validate='one_to_one',suffixes=('','_index'),indicator=True)
  if len(wse)!=51779 or not wse._merge.eq('both').all():die('WSE OOF event index join incomplete')
  if not wse.reach_id.eq(wse.reach_id_index).all() or not wse.final_hydro_fold.eq(wse.final_hydro_fold_index).all():die('WSE OOF site/fold join mismatch')
  # Important 161g5 caveat: OOF legacy metadata may be partially NULL
  # for folds 1..4; ALWAYS take physical/geometry/path fields from the
  # original complete frozen index, never from OOF legacy columns.
  for col in ('sequence_index_time_0based','group_wse_median_m_noice',
              'model_local_source160_path','local_tif_path','final_hydro_group'):
   idxcol=col+'_index'
   if idxcol in wse:
    wse[col]=wse[idxcol]
    wse=wse.drop(columns=[idxcol])
  wse=wse.drop(columns=['_merge','reach_id_index','final_hydro_fold_index'])
  if wse.final_hydro_group.isna().any():die('WSE hydrologic-network group unavailable in original index')
  if not np.isfinite(wse.group_wse_median_m_noice.to_numpy(float)).all():die('Nonfinite actual WSE')
  if not wse.groupby('reach_id').size().between(18,30).all():die('WSE OOF evaluated sequence 18..30 required')
 text=modelcode.read_text(encoding='utf8')
 sem=['amp_selected = ((selected_wse - wse_min) / wse_range)',
      'amplitude_logit = self.amplitude_head(h).squeeze(-1)',
      'pred_amp = torch.sigmoid(amplitude_logits)']
 if any(z not in text for z in sem):die('Unexpected source: auxiliary output semantics changed')
 contract={'version':VERSION,'status':'FROZEN_INPUTS_CHECKED','reaches_T40':1830,
          'T40_scenes':73200,'Q_primary_reaches':1686,'Q_primary_events':39533,
          'WSE_OOF_reaches':2133 if include_wse else None,'WSE_OOF_events':51779 if include_wse else None,
          'frozen_manifest_sha256':digest(manifest),'frozen_rank_sha256':digest(rank),
          'model_source_sha256':digest(modelcode),'q_input_sha256':digest(q),
          'WSE_OOF_input_sha256':digest(wse_pred) if include_wse else None,
          'WSE_index_sha256':digest(wse_idx) if include_wse else None,
          'fold_model_shas':{str(k):digest(v[0]) for k,v in assets.items()},
          'fold_map':str(fmap),
          'source_paths':{k:str(v) for k,v in {'manifest':manifest,'rank':rank,'q':q,'wse_oof':wse_pred,'wse_index':wse_idx}.items()},
          'Q_firststage_output_is_metres':False,'Q_labels_used_to_select_images':False,
          'EE_requests':0,'WSE_model_training':False}
 writejson(out/'00_preflight_contract.json',contract)
 print('[PREFLIGHT PASS] 2133 WSE OOF, 1779 T20 subset; 1686 Q reaches and 39533 gauge-linked event rows')
 return out,t,joined,wse,assets,modelcode,contract


def cuda():
 import torch
 if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():die('C-machine A100 with BF16 CUDA required')
 return torch.device('cuda')

def wse_stage(a,full):
 out,t,Q,W,assets,modelcode,pre=preflight(a)
 device=cuda(); import torch
 wse= W.groupby('reach_id',sort=False).filter(lambda z:len(z)>=a.min_wse_t).copy()
 if a.min_wse_t==20 and wse.reach_id.nunique()!=1779:die('T20 WSE evaluation population must be 1779 reaches')
 chosen={}
 for fold in range(5):
  ids=wse.loc[wse.final_hydro_fold.eq(fold),'reach_id'].unique()
  chosen[fold]=selected_ids(ids,None if full else a.pilot_per_fold)
 summary=[]; sites=[]
 for fold in range(5):
  ck,mean,std=assets[fold];model=loadmodel(modelcode,ck,device)
  for j,rid in enumerate(chosen[fold]):
   cache=out/'wse_firststage'/f'{rid}_fold{fold}.csv.gz'
   if cache.exists():
    r=readcsv(cache,dtype={'reach_id':str,'swot_event_key':str})
    if len(r)<a.min_wse_t or r.reach_id.nunique()!=1:die('Bad cached WSE stage '+str(cache))
   else:
    g=wse.loc[wse.reach_id.eq(rid)].sort_values(['sequence_index_time_0based','swot_event_key']).reset_index(drop=True)
    if len(g)>30:die('WSE model input >30')
    paths=[mapwin(v,a.root) for v in g.model_local_source160_path]
    for i,p in enumerate(paths):
     if not p.is_file():
      p2=mapwin(g.local_tif_path.iloc[i],a.root)
      if not p2.is_file():die('WSE historical TIFF missing '+str(p))
      paths[i]=p2
    x=np.stack([readimg(p,mean,std) for p in paths]);raw,aux=predict(model,x,device)
    H=g.group_wse_median_m_noice.to_numpy(float)
    if H.max()-H.min()<=1e-6:die('WSE OOF amplitude target degenerate')
    r=g[['reach_id','swot_event_key','final_hydro_fold','final_hydro_group']].copy()
    r['h_true_m']=H; r['h_true_norm']=(H-H.min())/(H.max()-H.min())
    r['rank_head_score']=raw;r['aux_head_shape']=aux
    r['frozen_rank_head_score']=g.scope_clean_raw_rank_score.to_numpy(float)
    r['true_wse_rank_pct']=g.scope_clean_label_rank_pct.to_numpy(float)
    writecsv(cache,r)
   Hr=r.h_true_norm.to_numpy(float);Ar=r.aux_head_shape.to_numpy(float)
   rr=r.rank_head_score.to_numpy(float);fr=r.frozen_rank_head_score.to_numpy(float)
   summary.append({'reach_id':rid,'final_hydro_fold':fold,'final_hydro_group':str(r.final_hydro_group.iloc[0]),'n_events':len(r),
    'rank_head_wse_spearman':rho(rr,r.h_true_m),
    'rank_head_WSE_pairacc':pairacc(rr,r.h_true_m),
    'aux_head_wse_spearman':rho(Ar,r.h_true_m),
    'aux_head_WSE_pairacc':pairacc(Ar,r.h_true_m),
    'aux_normalized_wse_MAE':float(np.mean(abs(Ar-Hr))),
    'aux_normalized_wse_RMSE':float(np.sqrt(np.mean((Ar-Hr)**2))),
    'aux_normalized_wse_bias':float(np.mean(Ar-Hr)),
    'rank_replay_vs_original_spearman':rho(rr,fr),
    'frozen_rank_wse_spearman':rho(fr,r.h_true_m)})
   if full and (j+1)%50==0:print('[WSE]',fold,j+1,'/',len(chosen[fold]),flush=True)
  del model;torch.cuda.empty_cache()
 s=pd.DataFrame(summary)
 name='02_wse_firststage_full_site_metrics.csv' if full else '01_wse_firststage_pilot_site_metrics.csv'
 writecsv(out/name,s)
 foldtab=s.groupby('final_hydro_fold',as_index=False).agg(n_reaches=('reach_id','size'),
  median_rank_WSE_spearman=('rank_head_wse_spearman','median'),
  median_aux_WSE_spearman=('aux_head_wse_spearman','median'),
  median_rank_WSE_pairacc=('rank_head_WSE_pairacc','median'),
  median_aux_WSE_pairacc=('aux_head_WSE_pairacc','median'),
  median_aux_normalized_MAE=('aux_normalized_wse_MAE','median'),
  median_rank_replay=('rank_replay_vs_original_spearman','median'))
 writecsv(out/('03_wse_firststage_by_fold_FULL.csv' if full else '01b_wse_firststage_by_fold_PILOT.csv'),foldtab)
 if full:
  if s.final_hydro_group.isna().any() or s.final_hydro_group.eq('').any():die('Missing WSE hydro group')
  n=s.final_hydro_group.nunique()
  if n!=390:die(f'Expected 390 independent T20 WSE river groups, found {n}')
  d=s.assign(delta_spearman=s.rank_head_wse_spearman-s.aux_head_wse_spearman)
  group_vals=[float(z.delta_spearman.mean()) for _,z in d.groupby('final_hydro_group')]
  rng=np.random.default_rng(20261109);bs=[];v=np.asarray(group_vals,float)
  for _ in range(2000):bs.append(float(v[rng.integers(0,len(v),len(v))].mean()))
  lo,hi=np.percentile(bs,[2.5,97.5])
  writejson(out/'03_wse_firststage_390network_bootstrap.json',{
    'status':'FULL390_GROUP_NETWORK_BOOTSTRAP','n_networks':n,
    'metric':'mean over networks of (rank head Spearman minus auxiliary head Spearman)',
    'network_equal_mean_delta':float(v.mean()),'CI95_lower':float(lo),'CI95_upper':float(hi),
    'bootstrap_draws':2000,'seed':20261109})
 finite=s[['rank_head_wse_spearman','aux_head_wse_spearman','aux_normalized_wse_MAE','rank_replay_vs_original_spearman']].notna().all(1)
 status='WSE_FULL_COMPLETE' if full else 'WSE_PILOT_COMPLETE'
 contract={'version':VERSION,'status':status,'n_reaches':len(s),
  'n_evaluated':int(finite.sum()),'sum_events':int(s.n_events.sum()),
  'median_rank_WSE_spearman':float(s.rank_head_wse_spearman.median()),
  'median_aux_WSE_spearman':float(s.aux_head_wse_spearman.median()),
  'median_aux_normalized_MAE':float(s.aux_normalized_wse_MAE.median()),
  'median_rank_WSE_pairacc':float(s.rank_head_WSE_pairacc.median()),
  'median_aux_WSE_pairacc':float(s.aux_head_WSE_pairacc.median()),
  'median_rank_replay_spearman':float(s.rank_replay_vs_original_spearman.median()),
  'min_rank_replay_spearman':float(s.rank_replay_vs_original_spearman.min()),
  'WSE_labels_used_only_for_evaluation':True,'gauge_Q_read_by_neural_network':False,
  'model_training':False}
 writejson(out/('02_wse_full_contract.json' if full else '01_wse_pilot_contract.json'),contract)
 print('[WSE RESULT]',status,json.dumps({k:contract[k] for k in ('n_reaches','median_rank_WSE_spearman','median_aux_WSE_spearman','median_aux_normalized_MAE','median_rank_replay_spearman')},ensure_ascii=False))
 if not full and (s.rank_replay_vs_original_spearman.median()<.995 or s.rank_replay_vs_original_spearman.min()<.95):
  print('[WARN] WSE rank replay deviates from frozen; investigate before full-scale interpretation')


def q_stage(a,full):
 out,T,Q,W,assets,modelcode,pre=preflight(a,include_wse=False)
 device=cuda();import torch
 chosen={}
 for fold in range(5):
  ids=Q.loc[Q.final_hydro_fold.eq(fold),'reach_id'].unique()
  chosen[fold]=selected_ids(ids,None if full else a.pilot_per_fold)
 srows=[]
 for fold in range(5):
  ck,mean,std=assets[fold];model=loadmodel(modelcode,ck,device)
  for j,rid in enumerate(chosen[fold]):
   cache=out/'q_head_export'/f'{rid}_fold{fold}.csv.gz'
   if cache.exists():
    v=readcsv(cache,dtype={'reach_id':str,'logical_scene_key':str})
    if len(v)!=40 or v.reach_id.nunique()!=1 or 'aux_head_shape' not in v:die('Bad cached Q head export: '+str(cache))
   else:
    g=T.loc[T.reach_id.eq(rid)].sort_values('scene_order0').reset_index(drop=True)
    if len(g)!=40 or g.scene_order0.tolist()!=list(range(40)):die('Frozen T40 order corrupt: '+rid)
    src=[Path(str(z)) for z in g.C_native_source160_path]
    if any(not z.is_file() for z in src):die('Missing frozen historical TIFF: '+str(next(z for z in src if not z.is_file())))
    x=np.stack([readimg(p,mean,std) for p in src])
    rank=[];amp=[]
    for start in (0,10):
     ra,am=predict(model,x[start:start+30],device);rank.append(ra);amp.append(am)
    rr,s,b=stitch(rank[0],rank[1]);aa,_,_=stitch(amp[0],amp[1])
    v=g[['reach_id','logical_scene_key','final_hydro_fold','scene_order0','observation_date']].copy()
    v['frozen_raw_score']=g.score_aligned_primary.to_numpy(float)
    v['replayed_raw_score']=rr
    v['frozen_p_hls']=g.p_hls_finite_hazen.to_numpy(float)
    v['replayed_p_hls']=rank_fraction(rr)
    v['aux_head_shape']=aa
    v['aux_head_hazen']=rank_fraction(aa)
    v['aux_head_numeric_01']=standardize(aa)
    v['rank_parity_spearman']=rho(rr,v.frozen_raw_score)
    v['rank_frozen_hazen_MAE']=float(np.mean(abs(v.frozen_p_hls-v.replayed_p_hls)))
    v['rank_overlap_spearman']=rho(rank[0][10:30],rank[1][:20])
    v['aux_overlap_spearman']=rho(amp[0][10:30],amp[1][:20])
    writecsv(cache,v)
   srows.append({'reach_id':rid,'final_hydro_fold':fold,'rank_parity_spearman':float(v.rank_parity_spearman.iloc[0]),
     'rank_frozen_hazen_MAE':float(v.rank_frozen_hazen_MAE.iloc[0]),
     'rank_overlap_spearman':float(v.rank_overlap_spearman.iloc[0]),
     'aux_overlap_spearman':float(v.aux_overlap_spearman.iloc[0]),
     'aux_numeric_range':float(v.aux_head_numeric_01.max()-v.aux_head_numeric_01.min())})
   if full and (j+1)%50==0:print('[Q HEAD]',fold,j+1,'/',len(chosen[fold]),flush=True)
  del model;torch.cuda.empty_cache()
 d=pd.DataFrame(srows)
 writecsv(out/('04_q_head_full_site_audit.csv' if full else '03_q_head_pilot_site_audit.csv'),d)
 status='Q_HEAD_FULL_COMPLETE' if full else 'Q_HEAD_PILOT_COMPLETE'
 n_expected=1686 if full else a.pilot_per_fold*5
 if len(d)!=n_expected:die('Q site count unexpectedly differs')
 c={'version':VERSION,'status':status,'reaches':len(d),'prediction_rows':len(d)*40,
   'median_rank_parity_spearman':float(d.rank_parity_spearman.median()),
   'minimum_rank_parity_spearman':float(d.rank_parity_spearman.min()),
   'median_rank_hazen_MAE':float(d.rank_frozen_hazen_MAE.median()),
   'n_rank_parity_lt_098':int((d.rank_parity_spearman<.98).sum()),
   'model_training':False,'SWOT_WSE_labels_read':False,'gauge_Q_not_read_by_neural_network':True}
 writejson(out/('04_q_full_contract.json' if full else '03_q_pilot_contract.json'),c)
 print('[Q RESULT]',status,json.dumps(c,ensure_ascii=False))
 if not full and (d.rank_parity_spearman.median()<.995 or d.rank_parity_spearman.min()<.95 or d.rank_frozen_hazen_MAE.median()>.025):
  die('Q pilot rank replay FAILED gate; investigate before full inference')


def pilot_report(a):
 out=a.out or a.root/'outputs'/'168d_wse_firststage_Q_fair_ablation_v1'
 wp=out/'01_wse_pilot_contract.json';qp=out/'03_q_pilot_contract.json'
 if not wp.is_file() or not qp.is_file():die('Run wse-pilot and q-pilot first')
 w=json.loads(wp.read_text('utf8'));q=json.loads(qp.read_text('utf8'))
 passed=(w.get('status')=='WSE_PILOT_COMPLETE' and q.get('status')=='Q_HEAD_PILOT_COMPLETE'
 and w['median_rank_replay_spearman']>=.995 and w['min_rank_replay_spearman']>=.95
 and q['median_rank_parity_spearman']>=.995 and q['minimum_rank_parity_spearman']>=.95
 and q['median_rank_hazen_MAE']<=.025)
 res={'version':VERSION,'status':'PILOT_GATE_PASS' if passed else 'PILOT_GATE_STOP',
      'wse_median_original_score_parity':w['median_rank_replay_spearman'],
      'q_median_original_score_parity':q['median_rank_parity_spearman'],
      'wse_median_WSE_rank_spearman':w['median_rank_WSE_spearman'],
      'wse_median_WSE_aux_spearman':w['median_aux_WSE_spearman'],
      'wse_median_aux_MAE_normalized':w['median_aux_normalized_MAE'],
      'q_med_rank_Hazen_MAE':q['median_rank_hazen_MAE'],
      'Q_comparison_not_yet_computed':True}
 writejson(out/'05_pilot_gate.json',res)
 print('[PILOT GATE]',res['status'],json.dumps(res,ensure_ascii=False))
 if not passed:die('Full inference prohibited until original-score parity issue investigated')


def decode(p,mu,sig,z):
 from scipy.special import ndtri
 p=np.asarray(p,float);mu=np.asarray(mu,float);sig=np.asarray(sig,float);z=np.asarray(z,float)
 valid=np.isfinite(p)&np.isfinite(mu)&np.isfinite(sig)&np.isfinite(z)&(sig>=0)&(z>=0)&(z<1)
 if not valid.all():die('Bad static Q distribution parameters')
 r=(p-z)/(1-z)
 with np.errstate(over='ignore',invalid='ignore'):
  ans=np.where(p<=z,0,10**(mu+sig*ndtri(np.clip(r,1e-9,1-1e-9))))
 if not np.isfinite(ans).all():die('Nonfinite decoded discharge')
 return ans

def kge(q,pred):
 q=np.asarray(q,float);pred=np.asarray(pred,float)
 if len(q)<3 or np.std(q)==0 or np.mean(q)<=0:return np.nan
 r=np.corrcoef(q,pred)[0,1]
 if not np.isfinite(r):return np.nan
 return float(1-np.sqrt((r-1)**2+(np.std(pred)/np.std(q)-1)**2+(np.mean(pred)/np.mean(q)-1)**2))

def compare(a):
 from sklearn.ensemble import HistGradientBoostingRegressor
 from scipy.stats import rankdata
 out,T,Q,W,assets,modelcode,pre=preflight(a,include_wse=True)
 wct=out/'02_wse_full_contract.json';qct=out/'04_q_full_contract.json';gate=out/'05_pilot_gate.json'
 for z in [wct,qct,gate]:
  if not z.is_file():die('Missing complete WSE+Q stage and pilot gate: '+str(z))
 if json.loads(wct.read_text('utf8')).get('status')!='WSE_FULL_COMPLETE' or json.loads(qct.read_text('utf8')).get('status')!='Q_HEAD_FULL_COMPLETE' or json.loads(gate.read_text('utf8')).get('status')!='PILOT_GATE_PASS':
  die('Stage contract not complete')
 # Multiplicity: many gauges may map to a single optical scene. Many-to-one join.
 u=[]
 for fold in range(5):
  ids=sorted(Q.loc[Q.final_hydro_fold.eq(fold),'reach_id'].unique())
  for rid in ids:
   p=out/'q_head_export'/f'{rid}_fold{fold}.csv.gz'
   if not p.is_file():die('Full Q auxiliary export missing '+str(p))
   x=readcsv(p,dtype={'reach_id':str,'logical_scene_key':str})
   if len(x)!=40 or x.reach_id.nunique()!=1 or str(x.reach_id.iloc[0])!=rid:die('Bad Q aux payload: '+str(p))
   use=['reach_id','logical_scene_key','aux_head_hazen','aux_head_numeric_01','rank_parity_spearman']
   u.append(x[use])
 aux=pd.concat(u,ignore_index=True)
 if len(aux)!=1686*40 or aux[['reach_id','logical_scene_key']].duplicated().any():die('Full Q auxiliary population mismatch')
 D=Q.merge(aux,on=['reach_id','logical_scene_key'],how='left',validate='many_to_one',indicator=True)
 if not D._merge.eq('both').all() or len(D)!=39533:die('Q scene vs aux head missing')
 D=D.drop(columns=['_merge'])
 # Assert exact original rank-to-static FDC direct decoder before any new estimates.
 calculated=decode(D.p_hls_finite_hazen,D.B_mu,D.B_sigma,D.B_z0)
 if not np.allclose(calculated,D.qhat_LONG_DIRECT_B,rtol=1e-9,atol=1e-8):die('Frozen static B Q decoder parity failed')
 # Decoded uncalibrated comparison tests rank *only*. Numeric branch is below.
 D['pred_rank_direct_B']=calculated
 D['pred_aux_rerank_direct_B']=decode(D.aux_head_hazen,D.B_mu,D.B_sigma,D.B_z0)
 features=['state','event_doy_sin','event_doy_cos','sequence_n_months','sequence_year_span',
          'sequence_calendar_resultant','sequence_calendar_mean_sin','sequence_calendar_mean_cos',
          'B_mu','B_sigma','B_z0']
 if set(features[1:])-set(D):die('Q calendar/static features missing')
 if 'p_true_long_q_fdc' not in D:die('TRAIN-fold true Q distribution percentiles absent')
 # Identical calibration model and same training folds for rank and numeric WSE.
 arms={'rank':'p_hls_finite_hazen','aux_numeric':'aux_head_numeric_01'}
 for k in arms:D[f'pred_{k}_calibrated_B']=np.nan
 def mat(frame,col):
  x=frame[features[1:]].copy();x.insert(0,'state',pd.to_numeric(frame[col],errors='raise').to_numpy(float));return x
 for fold in range(5):
  tr=D[D.final_hydro_fold.ne(fold)].copy();te=D[D.final_hydro_fold.eq(fold)].copy()
  if tr.reach_id.isin(te.reach_id).any():die('Q training/test reach overlap')
  # Equal total weight per TRAIN reach. Gauge overlap remains visible and retained.
  weights=(1/tr.groupby('reach_id').reach_id.transform('size')).to_numpy(float)
  yt=tr.p_true_long_q_fdc.to_numpy(float)
  if not np.isfinite(yt).all() or np.any((yt<0)|(yt>1)):die('Q training target percentile is invalid')
  for name,col in arms.items():
   est=HistGradientBoostingRegressor(loss='squared_error',learning_rate=.05,max_iter=300,
        max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1,early_stopping=False,
        random_state=20261109)
   est.fit(mat(tr,col),yt,sample_weight=weights)
   pred=np.clip(est.predict(mat(te,col)),1e-6,1-1e-6)
   D.loc[te.index,f'pred_{name}_calibrated_B']=decode(pred,te.B_mu,te.B_sigma,te.B_z0)
  print('[COMPARE FOLD]',fold,'test reaches',te.reach_id.nunique(),'events',len(te),flush=True)
 if D[['pred_rank_calibrated_B','pred_aux_numeric_calibrated_B']].isna().any().any():die('Unfilled heldout Q predictions')
 # IMPORTANT: a paired KGE score must be computed at reach level, not by pooling
 # gauge sites across unrelated rivers; report each river as one unit.
 predcols=['pred_rank_direct_B','pred_aux_rerank_direct_B','pred_rank_calibrated_B','pred_aux_numeric_calibrated_B']
 if 'qhat_164j_T40_HGB_B' in D:predcols.append('qhat_164j_T40_HGB_B')
 rows=[]
 for rid,g in D.groupby('reach_id',sort=False):
  obs=g.q_obs.to_numpy(float)
  for col in predcols:
   y=g[col].to_numpy(float)
   rows.append({'reach_id':rid,'final_hydro_fold':int(g.final_hydro_fold.iloc[0]),
     'arm':col,'events':len(g),'spearman':rho(obs,y),'kge':kge(obs,y),
     'nmae_mean_q':float(np.mean(abs(y-obs))/np.mean(obs)) if np.mean(obs)>0 else np.nan,
     'rmse_m3s':float(np.sqrt(np.mean((y-obs)**2))),
     'pbias_percent':float(100*(np.sum(y)-np.sum(obs))/np.sum(obs)) if np.sum(obs)>0 else np.nan})
 scores=pd.DataFrame(rows)
 writecsv(out/'08_all_frozen_q_arms_reach_metrics.csv.gz',scores)
 # The same fixed 1,686 reaches contribute to each arm. No best-subset picking.
 summary=[]
 for arm,z in scores.groupby('arm',sort=False):
  summary.append({'arm':arm,'n_reaches':z.reach_id.nunique(),'n_valid_spearman':z.spearman.notna().sum(),
    'n_valid_kge':z.kge.notna().sum(),'median_spearman':z.spearman.median(),
    'median_kge':z.kge.median(),'median_nmae':z.nmae_mean_q.median(),
    'joint_Spearman_ge06_KGE_ge03':int(((z.spearman>=.6)&(z.kge>=.3)).sum()),
    'joint_Spearman_ge06_KGE_ge05':int(((z.spearman>=.6)&(z.kge>=.5)).sum())})
 summary=pd.DataFrame(summary);writecsv(out/'09_Q_matched_arm_summary.csv',summary)
 # Fold summaries expose model instability. Within-reach pair contrasts.
 wide=scores.pivot(index=['reach_id','final_hydro_fold'],columns='arm',values=['spearman','kge','nmae_mean_q'])
 contrasts=[]
 for metric in ('spearman','kge','nmae_mean_q'):
  for x,y in [('pred_rank_direct_B','pred_aux_rerank_direct_B'),
              ('pred_rank_calibrated_B','pred_aux_numeric_calibrated_B')]:
   d=(wide[(metric,x)]-wide[(metric,y)]).dropna()
   for fold,z in [(-1,d)]+[(i,d.loc[d.index.get_level_values(1)==i]) for i in range(5)]:
    contrasts.append({'metric':metric,'rank_arm':x,'aux_arm':y,'fold':fold,
      'n_reaches':len(z),'median_rank_minus_aux':float(z.median()) if len(z) else np.nan,
      'mean_rank_minus_aux':float(z.mean()) if len(z) else np.nan,
      'rank_better_fraction':float((z>0).mean()) if metric in ('spearman','kge') else float((z<0).mean())})
 writecsv(out/'10_Q_paired_rank_minus_aux.csv',pd.DataFrame(contrasts))
 # Cluster bootstrap in terms of whole independent networks. If reference
 # mapping unavailable, refuse to claim network CI instead of reach bootstrap.
 metrics=a.network_metrics or a.root/'code'/'global'/'00_Fig8_Q1686_frozen_reach_metrics.csv.gz'
 network_boot={'status':'NETWORK_REFERENCE_NOT_AVAILABLE','source':str(metrics)}
 if metrics.is_file():
  m=readcsv(metrics,dtype={'reach_id':str})
  if not {'reach_id','candidate_hydro_group'}<=set(m):die('Incorrect network metrics file')
  m['reach_id']=m.reach_id.map(normid)
  if len(m)!=1686 or m.reach_id.nunique()!=1686:die('Network reference must match all 1686 reaches')
  wc=scores.merge(m[['reach_id','candidate_hydro_group']],on='reach_id',validate='many_to_one')
  if wc.candidate_hydro_group.nunique()!=282:die('Expected 282 independent final Q networks')
  pv=wc.pivot(index=['reach_id','candidate_hydro_group'],columns='arm',values=['spearman','kge','nmae_mean_q'])
  rng=np.random.default_rng(20261109);group_keys=sorted(pv.index.get_level_values('candidate_hydro_group').unique())
  # Bootstrap group mean *reach-level paired differences*, not pooled gauge event deltas.
  b_rows=[]
  for metric in ('spearman','kge','nmae_mean_q'):
   for an,bn in [('pred_rank_direct_B','pred_aux_rerank_direct_B'),('pred_rank_calibrated_B','pred_aux_numeric_calibrated_B')]:
    di=(pv[(metric,an)]-pv[(metric,bn)]).dropna()
    frame=di.rename('delta').reset_index()
    groupvals={k:v.delta.to_numpy(float) for k,v in frame.groupby('candidate_hydro_group')}
    values=np.array([float(np.mean(groupvals[k])) if k in groupvals else np.nan for k in group_keys])
    obs=float(np.nanmean(values))
    boots=[]
    for _ in range(1500):
     ind=rng.integers(0,len(values),len(values));b=float(np.nanmean(values[ind]));boots.append(b)
    lo,hi=np.nanpercentile(boots,[2.5,97.5])
    b_rows.append({'metric':metric,'rank_arm':an,'aux_arm':bn,'n_networks':int(np.isfinite(values).sum()),
       'network_equal_mean_rank_minus_aux':obs,'CI95_lower':float(lo),'CI95_upper':float(hi)})
  writecsv(out/'11_Q_282_network_bootstrap.csv',pd.DataFrame(b_rows))
  network_boot={'status':'COMPLETE_282_NETWORKS','networks':282,'bootstrap_draws':1500}
 writejson(out/'12_comparison_contract.json',{
  'version':VERSION,'status':'MATCHED_CV_Q_ABLATION_COMPLETE',
  'all_Q_reaches':1686,'all_Q_events':39533,'paired_Q_arms':predcols,
  'WSE_head_source':'SHARED two-head CNN-Transformer frozen model',
  'WSE_stage_accuracies':'02_wse_firststage_full_site_metrics.csv',
  'Q_stage_rank_original':'166g frozen p_hls_finite_hazen',
  'Q_stage_numeric':'replayed auxiliary output, per-T40 predicted minmax rescaled without observed WSE',
  'Q_calibration':'Two *separate*, fixed-hyperparameter HGBR fits on same TRAIN folds and features, with only state column changed',
  'Q_calibration_target':'p_true_long_q_fdc (TRAIN fold only); held-out labels never used for fitting',
  'absolute_Q_scale':'Same frozen fold-heldout B_mu, B_sigma, B_z0 for both arms',
  'reference_164j':'Historical benchmark, not matched architecture; do not claim causal contrast',
  'bootstrap':network_boot,'EE_requests':0,'WSE_model_training':False,
  'Q_mapping_models_trained':10,
  'limits':['One shared two-head encoder, not independent rank-versus-WSE architectures',
   'Auxiliary training target is sequence-minmax WSE, not WSE metres',
   'Two-stage networks share spatial folds; calibration is trained on train folds only',
   'Whole-reach gauge duplicates preserved: per-reach metrics, network cluster bootstrap',
   'Model ability for independent numerical-WSE reconstruction not proven']})
 print('[COMPLETE] Matched Q comparison. Key table:',out/'09_Q_matched_arm_summary.csv')


def selftest():
 from scipy.special import ndtri
 x=np.linspace(.03,.95,20);y=1.4*x+.08
 s,b=robust_fit(x,y)
 assert abs(s-1.4)<1e-9 and abs(b-.08)<1e-9
 assert len(stitch(np.r_[np.arange(10),y],np.r_[x,np.arange(10)])[0])==40
 assert np.allclose(rank_fraction([1,2,3,4]),[.125,.375,.625,.875])
 assert np.allclose(standardize([1,2,3]),[0,.5,1])
 from scipy.stats import norm
 p=np.array([.2,.8]);mu=np.array([1.,1.]);sig=np.array([.5,.5]);z=np.array([.1,.1])
 expected=10**(mu+sig*norm.ppf((p-z)/(1-z)))
 assert np.allclose(decode(p,mu,sig,z),expected)
 assert np.isnan(kge([1,1,1],[1,1,1]))
 assert abs(pairacc([1,2,3],[1,2,3])-1)<1e-9
 print('[SELFTEST PASS] shared20 alignment; Hazen; normalized amplitude; hurdle-lognormal Q; KGE edge cases')


def main():
 ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 ap.add_argument('--mode',choices=['selftest','preflight','wse-pilot','q-pilot','pilot-report','wse-full','q-full','compare-full'],required=True)
 ap.add_argument('--root',type=Path,default=ROOT)
 ap.add_argument('--out',type=Path)
 for arg in ('t40','rank','q','model_code','fold_map','wse_oof','wse_index','network_metrics'):
  ap.add_argument('--'+arg.replace('_','-'),dest=arg,type=Path)
 ap.add_argument('--pilot-per-fold',type=int,default=5)
 ap.add_argument('--min-wse-t',type=int,default=20)
 ap.add_argument('--allow-full',action='store_true')
 a=ap.parse_args()
 if a.mode=='selftest':selftest();return
 if a.mode=='preflight':preflight(a);return
 if a.mode=='wse-pilot':wse_stage(a,False);return
 if a.mode=='q-pilot':q_stage(a,False);return
 if a.mode=='pilot-report':pilot_report(a);return
 if a.mode in ('wse-full','q-full'):
  if not a.allow_full:die('Full inference requires explicit --allow-full')
  rootout=a.out or a.root/'outputs'/'168d_wse_firststage_Q_fair_ablation_v1'
  gate=rootout/'05_pilot_gate.json'
  if not gate.is_file() or json.loads(gate.read_text('utf8')).get('status')!='PILOT_GATE_PASS':
   die('Run both pilots then pilot-report; need passed pilot gate before full')
  if a.mode=='wse-full':wse_stage(a,True)
  else:q_stage(a,True)
  return
 if a.mode=='compare-full':compare(a);return

if __name__=='__main__':main()
