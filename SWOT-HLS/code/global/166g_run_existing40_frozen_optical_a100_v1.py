#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""166g v1 — Q-blind A100 inference for the EXISTING 162c-frozen 40-date HLS archive.

Use the EXACT approved 162c inventory (no new dates, no EE, no downloading,
no re-training). Inference uses the proven 162d v1.1 TIFF adapter, center128
preprocessing, A100 BF16 frozen five-fold WSE models, and two 30-date overlapping
windows for each of 1,830 reaches with exactly 40 accepted dates. The published
162d3 positive Theil-Sen overlap20 alignment is re-used verbatim mathematically.

A complete, independently hashed Q-blind optical percentile table is frozen
BEFORE any gauge Q is opened by subsequent scripts. Nothing in this script
accesses gauge Q / static observed targets / Earth Engine / 164b database.

Modes: selftest, preflight, infer, freeze. Run one mode at a time.
C-machine: <PROJECT_ROOT>  (NVIDIA A100 BF16)
Required: 162d_A100_history_window_pilot_v1_1.py and original 22 model .py.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import pandas as pd

VERSION='166g_existing40_Qblind_full_inference_v1_20261016'
ROOT=Path(__file__).resolve().parents[2]
APPROVED=Path('outputs/history162c_A100_WSE_inference_preflight_v1')
AUDIT=Path('outputs/166f_existing40_finalQ_compatibility_v1')
OUT=Path('outputs/166g_frozen40_optical_oof_v1')
N_ALL=76009; N_R_ALL=1949; N_R40=1830; N_T40=73200; N_WIN=3660
FOLD_T40={0:362,1:332,2:361,3:361,4:414}
EXCLUDE={'64271000091','45100700061'}

def fail(msg): raise RuntimeError(str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for z in iter(lambda:f.read(4<<20),b''):h.update(z)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def jwrite(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(str(path)+'.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)
def cwrite(path,data,compress=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(str(path)+'.part')
    data.to_csv(tmp,index=False,compression='gzip' if compress else None)
    os.replace(tmp,path)
def windows(T):
    if T<1:fail('Empty sequence')
    if T<=30:return [(0,T)]
    starts=list(range(0,T-30+1,10))
    if starts[-1]!=T-30:starts.append(T-30)
    z=[(s,s+30) for s in starts]
    if z[0][0]!=0 or z[-1][1]!=T:fail('Window coverage invalid')
    if any(z[i][1]-z[i+1][0]<15 for i in range(len(z)-1)):
        fail('Insufficient adjacent window overlap')
    return z

def robust_fit(x,y):
    # 162d3_validate_full40_overlap_bridge_v1.py: robust_fit, exact formula.
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if len(x)<12 or not np.isfinite(x).all() or not np.isfinite(y).all():fail('invalid anchor vectors')
    xiqr=float(np.percentile(x,75)-np.percentile(x,25))
    yiqr=float(np.percentile(y,75)-np.percentile(y,25))
    if xiqr<=1e-7 or yiqr<=1e-7:fail('shared score IQR nearly zero')
    min_dx=max(1e-7,0.10*xiqr)
    dx=x[:,None]-x[None,:];dy=y[:,None]-y[None,:]
    mask=np.triu(np.ones(dx.shape,dtype=bool),1)&(np.abs(dx)>=min_dx)
    slopes=dy[mask]/dx[mask];slopes=slopes[np.isfinite(slopes)]
    if len(slopes)<10:fail('insufficient robust anchor slope pairs')
    slope=float(np.median(slopes))
    if slope<=0 or not math.isfinite(slope):fail(f'non-positive anchor slope={slope}')
    offset=float(np.median(y-slope*x))
    return slope,offset

def align40(cache,inv):
    """Two 30-date contexts: [0:30] and [10:40], 20 shared anchor dates.
    Map window1 scores to window0 via monotone Theil-Sen; fuse anchors equally.
    This is a Q-blind *candidate* historical order, NOT validated historic WSE.
    """
    rid=str(inv.reach_id.iloc[0]); f=int(inv.final_hydro_fold.iloc[0])
    if len(inv)!=40 or list(inv.observation_date)!=sorted(inv.observation_date):fail('T40 identity/order mismatch '+rid)
    if len(cache)!=60 or set(cache.window_id)!={'w00','w01'}:fail('T40 predicted windows incomplete '+rid)
    a=cache.loc[cache.window_id=='w00'].sort_values('scene_order0')
    b=cache.loc[cache.window_id=='w01'].sort_values('scene_order0')
    if a.scene_order0.astype(int).tolist()!=list(range(30)) or b.scene_order0.astype(int).tolist()!=list(range(10,40)):
        fail('Wrong window chronological indices '+rid)
    source=inv.logical_scene_key.tolist()
    if a.logical_scene_key.tolist()!=source[:30] or b.logical_scene_key.tolist()!=source[10:]:
        fail('Input/output source scene identities differ '+rid)
    s0=a.raw_rank_score.to_numpy(dtype=float);s1=b.raw_rank_score.to_numpy(dtype=float)
    slope,offset=robust_fit(s1[:20],s0[10:30])
    aligned=np.empty(40,dtype=float)
    aligned[:10]=s0[:10]
    aligned[10:30]=(s0[10:30]+slope*s1[:20]+offset)/2.
    aligned[30:]=slope*s1[20:]+offset
    if not np.isfinite(aligned).all():fail('Nonfinite stitched score '+rid)
    ranks=pd.Series(aligned).rank(method='average').to_numpy(dtype=float)
    p=(ranks-.5)/40.
    r01=(ranks-1.)/39.
    if not np.isclose(p.mean(),.5,atol=1e-12) or not ((p>0)&(p<1)).all():
        fail('Invalid 40-date Hazen percentile '+rid)
    overlap_rho=float(pd.Series(s0[10:30]).rank().corr(pd.Series(s1[:20]).rank()))
    out=inv[['reach_id','final_hydro_fold','observation_date','logical_scene_key']].copy()
    out['T']=40
    out['scene_order0']=np.arange(40)
    out['score_aligned_primary']=aligned
    out['rank01_40date']=r01
    out['p_hls_finite_hazen']=p
    out['optical_state_protocol']='162d3_OVERLAP20_THEILSEN_AFFINE_FUSE'
    diag={'reach_id':rid,'final_hydro_fold':f,'slope_w1_to_w0':slope,'offset_w1_to_w0':offset,
          'shared_anchor_rho':overlap_rho,'p_min':float(np.min(p)),'p_max':float(np.max(p))}
    return out,diag

def test():
    assert windows(40)==[(0,30),(10,40)]
    assert windows(80)==[(0,30),(10,40),(20,50),(30,60),(40,70),(50,80)]
    x=np.linspace(-3,3,20);y=2.5*x+.7
    slope,off=robust_fit(x,y)
    assert abs(slope-2.5)<1e-10 and abs(off-.7)<1e-10
    ids=[f'key-{i}' for i in range(40)]
    inv=pd.DataFrame({'reach_id':['test']*40,'final_hydro_fold':[0]*40,
                      'observation_date':pd.date_range('2020-01-01',periods=40).strftime('%Y-%m-%d'),
                      'logical_scene_key':ids})
    scores=np.linspace(-2,2,40)**3+np.linspace(0,.03,40)
    c0=pd.DataFrame({'window_id':['w00']*30,'scene_order0':range(30),'raw_rank_score':scores[:30],
                     'logical_scene_key':ids[:30]})
    c1=pd.DataFrame({'window_id':['w01']*30,'scene_order0':range(10,40),
                     'raw_rank_score':(scores[10:]-0.7)/2.5,'logical_scene_key':ids[10:]})
    rows,diag=align40(pd.concat([c0,c1],ignore_index=True),inv)
    assert np.array_equal(rows.p_hls_finite_hazen.to_numpy(),(np.arange(1,41)-.5)/40)
    assert diag['shared_anchor_rho']>.999
    print('[166g SELFTEST] PASS robust 162d3 mapping, identity/order and Hazen frozen40')

def paths(root):
    src=root/APPROVED;old=root/AUDIT
    return (src/'01_history_approved_C_native_inference_INPUT_NOT_PREDICTED.csv.gz',
            src/'02_C_transfer_and_models_contract.json',
            old/'05_reuse_compatibility_contract.json',root/'code'/'global'/'162d_A100_history_window_pilot_v1_1.py',
            root/'code'/'22_train_s1_rank_amp_twohead_v1_1.py')

def build_inputs(root,check_models=True):
    manifest,ctpath,fpath,script,model_code=paths(root)
    for p in (manifest,ctpath,fpath,script,model_code):
        if not p.is_file():fail('Frozen prerequisite missing: '+str(p))
    c=js(ctpath); f=js(fpath)
    if c.get('status')!='PASS_FILES_AND_CHECKPOINTS_READY_FOR_MODEL_PARITY':fail('162c preflight has not passed')
    if f.get('status')!='PASS_ORIGINAL40_REUSE__PRODUCTION_RUNNER_ADAPTATION_REQUIRED':fail('166f 40-date reuse has not passed')
    if f['inputs'].get('sha256')!=sha(manifest) or f['inputs'].get('contract_sha256')!=sha(ctpath):
        fail('162c source manifest/contract changed after 166f; STOP')
    x=pd.read_csv(manifest,dtype={'reach_id':str,'observation_date':str,'logical_scene_key':str},low_memory=False)
    need={'reach_id','observation_date','logical_scene_key','final_hydro_fold','C_native_source160_path',
          'product','bytes','nodata_pixels','strict_bad_pixels','relaxed_bad_pixels'}
    if need-set(x.columns):fail('Missing approved columns: '+str(sorted(need-set(x.columns))))
    if len(x)!=N_ALL or x.reach_id.nunique()!=N_R_ALL or x.logical_scene_key.duplicated().any():
        fail('Approved archive 76009/1949 frozen inventory drift')
    if x[['reach_id','observation_date']].duplicated().any() or set(x.reach_id)&EXCLUDE:
        fail('Duplicate dates or marine reach in source')
    x['final_hydro_fold']=pd.to_numeric(x.final_hydro_fold,errors='raise').astype(int)
    if (x.groupby('reach_id').final_hydro_fold.nunique()>1).any():fail('Reach in multiple folds')
    x=x.sort_values(['final_hydro_fold','reach_id','observation_date','logical_scene_key'],kind='stable').reset_index(drop=True)
    cnt=x.groupby('reach_id').size()
    reachids=set(cnt[cnt==40].index)
    z=x.loc[x.reach_id.isin(reachids)].copy().reset_index(drop=True)
    if z.reach_id.nunique()!=N_R40 or len(z)!=N_T40 or len(z.groupby('reach_id'))!=N_R40:
        fail('Frozen40 selected population changed')
    fold=z.groupby('final_hydro_fold').reach_id.nunique().to_dict()
    if fold!=FOLD_T40:fail('Frozen fold 40-date capacities changed: '+str(fold))
    entries={}
    maps=c.get('checkpoint_map',[])
    if len(maps)!=5 or set(int(t['final_hydro_fold']) for t in maps)!=set(range(5)):
        fail('Missing 5 approved model identities')
    for r in maps:
        k=int(r['final_hydro_fold'])
        ck=Path(r['checkpoint']);norm=Path(r['normalization'])
        if not ck.is_file() or not norm.is_file():fail('Missing approved fold weights/norm '+str(k))
        obj=js(norm);mean=np.asarray(obj.get('mean',[]),np.float32);std=np.asarray(obj.get('std',[]),np.float32)
        if mean.shape!=(6,) or std.shape!=(6,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
            fail('Bad train-only fold normalization '+str(k))
        if obj.get('split_used','TRAIN_ONLY')!='TRAIN_ONLY' or obj.get('clip_before_normalization',False):
            fail('Normalization leakage/clipping mismatch')
        entries[k]={'ck':ck,'norm':norm,'mean':mean,'std':std,
                    'checkpoint_sha256':sha(ck),'normalization_sha256':sha(norm)}
    return z,entries,{'162c_inventory_sha256':sha(manifest),'162c_contract_sha256':sha(ctpath),
                      '166f_contract_sha256':sha(fpath),'162d_script_sha256':sha(script),
                      'wse_22_model_sha256':sha(model_code)}

def preflight(root,out):
    z,entries,h=build_inputs(root)
    out.mkdir(parents=True,exist_ok=True)
    plan=out/'00_preflight.json';scenes=out/'01_exact_existing_T40_scenes.csv.gz';wp=out/'02_T40_162d_windows.csv'
    if plan.exists():
        j=js(plan)
        if j.get('status')!='PREFLIGHT_FROZEN40_QBLIND_READY' or j.get('upstream_sha256')!=h:
            fail('Existing preflight plan differs; never overwrite a frozen experiment')
        if sha(scenes)!=j.get('scenes_sha256') or sha(wp)!=j.get('windows_sha256'):
            fail('Saved frozen40 input plan changed')
        print('[166g PREFLIGHT] REUSE existing frozen plan',out,flush=True)
        return
    if (out/'cache').exists() or (out/'05_frozen_p_hls_T40_QBLIND.csv.gz').exists():
        fail('Output directory contains model outputs but no approved preflight; do not overwrite')
    z['scene_order0']=z.groupby('reach_id',sort=False).cumcount()
    windows_rows=[]
    for (fold,rid),grp in z.groupby(['final_hydro_fold','reach_id'],sort=True):
        assert len(grp)==40
        for w,(left,right) in enumerate(windows(40)):
            windows_rows.append({'reach_id':rid,'final_hydro_fold':int(fold),'window_id':f'w{w:02d}',
                                 'left_index0':left,'right_exclusive0':right,'window_T':right-left})
    w=pd.DataFrame(windows_rows)
    if len(w)!=N_WIN or not (w.groupby('reach_id').size()==2).all():fail('Window population malformed')
    # Verify against 166f's deterministic Q-blind preplanned windows, not historical Q.
    plan166f=root/AUDIT/'03_162d_compatible_overlapping_window_PLAN_ONLY.csv.gz'
    if not plan166f.is_file():fail('Missing 166f frozen window plan '+str(plan166f))
    p=pd.read_csv(plan166f,dtype={'reach_id':str})
    q=p.loc[p.reach_id.isin(set(z.reach_id))].sort_values(['reach_id','window_id'],kind='stable')
    if len(q)!=N_WIN:fail('166f window coverage count mismatch')
    qq=q[['reach_id','window_id','scene_start_0based','scene_stop_exclusive']].reset_index(drop=True)
    ww=w[['reach_id','window_id','left_index0','right_exclusive0']].copy()
    ww['window_id']=ww.window_id.str.removeprefix('w').astype(int)
    ww=ww.sort_values(['reach_id','window_id'],kind='stable').reset_index(drop=True)
    if not np.array_equal(qq[['reach_id','window_id']].astype(str).to_numpy(),ww[['reach_id','window_id']].astype(str).to_numpy()) or not np.array_equal(qq[['scene_start_0based','scene_stop_exclusive']].to_numpy(int),ww[['left_index0','right_exclusive0']].to_numpy(int)):
        fail('166f Qblind window plan differs from exact 162d overlap geometry')
    cwrite(scenes,z,compress=True);cwrite(wp,w)
    obj={'version':VERSION,'status':'PREFLIGHT_FROZEN40_QBLIND_READY','created_utc':datetime.now(timezone.utc).isoformat(),
         'upstream_sha256':h,'scenes_sha256':sha(scenes),'windows_sha256':sha(wp),
         'source_scenes':N_ALL,'frozen40_reaches':N_R40,'frozen40_scenes':N_T40,
         'frozen40_windows':N_WIN,'fold_reaches':FOLD_T40,'Q_access':False,
         'model_sha256':{str(k):{'checkpoint':v['checkpoint_sha256'],'normalization':v['normalization_sha256']} for k,v in entries.items()},
         'final_interpretation':'Plan-only: no A100 predictions; fold-clean historical HLS40 population frozen.'}
    jwrite(plan,obj)
    print(f'[166g PREFLIGHT] PASS frozen40={N_R40} reaches {N_T40} images {N_WIN} contexts; Q-BLIND',flush=True)
    print('Output:',out,flush=True)

def require_plan(root,out):
    jpath=out/'00_preflight.json';scene=out/'01_exact_existing_T40_scenes.csv.gz';wp=out/'02_T40_162d_windows.csv'
    if not jpath.is_file() or not scene.is_file() or not wp.is_file():fail('Run --mode preflight first')
    j=js(jpath);z,entries,h=build_inputs(root)
    if j.get('status')!='PREFLIGHT_FROZEN40_QBLIND_READY' or j.get('upstream_sha256')!=h:
        fail('Upstream project changed since frozen40 preflight')
    if sha(scene)!=j.get('scenes_sha256') or sha(wp)!=j.get('windows_sha256'):
        fail('Frozen 166g experiment manifest or window plan tampered')
    frozen=pd.read_csv(scene,dtype={'reach_id':str,'logical_scene_key':str,'observation_date':str})
    if len(frozen)!=N_T40 or frozen.reach_id.nunique()!=N_R40 or frozen.logical_scene_key.tolist()!=z.logical_scene_key.tolist():
        fail('Frozen scene identity mismatched approved 162c input')
    w=pd.read_csv(wp,dtype={'reach_id':str})
    if len(w)!=N_WIN:fail('Frozen window inventory changed')
    return frozen,w,entries,j

def load_162d(root):
    path=root/'code'/'global'/'162d_A100_history_window_pilot_v1_1.py'
    sp=importlib.util.spec_from_file_location('swot_162d_frozen40_engine',path)
    if sp is None or sp.loader is None:fail('Cannot import original 162d engine')
    mod=importlib.util.module_from_spec(sp);sys.modules[sp.name]=mod;sp.loader.exec_module(mod)
    if mod.RUN_VERSION!='162d_A100_history_window_pilot_v1_1_20261014_unlabelled_HLS_bands':
        fail('Unexpected 162d model reader version')
    return mod

def infer(root,out,device_name,max_reaches=0):
    import torch
    src,wins,entries,j=require_plan(root,out)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        fail('Production mode requires A100-class CUDA + BF16')
    device=torch.device(device_name)
    if device.type!='cuda':fail('No CPU inference for final product')
    torch.cuda.set_device(device)
    S=load_162d(root)
    M=S.import_model(root/'code'/'22_train_s1_rank_amp_twohead_v1_1.py')
    cache=out/'cache';cache.mkdir(parents=True,exist_ok=True)
    total=0;new=0;resumed=0
    for fold in range(5):
        model,epoch=S.model_for_fold(M,entries[fold],device)
        if str(epoch)!='17':fail('Frozen checkpoint epoch must be 17 fold='+str(fold))
        group=src.loc[src.final_hydro_fold==fold]
        print(f'[FOLD {fold}] reaches={group.reach_id.nunique()} checkpoint=epoch{epoch}',flush=True)
        for rid,g in group.groupby('reach_id',sort=True):
            rid=str(rid);total+=1
            cp=cache/f'reach_{rid}.csv.gz';meta=cache/f'reach_{rid}.json'
            if cp.exists() or meta.exists():
                if not cp.exists() or not meta.exists():fail('Partial cache cannot resume '+rid)
                md=js(meta)
                if md.get('plan_sha256')!=sha(out/'00_preflight.json') or md.get('predict_sha256')!=sha(cp) or md.get('checkpoint_sha256')!=entries[fold]['checkpoint_sha256'] or md.get('normalization_sha256')!=entries[fold]['normalization_sha256']:
                    fail('Cached reach changed: '+rid)
                s=pd.read_csv(cp,dtype={'reach_id':str,'logical_scene_key':str})
                expected=[('w00',i,g.iloc[i].logical_scene_key) for i in range(30)]+[('w01',i,g.iloc[i].logical_scene_key) for i in range(10,40)]
                got=list(s[['window_id','scene_order0','logical_scene_key']].itertuples(index=False,name=None))
                if len(s)!=60 or [(str(a),int(b),str(c)) for a,b,c in got]!=expected:
                    fail('Cached window identities/order changed '+rid)
                resumed+=1
                continue
            g=g.sort_values('scene_order0').copy()
            for row in g.itertuples(index=False):
                p=Path(row.C_native_source160_path)
                if not p.is_file() or p.stat().st_size!=int(row.bytes):
                    fail('162c-approved original TIFF moved/changed '+str(p))
            g['verified_C_tif_path']=g.C_native_source160_path
            images,invalid,policy=S.read_reach(M,g,entries[fold])
            if images.shape!=(40,6,128,128):fail('Unexpected input stack dimensions '+rid)
            pred_rows=[]
            for wid,left,right in [('w00',0,30),('w01',10,40)]:
                n=right-left
                x=torch.from_numpy(np.asarray(images[left:right],dtype=np.float32)[None]).to(device)
                m=torch.ones((1,n),dtype=torch.bool,device=device)
                with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    outputs=model(x,m)
                    p=(outputs[0] if isinstance(outputs,(tuple,list)) else outputs)[0,:n]
                scores=p.detach().float().cpu().numpy()
                if not np.isfinite(scores).all():fail('Model returned nonfinite rank score '+rid)
                for idx,val in enumerate(scores):
                    rr=g.iloc[left+idx]
                    pred_rows.append({'reach_id':rid,'final_hydro_fold':int(fold),'window_id':wid,
                                      'scene_order0':left+idx,'logical_scene_key':rr.logical_scene_key,
                                      'observation_date':rr.observation_date,'raw_rank_score':float(val),
                                      'model_epoch':str(epoch)})
            preds=pd.DataFrame(pred_rows)
            if len(preds)!=60:fail('Missing window scores '+rid)
            cwrite(cp,preds,compress=True)
            jwrite(meta,{'version':VERSION,'reach_id':rid,'fold':fold,'T':40,'window_count':2,
                         'source_inventory_sha256':j['scenes_sha256'],
                         'plan_sha256':sha(out/'00_preflight.json'),
                         'checkpoint_sha256':entries[fold]['checkpoint_sha256'],
                         'normalization_sha256':entries[fold]['normalization_sha256'],
                         'predict_sha256':sha(cp),'reader_policy':S.READER_POLICY,'Q_read':False,
                         'source_description_policy':policy})
            new+=1
            if total%25==0:print(f'[166g INFER] n={total}/{N_R40} computed={new} resumed={resumed}',flush=True)
            del images,x,m,outputs,p
            if max_reaches and new>=max_reaches:
                print('[166g INFER] deliberate max-new-reaches limit reached; rerun to continue')
                return
        del model
        torch.cuda.empty_cache()
    print(f'[166g INFER] COMPLETE reaches={total} new={new} resumed={resumed}; run --mode freeze')

def freeze(root,out):
    src,wins,entries,j=require_plan(root,out)
    cache=out/'cache'
    all_rows=[];diags=[];errors=[]
    for (fold,rid),g in src.groupby(['final_hydro_fold','reach_id'],sort=True):
        cp=cache/f'reach_{rid}.csv.gz';meta=cache/f'reach_{rid}.json'
        if not cp.is_file() or not meta.is_file():
            errors.append({'reach_id':rid,'fold':fold,'reason':'MISSING_INFER_CACHE'});continue
        try:
            md=js(meta)
            if (md.get('source_inventory_sha256')!=j['scenes_sha256'] or
                md.get('plan_sha256')!=sha(out/'00_preflight.json') or
                md.get('checkpoint_sha256')!=entries[fold]['checkpoint_sha256'] or
                md.get('normalization_sha256')!=entries[fold]['normalization_sha256'] or
                md.get('predict_sha256')!=sha(cp)):
                fail('Cached prediction hashes changed')
            p=pd.read_csv(cp,dtype={'reach_id':str,'logical_scene_key':str,'observation_date':str})
            r,diag=align40(p,g)
            all_rows.append(r);diags.append(diag)
        except Exception as e:
            errors.append({'reach_id':rid,'fold':int(fold),'reason':str(e)})
    errs=pd.DataFrame(errors,columns=['reach_id','fold','reason'])
    cwrite(out/'04_alignment_errors.csv',errs)
    if errors:
        counts=Counter(e['reason'] for e in errors)
        print('[166g FREEZE] BLOCKED: non-Qblind attrition cannot be silently dropped.',dict(counts),flush=True)
        print('Review',out/'04_alignment_errors.csv','; no final optical percentile file written.',flush=True)
        return
    q=pd.concat(all_rows,ignore_index=True)
    stats=pd.DataFrame(diags)
    if len(q)!=N_T40 or q.reach_id.nunique()!=N_R40 or len(stats)!=N_R40:
        fail('Qblind optical freeze population mismatch')
    if q[['reach_id','observation_date']].duplicated().any():fail('Duplicate optical dated prediction')
    if q.logical_scene_key.tolist()!=src.logical_scene_key.tolist():fail('Final optical order changed')
    outcsv=out/'05_frozen_p_hls_T40_QBLIND.csv.gz';outstats=out/'06_stitch_Qblind_diagnostics.csv'
    if outcsv.exists() or (out/'07_QBLIND_OPTICAL_FROZEN.json').exists():
        if not outcsv.is_file() or not (out/'07_QBLIND_OPTICAL_FROZEN.json').is_file():
            fail('Partial existing optical freeze; stop to preserve immutable endpoint')
        old=js(out/'07_QBLIND_OPTICAL_FROZEN.json')
        if old.get('frozen_prediction_sha256')!=sha(outcsv):fail('Previously frozen optical output changed')
        print('[166g FREEZE] already exists and hash-valid, preserve',outcsv)
        return
    cwrite(outcsv,q,compress=True);cwrite(outstats,stats)
    jwrite(out/'07_QBLIND_OPTICAL_FROZEN.json',{'version':VERSION,
      'status':'QBLIND_OPTICAL_T40_FROZEN_COMPLETE','created_utc':datetime.now(timezone.utc).isoformat(),
      'reaches':N_R40,'dated_optical_states':N_T40,'window_forward_passes':N_WIN,
      'observed_Q_read':False,'Q_used_for_selection':False,'model_training':False,'EE_requests':0,
      'frozen_prediction_sha256':sha(outcsv),'diagnostics_sha256':sha(outstats),
      'preflight_sha256':sha(out/'00_preflight.json'),
      'percentile_semantics':'finite HLS40 date-level Hazen (rank-0.5)/40; not automatically long-term FDC p',
      'alignment':'162d3 shared20 monotone Theil-Sen, fused aligned duplicate dates',
      'scientific_limit':'Q-blind optical historical percentile is NOT observed WSE and NOT yet Q-validated.'})
    print('[166g FREEZE] SUCCESS QBLIND optical T40',N_R40,'reaches',N_T40,'dates',outcsv,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--output',type=Path,default=None)
    ap.add_argument('--mode',choices=['selftest','preflight','infer','freeze'],required=True)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--max-new-reaches',type=int,default=0,help='0=all, else limit new A100 reach predictions per invocation')
    a=ap.parse_args()
    if a.mode=='selftest':test();return
    root=a.root;out=a.output or root/OUT
    if a.mode=='preflight':preflight(root,out)
    elif a.mode=='infer':infer(root,out,a.device,a.max_new_reaches)
    elif a.mode=='freeze':freeze(root,out)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('[166g FATAL]',e,file=sys.stderr);traceback.print_exc();sys.exit(2)
