#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
162d1/162d2 v1.1 -- Q-blind frozen five-fold WSE historical inference PILOT.
Frozen historical EE GeoTIFFs may have blank band descriptions: validated positional adapter.
Run mandatory --mode audit-tiff after original plan and before inference.

Read 162c-approved C-native HLS source160 inventory; deterministic, fold-stratified
sample of 5 reaches per fold (T>=35); pass the exact original 22-model
source160->center128 reader, fold TRAIN-only normalization and frozen checkpoint.
For T>30, use overlapping 30-image windows (step 10; last window right-aligned).
Evaluate stability of independent window predictions *on identical shared dates*.
NO mixing of unaligned raw scores, NO global historical ranks, NO labels/Q,
NO model training, NO Earth Engine, NO model-selection on historical discharge.

Modes: selftest, plan, infer, report. Run on C machine using PowerShell:
 python -u <PROJECT_ROOT>\code\global\162d_A100_history_window_pilot_v1.py --mode selftest
 python -u <PROJECT_ROOT>\code\global\162d_A100_history_window_pilot_v1.py --mode plan
 python -u <PROJECT_ROOT>\code\global\162d_A100_history_window_pilot_v1_1.py --mode audit-tiff
 python -u <PROJECT_ROOT>\code\global\162d_A100_history_window_pilot_v1_1.py --mode infer
 python -u <PROJECT_ROOT>\code\global\162d_A100_history_window_pilot_v1.py --mode report

All files and selection are local. Pilot outputs are exploratory window scores only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

VERSION = '162d_A100_history_window_pilot_v1_20261014'  # Frozen PLAN identity; do not change.
RUN_VERSION = '162d_A100_history_window_pilot_v1_1_20261014_unlabelled_HLS_bands'
READER_POLICY = '162d_HLS_7band_unlabelled_verified_position_v1'
EXPECTED_HLS_BAND_ORDER = ('BLUE','GREEN','RED','NIR','SWIR1','SWIR2','FMASK')
SOURCE_BANDS = {'HLSL30':('B2','B3','B4','B5','B6','B7'),
                'HLSS30':('B2','B3','B4','B8A','B11','B12')}
# Band mapping is frozen by upstream 161f6a.mosaic_image and 161f6c getDownloadURL(bands=...);
# EE GeoTIFF export omits per-band DESCRIPTIONS. Do NOT modify original TIFF files.
UPSTREAM_WRITER = '161f6a_download_pilot146_strict_hls_source160_v1 + 161f6c_global1951_fast_hls_download_qa_v1_2'
ROOT = Path(__file__).resolve().parents[2]
HLS_ROOT_MARKER = 'hls30_final2467_historical_source160_v1'
EXCLUDED_REACHES = {'64271000091'}  # frozen manually audited estuary exclusion
SALT = '162d_pilot_qblind_hash_stratified_v1'
L_MAX, STEP, MIN_OVERLAP = 30, 10, 15
INV_NAME = '01_history_approved_C_native_inference_INPUT_NOT_PREDICTED.csv.gz'
CONTRACT_NAME = '02_C_transfer_and_models_contract.json'


def die(s):
    raise RuntimeError(str(s))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save_json(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.part')
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def save_csv(p, x, gzip=False):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.part')
    x.to_csv(tmp, index=False, compression=('gzip' if gzip else None))
    os.replace(tmp, p)


def normid(x):
    s = str(x).strip()
    return s[:-2] if s.endswith('.0') and s[:-2].isdigit() else s


def windows(n, length=L_MAX, step=STEP):
    if n < 1: die('Empty scene list')
    if n <= length: return [(0, n)]
    starts = list(range(0, n - length + 1, step))
    if starts[-1] != n - length: starts.append(n - length)
    spans = [(k, k + length) for k in starts]
    if spans[0][0] != 0 or spans[-1][1] != n: die('Window coverage failure')
    if any(spans[i][1] - spans[i+1][0] < MIN_OVERLAP for i in range(len(spans)-1)):
        die('Window overlap too small -- disallow unanchored inference')
    return spans


def score_rank(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    ix = np.argsort(x, kind='mergesort')
    result = np.empty(n, dtype=float)
    start = 0
    while start < n:
        end = start + 1
        while end < n and x[ix[end]] == x[ix[start]]:
            end += 1
        result[ix[start:end]] = (start + 1 + end) / 2
        start = end
    return result


def corr_rank(x, y):
    if len(x) < 3: return float('nan')
    a = score_rank(x); b = score_rank(y)
    a -= a.mean(); b -= b.mean()
    den = np.sqrt(float(np.sum(a*a) * np.sum(b*b)))
    return float(np.sum(a*b)/den) if den > 0 else float('nan')


def sign_agreement(x, y):
    # Compare predictions from two windows for the SAME dates; no WSE labels.
    a = np.asarray(x, float); b = np.asarray(y, float)
    i, j = np.triu_indices(len(a), 1)
    s1 = np.sign(a[i]-a[j]); s2 = np.sign(b[i]-b[j])
    equivalent = (s1 == s2)
    both_tie = (s1 == 0) & (s2 == 0)
    one_tie = (s1 == 0) ^ (s2 == 0)
    strict_comp = (s1 != 0) & (s2 != 0)
    return {'pairs_all':int(len(i)), 'pairs_strict_both':int(strict_comp.sum()),
            'order_agreement_strict':float(np.mean(equivalent[strict_comp])) if strict_comp.any() else float('nan'),
            'pair_relation_agreement_all':float(np.mean(equivalent)) if len(i) else float('nan'),
            'both_tie_pairs':int(both_tie.sum()),'one_tie_pairs':int(one_tie.sum()),
            'reversal_pairs':int(((s1*s2)<0).sum())}


def remap_model(s, root):
    raw = str(s).replace('/', '\\'); lo = raw.lower(); anchor = '\\swot\\'
    if anchor not in lo: die('Model path lacks SWOT root anchor: '+raw)
    tail = PureWindowsPath(raw[lo.index(anchor)+len(anchor):])
    if '..' in tail.parts: die('Unsafe model path '+raw)
    return root.joinpath(*tail.parts)


def scene_path(row, root):
    rel = PureWindowsPath(str(row['relative_to_data']))
    if not rel.parts or rel.parts[0].lower() != HLS_ROOT_MARKER.lower() or '..' in rel.parts:
        die('Not a valid 162c historical source160 relative path: '+str(rel))
    p = root.joinpath('data', *rel.parts)
    native = str(row['C_native_source160_path']).replace('/', '\\').lower()
    if str(PureWindowsPath(str(p))).lower() != native:
        die('C-native path and remapped inventory path disagree: '+native+' / '+str(p))
    return p


def get_inputs(a):
    root = a.root
    out = a.out or root/'outputs'/'history162d_A100_window_pilot_v1'
    old = a.old or root/'outputs'/'history162c_A100_WSE_inference_preflight_v1'
    inventory = a.inventory or old/INV_NAME
    contract = a.transfer_contract or old/CONTRACT_NAME
    model_map = a.fold_map or root/'outputs'/'final_wse_hydro5fold_scope_clean_oof_v1'/'04_fold_checkpoint_map_scope_clean.csv'
    model_code = root/'code'/'22_train_s1_rank_amp_twohead_v1_1.py'
    for p in (inventory, contract, model_map, model_code):
        if not p.is_file(): die('Missing prerequisite: '+str(p))
    ctr = json.loads(contract.read_text(encoding='utf-8'))
    if ctr.get('status') != 'PASS_FILES_AND_CHECKPOINTS_READY_FOR_MODEL_PARITY':
        die('162c contract not a full PASS')
    if ctr.get('files_checked') != 76009 or ctr.get('total_QA_PASS_TIFFs') != 76009 or ctr.get('issues'):
        die('162c transfer count/issue gate failed')
    inv = pd.read_csv(inventory, dtype={'reach_id':str,'logical_scene_key':str,'observation_date':str}, low_memory=False)
    necessary = {'reach_id','final_hydro_fold','observation_date','logical_scene_key','relative_to_data','bytes','C_native_source160_path'}
    if missing := necessary - set(inv.columns): die('162c inventory missing: '+str(sorted(missing)))
    inv['reach_id'] = inv.reach_id.map(normid)
    if len(inv) != 76009 or inv.logical_scene_key.duplicated().any() or inv[['reach_id','observation_date']].duplicated().any():
        die('162c historical 76,009-event identity invariant broken')
    if set(inv.final_hydro_fold.astype(int)) != set(range(5)) or (inv.groupby('reach_id').final_hydro_fold.nunique()>1).any():
        die('Historical five-fold mapping inconsistent')
    inv = inv.loc[~inv.reach_id.isin(EXCLUDED_REACHES)].copy()
    if not inv['observation_date'].str.fullmatch(r'\d{4}-\d{2}-\d{2}').all():
        die('Historical dates invalid')
    inv = inv.sort_values(['reach_id','observation_date','logical_scene_key'], kind='stable').reset_index(drop=True)
    fm = pd.read_csv(model_map)
    if set(fm.final_hydro_fold.astype(int)) != set(range(5)) or len(fm)!=5:
        die('Exactly five frozen fold mappings required')
    folds = {}
    for rr in fm.itertuples(index=False):
        f = int(rr.final_hydro_fold)
        ck = remap_model(rr.checkpoint,root); norm = remap_model(rr.normalization,root)
        if not ck.is_file() or not norm.is_file(): die('Missing fold checkpoint/norm '+str(f))
        obj = json.loads(norm.read_text(encoding='utf-8'))
        mean = np.asarray(obj.get('mean',[]),dtype=np.float32); std=np.asarray(obj.get('std',[]),dtype=np.float32)
        if mean.shape!=(6,) or std.shape!=(6,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
            die('Invalid fold TRAIN-only six-band normalization '+str(norm))
        if obj.get('split_used','TRAIN_ONLY') != 'TRAIN_ONLY': die('Normalization not TRAIN_ONLY')
        if obj.get('clip_before_normalization',False): die('Frozen scratch normalization must not clip')
        folds[f] = {'ck':ck,'norm':norm,'mean':mean,'std':std}
    return root, out, inv, inventory, contract, model_map, model_code, folds


def plan(a):
    root,out,inv,ip,cp,mp,model_code,folds = get_inputs(a)
    if a.sites_per_fold < 1 or a.sites_per_fold>25 or a.min_dates<31 or a.min_dates>40:
        die('Pilot plan requires 1..25 per fold and 31..40 minimum dates')
    sizes=inv.groupby(['final_hydro_fold','reach_id']).size().rename('historical_T').reset_index()
    candidate=sizes.loc[sizes.historical_T>=a.min_dates].copy()
    candidate['hash_order']=candidate.reach_id.map(lambda x:hashlib.sha256((SALT+'|'+x).encode()).hexdigest())
    selected = candidate.sort_values(['final_hydro_fold','hash_order']).groupby('final_hydro_fold',sort=True).head(a.sites_per_fold)
    selected = selected.sort_values(['final_hydro_fold','hash_order']).reset_index(drop=True)
    if len(selected)!=5*a.sites_per_fold: die('Insufficient site count for one fold')
    selected['selection_policy']=SALT
    selected['n_windows']=selected.historical_T.map(lambda n:len(windows(int(n))))
    if out.exists() and (out/'01_selected_reaches.csv').is_file() and not a.overwrite_plan:
        die('Plan exists, preserve frozen sample; add --overwrite-plan ONLY before inference')
    if a.overwrite_plan and ((out/'04_window_predictions.csv.gz').exists() or
                              any((out/'cache').glob('reach_*.csv.gz'))):
        die('Cannot overwrite pilot selection after any model prediction cache exists; use another --out')
    sr=inv.loc[inv.reach_id.isin(selected.reach_id)].copy()
    sr=sr.merge(selected[['reach_id','historical_T','selection_policy']],on='reach_id',validate='many_to_one')
    sr['scene_order0']=sr.groupby('reach_id').cumcount()
    spans=[]
    for rr in selected.itertuples(index=False):
        for k,(left,right) in enumerate(windows(int(rr.historical_T))):
            spans.append({'reach_id':rr.reach_id,'final_hydro_fold':int(rr.final_hydro_fold),
                          'historical_T':int(rr.historical_T), 'window_id':f'w{k:02d}',
                          'left_index0':left, 'right_exclusive0':right,'window_T':right-left})
    wp=pd.DataFrame(spans)
    # Before any A100 work, check that 25*~40 unique selected images are intact.
    paths=[]; file_hashes=[]
    for i,row in enumerate(sr.to_dict('records')):
        p=scene_path(row, root)
        if not p.is_file():die('Pilot TIFF missing: '+str(p))
        if p.stat().st_size!=int(row['bytes']):die('Pilot TIFF file size mismatch: '+str(p))
        paths.append(str(p));file_hashes.append(sha(p))
        if (i+1)%250==0:print(f'[PILOT TIFF] SHA256 verified {i+1}/{len(sr)}',flush=True)
    sr['verified_C_tif_path']=paths
    sr['verified_C_tif_SHA256']=file_hashes
    out.mkdir(parents=True,exist_ok=True)
    save_csv(out/'01_selected_reaches.csv', selected)
    save_csv(out/'02_pilot_window_plan.csv',wp)
    save_csv(out/'03_pilot_scene_plan.csv.gz',sr,gzip=True)
    save_json(out/'00_pilot_plan_contract.json',{
        'version':VERSION,'status':'PILOT_PLAN_READY_NOT_PREDICTED',
        'sites':len(selected),'scenes':len(sr),'windows':len(wp),
        'folds':selected.groupby('final_hydro_fold').size().astype(int).to_dict(),
        'strategy':SALT,'min_dates':a.min_dates,'sites_per_fold':a.sites_per_fold,
        'l_max':L_MAX,'window_step':STEP,'min_adjacent_overlap':MIN_OVERLAP,
        'inventory_sha256':sha(ip),'162c_contract_sha256':sha(cp),'fold_map_sha256':sha(mp),
        'selected_reaches_sha256':sha(out/'01_selected_reaches.csv'),
        'window_plan_sha256':sha(out/'02_pilot_window_plan.csv'),
        'scene_plan_sha256':sha(out/'03_pilot_scene_plan.csv.gz'),
        'training_module_sha256':sha(model_code),
        'scientific_limits':'NO SWOT labels or Q, no inferred absolute WSE, raw scores not comparable across windows',
        'excluded_estuary':sorted(EXCLUDED_REACHES)})
    print(f'[162d PLAN] PASS reaches={len(selected)}, unique_TIFFs={len(sr)}, windows={len(wp)}, per_fold={a.sites_per_fold}',flush=True)
    print('OUTPUT',out,flush=True)


def check_plan(a):
    root,out,inv,ip,cp,mp,model_code,folds=get_inputs(a)
    pc=out/'00_pilot_plan_contract.json'
    if not pc.is_file():die('Missing frozen pilot plan; run --mode plan first')
    j=json.loads(pc.read_text(encoding='utf-8'))
    if j.get('status')!='PILOT_PLAN_READY_NOT_PREDICTED' or j.get('version')!=VERSION:
        die('Invalid 162d pilot selection contract')
    verify={'inventory_sha256':ip,'162c_contract_sha256':cp,'fold_map_sha256':mp,
            'selected_reaches_sha256':out/'01_selected_reaches.csv',
            'window_plan_sha256':out/'02_pilot_window_plan.csv',
            'scene_plan_sha256':out/'03_pilot_scene_plan.csv.gz',
            'training_module_sha256':model_code}
    for key,p in verify.items():
        if sha(p)!=j.get(key):die('Pilot immutable input/selection SHA mismatch: '+key)
    selected=pd.read_csv(out/'01_selected_reaches.csv',dtype={'reach_id':str})
    scenes=pd.read_csv(out/'03_pilot_scene_plan.csv.gz',dtype={'reach_id':str,'logical_scene_key':str})
    wp=pd.read_csv(out/'02_pilot_window_plan.csv',dtype={'reach_id':str})
    if len(selected)!=j['sites'] or len(scenes)!=j['scenes'] or len(wp)!=j['windows']:
        die('Pilot manifest count mismatch')
    if scenes.logical_scene_key.duplicated().any(): die('Pilot scene keys duplicated')
    for rr in selected.itertuples(index=False):
        g=scenes.loc[scenes.reach_id==rr.reach_id].sort_values('scene_order0')
        if len(g)!=rr.historical_T or not np.array_equal(g.scene_order0.to_numpy(int),np.arange(rr.historical_T)):
            die('Pilot dates/order mismatch: '+rr.reach_id)
    return root,out,scenes,wp,selected,model_code,folds,j


def import_model(path):
    spec=importlib.util.spec_from_file_location('swot_162d_historical_tw_head',path)
    if spec is None or spec.loader is None: die('Cannot import exact historic module')
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    if str(path.parent) not in sys.path:sys.path.insert(0,str(path.parent))
    spec.loader.exec_module(m)
    if m.L_MAX!=L_MAX or m.SOURCE_SIZE!=160 or m.CROP_SIZE!=128:
        die('Original model expected geometry not center128/30')
    return m


def model_for_fold(M, entry, device):
    import torch
    try: ck=torch.load(entry['ck'],map_location='cpu',weights_only=False)
    except TypeError:ck=torch.load(entry['ck'],map_location='cpu')
    if 'model_state_dict' not in ck:die('Frozen checkpoint lacks model_state_dict')
    obj=M.build_model('s1_scratch_context')
    obj.load_state_dict(ck['model_state_dict'],strict=True)
    return obj.to(device).eval(), str(ck.get('epoch','UNKNOWN'))


def _validate_historical_tiff(M, path, row, entry, decode=True):
    """Read approved 161f6c GeoTIFF; only adapt absent band DESCRIPTIONS.

    The upstream writer makes bands 1..7 in BLUE,GREEN,RED,NIR,SWIR1,SWIR2,FMASK
    order, even when EE/rasterio provides no band descriptions. Both full-scene
    Fmask/NoData QA and model crop/normalization match frozen source routines.
    Never rename or overwrite the original GeoTIFF.
    """
    import rasterio
    from rasterio.windows import Window
    path = str(path)
    key = str(row['logical_scene_key'])
    product = str(row['product'])
    if product not in SOURCE_BANDS: die('Unknown historical HLS product '+product+' '+key)
    expected_stem=key.replace('__','_')
    if Path(path).stem!=expected_stem:
        die('Historical TIFF filename disagrees with frozen logical_scene_key '+key+' '+path)
    with rasterio.open(path) as ds:
        if ds.count!=7 or ds.width!=160 or ds.height!=160:
            die('Historical TIFF shape/band count invalid: '+path)
        if any(str(t).lower()!='float32' for t in ds.dtypes):
            die('Historical TIFF dtype must be float32 from frozen EE .toFloat(): '+path+' '+str(ds.dtypes))
        if ds.crs is None or not ds.crs.is_projected:
            die('Missing/unprojected historical HLS CRS: '+path)
        tr=ds.transform
        if (abs(tr.a-30)>1e-3 or abs(tr.e+30)>1e-3 or abs(tr.b)>1e-6 or abs(tr.d)>1e-6):
            die('Historical TIFF 30m pixel grid mismatch: '+path+' '+str(tr))
        descriptions=tuple((v or '').strip() for v in ds.descriptions)
        if descriptions==EXPECTED_HLS_BAND_ORDER: descriptor_policy='LABELLED_ORIGINAL'
        elif descriptions==('',)*7: descriptor_policy='UNLABELLED_UPSTREAM_POSITIONAL'
        else: die('Partially labelled or unexpected band descriptions: '+str(descriptions)+' '+path)
        full=ds.read().astype(np.float32,copy=False)
        reflect=full[:6];fmask=full[6]
        # EXACT 161f6c local_counts() integer 1% QA policy.
        bad_ref=(~np.isfinite(reflect).all(axis=0)) | (np.abs(reflect+9999)<1e-4).any(axis=0)
        nodata=bad_ref | ~np.isfinite(fmask) | (np.rint(fmask)==255)
        valid=~nodata
        fm_finite=fmask[valid]
        if fm_finite.size and (np.any(np.abs(fm_finite-np.rint(fm_finite))>1e-4)
             or np.any(fm_finite<0) or np.any(fm_finite>255)):
            die('Band 7 is not valid integer-valued HLS Fmask: '+path)
        bits=np.rint(np.nan_to_num(fmask,nan=255)).astype(np.uint16)
        strict=((bits & sum(1<<b for b in (1,2,3,4)))!=0)&valid
        relaxed=((bits & sum(1<<b for b in (1,3,4)))!=0)&valid
        counts={'nodata_pixels':int(nodata.sum()),'strict_bad_pixels':int(strict.sum()),
                'relaxed_bad_pixels':int(relaxed.sum())}
        for col, actual in counts.items():
            if col not in row or pd.isna(row[col]):
                die('Frozen 162c inventory missing actual '+col+' on '+key)
            if actual!=int(row[col]):
                die('162c frozen QA mismatch: '+col+' expected='+str(row[col])+
                    ' actual='+str(actual)+' scene='+key)
            if actual>256+1e-9:
                die('Historical HLS 1% strict QA failed: '+col+' '+key)
        if not decode: 
            valid_ref=reflect[:,valid]
            med=float(np.median(np.abs(valid_ref))) if valid_ref.size else float('nan')
            return None,0.,0,{'description_policy':descriptor_policy,
                'qa':counts,'median_abs_reflectance':med,'dtype':'float32','crs':str(ds.crs),
                'source_bands':SOURCE_BANDS[product]}
        if descriptor_policy=='LABELLED_ORIGINAL':
            # Strict re-use of existing 22-model reader for normal training-format scenes.
            temp=M.HLSSequenceDataset.__new__(M.HLSSequenceDataset)
            temp.preprocess='scratch';temp.scratch_mean=entry['mean'];temp.scratch_std=entry['std']
            model_x, frac, count=M.HLSSequenceDataset._read_center128(temp,path)
        else:
            # EXACT model _read_center128(), minus the descriptions-only guard.
            center=reflect[:,16:144,16:144]
            original_valid=np.all(np.isfinite(center),axis=0)
            if ds.nodata is not None:
                original_valid &= np.all(center!=float(ds.nodata),axis=0)
            missing=~original_valid
            count=int(missing.sum());frac=count/(128*128)
            if frac>0.01+1e-12:
                die('Frozen model center128 reflectance invalid ratio > 1%: '+path)
            model_x=(center-entry['mean'][:,None,None])/entry['std'][:,None,None]
            if count:model_x[:,missing]=0.
            if not np.isfinite(model_x).all():die('Nonfinite historical normalized reflectance '+path)
            model_x=model_x.astype(np.float32,copy=False)
        if model_x.shape!=(6,128,128):die('Historical image shape wrong '+path)
        return model_x,frac,count,{'description_policy':descriptor_policy,
            'qa':counts,'crs':str(ds.crs),'source_bands':SOURCE_BANDS[product]}


def read_reach(M, g, entry):
    xs=[]; invalid=[]; policies={}
    for row in g.to_dict('records'):
        x, frac, cnt, info=_validate_historical_tiff(M,row['verified_C_tif_path'],row,entry)
        xs.append(x);invalid.append(frac)
        pol=info['description_policy'];policies[pol]=policies.get(pol,0)+1
    return np.stack(xs),np.asarray(invalid),policies


def _compare_frozen_training_input_scale(root, hist_median_abs):
    """Empirical RAW input-scale safety check against frozen 165b/161g5 HLS scenes.

    No ground-truth WSE or Q is read: uses only TIFF paths from frozen 165b
    experimental subset. A factor-of-100/10000 scale mismatch must be rejected.
    """
    import rasterio
    ref_index=root/'outputs'/'wse165b_mechanism_audit_v1'/'03_selected_frozen_events.csv.gz'
    if not ref_index.is_file():
        die('Cannot verify historical/training reflectance scale: missing '+str(ref_index)+
            '; transfer 165b event inventory (already used in 165c1)')
    refs=pd.read_csv(ref_index,dtype={'reach_id':str},low_memory=False)
    required={'final_hydro_fold','local_tif_path'}
    if required-set(refs.columns):die('165b frozen training reference missing path/fold columns')
    samples=(refs.sort_values('reach_id',kind='stable')
             .groupby('final_hydro_fold',sort=True,group_keys=False).head(3))
    values=[];checked_paths=[]
    for row in samples.itertuples(index=False):
        path=remap_model(row.local_tif_path,root)
        if not path.is_file():die('Missing 165b frozen training raw HLS ref '+str(path))
        with rasterio.open(path) as src:
            if src.count!=7 or src.width!=160 or src.height!=160:
                die('165b training TIFF bad dimensions '+str(path))
            desc=tuple((v or '').strip() for v in src.descriptions)
            if desc!=EXPECTED_HLS_BAND_ORDER:
                die('Training 165b TIFF does not have frozen seven-band names '+str(path))
            a=src.read(indexes=[1,2,3,4,5,6],window=rasterio.windows.Window(16,16,128,128)).astype(np.float32)
            valid=np.isfinite(a).all(axis=0)
            if src.nodata is not None: valid &= (a!=float(src.nodata)).all(axis=0)
            if not np.any(valid):die('Empty training optical ref '+str(path))
            values.append(float(np.median(np.abs(a[:,valid]))))
            checked_paths.append(str(path))
    if len(values)<10:die('Insufficient training reference scenes for reflectance scale check')
    train_mag=float(np.median(values)); hist_mag=float(hist_median_abs)
    if not (np.isfinite(train_mag) and np.isfinite(hist_mag) and train_mag>1e-7 and hist_mag>1e-7):
        die('Cannot compare original training and historical reflectance scales')
    ratio=hist_mag/train_mag
    if not (0.05 <= ratio <= 20.):
        die(f'Historical/training HLS reflectance scale mismatch: historical={hist_mag:.5g} '
            f'training={train_mag:.5g} ratio={ratio:.5g}; DO NOT infer with mismatched units')
    return {'reference_source':str(ref_index),'training_reference_n':len(values),
            'training_reference_median_abs_reflectance':train_mag,
            'historical_median_abs_reflectance':hist_mag,
            'history_over_training_raw_scale_ratio':ratio,
            'scale_guard':'0.05 <= historical/training median abs raw six-band reflectance <= 20',
            'reference_TIFF_paths':checked_paths}

def audit_tiff(a):
    # Offline exact TIFF QA, band-order provenance and input value distribution.
    # MUST PASS before A100 run; no inference is performed here.
    root,out,scenes,wp,sel,code,folds,plan_data=check_plan(a)
    policies={}; med_by_product={}; counts=0
    for row in scenes.to_dict('records'):
        path=scene_path(row,root)
        if not path.is_file() or path.stat().st_size!=int(row['bytes']) or sha(path)!=row['verified_C_tif_SHA256']:
            die('Pilot TIFF changed since plan: '+str(path))
        arr,frac,count,info=_validate_historical_tiff(None,path,row,folds[int(row['final_hydro_fold'])],decode=False)
        pol=info['description_policy'];policies[pol]=policies.get(pol,0)+1
        med_by_product.setdefault(row['product'],[]).append(info['median_abs_reflectance'])
        counts+=1
        if counts%250==0:print(f'[AUDIT] source160 {counts}/{len(scenes)} matched to 162c pixel QA',flush=True)
    med={p:float(np.median(v)) for p,v in med_by_product.items()}
    overall_med=float(np.median([v for values in med_by_product.values() for v in values]))
    scale=_compare_frozen_training_input_scale(root,overall_med)
    contract={'version':RUN_VERSION,'status':'PILOT_HLS_BAND_AND_QA_AUDITED',
              'scenes':counts,'reaches':len(sel),'description_policies':policies,
              'source_band_mapping':{p:list(v) for p,v in SOURCE_BANDS.items()},
              'export_order':list(EXPECTED_HLS_BAND_ORDER),'upstream_writer':UPSTREAM_WRITER,
              'median_abs_reflectance_by_product':med,
              'empirical_training_history_scale_check':scale,
              'scientific_limit':'Unlabelled EE TIFF positional order is supported by frozen exporter code and exact 162c Fmask/NoData QA; raw six-band magnitude is checked against original frozen 165b training TIFFs. This does NOT prove identical acquisition-domain distributions or WSE accuracy.',
              'input_plan_sha256':sha(out/'00_pilot_plan_contract.json'),
              'scene_plan_sha256':sha(out/'03_pilot_scene_plan.csv.gz'),
              'model_code_sha256':sha(code),
              'training':False,'EE_requests':0,'Q_read':False}
    save_json(out/'03b_historical_HLS_band_QA_audit.json',contract)
    print('[162d HLS AUDIT]',json.dumps(contract,indent=2,ensure_ascii=False),flush=True)


def check_historical_audit(out,pl,code,scenes):
    ap=out/'03b_historical_HLS_band_QA_audit.json'
    if not ap.is_file():die('Run --mode audit-tiff first (mandatory 162d v1.1 band/QA audit)')
    j=json.loads(ap.read_text(encoding='utf8'))
    if (j.get('status')!='PILOT_HLS_BAND_AND_QA_AUDITED' or j.get('version')!=RUN_VERSION
        or j.get('scenes')!=len(scenes)
        or j.get('input_plan_sha256')!=sha(out/'00_pilot_plan_contract.json')
        or j.get('scene_plan_sha256')!=sha(out/'03_pilot_scene_plan.csv.gz')
        or j.get('model_code_sha256')!=sha(code)):
        die('Historical HLS band/QA audit incompatible with frozen plan or training code')
    return ap,j

def infer(a):
    import torch
    root,out,scenes,wp,sel,code,folds,plan_data=check_plan(a)
    if not torch.cuda.is_available() and a.device.startswith('cuda'):
        die('CUDA A100 requested but unavailable')
    device=torch.device(a.device)
    if device.type=='cuda':
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():die('A100 BF16 capability required')
    if a.device=='cpu' and not a.allow_cpu:die('CPU inference requires explicit --allow-cpu, only for diagnostic testing')
    audit_path, audit_data=check_historical_audit(out,plan_data,code,scenes)
    M=import_model(code)
    cache=out/'cache';cache.mkdir(exist_ok=True)
    results={}
    epochs={}
    model_sha={};norm_sha={}
    for fold in range(5):
        ss=sel.loc[sel.final_hydro_fold==fold]
        if ss.empty:continue
        ck_sha=sha(folds[fold]['ck']); nm_sha=sha(folds[fold]['norm'])
        model_sha[str(fold)]=ck_sha;norm_sha[str(fold)]=nm_sha
        model, epoch=model_for_fold(M,folds[fold],device)
        epochs[str(fold)]=epoch
        print(f'[FOLD{fold}] frozen epoch={epoch}, reaches={len(ss)}',flush=True)
        for rr in ss.itertuples(index=False):
            rid=str(rr.reach_id); out_one=cache/f'reach_{rid}.csv.gz'
            meta_one=cache/f'reach_{rid}.contract.json'
            if out_one.is_file() or meta_one.is_file():
                if not out_one.is_file() or not meta_one.is_file():die('Partial reach cache, cannot resume: '+rid)
                cm=json.loads(meta_one.read_text(encoding='utf-8'))
                if (cm.get('plan_sha256')!=sha(out/'00_pilot_plan_contract.json') or
                    cm.get('ck_sha256')!=ck_sha or cm.get('norm_sha256')!=nm_sha or
                    cm.get('pred_sha256')!=sha(out_one) or
                    cm.get('reader_policy')!=READER_POLICY or
                    cm.get('HLS_audit_sha256')!=sha(audit_path)):
                    die('Stale/replaced reach cache rejected: '+rid)
                existing=pd.read_csv(out_one,dtype={'reach_id':str,'logical_scene_key':str})
                subp=wp.loc[wp.reach_id==rid]
                expected=sum(int(q.window_T) for q in subp.itertuples(index=False))
                if len(existing)!=expected or existing.logical_scene_key.isna().any():die('Incomplete cached reach: '+str(out_one))
                expect_keys=[]
                source=scenes.loc[scenes.reach_id==rid].sort_values('scene_order0')
                for ww in subp.itertuples(index=False):
                    expect_keys.extend([(ww.window_id,k) for k in source.iloc[int(ww.left_index0):int(ww.right_exclusive0)].logical_scene_key])
                got_keys=list(existing[['window_id','logical_scene_key']].itertuples(index=False,name=None))
                if got_keys!=expect_keys:die('Cached reach window-scene identities differ: '+rid)
                results[rid]=existing
                print(f'[RESUME] fold{fold} {rid}',flush=True)
                continue
            g=scenes.loc[scenes.reach_id==rid].sort_values('scene_order0')
            if int(g.final_hydro_fold.iloc[0])!=fold or len(g)!=int(rr.historical_T):die('Fold/T mismatch on '+rid)
            for row in g.to_dict('records'):
                p=scene_path(row,root)
                if not p.is_file() or p.stat().st_size!=int(row['bytes']) or sha(p)!=row['verified_C_tif_SHA256']:
                    die('Transferred source TIFF size/SHA changed: '+str(p))
            images, invalid, reader_policies=read_reach(M,g,folds[fold])
            if len(images)!=int(rr.historical_T):die('Input stack size mismatch')
            rows=[]
            for w in wp.loc[wp.reach_id==rid].itertuples(index=False):
                subset=images[int(w.left_index0):int(w.right_exclusive0)]
                n=len(subset)
                if n!=int(w.window_T) or n>30:die('Window index mismatch')
                x=torch.zeros((1,L_MAX,6,128,128),dtype=torch.float32,device=device)
                m=torch.zeros((1,L_MAX),dtype=torch.bool,device=device)
                x[0,:n]=torch.from_numpy(subset).to(device)
                m[0,:n]=True
                with torch.inference_mode(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    outputs=model(x,m)
                    pred=(outputs[0] if isinstance(outputs,(tuple,list)) else outputs)[0,:n]
                vals=pred.float().detach().cpu().numpy()
                if not np.isfinite(vals).all():die('Nonfinite predicted WSE rank scores')
                items=g.iloc[int(w.left_index0):int(w.right_exclusive0)].reset_index(drop=True)
                for j, r in enumerate(items.itertuples(index=False)):
                    rows.append({'reach_id':rid,'final_hydro_fold':fold,'historical_T':int(rr.historical_T),
                                 'window_id':w.window_id,'window_position0':j,
                                 'scene_order0':int(r.scene_order0), 'logical_scene_key':str(r.logical_scene_key),
                                 'observation_date':str(r.observation_date),
                                 'raw_rank_score':float(vals[j]),'source_invalid_fraction':float(invalid[int(r.scene_order0)]),
                                 'model_epoch':epoch})
            result=pd.DataFrame(rows)
            save_csv(out_one,result,gzip=True)
            save_json(meta_one,{'version':RUN_VERSION,'reach_id':rid,'fold':fold,
                                'reader_policy':READER_POLICY,'reader_band_metadata_count':reader_policies,
                                'HLS_audit_sha256':sha(audit_path),
                                'plan_sha256':sha(out/'00_pilot_plan_contract.json'),
                                'ck_sha256':ck_sha,'norm_sha256':nm_sha,
                                'pred_sha256':sha(out_one)})
            results[rid]=result
            print(f'[INFER] fold{fold} reach={rid} T={rr.historical_T}, windows={len(wp.loc[wp.reach_id==rid])}, predicted_rows={len(result)}',flush=True)
        del model
        if device.type=='cuda':torch.cuda.empty_cache()
    all_rows=pd.concat([results[str(i)] for i in sel.reach_id],ignore_index=True)
    expected=int(wp.window_T.sum())
    if len(all_rows)!=expected or all_rows[['reach_id','window_id','logical_scene_key']].duplicated().any():
        die('Incomplete/duplicate pilot predictions')
    save_csv(out/'04_window_predictions.csv.gz',all_rows,gzip=True)
    save_json(out/'04b_inference_contract.json',{
        'version':RUN_VERSION,'status':'PILOT_INFERENCE_COMPLETE_NOT_GLOBAL_RANKED',
        'reader_policy':READER_POLICY,'HLS_audit_sha256':sha(audit_path),
        'source_band_order':list(EXPECTED_HLS_BAND_ORDER),
        'reaches':len(sel),'unique_historical_scenes':len(scenes),'window_prediction_rows':len(all_rows),
        'window_count':len(wp),'epochs_by_fold':epochs,
        'checkpoint_SHA256_by_fold':model_sha,'norm_SHA256_by_fold':norm_sha,
        'AMP':'BF16' if device.type=='cuda' else 'OFF',
        'training':False,'Earth_Engine_requests':0,'Q_or_SWOT_labels_read':False,
        'selection_contract_sha256':sha(out/'00_pilot_plan_contract.json'),
        'predictions_sha256':sha(out/'04_window_predictions.csv.gz'),
        'meaning':'Raw window-context scores only; DO NOT concatenate scores or claim historical WSE accuracy.'})
    print('[162d INFER] PILOT_INFERENCE_COMPLETE_NOT_GLOBAL_RANKED',flush=True)


def report(a):
    root,out,scenes,wp,sel,code,folds,pl=check_plan(a)
    audit_path, audit_data=check_historical_audit(out,pl,code,scenes)
    ctr=out/'04b_inference_contract.json';pred=out/'04_window_predictions.csv.gz'
    if not ctr.is_file() or not pred.is_file():die('Run --mode infer before report')
    cc=json.loads(ctr.read_text(encoding='utf-8'))
    if (cc['status']!='PILOT_INFERENCE_COMPLETE_NOT_GLOBAL_RANKED'
        or cc['predictions_sha256']!=sha(pred)
        or cc['selection_contract_sha256']!=sha(out/'00_pilot_plan_contract.json')
        or cc.get('HLS_audit_sha256')!=sha(audit_path)
        or cc.get('reader_policy')!=READER_POLICY):
        die('Incomplete or modified pilot inference output')
    if cc.get('AMP')!='BF16' and not a.allow_cpu:
        die('Only frozen A100 BF16 pilot can be scientifically reported; CPU dry-run requires --allow-cpu')
    z=pd.read_csv(pred,dtype={'reach_id':str,'logical_scene_key':str,'observation_date':str})
    if len(z)!=cc['window_prediction_rows'] or z[['reach_id','window_id','logical_scene_key']].duplicated().any():
        die('Window scores missing/duplicated')
    pairrows=[];reachrows=[]
    for rr in sel.itertuples(index=False):
        rid=str(rr.reach_id); g=z.loc[z.reach_id==rid]
        wlist=sorted(g.window_id.unique())
        overlaps=[]
        for ia, wa in enumerate(wlist):
            aa=g.loc[g.window_id==wa, ['logical_scene_key','raw_rank_score']]
            for wb in wlist[ia+1:]:
                bb=g.loc[g.window_id==wb,['logical_scene_key','raw_rank_score']]
                common=aa.merge(bb,on='logical_scene_key',suffixes=('_a','_b'),validate='one_to_one')
                if len(common)<MIN_OVERLAP:continue
                va=common.raw_rank_score_a.to_numpy(float)
                vb=common.raw_rank_score_b.to_numpy(float)
                stats=sign_agreement(va,vb)
                ov=corr_rank(va,vb)
                sd=float(np.std(va))
                slope=float(np.cov(va,vb,bias=True)[0,1]/np.var(va)) if sd>0 else float('nan')
                intercept=float(np.mean(vb)-slope*np.mean(va)) if np.isfinite(slope) else float('nan')
                d={'reach_id':rid,'final_hydro_fold':int(rr.final_hydro_fold),
                   'window_a':wa,'window_b':wb,'n_shared_dates':len(common),
                   'shared_date_spearman':ov,'raw_median_abs_diff':float(np.median(np.abs(va-vb))),
                   'raw_median_signed_shift':float(np.median(vb-va)),
                   'raw_affine_slope_diagnostic':slope,'raw_affine_intercept_diagnostic':intercept,
                   'shared_a_constant':bool(np.unique(va).size<2),
                   'shared_b_constant':bool(np.unique(vb).size<2),**stats}
                pairrows.append(d)
                overlaps.append(d)
        if len(wlist)>1 and not overlaps:die('Mult-window reach with no sufficient window overlap: '+rid)
        # Verify all historical events are covered; no attempt to rank them globally.
        if len(set(g.logical_scene_key))!=int(rr.historical_T):die('Window coverage incomplete: '+rid)
        near=[v for v in overlaps if int(v['window_b'][1:])==int(v['window_a'][1:])+1]
        if len(wlist)>1 and len(near)!=len(wlist)-1:die('Adjacent window overlap missing: '+rid)
        reachrows.append({'reach_id':rid,'final_hydro_fold':int(rr.final_hydro_fold),'historical_T':int(rr.historical_T),
                          'window_count':len(wlist),'adjacent_pairs':len(near),
                          'min_adjacent_overlap':min((q['n_shared_dates'] for q in near),default=0),
                          'median_adjacent_overlap_rho':float(np.median([q['shared_date_spearman'] for q in near])) if near else float('nan'),
                          'min_adjacent_overlap_rho':float(np.min([q['shared_date_spearman'] for q in near])) if near else float('nan'),
                          'mean_adjacent_order_agreement':float(np.mean([q['pair_relation_agreement_all'] for q in near])) if near else float('nan'),
                          'adjacent_reversal_pairs':sum(q['reversal_pairs'] for q in near),
                          'raw_window_median_shift_abs':float(np.median([abs(q['raw_median_signed_shift']) for q in near])) if near else float('nan'),
                          'constant_score_flag':bool(any(q['shared_a_constant'] or q['shared_b_constant'] for q in near))})
    pairs=pd.DataFrame(pairrows); reaches=pd.DataFrame(reachrows)
    if len(pairs)==0:die('No overlap pairs measured')
    save_csv(out/'05_shared_date_window_consistency.csv',pairs)
    save_csv(out/'06_reach_window_consistency.csv',reaches)
    by_fold=[]
    for fold, s in reaches.groupby('final_hydro_fold'):
        by_fold.append({'fold':int(fold),'reaches':len(s),
                        'median_overlap_rho':float(s.median_adjacent_overlap_rho.median()),
                        'min_overlap_rho':float(s.min_adjacent_overlap_rho.min()),
                        'median_order_agreement':float(s.mean_adjacent_order_agreement.median()),
                        'reversal_pairs':int(s.adjacent_reversal_pairs.sum()),
                        'median_abs_window_shift':float(s.raw_window_median_shift_abs.median())})
    summary=pd.DataFrame(by_fold);save_csv(out/'07_fold_consistency_summary.csv',summary)
    status=('PILOT_COMPLETE_WINDOW_DIAGNOSTICS_ONLY' if cc.get('AMP')=='BF16'
            else 'CPU_DIAGNOSTIC_ONLY_NOT_FOR_SCIENCE')
    rc={'version':RUN_VERSION,'status':status,
        'reader_policy':READER_POLICY,'HLS_audit_sha256':sha(audit_path),
        'reaches':len(reaches),'historical_dates':len(scenes),'window_comparisons':len(pairs),
        'min_common_dates':int(pairs.n_shared_dates.min()),
        'median_shared_date_spearman':float(pairs.shared_date_spearman.median()),
        'minimum_shared_date_spearman':float(pairs.shared_date_spearman.min()),
        'median_pair_relation_agreement_all':float(pairs.pair_relation_agreement_all.median()),
        'total_reversed_pairs':int(pairs.reversal_pairs.sum()),
        'n_reaches_overlap_rho_below_0p9':int((reaches.min_adjacent_overlap_rho<0.9).sum()),
        'n_reaches_overlap_rho_below_0p8':int((reaches.min_adjacent_overlap_rho<0.8).sum()),
        'n_reaches_with_score_constant':int(reaches.constant_score_flag.sum()),
        'selection_Qblind':True,'no_WSE_labels':True,'absolute_WSE_predicted':False,
        'global_historical_ranks_produced':False,'training':False,
        'limitation':'Window scores use different Transformer contexts; neither raw concatenation nor historical accuracy claims are permitted.',
        'next':'Inspect overlap stability, then freeze an alignment/aggregation protocol before global historical inference.'}
    save_json(out/'08_pilot_report_contract.json',rc)
    print(json.dumps(rc,ensure_ascii=False,indent=2),flush=True)
    print('OUTPUT',out,flush=True)


def selftest():
    assert windows(20)==[(0,20)]
    assert windows(30)==[(0,30)]
    assert windows(35)==[(0,30),(5,35)]
    assert windows(40)==[(0,30),(10,40)]
    assert windows(80)==[(0,30),(10,40),(20,50),(30,60),(40,70),(50,80)]
    x=np.arange(20,dtype=float)
    assert abs(corr_rank(x,2*x+5)-1)<1e-12
    assert abs(corr_rank(x,-x)+1)<1e-12
    p=sign_agreement(x,2*x+5)
    assert p['reversal_pairs']==0 and p['order_agreement_strict']==1
    assert sign_agreement(x,-x)['reversal_pairs']==190
    assert EXPECTED_HLS_BAND_ORDER==('BLUE','GREEN','RED','NIR','SWIR1','SWIR2','FMASK')
    assert SOURCE_BANDS['HLSL30']==('B2','B3','B4','B5','B6','B7')
    assert SOURCE_BANDS['HLSS30']==('B2','B3','B4','B8A','B11','B12')
    print('[162d SELFTEST] PASS -- overlap windows, ranking correlation, sign agreement',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['selftest','plan','audit-tiff','infer','report'],required=True)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--old',type=Path,help='Directory containing prior 162c transfer preflight outputs')
    ap.add_argument('--inventory',type=Path)
    ap.add_argument('--transfer-contract',type=Path)
    ap.add_argument('--fold-map',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--sites-per-fold',type=int,default=5)
    ap.add_argument('--min-dates',type=int,default=35)
    ap.add_argument('--overwrite-plan',action='store_true')
    ap.add_argument('--device',type=str,default='cuda:0')
    ap.add_argument('--allow-cpu',action='store_true',help='Test only, no scientific report from CPU instead of frozen A100 BF16')
    a=ap.parse_args()
    if a.mode=='selftest':selftest()
    elif a.mode=='plan':plan(a)
    elif a.mode=='audit-tiff':audit_tiff(a)
    elif a.mode=='infer':infer(a)
    else:report(a)

if __name__=='__main__':
    try:main()
    except Exception as ex:
        print('[162d FATAL]',repr(ex),file=sys.stderr,flush=True)
        traceback.print_exc();sys.exit(2)
