#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""170d: export water-fraction variability for the frozen 1,779 WSE reaches.

Reads ONLY existing 165c2f per-scene audit CSV.gz files, not image TIFFs.
No CNN inference/training, new HLS data, Earth Engine, internet, or gauge data.
Output is a small reach-level CSV and provenance contract for upload/170c ablation.

Two intentionally distinct water-fraction measures:
  corridor: target_water_frac_within_corridor, target SWORD buffered corridor
  center64: core_water_pix / (core_water_pix + core_nonwater_valid_pix)
Both are per-scene estimates, then per-reach temporal IQR = Q75-Q25.
Neither should be called identical to a Figure 6 SHAP feature without checking
that original feature's spatial mask and QA denominator.

C-machine PowerShell:
  $py='python'
  $s='<PROJECT_ROOT>\\code\\global\\170d_extract_WSE1779_water_fraction_IQR_v1.py'
  & $py -u $s

Optional: --root, --input, --master, --output, --no-check-sha.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

VERSION = '170d_wse1779_water_fraction_iqr_v1_20261110'
N_REACH = 1779
N_EVENTS = 45238
N_GROUPS = 390
FIELD_LIST = ['reach_id','swot_event_key','target_water_frac_within_corridor',
              'target_water_pix','core_water_pix','core_nonwater_valid_pix']

def sha256(path):
    d=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            d.update(b)
    return d.hexdigest()

def fail(s): raise RuntimeError(s)

def q(arr,q):
    return float(np.quantile(arr,q)) if len(arr) else float('nan')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--input',type=Path,default=None,help='Existing 165c2f output root')
    ap.add_argument('--master',type=Path,default=None,help='165c2f reach-level master CSV')
    ap.add_argument('--output',type=Path,default=None,help='New output directory')
    ap.add_argument('--no-check-sha',action='store_true',help='Skip original per-file scan SHA check; not recommended')
    args=ap.parse_args()
    inp=args.input or args.root/'outputs'/'wse165c2f_global1779_optical_visibility_v1'
    master_path=args.master or inp/'04_T20_1779_visibility_skill_master.csv'
    out=args.output or args.root/'outputs'/'170d_wse1779_water_fraction_IQR_v1'
    folder=inp/'per_reach'
    scan_file=inp/'03_scan_contract.json'
    print('170d version:',VERSION,flush=True)
    print('original 165c2f:',inp,flush=True)
    if not master_path.is_file():fail(f'Missing original reach master: {master_path}')
    if not folder.is_dir():fail(f'Missing original 165c2f per-reach directory: {folder}')
    if not scan_file.is_file():fail(f'Missing frozen 165c2f scan contract: {scan_file}')
    with open(scan_file,'r',encoding='utf-8') as f: scan=json.load(f)
    if scan.get('status')!='SCAN_COMPLETE_READY_TO_REPORT' or int(scan.get('reaches',-1))!=N_REACH or int(scan.get('events',-1))!=N_EVENTS:
        fail('165c2f scan incomplete or different population; will not silently substitute.')
    master=pd.read_csv(master_path,dtype={'reach_id':str,'final_hydro_group':str})
    if len(master)!=N_REACH or master.reach_id.nunique()!=N_REACH:
        fail('Reach master is not exactly 1,779 unique reaches')
    if master.final_hydro_group.nunique()!=N_GROUPS:
        fail('Master is not the frozen 390-network WSE population')
    if set(master.final_hydro_fold.astype(int))!={0,1,2,3,4}:
        fail('Master folds do not match 0..4')
    if int(master.optical_event_count.sum())!=N_EVENTS:
        fail('Reach event total does not match 45,238')
    expected=set(master.reach_id)
    files=sorted(folder.glob('*.csv.gz'))
    got={p.name.removesuffix('.csv.gz') for p in files}
    if len(files)!=N_REACH or got!=expected:
        fail(f'Incomplete/stale 165c2f per-reach files: {len(files)}, missing={list(expected-got)[:5]}, extra={list(got-expected)[:5]}')
    baseline=master.set_index('reach_id')
    signatures=scan.get('per_reach_sha256',{})
    records=[]
    seen=set();total=0
    for n,p in enumerate(files,1):
        rid=p.name.removesuffix('.csv.gz')
        if not args.no_check_sha:
            expected_sha=signatures.get(p.name)
            if expected_sha is None or sha256(p)!=expected_sha:
                fail(f'Source SHA mismatch, stop: {p.name}')
        df=pd.read_csv(p,dtype={'reach_id':str,'swot_event_key':str})
        missing=set(FIELD_LIST)-set(df.columns)
        if missing:fail(f'{p.name}: missing columns {missing}')
        if not df.reach_id.eq(rid).all():fail(f'{p.name}: reach_id mismatch')
        if len(df)!=int(baseline.loc[rid,'optical_event_count']):
            fail(f'{p.name}: number of scenes disagrees with frozen master')
        if df.swot_event_key.duplicated().any():fail(f'{p.name}: duplicate scene keys')
        ids=set(df.swot_event_key)
        if len(ids&seen):fail(f'{p.name}: repeated scene key across reaches')
        seen.update(ids)
        total+=len(df)
        corridor=pd.to_numeric(df.target_water_frac_within_corridor,errors='coerce').to_numpy(dtype=float)
        invalid_inf=np.isinf(corridor).any()
        if invalid_inf:fail(f'{p.name}: nonfinite corridor fraction')
        corridor=corridor[np.isfinite(corridor)]
        if len(corridor) and ((corridor<0).any() or (corridor>1+1e-6).any()):
            fail(f'{p.name}: corridor fractions outside [0,1]')
        pix=pd.to_numeric(df.core_water_pix,errors='coerce').to_numpy(dtype=float)
        no=pd.to_numeric(df.core_nonwater_valid_pix,errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(pix).all() or not np.isfinite(no).all() or (pix<0).any() or (no<0).any():
            fail(f'{p.name}: invalid pixel counts')
        denom=pix+no
        center=np.divide(pix,denom,out=np.full_like(pix,np.nan),where=denom>0)
        center=center[np.isfinite(center)]
        if len(center) and ((center<0).any() or (center>1+1e-6).any()):fail('Center64 fraction invalid')
        # Compare audited mean to original reach summary to protect denominator/QA consistency.
        if len(corridor) and abs(np.mean(corridor)-float(baseline.loc[rid,'mean_corridor_water_fraction']))>1e-6:
            fail(f'{p.name}: original mean corridor fraction mismatch')
        records.append({
            'reach_id':rid,'n_original_scenes':len(df),
            'n_valid_corridor_scenes':len(corridor),'n_valid_center64_scenes':len(center),
            'corridor_water_fraction_iqr':q(corridor,.75)-q(corridor,.25),
            'center64_water_fraction_iqr':q(center,.75)-q(center,.25),
            'corridor_water_fraction_p90_p10':q(corridor,.90)-q(corridor,.10),
            'center64_water_fraction_p90_p10':q(center,.90)-q(center,.10),
        })
        if n%250==0 or n==N_REACH:print(f'[170d] {n}/{N_REACH} reaches, {total}/{N_EVENTS} scenes',flush=True)
    if total!=N_EVENTS or len(seen)!=N_EVENTS:fail(f'Total/unique event count wrong: {total}/{len(seen)}')
    data=pd.DataFrame(records)
    if data.reach_id.nunique()!=N_REACH:fail('Wrong unique reach count')
    if (data.n_valid_corridor_scenes<10).any() or (data.n_valid_center64_scenes<10).any():
        # A warning, not a fabricated change in the study population.
        print('WARNING: At least one reach has <10 valid scenes for a water-fraction feature; these rows retain NaN/observed IQR, check imputation policy.',flush=True)
    if ((data.n_valid_corridor_scenes==0)|(data.n_valid_center64_scenes==0)).any():
        print('WARNING: Missing variation features on some reaches. Do not silently remove these reaches in classifier comparison.',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    data.sort_values('reach_id',kind='stable').to_csv(out/'01_WSE1779_optical_variation_features.csv',index=False,float_format='%.12g',encoding='utf-8')
    contract={
        'version':VERSION,'status':'PASS','reaches':N_REACH,'events':N_EVENTS,'hydro_groups':N_GROUPS,
        'main_source':'165c2f original frozen per-reach scene audit',
        'input_165c2f_folder':str(inp),'master_path':str(master_path),
        'master_sha256':sha256(master_path),'scan_contract_sha256':sha256(scan_file),
        'source_scan_sha_checked':not args.no_check_sha,
        'per_reach_water_fraction_method':{
            'corridor':'165c2f target_water_frac_within_corridor using SWORD corridor and QA-valid pixels',
            'center64':'core_water_pix/(core_water_pix + core_nonwater_valid_pix) in center64',
            'iqr':'75th minus 25th percentile of valid scene fractions for the same frozen 45,238 scenes',
            'figure6_equivalence':'NOT ASSUMED; must verify spatial mask, denominator and scene inventory of original Figure 6 SHAP feature',
        },
        'n_nan_corridor_iqr':int(data.corridor_water_fraction_iqr.isna().sum()),
        'n_nan_center64_iqr':int(data.center64_water_fraction_iqr.isna().sum()),
        'feature_table_sha256':sha256(out/'01_WSE1779_optical_variation_features.csv'),
    }
    with open(out/'00_contract.json','w',encoding='utf-8') as f:
        json.dump(contract,f,indent=2,ensure_ascii=False)
    print('PASS; upload only these files:',flush=True)
    print(out/'01_WSE1779_optical_variation_features.csv',flush=True)
    print(out/'00_contract.json',flush=True)

if __name__=='__main__':main()
