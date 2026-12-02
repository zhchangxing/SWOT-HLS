#!/usr/bin/env python3
"""Export only identity metadata from existing frozen indices; no values or imagery.
The scene/event keys are project keys, not guaranteed provider granule IDs.
Review identifier resolvability before publishing. No files are uploaded.
"""
import argparse, json, zipfile
from pathlib import Path
import pandas as pd

def read(path, required, optional, n, reaches):
    cols=pd.read_csv(path,nrows=0).columns.tolist()
    missing=set(required)-set(cols)
    if missing: raise ValueError(f'{path.name}: missing {sorted(missing)}')
    keep=required+[c for c in optional if c in cols and c not in required]
    df=pd.read_csv(path,usecols=keep,dtype=str,keep_default_na=False)
    if len(df)!=n or df.reach_id.nunique()!=reaches:raise ValueError(f'{path.name}: unexpected rows/reaches {len(df)}/{df.reach_id.nunique()}')
    if df[required].eq('').any().any():raise ValueError(f'{path.name}: missing required identifiers')
    if 'final_hydro_fold' in df and (df.groupby('reach_id').final_hydro_fold.nunique()>1).any():raise ValueError('fold mismatch')
    return df[keep]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path)
    p.add_argument('--wse',type=Path);p.add_argument('--q-scenes',type=Path);p.add_argument('--q-reaches',type=Path)
    a=p.parse_args();r=a.root;o=a.out or r/'outputs'/'paper_download_manifests';o.mkdir(parents=True,exist_ok=True)
    w=a.wse or r/'outputs/final_shared_hydro5fold_scope_clean_v1/02_WSE2133_event_fold_index.csv.gz'
    q=a.q_scenes or r/'code/global/01_exact_existing_T40_scenes.csv.gz'
    if not q.exists() and not a.q_scenes:q=r/'outputs/166g_frozen40_optical_oof_v1/01_exact_existing_T40_scenes.csv.gz'
    g=a.q_reaches or r/'outputs/final_shared_hydro5fold_scope_clean_v1/03_Q2467_static_with_fold.csv.gz'
    ids=['granule_id','hls_granule_id','hls_scene_id','scene_id','system_index','tile_id','mgrs_tile','swot_granule_id','swot_cycle','swot_pass','cycle_id','pass_id']
    wd=read(w,['reach_id','swot_event_key','scene_group_id','final_hydro_fold'],['product','acquisition_datetime_utc','swot_event_time_utc','sequence_index_time_0based','final_hydro_group']+ids,53772,2133)
    qd=read(q,['reach_id','observation_date','logical_scene_key','final_hydro_fold','product'],['scene_order0']+ids,73200,1830)
    gd=read(g,['reach_id','final_hydro_fold'],['candidate_hydro_group','final_hydro_group'],2467,2467)
    if wd.swot_event_key.duplicated().any() or qd.logical_scene_key.duplicated().any() or gd.reach_id.duplicated().any():raise ValueError('Duplicate identifiers')
    if not qd.groupby('reach_id').size().eq(40).all():raise ValueError('Q sequence length mismatch')
    files=[]
    for name,df in [('wse_observation_manifest.csv.gz',wd),('q_optical_manifest.csv.gz',qd),('q_candidate_reach_fold_manifest.csv',gd)]:
        f=o/name;df.to_csv(f,index=False);files.append(f)
    report={'status':'METADATA_EXPORTED_REVIEW_REQUIRED','wse_rows':len(wd),'q_scene_rows':len(qd),'q_candidate_reaches':len(gd),'wse_columns':list(wd),'q_columns':list(qd),'q_candidate_columns':list(gd),'note':'Only allowlisted identifiers. Provider granule resolution and rights not established by this script. No observed Q, WSE values, image pixels, weights, or local path columns.'}
    f=o/'manifest_summary.json';f.write_text(json.dumps(report,indent=2),encoding='utf8');files.append(f)
    z=o/'download_manifests.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
        for f in files:zz.write(f,f.name)
    print(json.dumps(report,indent=2));print(z)
if __name__=='__main__':main()
