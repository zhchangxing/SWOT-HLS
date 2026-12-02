#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
165c2f — 1779 frozen T>=20 WSE-OOF reach optical visibility vs skill.

NO training, model inference, network/EE, new HLS selection, gauge/Q, label
recomputation, or tuning the optical mask from OOF skill.

Uses EXACT 165c2a make_corridor_mask/raster_masks/parse_geometry functions on
original 161g5 PREDICTED events (not every historical scene in the clean index).
Supports strict fingerprint checks, per-reach atomic checkpoints, strict
104-reach overlap pixel parity with frozen 165c2a, hydro-cluster bootstrap,
and predeclared adjusted descriptive OLS with network-cluster resampling.

C PowerShell:
$py='D:\lab_users\user10\python\python.exe'
$sc='D:\lab_users\user10\SWOT\code\global\165c2f_global1779_optical_visibility_audit_v1.py'
& $py -u $sc --mode preflight
& $py -u $sc --mode scan
& $py -u $sc --mode report

For subset smoke run --mode scan --max-reaches 5; saves to _SMOKE5
(separate preflight is unnecessary for the smoke but full preflight REQUIRED).
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

VERSION = '165c2f_global1779_visibility_vs_WSE_OOF_v1_20261015'
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SITE_N, EXPECTED_T20, EXPECTED_PRED, EXPECTED_INDEX = 2133, 1779, 51779, 53772
EXCLUDED = {'64271000091', '45100700061'}
EXPECTED_MEAN_RHO = 0.38902073896678524
DATASET = 'batch01_TRAIN_EXT_T18_source160_v1'
EVENT_FIELDS = ['swot_event_key','reach_id','final_hydro_fold','final_hydro_group',
                'local_tif_path','swot_event_time_utc','product']
COUNT_COLUMNS = ['core_corridor_pix','core_corridor_valid_pix','core_water_pix',
                 'target_water_pix','other_water_pix','core_nonwater_valid_pix',
                 'centerline_in_center128_pix','full128_corridor_pix',
                 'target_mask_pixels_for_equal_area','background_candidate_pixels']
METRIC_FIELDS = ('spearman','pairacc')


def stop(m): raise RuntimeError(str(m))


def norm_id(series):
    s = series.astype('string').str.strip().str.replace(r'\.0$', '',regex=True)
    if s.isna().any() or s.eq('').any(): stop('Missing reach/event identity')
    return s.astype(str)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def json_save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf8')
    os.replace(temp,path)


def csv_save(path,df,compressed=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    df.to_csv(temp,index=False,compression={'method':'gzip','mtime':0} if compressed else None,float_format='%.12g')
    os.replace(temp,path)


def load_json(path):return json.loads(path.read_text(encoding='utf8'))


def ensure_columns(d,names,where):
    miss=set(names)-set(d.columns)
    if miss: stop(f'{where}: missing columns {sorted(miss)}; available={list(d.columns)}')


def resolve_file(root,explicit,choices,label):
    if explicit is not None:
        if not explicit.is_file(): stop(f'{label} not found: {explicit}')
        return explicit
    for s in choices:
        p=root/s
        if p.is_file():return p
    stop(f'{label} not found under {root}; tried {choices}; supply --{label.replace("_","-")} PATH')


def paths(a):
    r=a.root
    oof=resolve_file(r,a.oof,[Path('outputs/final_wse_hydro5fold_scope_clean_oof_v1/01_oof_predictions_scope_clean.csv.gz')],'oof')
    metrics=resolve_file(r,a.site_metrics,[Path('outputs/final_wse_hydro5fold_scope_clean_oof_v1/02_oof_site_metrics_scope_clean.csv')],'site_metrics')
    ix=resolve_file(r,a.clean_index,[Path('outputs/final_shared_hydro5fold_scope_clean_v1/02_WSE2133_event_fold_index.csv.gz'),
           Path('code/global/161g4_a100_fold1_4_retrain_v1_1/package_data/02_WSE2133_event_fold_index.csv.gz'),
           Path('code/global/161g4_a100_fold1_4_retrain_v1/package_data/02_WSE2133_event_fold_index.csv.gz'),
           Path('outputs/final_wse_hydro5fold_scope_clean_oof_v1/02_WSE2133_event_fold_index.csv.gz')],'clean_index')
    sword=resolve_file(r,a.sword,[Path('data/sword/SWORD_global_reaches.parquet')],'sword')
    geo=a.geometry_script or r/'code'/'global'/'165c2a_audit_target_river_geometry_v1.py'
    if not geo.is_file():stop('Exact original 165c2a source is required: '+str(geo))
    out=a.out or r/'outputs'/'wse165c2f_global1779_optical_visibility_v1'
    return {'oof':oof,'site_metrics':metrics,'clean_index':ix,'sword':sword,'geometry_script':geo},out


def import_geo(p):
    spec=importlib.util.spec_from_file_location('165c2a_exact_165c2f',p)
    if spec is None or spec.loader is None:stop('Cannot import original 165c2a module')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for name in ('get_reach_geometry','parse_geometry','make_corridor_mask','raster_masks'):
        if not callable(getattr(m,name,None)):stop('Original 165c2a missing: '+name)
    if not str(getattr(m,'VERSION','')).startswith('165c2a_target_reach_geometry_audit_v1'):
        stop('Geometry module version differs from frozen 165c2a: '+str(getattr(m,'VERSION',None)))
    return m


def build_frozen_population(source):
    site=pd.read_csv(source['site_metrics'],dtype={'reach_id':str},low_memory=False)
    ensure_columns(site,['reach_id','full_T','predicted_events','spearman','final_hydro_fold'], '161g5 site')
    site['reach_id']=norm_id(site.reach_id)
    if len(site)!=EXPECTED_SITE_N or site.reach_id.duplicated().any():stop('Expected 2133 unique 161g5 OOF sites')
    if site.reach_id.isin(EXCLUDED).any():stop('Excluded marine/non-scope reach in frozen site OOF')
    site.full_T=pd.to_numeric(site.full_T,errors='raise')
    site.predicted_events=pd.to_numeric(site.predicted_events,errors='raise')
    sub=site.loc[site.full_T>=20].copy()
    if len(sub)!=EXPECTED_T20:stop(f'Expected 1779 frozen T20 reaches, got {len(sub)}')
    if not np.isclose(sub.spearman.mean(),EXPECTED_MEAN_RHO,atol=2e-7,rtol=0):
        stop('Frozen 1779 OOF Spearman mean mismatch; do not replace benchmark')
    pred=pd.read_csv(source['oof'],usecols=['swot_event_key','reach_id','final_hydro_fold'],dtype={'swot_event_key':str,'reach_id':str},low_memory=False)
    if len(pred)!=EXPECTED_PRED or pred.swot_event_key.duplicated().any():stop('Expected 51779 unique OOF event predictions')
    pred['reach_id']=norm_id(pred.reach_id)
    ix=pd.read_csv(source['clean_index'],usecols=EVENT_FIELDS,dtype={'swot_event_key':str,'reach_id':str},low_memory=False)
    if len(ix)!=EXPECTED_INDEX or ix.swot_event_key.duplicated().any():stop('Expected 53772 unique frozen clean-index event keys')
    ix['reach_id']=norm_id(ix.reach_id)
    ev=pred.merge(ix,on='swot_event_key',how='left',suffixes=('_oof',''),validate='one_to_one',indicator=True)
    if (ev['_merge']!='both').any() or (ev.reach_id_oof!=ev.reach_id).any():stop('OOF event vs clean index REACH mismatch')
    if not np.array_equal(pd.to_numeric(ev.final_hydro_fold_oof,errors='coerce').to_numpy(dtype=float),
                          pd.to_numeric(ev.final_hydro_fold,errors='coerce').to_numpy(dtype=float)):
        stop('OOF event vs clean index FOLD mismatch')
    ev=ev.loc[ev.reach_id.isin(sub.reach_id),EVENT_FIELDS].copy()
    if ev.swot_event_key.isna().any() or ev.swot_event_key.duplicated().any():stop('T20 identity missing/duplicate')
    counts=ev.groupby('reach_id').size()
    if not counts.reindex(sub.reach_id).fillna(0).astype(int).eq(sub.predicted_events.astype(int).to_numpy()).all():
        stop('T20 OOF predicted_events mismatch vs joined index')
    if (ev.reach_id.isin(EXCLUDED)).any():stop('Excluded reaches present')
    if ev[EVENT_FIELDS].isna().any().any():stop('Missing frozen event path/fold/network/time/product')
    if (ev.groupby('reach_id').final_hydro_group.nunique()!=1).any() or (ev.groupby('reach_id').final_hydro_fold.nunique()!=1).any():
        stop('Within-reach hydro group/fold changes')
    ev_fold=ev.groupby('reach_id').final_hydro_fold.first()
    site_fold=sub.set_index('reach_id').final_hydro_fold
    if not np.array_equal(pd.to_numeric(ev_fold.reindex(site_fold.index)).to_numpy(),pd.to_numeric(site_fold).to_numpy()):
        stop('Event vs site hydrofold mismatch')
    sub['final_hydro_group']=sub.reach_id.map(ev.groupby('reach_id').final_hydro_group.first())
    if sub.final_hydro_group.isna().any():stop('Missing network groups')
    # Original static width and geometry from the SAME SWORD parquet that 165c2a used.
    import pyarrow.parquet as pq
    fields=set(pq.ParquetFile(str(source['sword'])).schema_arrow.names)
    needed={'reach_id','width','geometry'}
    if not needed<=fields:stop('SWORD missing original reach_id/width/geometry fields')
    static=['reach_id','width','slope','facc','strm_order','reach_len']
    cols=[x for x in static if x in fields]
    sword=pd.read_parquet(source['sword'],columns=cols)
    sword['reach_id']=norm_id(sword.reach_id)
    sword=sword.loc[sword.reach_id.isin(sub.reach_id)].copy()
    if len(sword)!=len(sub) or sword.reach_id.duplicated().any():stop('SWORD static match is not exactly 1779')
    sword=sword.rename(columns={c:'sword_'+c for c in sword if c!='reach_id'})
    sub=sub.merge(sword,on='reach_id',validate='one_to_one')
    if not np.isfinite(pd.to_numeric(sub.sword_width,errors='coerce')).all() or (sub.sword_width<=0).any():
        stop('Missing or nonpositive SWORD width; no substitute geometry allowed')
    ev=ev.sort_values(['reach_id','swot_event_time_utc','swot_event_key'],kind='stable').reset_index(drop=True)
    sub=sub.sort_values('reach_id',kind='stable').reset_index(drop=True)
    return sub,ev


def tif_path(original,root):
    parts=PureWindowsPath(str(original).replace('/','\\')).parts
    lower=[str(z).lower() for z in parts]
    if DATASET.lower() not in lower: stop('Frozen TIFF not inside original source160 archive: '+str(original))
    tail=parts[lower.index(DATASET.lower()):]
    if any(str(z) in ('.','..') for z in tail): stop('Invalid frozen TIFF path: '+str(original))
    choices=[root.joinpath('data',*tail),root.joinpath('data','hls',*tail)]
    found=[p for p in choices if p.is_file() and p.stat().st_size>0]
    if len(found)!=1:stop(f'Missing/ambiguous frozen HLS TIFF: {original} -> {choices}')
    return found[0]


def fingerprint(source,script,extra=None):
    d={str(p):sha(p) for p in [*source.values(),script]}
    if extra:
        for p in extra:
            if p.is_file():d[str(p)]=sha(p)
    return d


def read_overlap(a):
    p=a.geometry_audit or a.root/'outputs'/'wse165c2a_target_river_geometry_v1'/'02_event_mask_alignment.csv.gz'
    if not p.is_file():stop('165c2a 104-reach parity reference missing: '+str(p))
    d=pd.read_csv(p,dtype={'reach_id':str,'swot_event_key':str})
    ensure_columns(d,['reach_id','swot_event_key','status',*COUNT_COLUMNS],'165c2a overlap')
    if len(d)!=2660 or d.swot_event_key.duplicated().any() or d.status.ne('OK').any():
        stop('165c2a 104/2660 pixel parity reference must be fully successful')
    return p,d.set_index('swot_event_key',drop=False)


def preflight(a):
    sources,out=paths(a)
    out.mkdir(parents=True,exist_ok=True)
    sub,ev=build_frozen_population(sources)
    geo=import_geo(sources['geometry_script'])
    ref_path,ref=read_overlap(a)
    if not set(ref.index).issubset(set(ev.swot_event_key)):
        missing=set(ref.index)-set(ev.swot_event_key)
        stop(f'165c2a previously frozen 2660 events not included in 1779 OOF selection: {len(missing)}')
    # Match static widths of 104 prior reaches EXACTLY (floating point CSV write tolerance).
    prior_reaches=a.geometry_reaches or a.root/'outputs'/'wse165c2a_target_river_geometry_v1'/'01_reach_geometry.csv'
    if not prior_reaches.is_file():stop('Missing original 165c2a static reach geometry audit: '+str(prior_reaches))
    prior=pd.read_csv(prior_reaches,dtype={'reach_id':str})
    ensure_columns(prior,['reach_id','static_width_m'],'165c2a reach geometry')
    merged=sub[['reach_id','sword_width']].merge(prior[['reach_id','static_width_m']],on='reach_id',how='inner',validate='one_to_one')
    if len(merged)!=104 or not np.allclose(merged.sword_width,merged.static_width_m,atol=1e-7,rtol=0):
        stop('104 original frozen width mismatch; cannot assume new corridor is comparable')
    geomap,missing=geo.get_reach_geometry(sources['sword'],set(sub.reach_id))
    if missing:stop(f'Missing SWORD geometry for {len(missing)} T20 reaches: {missing[:8]}')
    failures=[]
    start=time.monotonic()
    for i,row in enumerate(ev.itertuples(index=False),1):
        try:tif_path(row.local_tif_path,a.root)
        except Exception as ex:
            failures.append({'reach_id':row.reach_id,'swot_event_key':row.swot_event_key,'error':str(ex)})
            if len(failures)>=30:break
        if i%5000==0:print(f'[PREFLIGHT PATH] {i}/{len(ev)}',flush=True)
    if failures:
        csv_save(out/'00b_missing_or_ambiguous_TIFF.csv',pd.DataFrame(failures))
        stop(f'{len(failures)} examples of missing/ambiguous TIFF; inspect 00b file')
    manifest=out/'01_frozen_T20_event_manifest.csv.gz'
    reaches=out/'02_frozen_T20_reach_manifest.csv'
    # Keep frozen manifest bytes stable if user accidentally repeats preflight.
    gatepath=out/'00_preflight_contract.json'
    if gatepath.is_file():
        old=load_json(gatepath)
        if old.get('status')=='PREFLIGHT_PASS':
            inp=fingerprint(sources,Path(__file__).resolve(),[ref_path,prior_reaches])
            if inp!=old.get('source_sha256'):
                stop('Existing preflight references changed. Use a NEW --out, do not overwrite frozen audit.')
            stored=old.get('manifest_sha256',{})
            if not manifest.is_file() or not reaches.is_file() or sha(manifest)!=stored.get(str(manifest)) or sha(reaches)!=stored.get(str(reaches)):
                stop('Existing preflight manifest modified/missing; do not overwrite frozen audit')
            same_e=pd.read_csv(manifest,usecols=['swot_event_key'],dtype=str)
            same_s=pd.read_csv(reaches,usecols=['reach_id'],dtype=str)
            if set(same_e.swot_event_key)!=set(ev.swot_event_key) or set(same_s.reach_id)!=set(sub.reach_id):
                stop('Existing preflight population differs from new population')
            print('[165c2f PREFLIGHT ALREADY PASSED] frozen files left unchanged',flush=True)
            return old
    csv_save(manifest,ev,compressed=True)
    csv_save(reaches,sub)
    inputfiles=[ref_path,prior_reaches]
    c={'version':VERSION,'status':'PREFLIGHT_PASS','source_files':{k:str(v) for k,v in sources.items()},
       'source_sha256':fingerprint(sources,Path(__file__).resolve(),inputfiles),
       'manifest_sha256':{str(manifest):sha(manifest),str(reaches):sha(reaches)},
       'overlap_reference_path':str(ref_path),'overlap_reach_reference_path':str(prior_reaches),
       'reaches':len(sub),'events':len(ev),'hydro_networks':sub.final_hydro_group.nunique(),
       'full_OOF_reaches':EXPECTED_SITE_N,'full_OOF_events':EXPECTED_PRED,
       'existing_165c2a_parity_events':len(ref),'extra_m':float(a.extra_m),
       'TIFF_path_missing':0,'duration_seconds':round(time.monotonic()-start,2),
       'note':'No HLS pixels read in preflight; 165c2a pixel parity checked in scan'}
    if a.extra_m!=15.:stop('165c2f requires same 15m corridor as frozen 165c2a; use separate future sensitivity analysis')
    json_save(out/'00_preflight_contract.json',c)
    print('[165c2f PREFLIGHT PASS]',len(sub),'reaches',len(ev),'OOF events',sub.final_hydro_group.nunique(),'networks')
    print('[NEXT] --mode scan')
    return c


def load_gate(a):
    source,out=paths(a)
    gatepath=out/'00_preflight_contract.json'
    if not gatepath.is_file():stop('Run --mode preflight first')
    c=load_json(gatepath)
    if c.get('version')!=VERSION or c.get('status')!='PREFLIGHT_PASS':stop('Preflight status/version mismatch')
    if c.get('extra_m')!=a.extra_m:stop('Frozen geometry extra_m changed')
    prior=Path(c['overlap_reference_path']);prior_r=Path(c['overlap_reach_reference_path'])
    now=fingerprint(source,Path(__file__).resolve(),[prior,prior_r])
    if now!=c.get('source_sha256'):stop('Frozen source bytes or script changed; stop and investigate')
    for p,h in c['manifest_sha256'].items():
        if sha(Path(p))!=h:stop('Frozen manifest bytes changed: '+p)
    sub=pd.read_csv(out/'02_frozen_T20_reach_manifest.csv',dtype={'reach_id':str})
    ev=pd.read_csv(out/'01_frozen_T20_event_manifest.csv.gz',dtype={'reach_id':str,'swot_event_key':str})
    if len(sub)!=1779 or len(ev)!=c['events'] or ev.swot_event_key.duplicated().any():
        stop('Frozen preflight manifests have invalid identities/counts')
    return source,out,c,sub,ev


def scan_one(a,geo,geom,width,frame,reference):
    import rasterio
    core=np.zeros((128,128),dtype=bool);core[32:96,32:96]=True
    results=[]
    for e in frame.itertuples(index=False):
        f=tif_path(e.local_tif_path,a.root)
        with rasterio.open(f) as ds:
            water,valid=geo.raster_masks(ds)
            corridor,line,half,crs=geo.make_corridor_mask(geom,float(width),ds,a.extra_m)
        v=valid & core;c=corridor & core;w=water & v
        pix=int(c.sum()); cw=int((c&v).sum());tw=int((w&c).sum());wa=int(w.sum())
        bg=int((v&~corridor&~water).sum())
        vals={
            'swot_event_key':str(e.swot_event_key),'reach_id':str(e.reach_id),
            'final_hydro_fold':int(e.final_hydro_fold),
            'core_corridor_pix':pix,'core_corridor_valid_pix':cw,
            'core_water_pix':wa,'target_water_pix':tw,
            'other_water_pix':wa-tw,'core_nonwater_valid_pix':int((v&~water).sum()),
            'centerline_in_center128_pix':int(line.sum()),
            'full128_corridor_pix':int(corridor.sum()),
            'target_mask_pixels_for_equal_area':tw,'background_candidate_pixels':bg,
            'equal_area_target_vs_background_feasible':bool(tw>0 and bg>=tw),
            'target_water_frac_within_corridor':float(tw/cw) if cw else np.nan,
            'target_water_fraction_of_total_water':float(tw/wa) if wa else np.nan,
            'half_width_proxy_m':float(half),'crs':str(crs),
            'target_water_detected':bool(tw>0),
            'valid_corridor_fraction':float(cw/pix) if pix else np.nan,
        }
        k=str(e.swot_event_key)
        if k in reference.index:
            orig=reference.loc[k]
            if str(orig.reach_id)!=str(e.reach_id):stop('165c2a reach mismatch: '+k)
            for col in COUNT_COLUMNS:
                if int(orig[col])!=vals[col]:
                    stop(f'165c2a PIXEL PARITY FAIL reach={e.reach_id} key={k} {col}: expected={int(orig[col])} got={vals[col]}')
            if not np.isclose(float(orig.half_width_proxy_m),vals['half_width_proxy_m'],atol=1e-6,rtol=0):
                stop('165c2a frozen buffer width mismatch: '+k)
        results.append(vals)
    if len(results)!=len(frame):stop('Event output shorter than input')
    return pd.DataFrame(results)


def scan(a):
    source,out,c,sub,ev=load_gate(a)
    target=out if not a.max_reaches else out/f'_SMOKE{a.max_reaches}'
    if a.max_reaches:
        ids=set(sorted(sub.reach_id)[:a.max_reaches])
        sub=sub.loc[sub.reach_id.isin(ids)]
        ev=ev.loc[ev.reach_id.isin(ids)]
        target.mkdir(parents=True,exist_ok=True)
    geo=import_geo(source['geometry_script'])
    _,reference=read_overlap(a)
    geomap,missing=geo.get_reach_geometry(source['sword'],set(sub.reach_id))
    if missing:stop('Missing SWORD geometries at scan '+str(missing[:8]))
    reach_metadata=sub.set_index('reach_id',drop=False)
    total_done=0; new_done=0; start=time.monotonic(); events_done=0
    for rid,g in ev.groupby('reach_id',sort=True):
        p=target/'per_reach'/f'{rid}.csv.gz'
        keys=set(g.swot_event_key)
        if p.is_file():
            previous=pd.read_csv(p,dtype={'reach_id':str,'swot_event_key':str})
            ensure_columns(previous,['reach_id','swot_event_key',*COUNT_COLUMNS],str(p))
            if len(previous)!=len(g) or set(previous.swot_event_key)!=keys or previous.swot_event_key.duplicated().any():
                stop('Partial/stale checkpoint: '+str(p))
            # Saved overlap cannot be silently skipped without comparison.
            overlap=previous[previous.swot_event_key.isin(reference.index)]
            for e in overlap.itertuples(index=False):
                row=reference.loc[e.swot_event_key]
                if any(int(getattr(e,col))!=int(row[col]) for col in COUNT_COLUMNS):
                    stop('Saved checkpoint violated original 165c2a overlap parity: '+str(p))
        else:
            geom=geo.parse_geometry(geomap[rid].geometry)
            if geom.is_empty or not geom.is_valid or geom.geom_type not in ('LineString','MultiLineString'):
                stop('Invalid SWORD geometry: '+rid)
            width=float(reach_metadata.loc[rid,'sword_width'])
            frame=scan_one(a,geo,geom,width,g,reference)
            csv_save(p,frame,compressed=True)
            new_done+=1
        total_done+=1;events_done+=len(g)
        if total_done%25==0 or total_done==len(sub):
            print(f'[165c2f SCAN] reaches={total_done}/{len(sub)} events={events_done}/{len(ev)} '
                  f'new={new_done} elapsed={time.monotonic()-start:.1f}s',flush=True)
    fingerprint_dir={p.name:sha(p) for p in sorted((target/'per_reach').glob('*.csv.gz'))}
    status='SMOKE_ONLY' if a.max_reaches else 'SCAN_COMPLETE_READY_TO_REPORT'
    json_save(target/'03_scan_contract.json',{'version':VERSION,'status':status,
              'reaches':total_done,'events':events_done,'new_reaches_this_run':new_done,
              'per_reach_sha256':fingerprint_dir,
              'preflight_manifest_sha256':c['manifest_sha256'],
              'source_sha256':c['source_sha256'],
              'overlap_frozen_events_expected':2660 if not a.max_reaches else 'SMOKE_SUBSET'})
    print('[SCAN COMPLETE]',status,'out=',target)


def corr(x,y):
    from scipy.stats import spearmanr
    x=np.asarray(x,float);y=np.asarray(y,float)
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<3 or len(np.unique(x[ok]))<2 or len(np.unique(y[ok]))<2:return np.nan
    return float(spearmanr(x[ok],y[ok]).statistic)


def hydro_boot(d,ycol,xcol='visibility_fraction',nboot=3000,seed=20261015):
    rng=np.random.default_rng(seed)
    d=d[[xcol,ycol,'final_hydro_group']].copy().dropna()
    d['final_hydro_group']=d.final_hydro_group.astype(str)
    groups=np.unique(d.final_hydro_group.to_numpy())
    if len(groups)<10:stop('Too few independent hydro clusters for inference')
    arrays={s:d.loc[d.final_hydro_group==s,[xcol,ycol]].to_numpy(float) for s in groups}
    values=[]
    for _ in range(nboot):
        draw=rng.choice(groups,size=len(groups),replace=True)
        v=np.concatenate([arrays[z] for z in draw],axis=0)
        cc=corr(v[:,0],v[:,1])
        if np.isfinite(cc):values.append(cc)
    if len(values)<.95*nboot:stop('Too many invalid network resamples')
    low,hi=np.quantile(values,[.025,.975])
    return {'n_reaches':len(d),'n_hydro_networks':len(groups),'spearman':corr(d[xcol],d[ycol]),
            'CI95_lower':float(low),'CI95_upper':float(hi),'n_boot_valid':len(values)}


def adjusted_model(d,nboot=3000,seed=20261015):
    # Predeclared descriptive OLS, NOT a prediction model / causal effect.
    # Center/scale no need: beta_visibility is change in rho per 0->1 visibility.
    d=d.copy()
    d['log10_width']=np.where(pd.to_numeric(d.sword_width,errors='coerce')>0,np.log10(d.sword_width),np.nan)
    slope=pd.to_numeric(d.get('sword_slope',np.nan),errors='coerce')
    d['log10_slope']=np.where(slope>0,np.log10(slope),np.nan)
    d['log1p_T']=np.log1p(pd.to_numeric(d.predicted_events,errors='coerce'))
    d['abs_lat_div90']=np.abs(pd.to_numeric(d.center_lat,errors='coerce'))/90.
    xs=['visibility_fraction','log10_width','log10_slope','abs_lat_div90','log1p_T']
    d=d[['reach_id','final_hydro_group','spearman',*xs]].replace([np.inf,-np.inf],np.nan).dropna().copy()
    if len(d)<1500 or d.final_hydro_group.nunique()<100:
        return {'status':'UNDERCOVERED_STATIC_COVARIATES','complete_cases':len(d),'groups':d.final_hydro_group.nunique()},pd.DataFrame()
    X=np.column_stack((np.ones(len(d)),d[xs].to_numpy(float)))
    y=d.spearman.to_numpy(float)
    if np.linalg.matrix_rank(X)<X.shape[1]:stop('Adjusted analysis design rank deficient')
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    labels=['intercept',*xs]
    groups=d.final_hydro_group.astype(str).to_numpy();uniq=np.unique(groups)
    idxs={z:np.flatnonzero(groups==z) for z in uniq}
    rng=np.random.default_rng(seed)
    reps=[]
    for _ in range(nboot):
        sample=rng.choice(uniq,len(uniq),replace=True)
        ii=np.concatenate([idxs[z] for z in sample])
        xx=X[ii];yy=y[ii]
        if np.linalg.matrix_rank(xx)!=len(labels):continue
        reps.append(np.linalg.lstsq(xx,yy,rcond=None)[0])
    if len(reps)<.95*nboot:stop('Too many rank-deficient OLS network resamples')
    lo=np.quantile(reps,.025,axis=0);hi=np.quantile(reps,.975,axis=0)
    table=pd.DataFrame({'predictor':labels,'coefficient':coef,'CI95_lower':lo,'CI95_upper':hi})
    return {'status':'EXPLORATORY_ASSOCIATION_COMPLETE_CASE','complete_cases':len(d),
            'groups':len(uniq),'visibility_effect_unit':'Spearman points for visibility fraction 0 to 1',
            'regression':'OLS plus network cluster bootstrap; not causal and not heldout model'},table


def report(a):
    source,out,c,sub,ev=load_gate(a)
    scanpath=out/'03_scan_contract.json'
    if not scanpath.is_file():stop('Full --mode scan first')
    scaninfo=load_json(scanpath)
    if scaninfo.get('status')!='SCAN_COMPLETE_READY_TO_REPORT' or scaninfo.get('reaches')!=1779:
        stop('Need full 1779/1779 scan; smoke is not reportable')
    folder=out/'per_reach'
    files=sorted(folder.glob('*.csv.gz'))
    if len(files)!=1779 or set(p.stem.split('.')[0] for p in files)!=set(sub.reach_id):
        stop('Per-reach files not exactly 1779, missing or extra; do not report partial subset')
    if scaninfo.get('source_sha256')!=c['source_sha256'] or scaninfo.get('preflight_manifest_sha256')!=c['manifest_sha256']:
        stop('Scan fingerprint stale')
    frames=[]
    for p in files:
        if scaninfo['per_reach_sha256'].get(p.name)!=sha(p):stop('Checkpoint file modified since scan '+str(p))
        frames.append(pd.read_csv(p,dtype={'reach_id':str,'swot_event_key':str}))
    z=pd.concat(frames,ignore_index=True)
    if len(z)!=len(ev) or z.swot_event_key.duplicated().any() or set(z.swot_event_key)!=set(ev.swot_event_key):
        stop('Full report event identity mismatch')
    merged=z.merge(ev[['swot_event_key','reach_id','final_hydro_group']],on='swot_event_key',suffixes=('','_idx'),validate='one_to_one')
    if not merged.reach_id.eq(merged.reach_id_idx).all():stop('Report event-reach mismatch')
    if merged.target_water_pix.lt(0).any() or merged.target_water_pix.gt(merged.core_water_pix).any():
        stop('Illogical water pixels')
    p,audit=read_overlap(a)
    overlap=merged[merged.swot_event_key.isin(audit.index)]
    if len(overlap)!=2660:stop('165c2a 104-reach overlap incomplete in full report')
    for col in COUNT_COLUMNS:
        expect=audit.loc[overlap.swot_event_key,col].to_numpy(dtype=int)
        if not np.array_equal(overlap[col].to_numpy(dtype=int),expect):stop('Frozen 104 reach overlap changes: '+col)
    # River-centre latitude from SWORD original WGS84 geometry, for descriptive regression.
    geo=import_geo(source['geometry_script'])
    gm,missing=geo.get_reach_geometry(source['sword'],set(sub.reach_id))
    if missing:stop('Missing geometry in final report')
    lat={rid:float(geo.parse_geometry(obj.geometry).centroid.y) for rid,obj in gm.items()}
    agg=merged.groupby('reach_id',sort=False).agg(
        visible_events=('target_water_pix',lambda x:int((x>0).sum())),
        optical_event_count=('target_water_pix','size'),
        median_target_water_pixels=('target_water_pix','median'),
        mean_target_water_pixels=('target_water_pix','mean'),
        median_water_pixels_nonzero=('target_water_pix',lambda x:float(x.loc[x>0].median()) if (x>0).any() else 0.),
        median_corridor_water_fraction=('target_water_frac_within_corridor','median'),
        mean_corridor_water_fraction=('target_water_frac_within_corridor','mean'),
        median_valid_corridor_fraction=('valid_corridor_fraction','median'),
        equal_area_eligible_events=('equal_area_target_vs_background_feasible',lambda x:int(x.astype(str).str.lower().isin(['true','1']).sum())),
    ).reset_index()
    agg['visibility_fraction']=agg.visible_events/agg.optical_event_count
    agg['equal_area_eligible_fraction']=agg.equal_area_eligible_events/agg.optical_event_count
    master=sub.merge(agg,on='reach_id',validate='one_to_one')
    master['center_lat']=master.reach_id.map(lat)
    if len(master)!=1779 or master.isna().loc[:,['spearman','visibility_fraction','sword_width','center_lat']].any().any():
        stop('Missing primary skill/visibility/width/latitude')
    if not master.optical_event_count.eq(master.predicted_events).all():stop('OOF event count changed')
    csv_save(out/'04_T20_1779_visibility_skill_master.csv',master)
    # Predeclared bins. Distinguish zero-visibility from low-but-nonzero in supplemental table.
    edges=[-1e-12,.25,.5,.75,1.0]
    names=['0–25%','25–50%','50–75%','75–100%']
    master['visibility_bin']=pd.cut(master.visibility_fraction,bins=edges,labels=names,include_lowest=True)
    bins=master.groupby('visibility_bin',observed=False).agg(n_reaches=('reach_id','size'),
      n_networks=('final_hydro_group','nunique'),mean_spearman=('spearman','mean'),
      median_spearman=('spearman','median'),mean_visibility=('visibility_fraction','mean')).reset_index()
    if 'pairacc' in master:
        bins=bins.merge(master.groupby('visibility_bin',observed=False).pairacc.mean().rename('mean_pairacc').reset_index(),on='visibility_bin')
    elif 'pairwise_order_acc' in master:
        bins=bins.merge(master.groupby('visibility_bin',observed=False).pairwise_order_acc.mean().rename('mean_pairacc').reset_index(),on='visibility_bin')
    bins['zero_visibility_reaches']=bins.visibility_bin.map(master.assign(zero=master.visibility_fraction.eq(0)).groupby('visibility_bin',observed=False).zero.sum()).astype(int)
    csv_save(out/'05_visibility_bin_summary.csv',bins)
    xvars=['visibility_fraction','median_target_water_pixels','median_corridor_water_fraction']
    master['log1p_median_target_water_pixels']=np.log1p(master.median_target_water_pixels)
    xvars[1]='log1p_median_target_water_pixels'
    yvars=['spearman']+(['pairacc'] if 'pairacc' in master else ['pairwise_order_acc'] if 'pairwise_order_acc' in master else [])
    stats=[]
    for x in xvars:
        for y in yvars:
            b=hydro_boot(master,y,x,a.bootstrap,a.seed+len(stats))
            stats.append({'predictor':x,'response':y,**b})
    csv_save(out/'06_unadjusted_network_bootstrap.csv',pd.DataFrame(stats))
    adjusted,table=adjusted_model(master,a.bootstrap,a.seed+383)
    if not table.empty:csv_save(out/'07_adjusted_OLS_network_bootstrap.csv',table)
    else:csv_save(out/'07_adjusted_OLS_network_bootstrap.csv',pd.DataFrame(columns=['predictor','coefficient','CI95_lower','CI95_upper']))
    contract={'version':VERSION,'status':'COMPLETE_FULL1779' if adjusted['status'].startswith('EXPLORATORY') else 'COMPLETE_WITH_ADJUSTED_COVARIATE_CAVEAT',
      'reaches':len(master),'events':len(merged),'hydro_groups':int(master.final_hydro_group.nunique()),
      'overlap_pixel_parity_165c2a':len(overlap),'zero_visibility_reaches':int((master.visibility_fraction==0).sum()),
      'bootstrap_network_repetitions':a.bootstrap,'primary_visibility_Spearman':next(v for v in stats if v['predictor']=='visibility_fraction' and v['response']=='spearman'),
      'adjusted_analysis':adjusted,'population_policy':'All frozen 161g5 T>=20 predicted-event sequences; no performance-selected sites',
      'limitations':['Posthoc observational association, not causal; OOF performance already frozen',
        'Optical proxy is green-SWIR1 MNDWI>0 with strict QA inside buffered SWORD centreline, not true wetted channel',
        'Missing proxy pixels can indicate mixed pixels, georegistration, canopy/shadow, not dry rivers',
        'Original SWOT-HLS event alignment retained; no new historical HLS data used',
        'Some sites contain more original events than evaluated OOF tokens; use only evaluated OOF tokens',
        'Hydro-network spatial dependence addressed by clustered resampling; no fold/label changes',
        'Adjusted complete-case regressions can retain residual confounding and limited latitude/width coverage'],
      'input_manifest_sha256':c['manifest_sha256'],'scan_contract_sha256':sha(scanpath),
      'no_training':True,'EE_requests':0,'gauge_Q_read':False}
    json_save(out/'08_report_contract.json',contract)
    print('[REPORT]',contract['status'],'1779 reaches,',len(merged),'OOF events,',contract['hydro_groups'],'networks')
    print('[PRIMARY] Spearman(visibility,OOF_rho)=',contract['primary_visibility_Spearman'])
    print('[ADJUSTED]',adjusted)
    print('OUTPUT',out)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode',required=True,choices=('preflight','scan','report'))
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--oof',type=Path)
    p.add_argument('--site-metrics',type=Path)
    p.add_argument('--clean-index',type=Path)
    p.add_argument('--sword',type=Path)
    p.add_argument('--geometry-script',type=Path)
    p.add_argument('--geometry-audit',type=Path)
    p.add_argument('--geometry-reaches',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--extra-m',type=float,default=15.)
    p.add_argument('--max-reaches',type=int,default=0,help='Smoke subset, --mode scan only, writes _SMOKEn')
    p.add_argument('--bootstrap',type=int,default=3000)
    p.add_argument('--seed',type=int,default=20261015)
    a=p.parse_args()
    if a.max_reaches<0 or a.max_reaches>1779:stop('Invalid --max-reaches')
    if a.max_reaches and a.mode!='scan':stop('Smoke only supported in scan; run full preflight first')
    if a.bootstrap<100:stop('Bootstrap>=100 for report')
    if a.extra_m!=15.:stop('The frozen original 165c2a corridor buffer is exactly 15 metres')
    if a.mode=='preflight':preflight(a)
    elif a.mode=='scan':scan(a)
    else:report(a)

if __name__=='__main__':
    try:main()
    except Exception as ex:
        print('[165c2f FATAL]',type(ex).__name__,str(ex),file=sys.stderr,flush=True)
        raise
