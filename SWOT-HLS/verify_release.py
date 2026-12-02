#!/usr/bin/env python3
"""Verify distributed metadata and code bytes, not scientific reproduction."""
import ast
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(name, columns):
    path = DATA / name
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == columns.split(','), name + ': unexpected schema')
        rows = list(reader)
    require(all(all(v is not None and v != '' for v in r.values()) for r in rows), name + ': missing value')
    require(len({tuple(r.values()) for r in rows}) == len(rows), name + ': duplicate rows')
    return rows

def main():
    with (ROOT / 'SOURCE_MAP.csv').open(newline='', encoding='utf-8-sig') as f:
        sources = list(csv.DictReader(f))
    for r in sources:
        require(sha(ROOT / r['release_file']) == r['release_sha256'], 'Source hash mismatch: ' + r['release_file'])
    py = list(ROOT.rglob('*.py'))
    for p in py:
        ast.parse(p.read_text(encoding='utf-8-sig'))
    contract = json.loads((DATA/'manifest_validation.json').read_text())
    for name, digest in contract['sha256'].items():
        require(sha(DATA/name) == digest, 'Metadata hash mismatch: ' + name)
    reaches = read('reach_fold_manifest.csv','reach_id,fold,basin_group,wse_study,q_candidate,q_T40')
    byid = {r['reach_id']:r for r in reaches}
    require(len(reaches)==len(byid)==4554, 'Study population')
    groups=defaultdict(set)
    for r in reaches:
        groups[r['basin_group']].add(r['fold'])
        require(r['fold'] in {'0','1','2','3','4'}, 'Fold range')
    require(len(groups)==738 and all(len(v)==1 for v in groups.values()), 'Basin/fold consistency')
    w = read('wse_observation_manifest.csv.gz','reach_id,swot_event_key,scene_group_id,final_hydro_fold,product,acquisition_datetime_utc,swot_event_time_utc,sequence_index_time_0based,final_hydro_group')
    q = read('q_optical_manifest.csv.gz','reach_id,observation_date,logical_scene_key,final_hydro_fold,product,scene_order0')
    c = read('q_candidate_reach_fold_manifest.csv','reach_id,final_hydro_fold,final_hydro_group')
    e = read('evaluation_reach_fold_manifest.csv','population,reach_id,basin_group,fold')
    f = read('suitability_feature_order.csv','model,feature_order,feature_name')
    require(len(w)==53772 and len({r['reach_id'] for r in w})==2133,'WSE count')
    require(len({r['swot_event_key'] for r in w})==len(w),'WSE event uniqueness')
    require(len(q)==73200 and len({r['reach_id'] for r in q})==1830,'T40 count')
    require(len({r['logical_scene_key'] for r in q})==len(q),'T40 key uniqueness')
    require(set(Counter(r['reach_id'] for r in q).values())=={40},'40 observations per reach')
    require(len(c)==len({r['reach_id'] for r in c})==2467,'Q candidates')
    require(len({r['reach_id'] for r in w}&{r['reach_id'] for r in c})==46,'Study overlap')
    for table in (w,q,c):
        for r in table:
            require(byid[r['reach_id']]['fold']==r['final_hydro_fold'],'Fold mismatch')
            if 'final_hydro_group' in r:
                require(byid[r['reach_id']]['basin_group']==r['final_hydro_group'],'Basin mismatch')
    for r in e:
        require(byid[r['reach_id']]['fold']==r['fold'] and byid[r['reach_id']]['basin_group']==r['basin_group'],'Evaluation membership mismatch')
    require(sorted(Counter(r['population'] for r in e).values())==[1686,1779],'Evaluation population count')
    require(sorted(Counter(r['model'] for r in f).values())==[285,289],'Feature list count')
    print(f'PASS: {len(py)} Python sources parsed, {len(sources)} mapped source hashes, 4554 reaches, 53772 WSE records, 73200 T40 records; metadata only.')
    print('Provider retrieval, trained-model parity and full scientific reproducibility are not established by this check.')

if __name__ == '__main__':
    main()
