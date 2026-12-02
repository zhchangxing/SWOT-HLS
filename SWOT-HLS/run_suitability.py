#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final two-stage suitability screening with fixed LightGBM and original RF.
Default: refit the 186 RF on the original grouped folds, then run the 191
screening logic. Optional --frozen-rf reuses local archived probabilities.
No 190 comparison or 186 WSE6 comparator is required. Retrospective evaluation,
not an independent external test. Five processed local input tables required.
"""
import argparse, importlib.util, json, platform, time, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import sklearn, lightgbm

BUDGETS=(.05,.10,.15,.20,.25,.30,.40,.50)
GATES=(None,.9,.75,.5)

def module_import(path):
    spec=importlib.util.spec_from_file_location('old189_model',str(path))
    model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model)
    return model

def select_mask(wp,qp,ids,budget,gate):
    # Exact frozen 186 score ordering/tie resolution.
    n=len(qp);k=int(np.floor(n*budget+.5))
    out=np.zeros(n,dtype=bool)
    if k==0:return out
    s=np.asarray(qp,dtype=float).copy();ids=np.asarray(ids,dtype=str)
    if gate is not None:
        gk=int(np.floor(n*gate+.5))
        wi=np.lexsort((ids,-np.asarray(wp,dtype=float)))
        eligible=np.zeros(n,bool);eligible[wi[:gk]]=True
        if gk<=k: raise ValueError('Gate cannot preserve Q ranking')
        s[~eligible]=-np.inf
    order=np.lexsort((ids,-s))
    out[order[:k]]=True
    return out

def group_select(wp,qp,ids,folds,budget,gate):
    result=np.zeros(len(ids),bool)
    for j in sorted(np.unique(folds)):
        ix=np.flatnonzero(folds==j)
        result[ix]=select_mask(wp[ix],qp[ix],ids[ix],budget,gate)
    return result

def allowed_gates(budget):
    # Guard against gate 0.30 when the final budget is also 0.30.
    # Only evaluate real two-stage candidates with gate >= 1.5x budget.
    return [g for g in GATES if g is None or (g>budget and g>=1.5*budget)]

def network_bootstrap(d,budget,draws,seed=190261120):
    network,ii=np.unique(d.network.astype(str),return_inverse=True)
    y=d.target.to_numpy(int)
    a=d['selected_joint_'+str(int(budget*100))].to_numpy(int)
    b=d['selected_qonly_'+str(int(budget*100))].to_numpy(int)
    pa=np.bincount(ii,weights=y*a,minlength=len(network));na=np.bincount(ii,weights=a,minlength=len(network))
    pb=np.bincount(ii,weights=y*b,minlength=len(network));nb=np.bincount(ii,weights=b,minlength=len(network))
    rng=np.random.default_rng(seed+int(budget*100));arr=[]
    for i in range(0,draws,400):
        ix=rng.integers(0,len(network),size=(min(draws-i,400),len(network)))
        va=pa[ix].sum(axis=1)/np.maximum(na[ix].sum(axis=1),1)
        vb=pb[ix].sum(axis=1)/np.maximum(nb[ix].sum(axis=1),1)
        arr.extend((100*(va-vb)).tolist())
    lo,hi=np.percentile(arr,[2.5,97.5]);return float(lo),float(hi)


def fixed_wse_lightgbm(old, wtrain, wtest, cols, seed, outaudit=None):
    """The ONLY changed learning rule relative to 190: no RF-vs-LGBM selection.

    Original 189's fit_184_candidate (hyperparameters, preprocessor, seed+98)
    is called unmodified so a fold selecting LGBM in 190 yields identical scores.
    Group/reach purge is still performed by original 189's transfer_predict.
    """
    y=wtrain.target.to_numpy(dtype=int)
    if len(wtrain)<1000 or set(np.unique(y))!={0,1}:
        raise ValueError('WSE source split has too few rows or just one class')
    prob,fs=old.fit_184_candidate('LGBM_all',wtrain,y,wtest,cols,seed+98)
    if outaudit is not None:
        outaudit.update({'chosen_wse_model':'LGBM_all',
            'n_WSE_training':len(wtrain),
            'WSE_training_groups':int(wtrain.network.nunique()),
            'model_selected_features':'(all)',
            'n_WSE_model_features':len(fs),
            'WSE_model_seed':int(seed+98),
            'WSE_model_choice_frozen':True,
            'WSE_inner_model_selection':False})
    return prob


def finish191(root,out,old,w,wcols,q,df,table,bootstrap):
    # Standalone WSE control: same WSE population, identical 5-fold splits and
    # LGBM_all config; unlike 189, no retrospective fold-local RF choice.
    y=w.target.to_numpy(dtype=int);fold=w.fold.to_numpy(int)
    ids=w.reach_id.astype(str).to_numpy()
    prob=np.full(len(w),np.nan)
    w_audit=[]
    for f in range(5):
        train=w.loc[fold!=f].reset_index(drop=True)
        test=w.loc[fold==f].reset_index(drop=True)
        if np.intersect1d(train.network.astype(str),test.network.astype(str)).size:
            raise AssertionError('Standalone WSE hydro network folded into train and test')
        aa={'fold':f,'n_test':len(test)}
        print(f'[191 WSE] fixed LGBM standalone fold {f+1}/5',flush=True)
        prob[fold==f]=fixed_wse_lightgbm(old,train,test,wcols,old.WSE_SEED+f,aa)
        w_audit.append(aa)
    dw=w[['reach_id','network','fold','spearman','target']].copy()
    dw['p_fixed_LGBM_WSE']=prob
    wres=[]
    for b in (.05,.15,.30):
        mask=old.fold_selection(prob,fold,ids,b)
        k=int(round(b*100))
        dw[f'selected_{k}']=mask
        wres.append(dict(budget=b,n_selected=int(mask.sum()),n_pass=int(y[mask].sum()),
            precision=float(y[mask].mean()),baseline_prevalence=float(y.mean()),
            median_Spearman=float(np.median(w.spearman.to_numpy(float)[mask]))))
    dw.to_csv(out/'11_WSE_standalone_LGBM_1779_OOF.csv.gz',index=False,compression='gzip')
    pd.DataFrame(wres).to_csv(out/'12_WSE_standalone_LGBM_precision.csv',index=False)
    pd.DataFrame(w_audit).to_csv(out/'13_WSE_standalone_model_audit.csv',index=False)
    print(pd.DataFrame(wres).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    p.add_argument('--root',type=Path,default=root)
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--mode',choices=['preflight','full'],default='full')
    p.add_argument('--bootstrap',type=int,default=1200)
    p.add_argument('--frozen-rf', action='store_true', help='Reuse local archived RF results instead of refitting')
    args=p.parse_args();root=args.root
    out=args.out or (root/'results_191_fixed_LGBM');out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    log=lambda msg:print(f'[191 {time.strftime("%H:%M:%S")}] {msg}',flush=True)
    log('Python '+sys.executable+' | scikit-learn='+sklearn.__version__+' | LightGBM='+lightgbm.__version__)
    old=module_import(Path(__file__).resolve().parent/'suitability_features.py')
    old.train_wse_184_selector=lambda wtrain,wtest,cols,seed,outaudit=None: fixed_wse_lightgbm(old,wtrain,wtest,cols,seed,outaudit)
    I=root/'inputs';F=root/'frozen186'
    required=[I/'WSE1779_site_master.csv',I/'Q1686_frozen_reach_metrics.csv.gz',
        I/'Q1686_HLS_water_features.csv.gz',I/'10_RiverATLAS_eval_reaches_static_subset.csv.gz',
        I/'RiverATLAS_329field_audit_v1.csv']
    if args.frozen_rf: required += [F/'186_Q_inner_OOF_frozen.csv.gz',F/'186_Q_outer_reference.csv.gz',F/'186_Q_reference_replay_audit.csv']
    missing=[str(f) for f in required if not f.exists()]
    if missing: raise FileNotFoundError('Missing:\n'+'\n'.join(missing))
    a=argparse.Namespace(wse=I/'WSE1779_site_master.csv',q=I/'Q1686_frozen_reach_metrics.csv.gz',
        q_optical=I/'Q1686_HLS_water_features.csv.gz',
        static=I/'10_RiverATLAS_eval_reaches_static_subset.csv.gz',audit=I/'RiverATLAS_329field_audit_v1.csv')
    w,q,_,wcols,_,diag=old.build(a)
    diag.to_csv(out/'00_optical_feature_audit_191.csv',index=False)
    if args.mode=='preflight':
        from rf_training import build as build_rf
        _,qr,_,qcols=build_rf(a)
        if len(wcols)!=289 or len(qcols)!=285 or not qr.reach_id.equals(q.reach_id):raise ValueError('Input alignment/feature count drift')
        log(f'PREFLIGHT PASS: Q={len(q)}, WSE={len(w)}, features={len(wcols)}/{len(qcols)}');return
    if args.frozen_rf:
        ref=pd.read_csv(F/'186_Q_outer_reference.csv.gz',dtype={'reach_id':'string'})
        inner=pd.read_csv(F/'186_Q_inner_OOF_frozen.csv.gz',dtype={'reach_id':'string'})
        audit=pd.read_csv(F/'186_Q_reference_replay_audit.csv')
        if not audit['match'].astype(bool).all():raise AssertionError('186 Q reference replay did not pass')
    else:
        from rf_training import refit
        ref,inner,qcols=refit(a)
        if len(qcols)!=285:raise ValueError('RF feature count drift')
    ref=ref.set_index('reach_id').loc[q.reach_id].reset_index()
    if not(ref.fold.to_numpy(int)==q.fold.to_numpy(int)).all():raise AssertionError('Fold mismatch')
    if not(ref.target.to_numpy(int)==q.target.to_numpy(int)).all():raise AssertionError('Label mismatch')
    ids=q.reach_id.astype(str).to_numpy();groups=q.network.astype(str).to_numpy()
    y=q.target.to_numpy(int);outer=q.fold.to_numpy(int)
    qprob=ref.Q_suitability_probability.to_numpy(float)
    # Verify archived baseline masks, or create them from the exact RF refit.
    for budget in BUDGETS:
        k=int(round(budget*100));bm=np.zeros(len(q),bool)
        for fold in range(5):
            te=np.flatnonzero(outer==fold)
            bm[te]=select_mask(qprob[te],qprob[te],ids[te],budget,None)
        if not args.frozen_rf:ref[f'sel_qonly_{k}']=bm
        if not np.array_equal(bm,ref[f'sel_qonly_{k}'].astype(bool).to_numpy()):
            raise AssertionError(f'Original 186 Q-only baseline not identical at budget {budget}')
    for fold in range(5):
        tr=np.flatnonzero(outer!=fold)
        di=inner[inner.outer_fold==fold]
        if len(di)!=len(tr) or set(di.reach_id.astype(str))!=set(ids[tr]):
            raise AssertionError(f'Original 186 inner Q population mismatch fold {fold}')
    log(f'RF ready: Q sample {len(q)}, WSE {len(w)}, WSE features {len(wcols)}')
    if args.mode=='preflight':return
    policy=[];audit_model=[];diagnostics=[];probs_w=np.full(len(q),np.nan)
    selected_q={b:np.zeros(len(q),bool) for b in BUDGETS}
    selected_joint={b:np.zeros(len(q),bool) for b in BUDGETS}
    for fold in range(5):
        tr=np.flatnonzero(outer!=fold);te=np.flatnonzero(outer==fold)
        iq=inner[inner.outer_fold==fold].set_index('reach_id').loc[ids[tr]]
        labels_i=iq.inner_fold.to_numpy(int)
        qinner=iq.Q_inner_probability.to_numpy(float)
        if not np.isfinite(qinner).all():raise ValueError('Invalid frozen inner Q probs')
        w_i=np.full(len(tr),np.nan)
        # Inner fold definitions are read from the exact frozen 186 Q inner OOF.
        for j in sorted(np.unique(labels_i)):
            vi=np.flatnonzero(labels_i==j)
            val_idx=tr[vi]
            forb_n=set(groups[val_idx])|set(groups[te])
            forb_r=set(ids[val_idx])|set(ids[te])
            arow=dict(outer_fold=fold,inner_fold=j,part='inner')
            log(f'Outer {fold+1}/5 inner {j+1}/3: fit fixed LightGBM WSE on allowed WSE source; Q is frozen')
            w_i[vi]=old.transfer_predict(w,q.iloc[val_idx],forb_n,forb_r,wcols,
                    old.WSE_SEED+fold*100+j,arow)
            audit_model.append(arow)
        if not np.isfinite(w_i).all():raise RuntimeError('Incomplete transferred WSE inner score')
        for budget in BUDGETS:
            qb=group_select(w_i,qinner,ids[tr],labels_i,budget,None)
            base=float(y[tr][qb].mean())
            candidates=[]
            for gate in allowed_gates(budget):
                mask=group_select(w_i,qinner,ids[tr],labels_i,budget,gate)
                score=float(y[tr][mask].mean())
                candidates.append(dict(outer_fold=fold,budget=budget,gate='Q_only' if gate is None else str(gate),inner_precision=score,inner_selected=int(mask.sum()),inner_good=int(y[tr][mask].sum())))
            diagnostics.extend(candidates)
            champ=max(candidates,key=lambda row: row['inner_precision'])
            gc=None if champ['gate']=='Q_only' or champ['inner_precision']<=base+.005 else float(champ['gate'])
            policy.append(dict(outer_fold=fold,budget=budget,chosen_gate='Q_only' if gc is None else gc,
                inner_Qonly_precision=base,inner_best_precision=champ['inner_precision'],inner_best_gain_pp=100*(champ['inner_precision']-base),
                gates_considered=';'.join(['Q_only' if g is None else str(g) for g in allowed_gates(budget)])))
        log(f'Outer {fold+1}/5: WSE transferred predictor for Q held-out fold')
        arow=dict(outer_fold=fold,inner_fold=-1,part='outer')
        probs_w[te]=old.transfer_predict(w,q.iloc[te],set(groups[te]),set(ids[te]),wcols,
                old.WSE_SEED+fold*1000+500,arow)
        audit_model.append(arow)
        for budget in BUDGETS:
            row=next(v for v in policy if v['outer_fold']==fold and v['budget']==budget)
            gc=None if row['chosen_gate']=='Q_only' else float(row['chosen_gate'])
            selected_q[budget][te]=select_mask(probs_w[te],qprob[te],ids[te],budget,None)
            selected_joint[budget][te]=select_mask(probs_w[te],qprob[te],ids[te],budget,gc)
        log(f'Outer {fold+1}/5 done, elapsed {time.time()-start:.0f} s')
    df=q[['reach_id','network','fold','spearman','kge','target']].copy()
    df['WSE_transfer_probability_191']=probs_w
    df['Q_suitability_probability_FROZEN_186']=qprob
    rows=[]
    for b in BUDGETS:
        key=int(round(b*100));sa=selected_joint[b];sb=selected_q[b]
        if not np.array_equal(sb,ref[f'sel_qonly_{key}'].astype(bool).to_numpy()):
            raise AssertionError('Locked 186 Q-only baseline changed')
        if sa.sum()!=sb.sum():raise AssertionError('Budget counts differ')
        n=int(sa.sum());qa=int(y[sb].sum());ja=int(y[sa].sum())
        df[f'selected_joint_{key}']=sa;df[f'selected_qonly_{key}']=sb
        rows.append(dict(budget=b,n_selected=n,Q_only_good_186=qa,Q_only_precision_186=qa/n,
                WSE_fixedLGBM_joint_good_191=ja,WSE_fixedLGBM_joint_precision_191=ja/n,
                delta_vs_Qonly_pp=100*(ja-qa)/n))
    table=pd.DataFrame(rows)
    table.to_csv(out/'01_Q_retention_comparison_186_locked_191.csv',index=False)
    inner.to_csv(out/'RF_inner_OOF.csv.gz',index=False)
    df.to_csv(out/'02_Q_outer_OOF_191.csv.gz',index=False,compression='gzip')
    pd.DataFrame(policy).to_csv(out/'03_Q_inner_selected_policies_191.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'04_Q_inner_candidate_precisions_191.csv',index=False)
    pd.DataFrame(audit_model).to_csv(out/'05_WSE_transfer_model_audit_191.csv',index=False)
    intervals=[]
    for b in (.05,.15,.30):
        lo,hi=network_bootstrap(df,b,args.bootstrap)
        intervals.append(dict(budget=b,delta_vs_Qonly_pp=float(table.loc[np.isclose(table.budget,b),'delta_vs_Qonly_pp'].iloc[0]),ci_low_pp=lo,ci_high_pp=hi,draws=args.bootstrap))
    pd.DataFrame(intervals).to_csv(out/'06_conditional_network_bootstrap_191.csv',index=False)
    summary=dict(version='suitability_screening_release_v0.2',sklearn_version=sklearn.__version__,lightgbm_version=lightgbm.__version__,python_version=platform.python_version(),
         source_WSE='FIXED LGBM_all only, original 190 harmonized 289 features, exactly same LightGBM parameters; not native 184 model weights',
         fixed_Q='archived RF OOF' if args.frozen_rf else 'refit original RF on original 5 outer / 3 inner folds',
         primary_original_protocol_retention=.15,manuscript_display_retention=.30,
         gate_rule='train-only selection from None, .50, .75, .90; g>budget and g>=1.5*budget; Q-only wins ties and must be improved by >0.5 percentage points',
         target='Q Spearman>=0.6 AND KGE>=0',validation='retrospective nested network-grouped CV; not independent holdout; candidate model was explored using same study population')
    (out/'00_protocol_191.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    finish191(root,out,old,w,wcols,q,df,table,args.bootstrap)
    log('191 FINISHED: Q baseline locked, LightGBM WSE forced, train-only gate selections.\n'+table.to_string(index=False))

if __name__=='__main__':main()
