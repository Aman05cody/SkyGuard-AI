"""Fit on clean 2023; tune threshold on 2024; evaluate untouched 2025 and heatwave week."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
try:
    from .detector import SkyGuardDetector, MODEL_PATH, timeline, policy_masks
except ImportError:
    from detector import SkyGuardDetector, MODEL_PATH, timeline, policy_masks
ROOT=Path(__file__).resolve().parents[1]


def labels_for(timestamps, truth):
    labels=pd.DataFrame({'timestamp':timestamps,'actual_anomaly':False,'actual_type':'NORMAL','event_id':''})
    used=np.zeros(len(labels),bool)
    for event in truth.itertuples(index=False):
        start=pd.Timestamp(event.start_timestamp); end=pd.Timestamp(event.end_timestamp_exclusive)
        mask=labels.timestamp.ge(start)&labels.timestamp.lt(end)
        if used[mask].any() or mask.sum()!=event.duration_hours: raise ValueError('Bad ground truth interval')
        used |= mask.to_numpy(); labels.loc[mask,'actual_anomaly']=event.label=='ANOMALY'; labels.loc[mask,'actual_type']=event.fault_type; labels.loc[mask,'event_id']=event.event_id
    return labels


def metrics(frame):
    y=frame.actual_anomaly.astype(bool); p=frame.is_anomaly.astype(bool)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[False,True]).ravel()
    precision,recall,f1,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
    heat=frame.actual_type.eq('HEATWAVE'); fault_events=frame[y].groupby('event_id').is_anomaly.any()
    return {'rows':len(frame),'TP':int(tp),'FP':int(fp),'TN':int(tn),'FN':int(fn),'precision':float(precision),'recall':float(recall),'f1':float(f1),
            'false_alarm_rate':float(fp/(fp+tn)) if fp+tn else None,'heatwave_fpr':float(p[heat].mean()) if heat.any() else None,
            'heatwave_rows':int(heat.sum()),'heatwave_false_alarms':int(p[heat].sum()),'heatwave_guard_passes':int(frame.loc[heat,'heat_guard'].sum()),
            'event_recall':float(fault_events.mean()) if len(fault_events) else None,'events_detected':int(fault_events.sum()),'events_total':len(fault_events)}


def select_policy(train_e, val_e, val_labels):
    """Select a policy on 2024 only; all cutoffs derive from clean 2023."""
    y=val_labels.actual_anomaly.to_numpy(bool)
    heat=val_labels.actual_type.eq('HEATWAVE').to_numpy()
    if not heat.any() or not y.any():
        raise ValueError('Validation requires fault events and heatwave rows')
    fixed=val_e['spike'] | val_e['missing'] | val_e['invalid']
    if np.any(fixed & heat):
        raise RuntimeError('Zero heatwave FPR infeasible: an independent spike, missing or bounds rule fired on a labelled heatwave row. Existing model untouched.')
    def quality(mask):
        if np.any(mask & heat): return None
        tp=int(np.count_nonzero(mask & y)); fp=int(np.count_nonzero(mask & ~y)); fn=int(y.sum())-tp
        return (2*tp/max(1,2*tp+fp+fn),tp/max(1,tp+fp),tp,-fp)
    def quantiles(a, qs):
        a=np.asarray(a); a=a[np.isfinite(a)]
        return sorted(set(float(v) for v in np.quantile(a,qs))) if len(a) else []
    # Contamination changes the IF decision offset, not its random trees.
    contaminations=[.002,.005,.01,.02,.04,.08,.15]
    ae_quantiles=[.85,.92,.96,.98,.99,.995,.999]
    if_options=[(c,float(np.quantile(train_e['if_raw'][np.isfinite(train_e['if_raw'])],1-c))) for c in contaminations]
    ae_options=[(q,float(np.quantile(train_e['ae_raw'][np.isfinite(train_e['ae_raw'])],q))) for q in ae_quantiles]
    best={'threshold':100.,'generic_mode':'off','require_temporal':False,
          'if_contamination':if_options[2][0],'if_cutoff':if_options[2][1],
          'ae_quantile':ae_options[3][0],'ae_cutoff':ae_options[3][1],
          'frozen_kind':'off','frozen_threshold':1.,'frozen_confirm_threshold':1.,
          'drift_kind':'off','drift_threshold':0.}
    frozen=[{'frozen_kind':'legacy','frozen_threshold':1.,'frozen_confirm_threshold':1.}]
    for th in (.5,.75,1.,1.5,2.,3.,4.,6.,8.,10.):
        frozen.append({'frozen_kind':'freeze_2h','frozen_threshold':th,'frozen_confirm_threshold':th})
    for th in (1.5,2.,3.,4.,6.):
        for confirm in (.75,1.5,3.):
            frozen.append({'frozen_kind':'freeze_1h','frozen_threshold':th,'frozen_confirm_threshold':confirm})
    if 'learned_frozen' in train_e['freeze_scores']:
        for th in np.arange(.05,.991,.025):
            frozen.append({'frozen_kind':'learned_frozen','frozen_threshold':float(th),'frozen_confirm_threshold':1.})
    frozen.append({'frozen_kind':'off','frozen_threshold':1.,'frozen_confirm_threshold':1.})
    drift=[{'drift_kind':'legacy','drift_threshold':0.}]
    for name,a in train_e['drift_scores'].items():
        cutoffs=sorted(set([.5,1.,1.5,2.,3.,4.,6.,8.,10.]+quantiles(a,[.75,.85,.90,.95,.98,.99,.995,.999])))
        if name=='learned_drift': cutoffs=sorted(set(cutoffs+list(np.arange(.02,1.,.02))))
        drift.extend({'drift_kind':name,'drift_threshold':th} for th in cutoffs)
    drift.append({'drift_kind':'off','drift_threshold':0.})
    def evaluate(policy):
        _,f,d,g,m=policy_masks(val_e,policy)
        return quality(fixed|f|d|m)
    best_q=evaluate(best); trials=0; log=[]
    def consider(candidate, stage):
        nonlocal best,best_q,trials
        trials+=1
        q=evaluate(candidate)
        # Prefer an active, finite temporal threshold over disabling that rule
        # when it has exactly the same validation confusion counts.
        enables_rule=any(best[k]=='off' and candidate[k]!='off' for k in ('frozen_kind','drift_kind'))
        if q is not None and (q>best_q or (q==best_q and enables_rule)):
            best,best_q=candidate.copy(),q
            log.append({'stage':stage,'validation_f1':q[0],'validation_precision':q[1],
                        'validation_tp':q[2],'validation_fp':-q[3],'policy':best.copy()})
    # Coordinate search: all rule candidates and all component score gates.
    # On a tie prefer precision, then TP; never inspect 2025 during selection.
    for sweep in range(2):
        for name,candidates in [('frozen',frozen),('drift',drift)]:
            anchor=best.copy()
            for option in candidates: consider(dict(anchor,**option),f'{name}_{sweep+1}')
        anchor=best.copy()
        _,f,d,g,_=policy_masks(val_e,dict(anchor,generic_mode='off'))
        hard=fixed|f|d; base=val_e['base']; available=val_e['valid']&~g&~hard
        tp0=int((hard&y).sum()); fp0=int((hard&~y).sum()); positives=int(y.sum())
        consider(dict(anchor,generic_mode='off',threshold=100.),f'generic_{sweep+1}')
        thresholds=np.arange(0.,100.01,2.)
        for contamination,ic in if_options:
            im=val_e['if_raw']>=ic
            for aq,ac in ae_options:
                am=val_e['ae_raw']>=ac
                for mode,gate in [('either',im|am),('both',im&am),('if',im),('ae',am)]:
                    for temporal in (True,False):
                        possible=available&gate
                        if temporal: possible &= val_e['temporal_warning']
                        order=np.flatnonzero(possible)
                        order=order[np.argsort(-base[order],kind='stable')]
                        k=np.searchsorted(-base[order],-thresholds,side='right')
                        tps=np.r_[0,np.cumsum(y[order])][k]+tp0
                        fps=np.r_[0,np.cumsum(~y[order])][k]+fp0
                        heats=np.r_[0,np.cumsum(heat[order])][k]
                        f1=2*tps/np.maximum(1,tps+fps+positives)
                        precision=tps/np.maximum(1,tps+fps)
                        trials+=len(thresholds)
                        feasible=np.flatnonzero(heats==0)
                        if not len(feasible): continue
                        i=max(feasible,key=lambda j:(f1[j],precision[j],tps[j],-fps[j],thresholds[j]))
                        q=(float(f1[i]),float(precision[i]),int(tps[i]),-int(fps[i]))
                        if q>best_q:
                            candidate=dict(anchor,generic_mode=mode,threshold=float(thresholds[i]),require_temporal=temporal,
                                           if_contamination=contamination,if_cutoff=ic,ae_quantile=aq,ae_cutoff=ac)
                            consider(candidate,f'generic_{sweep+1}')
    return best, {'candidates_checked':trials,'selection_objective':'maximize validation reading-level F1 subject to zero labelled heatwave false positives; tie-break precision then TP',
                  'validation_f1':best_q[0],'validation_precision':best_q[1],'selection_trace':log,
                  'if_contamination_candidates':contaminations,'ae_quantile_candidates':ae_quantiles,
                  'ensemble_threshold_grid':'0 to 100 in steps of 2; explicit off option'}


def run(clean_path, injected_path, truth_path, model_path, report_dir, epochs=35, source='historical_reanalysis_with_synthetic_faults', require_zero=False):
    clean=timeline(pd.read_csv(clean_path)); injected=timeline(pd.read_csv(injected_path)); truth=pd.read_csv(truth_path)
    if not clean.timestamp.equals(injected.timestamp): raise ValueError('Clean/injected time grids differ')
    if not set(truth.label).issubset({'NORMAL','ANOMALY'}): raise ValueError('Bad labels')
    if not truth.event_id.is_unique or not truth.label.eq(np.where(truth.fault_type.eq('HEATWAVE'),'NORMAL','ANOMALY')).all(): raise ValueError('Invalid ground truth labels or IDs')
    expected={'SPIKE':5,'FROZEN':3,'SLOW_DRIFT':2,'DROPOUT':4,'OUT_OF_RANGE':3,'HEATWAVE':1}
    if truth.fault_type.value_counts().to_dict()!=expected: raise ValueError('Unexpected event counts')
    expected_grid=pd.Series(pd.date_range('2023-01-01','2025-12-31 23:00',freq='h'))
    if not clean.timestamp.equals(expected_grid): raise ValueError('Expected complete 2023–2025 hourly grid')
    labels=labels_for(injected.timestamp,truth); years=clean.timestamp.dt.year
    if labels.loc[years.eq(2023),'actual_anomaly'].any(): raise ValueError('Training period must have no injected faults')
    heat=labels.actual_type.eq('HEATWAVE')
    if int(heat.sum())!=168 or not years[heat].eq(2024).all(): raise ValueError('Expected 168 labelled heatwave hours in validation')
    print('Fitting STL, Isolation Forest, autoencoder and conditional reference on clean 2023...',flush=True)
    detector=SkyGuardDetector.fit(clean.loc[years.eq(2023)],epochs=epochs)
    detector.artifact['data_source']=source
    train_e=detector.predict_batch(clean.loc[years.eq(2023)],explain=False,_evidence=True)
    val_input=injected.loc[years.le(2024)].tail(8784+168).reset_index(drop=True)
    e=detector.predict_batch(val_input,explain=False,_evidence=True)
    mask=val_input.timestamp.dt.year.eq(2024).to_numpy()
    def subset(d): return {k:subset(v) if isinstance(v,dict) else v[mask] for k,v in d.items()}
    val_e=subset(e); val_labels=labels.loc[years.eq(2024)].reset_index(drop=True)
    print('Searching validation policies with zero heatwave false alarms...',flush=True)
    policy,tuning=select_policy(train_e,val_e,val_labels)
    # Reproduce the old decision policy on exactly the same data and model fit.
    detector.artifact['threshold']=91.
    baseline=detector.predict_batch(injected,explain=False).merge(labels,on='timestamp',validate='one_to_one')
    old_val=baseline[baseline.timestamp.dt.year.eq(2024)]; old_test=baseline[baseline.timestamp.dt.year.eq(2025)]
    detector.artifact['decision_policy']=policy
    detector.artifact['threshold']=policy['threshold']
    detector.artifact['forest'].set_params(contamination=policy['if_contamination'])
    detector.artifact['forest'].offset_=-policy['if_cutoff']
    # No 2025 observations were used to select the policy.
    all_results=detector.predict_batch(injected,explain=False).merge(labels,on='timestamp',validate='one_to_one')
    val=all_results[all_results.timestamp.dt.year.eq(2024)]; test=all_results[all_results.timestamp.dt.year.eq(2025)]
    report={'source':source,'heatwave_source':truth.loc[truth.fault_type.eq('HEATWAVE'),'source'].iloc[0],
            'threshold':policy['threshold'],'decision_policy':policy,'weights':detector.artifact['weights'].tolist(),
            'validation_2024':metrics(val),'test_2025':metrics(test),'combined_2024_2025':metrics(pd.concat([val,test])),
            'baseline_threshold_91':{'validation_2024':metrics(old_val),'test_2025':metrics(old_test),'combined_2024_2025':metrics(pd.concat([old_val,old_test]))},
            'heatwave_target_is_validation_only':True,
            'policy_warnings':[f'{k} is off: the selected validation policy does not use this alert path.' for k in ('generic_mode','frozen_kind','drift_kind') if policy[k]=='off'],
            'metrics_scope':'raw causal ML decisions before backend recovery deduplication','tuning':tuning}
    report_dir=Path(report_dir); report_dir.mkdir(parents=True,exist_ok=True)
    all_results.to_csv(report_dir/'predictions.csv',index=False)
    pd.DataFrame({key:report[key] for key in ['validation_2024','test_2025','combined_2024_2025']}).T.to_csv(report_dir/'metrics.csv')
    per_fault=[]
    for (year,kind),g in all_results.loc[all_results.actual_anomaly].groupby([all_results.timestamp.dt.year,'actual_type']):
        expected_root={'SPIKE':'Spike','FROZEN':'Frozen','SLOW_DRIFT':'Drift','DROPOUT':'Dropout','OUT_OF_RANGE':'Out-of-Range'}[kind]
        per_fault.append({'year':int(year),'fault_type':kind,'rows':len(g),'row_recall':g.is_anomaly.mean(),'root_cause_recall':g.root_cause.eq(expected_root).mean(),'events_detected':int(g.groupby('event_id').is_anomaly.any().sum()),'events_total':g.event_id.nunique()})
    pd.DataFrame(per_fault).to_csv(report_dir/'per_fault.csv',index=False)
    before=baseline.loc[baseline.actual_anomaly].groupby([baseline.timestamp.dt.year,'actual_type']).is_anomaly.mean()
    comparison=pd.DataFrame(per_fault)
    comparison['old_row_recall']=[float(before.loc[(y,k)]) for y,k in zip(comparison.year,comparison.fault_type)]
    comparison.to_csv(report_dir/'per_fault_comparison.csv',index=False)
    false_alarms=all_results[~all_results.actual_anomaly & all_results.is_anomaly & all_results.timestamp.dt.year.ge(2024)]
    false_alarms.groupby([false_alarms.timestamp.dt.year,'root_cause']).size().rename('false_alarms').to_csv(report_dir/'false_alarms_by_rule.csv')
    (report_dir/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (report_dir/'tuning.json').write_text(json.dumps(tuning,indent=2),encoding='utf-8')
    # Mandatory zero heatwave FPR and no validation F1 regression. Test results
    # are never used to select or veto this operating point.
    if report['validation_2024']['heatwave_fpr']!=0:
        raise RuntimeError('HEATWAVE ACCEPTANCE FAIL: reports saved; existing model left untouched.')
    if abs(report['validation_2024']['f1']-tuning['validation_f1'])>1e-10:
        raise RuntimeError('Calibration/inference mismatch: model not published.')
    if report['validation_2024']['f1']+1e-12<report['baseline_threshold_91']['validation_2024']['f1']:
        raise RuntimeError('Validation F1 regressed versus threshold 91. Reports saved; existing model left untouched.')
    model_path=Path(model_path); model_path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=model_path.parent,suffix='.pkl',delete=False) as tmp: temp=Path(tmp.name)
    try:
        detector.save(temp); os.replace(temp,model_path)
    finally:
        temp.unlink(missing_ok=True)
    print('Selected policy:',json.dumps(policy,indent=2))
    for warning in report['policy_warnings']: print('WARNING:',warning)
    print('Split                    Precision    Recall        F1     TP     FP     FN')
    for key in ['validation_2024','test_2025','combined_2024_2025']:
        m=report[key]; print(f"{key:24s} {m['precision']:9.2%} {m['recall']:9.2%} {m['f1']:9.2%} {m['TP']:6d} {m['FP']:6d} {m['FN']:6d}")
    print('Heatwave validation:',report['validation_2024']['heatwave_false_alarms'],'false alarms /',report['validation_2024']['heatwave_rows'],'rows')
    print('Saved model:',model_path,'; reports:',report_dir)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean',type=Path,default=ROOT/'data/kolkata_aws.csv'); p.add_argument('--injected',type=Path,default=ROOT/'data/kolkata_aws_injected.csv'); p.add_argument('--truth',type=Path,default=ROOT/'data/ground_truth.csv'); p.add_argument('--model',type=Path,default=MODEL_PATH); p.add_argument('--report-dir',type=Path,default=ROOT/'ml/reports'); p.add_argument('--epochs',type=int,default=35); p.add_argument('--source',default='historical_reanalysis_with_synthetic_faults'); p.add_argument('--require-zero-heatwave-fpr',action='store_true'); a=p.parse_args()
    run(a.clean,a.injected,a.truth,a.model,a.report_dir,a.epochs,a.source,a.require_zero_heatwave_fpr)
