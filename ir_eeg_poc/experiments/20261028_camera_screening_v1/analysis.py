import time
from collections import Counter

import numpy as np

from data import Dataset
from utils import CFG,ROOT,HERE,read,save,csvsave,metric,memory

PAIRS=[('I5','G5'),('I30','G30'),('I30','I5'),('G30','G5'),('G30','logistic')]
FIELDS=['balanced_accuracy','macro_f1','high_recall','false_alarm_rate']


def vector_metrics(cm):
    low=cm[...,0,:].sum(-1);high=cm[...,1,:].sum(-1)
    with np.errstate(invalid='ignore',divide='ignore'):
        ba=(cm[...,0,0]/low+cm[...,1,1]/high)/2
        f1=(2*cm[...,0,0]/(low+cm[..., :,0].sum(-1))+2*cm[...,1,1]/(high+cm[..., :,1].sum(-1)))/2
    return ba,f1


def analyze(out):
    assert read(out/'evaluation_complete.json')['actual_runs']==42
    start=time.perf_counter();d=Dataset(out)
    runs=[read(p) for p in sorted((out/'evaluation').glob('*.done.json'))]
    preds=[r for p in sorted((out/'evaluation').glob('*.predictions.json')) for r in read(p)]
    save(out/'predictions.json',preds);csvsave(out/'predictions.csv',preds)
    csvsave(out/'results.csv',[dict(fold=r['fold'],model=r['model'],seed=r['seed'],threshold=r['threshold'],**r['metrics']) for r in runs])
    save(out/'results.json',runs)
    byid={r['window_id']:i for i,r in enumerate(d.rows)}
    arrays={};pooled=[];subjectrows=[];model_summary={}
    for model in ['I5','G5','I30','G30','logistic','majority']:
        seeds=CFG['evaluation_seeds'] if model in ['I5','G5','I30','G30'] else [0]
        pp=[];cms=[]
        for seed in seeds:
            rr=[r for r in preds if r['model']==model and r['seed']==seed]
            assert len(rr)==len(d.y) and len(set(r['window_id'] for r in rr))==len(d.y)
            pred=np.empty(len(d.y),int)
            for r in rr:
                pred[byid[r['window_id']]]=r['prediction']
            pp.append(pred);met=metric(d.y,pred)
            pooled.append(dict(model=model,seed=seed,**met))
            per=[];low_rates=[];high_rates=[]
            for person in sorted(set(d.groups)):
                mask=d.groups==person;m=metric(d.y[mask],pred[mask])
                if m['false_alarm_rate'] is not None:low_rates.append(1-m['false_alarm_rate'])
                if m['high_recall'] is not None:high_rates.append(m['high_recall'])
                cm=m['confusion_matrix'];per.append(cm)
                # A subject with a single class does not have a two-class BA.
                if m['present_classes']<2:
                    m['mean_recall_present_classes']=m['balanced_accuracy'];m['balanced_accuracy']=None
                subjectrows.append(dict(model=model,seed=seed,subject=int(person),**m))
            cms.append(per)
            pooled[-1]['subject_macro_balanced_accuracy']=float((np.mean(low_rates)+np.mean(high_rates))/2)
        if len(seeds)==1:
            pp=pp*3;cms=cms*3
        arrays[model]=dict(pred=np.stack(pp),cm_by_subject=np.array(cms))
        run=[r for r in runs if r['model']==model]
        model_summary[model]=dict(run_count=len(run),
            fold_seed={k:dict(mean=float(np.mean([r['metrics'][k] for r in run])),std=float(np.std([r['metrics'][k] for r in run]))) for k in FIELDS},
            pooled={k:dict(mean=float(np.mean([r[k] for r in pooled if r['model']==model])),std=float(np.std([r[k] for r in pooled if r['model']==model]))) for k in FIELDS+['subject_macro_balanced_accuracy']},
            coverage=read(out/'prepare_summary.json')['coverage'])
    save(out/'pooled_metrics.json',pooled);csvsave(out/'pooled_metrics.csv',pooled)
    save(out/'per_subject.json',subjectrows);csvsave(out/'per_subject.csv',subjectrows)
    rng=np.random.default_rng(CFG['bootstrap']['seed']);people=len(set(d.groups))
    weights=np.array([np.bincount(rng.integers(0,people,people),minlength=people) for _ in range(CFG['bootstrap']['replicates'])])
    pairrows=[];detail=[]
    for a,b in PAIRS:
        ca=np.einsum('bp,spij->bsij',weights,arrays[a]['cm_by_subject'])
        cb=np.einsum('bp,spij->bsij',weights,arrays[b]['cm_by_subject'])
        ba_a,f1_a=vector_metrics(ca);ba_b,f1_b=vector_metrics(cb)
        valid=np.isfinite(ba_a).all(1)&np.isfinite(ba_b).all(1)
        boot=(ba_a[valid]-ba_b[valid]).mean(1)
        boot_f1=(f1_a[valid]-f1_b[valid]).mean(1)
        deltas=[]
        for fid in [0,1,2]:
            for seed in CFG['evaluation_seeds']:
                ra=next(r for r in runs if r['model']==a and r['fold']==fid and r['seed']==seed)
                rb=next(r for r in runs if r['model']==b and r['fold']==fid and (r['seed']==seed or b=='logistic'))
                delta=ra['metrics']['balanced_accuracy']-rb['metrics']['balanced_accuracy'];deltas.append(delta)
                detail.append(dict(first=a,second=b,fold=fid,seed=seed,delta_balanced_accuracy=delta,
                                   delta_macro_f1=ra['metrics']['macro_f1']-rb['metrics']['macro_f1']))
        point=model_summary[a]['pooled']['balanced_accuracy']['mean']-model_summary[b]['pooled']['balanced_accuracy']['mean']
        ci=np.quantile(boot,[.025,.975]).tolist()
        pairrows.append(dict(first=a,second=b,delta_pooled_BA=point,bootstrap_CI95_BA=ci,
            fold_seed_delta_mean=float(np.mean(deltas)),fold_seed_delta_std=float(np.std(deltas)),
            fold_seed_delta_min=float(np.min(deltas)),fold_seed_delta_max=float(np.max(deltas)),
            delta_pooled_macro_f1=model_summary[a]['pooled']['macro_f1']['mean']-model_summary[b]['pooled']['macro_f1']['mean'],
            bootstrap_CI95_macro_f1=np.quantile(boot_f1,[.025,.975]).tolist(),
            bootstrap_valid=int(valid.sum()),bootstrap_missing_class_skipped=int((~valid).sum()),
            distinguishable_exploratory=bool(ci[0]>0 or ci[1]<0),
            practical_difference_at_least_3pp=bool(abs(point)>=.03)))
    save(out/'paired_comparisons.json',pairrows);csvsave(out/'paired_comparisons.csv',pairrows);csvsave(out/'paired_by_fold_seed.csv',detail)
    resources=[]
    for model in model_summary:
        rr=[r['resources'] for r in runs if r['model']==model]
        sel=[read(p) for p in (out/'selection').glob(f'*_{model}_inner*_seed11.json')]
        resources.append(dict(model=model,parameters=rr[0]['parameters'],float32_weights_bytes=rr[0]['float32_weight_bytes'],
            estimated_int8_weights_bytes=rr[0]['parameters'],int8_estimate_only=True,
            inner_training_seconds=float(sum(r['training_seconds'] for r in sel)) if model!='logistic' else None,
            refit_training_seconds=float(sum(r['training_seconds'] for r in rr)),
            refit_seconds_mean=float(np.mean([r['training_seconds'] for r in rr])),
            median_single_window_ms=float(np.median([r['single_window_ms_median'] for r in rr if 'single_window_ms_median' in r])) if model!='majority' else None,
            process_sampled_peak_working_set_bytes=max(r.get('sampled_max_working_set_bytes',r['memory_after']['working_set_bytes']) for r in rr),
            process_lifetime_peak_working_set_bytes=max(r['memory_after']['peak_working_set_bytes'] for r in rr),
            input_float32_bytes=(25 if model.endswith('5') else 150)*(64*64 if model.startswith('I') else 4)*4 if model in ['I5','G5','I30','G30'] else 16*8,
            caveat='CPU cached inputs; OS process RSS includes libraries/caches and previous jobs; not per-model activation RAM or P4 speed/RAM'))
    # Time the missing part of logistic inference: descriptive statistics from the 30s EAR history.
    stat_times=[]
    for _ in range(10):
        t=time.perf_counter();d.statistics();stat_times.append((time.perf_counter()-t)*1000/len(d.y))
    save(out/'resources.json',dict(models=resources,logistic_statistics_ms_per_window=float(np.median(stat_times)),
                                 memory=memory(),image_decode_crop_seconds=read(out/'prepare_summary.json')['seconds']))
    csvsave(out/'resources.csv',resources)
    lowfar=[]
    for r in runs:
        if r['model']=='majority':continue
        lowfar.append(dict(fold=r['fold'],model=r['model'],seed=r['seed'],threshold=r['low_far_threshold'],
                           status='available' if r['low_far_metrics'] is not None else 'no_inner_threshold_meets_FAR_10pct',
                           **(r['low_far_metrics'] or {})))
    save(out/'low_far_results.json',lowfar);csvsave(out/'low_far_results.csv',lowfar)
    err=[]
    # Select traceable examples after evaluation; these examples never feed back into training.
    for model in ['I30','G30','logistic']:
        candidates=[]
        for i,r in enumerate(d.rows):
            rr=[p for p in preds if p['model']==model and p['window_id']==r['window_id']]
            wrong=[p['prediction']!=r['label'] for p in rr]
            if wrong and all(wrong):
                margin=float(np.mean([abs(p['probability']-p['threshold']) for p in rr]))
                candidates.append((margin,i,rr))
        if candidates:
            _,i,rr=max(candidates,key=lambda z:(z[0],-z[1]));r=d.rows[i]
            err.append(dict(model=model,window_id=r['window_id'],subject=r['subject'],key=r['key'],kss=r['kss'],
                label=r['label'],score_time_s=r['score_time_s'],history_start_s=r['history_start_30_s'],
                seeds=[p['seed'] for p in rr],probabilities=[p['probability'] for p in rr],thresholds=[p['threshold'] for p in rr],
                predictions=[p['prediction'] for p in rr],sample_frame_index=r['frame_indices_30'][75],
                sample_actual_time_s=r['actual_frame_times_30_s'][75],image_valid_fraction=r['image_valid_fraction_30'],
                source_video=r['source_video'],source_landmarks=r['source_landmarks'],row_index=i,
                interpretation='wrong relative to session KSS; frame appearance does not prove momentary alertness/sleep or cause of error'))
    save(out/'error_examples.json',err);csvsave(out/'error_examples.csv',err)
    plots(out,d,model_summary,pairrows,err)
    summary=dict(models=model_summary,paired=pairrows,run_count=len(runs),prediction_rows=len(preds),
                 independent_subjects=people,windows_per_neural_seed=len(d.y),analysis_seconds=time.perf_counter()-start)
    save(out/'summary.json',summary)
    from reporting import report
    report(out)
    print('analysis_complete',summary,flush=True)


def plots(out,d,models,pairs,errors):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['I5','G5','I30','G30','logistic','majority']
    fig,ax=plt.subplots(figsize=(8,3.5))
    ax.bar(names,[100*models[m]['fold_seed']['balanced_accuracy']['mean'] for m in names],color=['#2477a8','#e6a134']*3)
    ax.axhline(50,linestyle='--',color='gray');ax.set_ylabel('Độ đúng cân bằng (%)');ax.set_ylim(0,100)
    ax.set_title('DROZY thăm dò: trung bình các lượt ngoài và seed')
    fig.tight_layout();fig.savefig(out/'balanced_accuracy.png',dpi=160);plt.close(fig)
    if errors:
        fig,axes=plt.subplots(len(errors),3,figsize=(8,len(errors)*2.7),squeeze=False)
        for a,e in zip(axes,errors):
            r=d.rows[e['row_index']]
            for ax,j in zip(a,[0,75,149]):
                ax.imshow(d.images[r['cache_index'],j],cmap='gray',vmin=0,vmax=255)
                ax.set_title(f"{e['model']} {r['window_id']} KSS={r['kss']}\nframe={r['frame_indices_30'][j]} t={r['actual_frame_times_30_s'][j]:.3f}s",fontsize=8)
                ax.axis('off')
        fig.suptitle('Sai so với KSS của phiên: ba ảnh mẫu, chưa có nhãn trạng thái mắt',fontsize=10)
        fig.tight_layout();fig.savefig(out/'error_examples.png',dpi=160);plt.close(fig)
