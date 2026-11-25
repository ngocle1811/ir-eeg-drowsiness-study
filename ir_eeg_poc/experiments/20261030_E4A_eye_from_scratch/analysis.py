import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from data import Dataset,tile
from utils import ROOT,SOURCE,CFG,read,save,csvsave,metric,memory

MODELS=['E30','G30','logistic','I30']
FIELDS=['balanced_accuracy','macro_f1','high_recall','false_alarm_rate']

def vector_metrics(cm):
    low=cm[...,0,:].sum(-1);high=cm[...,1,:].sum(-1)
    with np.errstate(invalid='ignore',divide='ignore'):
        ba=(cm[...,0,0]/low+cm[...,1,1]/high)/2
        f1=(2*cm[...,0,0]/(low+cm[..., :,0].sum(-1))+2*cm[...,1,1]/(high+cm[..., :,1].sum(-1)))/2
    return ba,f1

def analyze(out):
    assert read(out/'evaluation_complete.json')['actual_runs']==9
    start=time.perf_counter();d=Dataset(out)
    runs=[read(p) for p in sorted((out/'evaluation').glob('*.done.json'))]
    for p in sorted((SOURCE/'evaluation').glob('*.done.json')):
        r=read(p)
        if r['model'] in MODELS:runs.append(r)
    preds=[r for p in sorted((out/'evaluation').glob('*.predictions.json')) for r in read(p)]
    for p in sorted((SOURCE/'evaluation').glob('*.predictions.json')):
        rr=read(p)
        if rr[0]['model'] in MODELS:preds+=rr
    save(out/'predictions.json',preds);csvsave(out/'predictions.csv',preds);save(out/'results.json',runs)
    csvsave(out/'results.csv',[dict(fold=r['fold'],model=r['model'],seed=r['seed'],threshold=r['threshold'],**r['metrics']) for r in runs])
    lookup={r['window_id']:i for i,r in enumerate(d.rows)};pooled=[];persons=[];summary={};arrays={};personmean=[]
    for mode in MODELS:
        seeds=[0] if mode=='logistic' else CFG['evaluation_seeds'];pp=[];cms=[]
        for seed in seeds:
            rr=[r for r in preds if r['model']==mode and r['seed']==seed]
            assert len(rr)==len(d.rows)==len({r['window_id'] for r in rr})
            pred=np.empty(len(d.rows),int)
            for r in rr:
                i=lookup[r['window_id']];assert d.y[i]==r['label'];pred[i]=r['prediction']
            pp.append(pred);percm=[];low_rates=[];high_rates=[]
            met=metric(d.y,pred)
            for person in sorted(set(d.groups)):
                mask=d.groups==person;m=metric(d.y[mask],pred[mask]);percm.append(m['confusion_matrix'])
                if m['false_alarm_rate'] is not None:low_rates.append(1-m['false_alarm_rate'])
                if m['high_recall'] is not None:high_rates.append(m['high_recall'])
                if m['present_classes']<2:m['mean_recall_present_classes']=m['balanced_accuracy'];m['balanced_accuracy']=None
                persons.append(dict(model=mode,seed=seed,subject=int(person),**m))
            met['subject_macro_balanced_accuracy']=float((np.mean(low_rates)+np.mean(high_rates))/2)
            pooled.append(dict(model=mode,seed=seed,**met));cms.append(percm)
        if mode=='logistic':pp=pp*3;cms=cms*3
        arrays[mode]=dict(pred=np.stack(pp),cm_by_subject=np.array(cms))
        mm=[r for r in pooled if r['model']==mode];fr=[r for r in runs if r['model']==mode]
        summary[mode]=dict(run_count=len(fr),pooled={k:dict(mean=float(np.mean([r[k] for r in mm])),std=float(np.std([r[k] for r in mm]))) for k in FIELDS+['subject_macro_balanced_accuracy']},
            fold_seed={k:dict(mean=float(np.mean([r['metrics'][k] for r in fr])),std=float(np.std([r['metrics'][k] for r in fr]))) for k in FIELDS},
            confusion_sum=np.sum([r['confusion_matrix'] for r in mm],axis=0).tolist(),confusion_repeats=1 if mode=='logistic' else 3)
        for person in sorted(set(d.groups)):
            rr=[r for r in persons if r['model']==mode and r['subject']==person]
            personmean.append(dict(model=mode,subject=int(person),windows=rr[0]['windows'],
                low_windows=rr[0]['confusion_matrix'][0][0]+rr[0]['confusion_matrix'][0][1],
                high_windows=rr[0]['confusion_matrix'][1][0]+rr[0]['confusion_matrix'][1][1],
                **{k:float(np.mean([r[k] for r in rr])) if rr[0][k] is not None else None for k in FIELDS}))
    save(out/'pooled_metrics.json',pooled);csvsave(out/'pooled_metrics.csv',pooled)
    save(out/'per_subject.json',persons);csvsave(out/'per_subject.csv',persons);csvsave(out/'per_subject_mean.csv',personmean)
    rng=np.random.default_rng(CFG['bootstrap']['seed']);people=len(set(d.groups));bs=CFG['bootstrap']['replicates']
    weights=np.array([np.bincount(rng.integers(0,people,people),minlength=people) for _ in range(bs)])
    np.save(out/'bootstrap_subject_counts.npy',weights)
    comparisons=[];details=[];matched=[]
    indexed={(r['model'],r['seed'],r['window_id']):r for r in preds}
    for b in ['G30','logistic','I30']:
        a='E30';ca=np.einsum('bp,spij->bsij',weights,arrays[a]['cm_by_subject']);cb=np.einsum('bp,spij->bsij',weights,arrays[b]['cm_by_subject'])
        aa,af=vector_metrics(ca);bb,bf=vector_metrics(cb);valid=np.isfinite(aa).all(1)&np.isfinite(bb).all(1)
        delta=(aa[valid]-bb[valid]).mean(1);deltaf=(af[valid]-bf[valid]).mean(1);ds=[]
        for fid in range(3):
            for seed in CFG['evaluation_seeds']:
                ra=next(r for r in runs if r['model']==a and r['fold']==fid and r['seed']==seed)
                rb=next(r for r in runs if r['model']==b and r['fold']==fid and (r['seed']==seed or b=='logistic'))
                diff=ra['metrics']['balanced_accuracy']-rb['metrics']['balanced_accuracy'];ds.append(diff)
                details.append(dict(first=a,second=b,fold=fid,seed=seed,delta_BA=diff,delta_F1=ra['metrics']['macro_f1']-rb['metrics']['macro_f1']))
        comparisons.append(dict(first=a,second=b,delta_pooled_BA=summary[a]['pooled']['balanced_accuracy']['mean']-summary[b]['pooled']['balanced_accuracy']['mean'],
            bootstrap_CI95_BA=np.quantile(delta,[.025,.975]).tolist(),fold_seed_delta_mean=float(np.mean(ds)),fold_seed_delta_std=float(np.std(ds)),
            fold_seed_delta_min=float(min(ds)),fold_seed_delta_max=float(max(ds)),bootstrap_valid=int(valid.sum()),bootstrap_missing_class_skipped=int((~valid).sum()),
            delta_pooled_macro_f1=summary[a]['pooled']['macro_f1']['mean']-summary[b]['pooled']['macro_f1']['mean'],
            bootstrap_CI95_macro_f1=np.quantile(deltaf,[.025,.975]).tolist()))
        for seed in CFG['evaluation_seeds']:
            for r in d.rows:
                ar=indexed[a,seed,r['window_id']];br=indexed[b,0 if b=='logistic' else seed,r['window_id']]
                assert all(ar[k]==br[k] for k in ['fold','subject','session','kss','label','score_time_s'])
                matched.append(dict(first=a,second=b,seed=seed,fold=ar['fold'],window_id=r['window_id'],subject=r['subject'],session=r['session'],label=r['label'],
                  first_probability=ar['probability'],first_threshold=ar['threshold'],first_prediction=ar['prediction'],
                  second_probability=br['probability'],second_threshold=br['threshold'],second_prediction=br['prediction']))
    save(out/'paired_comparisons.json',comparisons);csvsave(out/'paired_comparisons.csv',comparisons);csvsave(out/'paired_by_fold_seed.csv',details);csvsave(out/'paired_predictions.csv',matched)
    resources=[]
    for mode in MODELS:
        rr=[r['resources'] for r in runs if r['model']==mode]
        source=out if mode=='E30' else SOURCE
        selection=[read(p) for p in (source/'selection').glob(f'*_{mode}_inner*_seed11.json')]
        resources.append(dict(model=mode,measurement_date='2026-10-30' if mode=='E30' else '2026-10-28',
            parameters=rr[0]['parameters'],float32_weight_bytes=rr[0]['float32_weight_bytes'],
            inner_training_seconds=sum(r['training_seconds'] for r in selection) if selection else None,
            refit_training_seconds=sum(r['training_seconds'] for r in rr),single_window_ms_median=float(np.median([r['single_window_ms_median'] for r in rr])),
            single_window_ms_p95_median=float(np.median([r['single_window_ms_p95'] for r in rr])),
            process_sampled_peak_working_set_bytes=max(r.get('sampled_max_working_set_bytes',r['memory_after']['working_set_bytes']) for r in rr),
            process_lifetime_peak_working_set_bytes=max(r['memory_after']['peak_working_set_bytes'] for r in rr),
            input_float32_bytes=150*(2*16*32+2)*4 if mode=='E30' else 150*(64*64+1)*4 if mode=='I30' else 150*4*4 if mode=='G30' else 16*8,
            caveat='CPU cached input timing; process memory includes Python/libraries/caches; historical baseline costs reused; excludes detector/landmark inference and raw video.'))
    save(out/'resources.json',dict(models=resources,preparation_seconds=read(out/'prepare_summary.json')['seconds'],memory=memory()))
    csvsave(out/'resources.csv',resources)
    lowfar=[dict(fold=r['fold'],model=r['model'],seed=r['seed'],threshold=r['low_far_threshold'],**(r['low_far_metrics'] or {})) for r in runs]
    csvsave(out/'low_far_results.csv',lowfar)
    errors=[];errorimages=[]
    for mode in MODELS:
        candidates=[]
        for i,r in enumerate(d.rows):
            rr=[p for p in preds if p['model']==mode and p['window_id']==r['window_id']]
            if all(p['prediction']!=r['label'] for p in rr):candidates.append((np.mean([abs(p['probability']-p['threshold']) for p in rr]),i,rr))
        if not candidates:continue
        _,i,rr=max(candidates,key=lambda z:(z[0],-z[1]));r=d.rows[i];pts=np.loadtxt(ROOT/r['source_landmarks']).reshape(-1,68,2)
        frames=[]
        for j in [0,75,149]:
            fi=r['frame_indices_30'][j];cap=cv2.VideoCapture(str(ROOT/r['source_video']));cap.set(cv2.CAP_PROP_POS_FRAMES,fi);ok,img=cap.read();cap.release();assert ok
            rec=dict(sample_id=f"error_{mode}_{j}",frame_index=fi,actual_time_s=r['actual_frame_times_30_s'][j]);path=f'errors/{mode}_{j}.png'
            (out/'errors').mkdir(exist_ok=True);tile(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),pts[fi],rec).save(out/path);errorimages.append(path)
            from data import eye_box,EYES
            frames.append(dict(sample_index=j,frame_index=fi,actual_time_s=rec['actual_time_s'],image=path,
                boxes=[eye_box(pts[fi],a,b)[0] for _,a,b in EYES]))
        errors.append(dict(model=mode,window_id=r['window_id'],subject=r['subject'],key=r['key'],kss=r['kss'],label=r['label'],
            score_time_s=r['score_time_s'],history_start_s=r['history_start_30_s'],seeds=[p['seed'] for p in rr],
            probabilities=[p['probability'] for p in rr],thresholds=[p['threshold'] for p in rr],predictions=[p['prediction'] for p in rr],
            source_video=r['source_video'],source_landmarks=r['source_landmarks'],source_timestamp=r['source_timestamp'],frames=frames,
            interpretation='Wrong relative to session KSS only; purposeful post-evaluation example, never used for model changes'))
    save(out/'error_examples.json',errors);csvsave(out/'error_examples.csv',errors)
    page=Image.new('RGB',(2250,254*len(MODELS)),'white')
    for i,p in enumerate(errorimages):page.paste(Image.open(out/p),((i%3)*750,(i//3)*254))
    page.save(out/'error_examples.jpg',quality=95)
    result=dict(models=summary,paired=comparisons,new_runs=9,reused_runs=21,prediction_rows=len(preds),
        independent_subjects=14,windows_per_seed=558,analysis_seconds=time.perf_counter()-start)
    save(out/'summary.json',result);plots(out,result)
    from reporting import report
    report(out)
    print('analysis_complete',__import__('json').dumps(result,ensure_ascii=False),flush=True)

def plots(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,3.5));names=MODELS
    axs[0].bar(names,[result['models'][m]['pooled']['balanced_accuracy']['mean']*100 for m in names],color=['#2378ab','#d08c24','#527b45','#888888'])
    axs[0].axhline(50,color='gray',ls='--');axs[0].set_ylim(0,100);axs[0].set_ylabel('Độ đúng cân bằng (%)');axs[0].set_title('558 đoạn; trung bình các seed')
    for i,r in enumerate(result['paired']):
        point=100*r['delta_pooled_BA'];lo,hi=np.array(r['bootstrap_CI95_BA'])*100
        axs[1].plot([lo,hi],[i,i],color='#2378ab');axs[1].plot(point,i,'o',color='#2378ab')
    axs[1].set_yticks(range(3),['E30 − G30','E30 − logistic','E30 − I30']);axs[1].axvline(0,color='gray',ls='--')
    axs[1].set_xlabel('Chênh lệch (điểm phần trăm)');axs[1].set_title('Khoảng 95%: lấy mẫu lại theo người')
    fig.tight_layout();fig.savefig(out/'results_plot.png',dpi=160);plt.close(fig)
