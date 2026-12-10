"""Fixed small learners, nested person splits and paired schedule diagnostics."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,brier_score_loss
from run_extract import OUT,sha
sys.path.insert(0,str(Path(__file__).parents[1]/'kss_future_combination'))
from common import loadz,dump,fit_kss,split_groups,rates,choose_threshold

def inputs(data,mask):
    schedule=np.eye(3)[data['test'][mask]-1]
    out={n:data[n][mask] for n in ('enrolled10','absolute10','absolute_plus_enrolled20','enrolled9_without_yawn')}
    out.update(schedule_only=schedule,
        schedule_plus_enrolled10=np.c_[schedule,out['enrolled10']],
        schedule_plus_absolute_enrolled20=np.c_[schedule,out['absolute_plus_enrolled20']])
    return out

def metrics(y,pred,people,scores=None):
    result=rates(y,pred,people)
    if scores is not None:
        result.update(roc_auc=float(roc_auc_score(y,scores)) if len(np.unique(y))==2 else None,
            brier=float(brier_score_loss(y,scores)))
    return result

def paired_bootstrap(y,a,b,s,seed=20261208,n=5000):
    rng=np.random.default_rng(seed);people=np.unique(s);vals=[]
    for _ in range(n):
        selected=rng.choice(people,len(people),replace=True)
        ix=np.concatenate([np.flatnonzero(s==u) for u in selected]);yy=y[ix]
        if len(np.unique(yy))<2:continue
        def ba(p):return .5*(p[ix][yy==1].mean()+1-p[ix][yy==0].mean())
        vals.append(ba(a)-ba(b))
    delta=metrics(y,a,s)['pooled_ba']-metrics(y,b,s)['pooled_ba']
    return dict(delta_session_ba=float(delta),conditional_person_bootstrap_ci95=np.percentile(vals,[2.5,97.5]),resamples=len(vals),
        caveat='Exploratory fixed out-of-person predictions; no refitting within bootstrap and no correction for multiple comparisons')

def main():
    if (OUT/'results.json').exists() or (OUT/'scores.npz').exists():raise RuntimeError('Existing results; refuse overwrite')
    d=loadz(OUT/'state_dataset.npz');protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    dump(OUT/'evaluation_code_manifest.json',{str(p):sha(p) for p in [Path(__file__),Path(__file__).parents[1]/'kss_future_combination/common.py',Path(__file__).parents[2]/'outputs/recall_ba_20261206_run02/code/threshold_rules.py']})
    all_results={};traces=[];payload={};fits=0
    for checkpoint in (120,180):
        m=d['t']==checkpoint;y=d['label'][m];people=d['subject'][m];keys=d['key'][m];tests=d['test'][m]
        arms=inputs(d,m);assert list(arms)==protocol['arms'];predictions={};result={}
        schedule=(tests>=2);discordant=schedule!=y
        for name,x in arms.items():
            scores=np.full(len(y),np.nan);thresholds=np.full(len(y),np.nan)
            for u in np.unique(people):
                tr=np.flatnonzero(people!=u);te=np.flatnonzero(people==u);inner=np.full(len(tr),np.nan);inner_splits=[]
                for a,b in split_groups(people[tr]):
                    inner[b]=fit_kss(x[tr[a]],y[tr[a]],people[tr[a]],keys[tr[a]],x[tr[b]])
                    inner_splits.append(dict(train=tr[a],validation=tr[b]));fits+=1
                choice=choose_threshold(y[tr],inner,np.arange(len(tr)))
                scores[te]=fit_kss(x[tr],y[tr],people[tr],keys[tr],x[te]);fits+=1
                thresholds[te]=choice['threshold']
                traces.append(dict(checkpoint=checkpoint,arm=name,heldout_person=int(u),
                    train=tr,test=te,inner_splits=inner_splits,inner_scores=inner,threshold=choice['threshold']))
            assert np.isfinite(scores).all() and np.isfinite(thresholds).all()
            pred=scores>=thresholds;predictions[name]=pred
            result[name]=dict(optimized=metrics(y,pred,people,scores),fixed_05=metrics(y,scores>=.5,people,scores),
                per_person=[dict(subject=int(u),**metrics(y[people==u],pred[people==u],people[people==u])) for u in np.unique(people)],
                schedule_discordant=metrics(y[discordant],pred[discordant],people[discordant]),
                schedule_discordant_sessions=[dict(key=k,label=int(yy),prediction=int(pp),score=float(sc)) for k,yy,pp,sc in zip(keys[discordant],y[discordant],pred[discordant],scores[discordant])],
                sessions=[dict(key=k,kss=int(ks),label=int(yy),score=float(sc),threshold=float(cut),prediction=int(pp)) for k,ks,yy,sc,cut,pp in zip(keys,d['kss'][m],y,scores,thresholds,pred)])
            payload[f'{checkpoint}_{name}_score']=scores;payload[f'{checkpoint}_{name}_threshold']=thresholds
            print('EVAL',checkpoint,name,json.dumps(result[name]['optimized']),flush=True)
        majority=np.array([np.bincount(y[people!=u],minlength=2).argmax() for u in people],dtype=bool)
        result['fixed_session_order_rule']=metrics(y,schedule,people,schedule.astype(float))
        result['training_majority']=metrics(y,majority,people,majority.astype(float))
        contrasts={}
        for text in protocol['primary_contrasts']:
            a,b=text.split(' minus ');contrasts[text]=paired_bootstrap(y,predictions[a],predictions[b],people)
        all_results[str(checkpoint)]=dict(n=len(y),positive=int(y.sum()),negative=int((y==0).sum()),
            people=len(np.unique(people)),arms=result,paired_contrasts=contrasts)
        payload[f'{checkpoint}_y']=y;payload[f'{checkpoint}_people']=people;payload[f'{checkpoint}_keys']=keys
    np.savez_compressed(OUT/'scores.npz',**payload)
    dump(OUT/'folds.json',traces)
    dump(OUT/'results.json',dict(status='complete',checkpoints=all_results,fits=fits,
        protocol_sha=sha(OUT/'protocol.json'),data_sha=sha(OUT/'state_dataset.npz'),
        extraction_sha=sha(OUT/'extraction_manifest.json'),scores_sha=sha(OUT/'scores.npz'),
        inference='Exploratory binary pre-session KSS discrimination. No proven future-event lead time and no external confirmation.'))
    print('COMPLETE',fits,'fits',flush=True)

if __name__=='__main__':main()
