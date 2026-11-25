"""Second-stage fixed person-balance intervention and target-alignment audit."""
import argparse
import csv
from pathlib import Path
import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .eye_improvement_20261117 import load,record,summarize,SOURCE,DEFAULT
from .eye_current_O_train_20261116 import statistics,metric
from .prepare_eye_learning_20261116 import read,write,table,sha


def main(out):
    out.mkdir(parents=True,exist_ok=False);(out/'models').mkdir()
    a,meta=load();z,_=statistics(a['raw'],a['source_missing']);y=a['labels'];g=a['subjects']
    write(out/'protocol.json',dict(stage=2,trigger='four logistic recency/reference candidates did not improve BA',
      hypotheses=['dominant person influences fitted decision','training-only imbalanced O classes across people'],
      interventions=['equal person within each class','equal person then equal class'],
      fixed_C=1.,selection='none, report both; no choice using heldout',
      data_sha256=sha(SOURCE/'data.npz'),same247windows=True,
      note='class_weight=None; explicit sample weights sum to n_train, training-only; weighted scaler and fit'))
    rows=[];models=[];trainmetrics=[]
    for p in sorted(set(g)):
        tr=np.flatnonzero(g!=p);te=np.flatnonzero(g==p)
        for arm in ['equal_person_within_class','equal_person_then_class']:
            w=np.ones(len(tr),float)
            if arm=='equal_person_within_class':
                for c in range(3):
                    people=set(g[tr][y[tr]==c])
                    for person in people:
                        mask=(g[tr]==person)&(y[tr]==c)
                        w[mask]=1/(3*len(people)*mask.sum())
            else:
                for person in set(g[tr]):
                    mask=g[tr]==person;w[mask]=1/mask.sum()
                for c in range(3):
                    mask=y[tr]==c;w[mask]/=w[mask].sum()
            w*=len(tr)/w.sum()
            imp=SimpleImputer(strategy='median').fit(z[tr]);x=imp.transform(z)
            scaler=StandardScaler().fit(x[tr],sample_weight=w);x=scaler.transform(x)
            model=LogisticRegression(C=1.,max_iter=2000,solver='lbfgs',random_state=0).fit(x[tr],y[tr],sample_weight=w)
            pb=model.predict_proba(x[te]);record(rows,arm,0,te,pb,a,meta)
            path=out/'models'/f'{arm}_hold{p}.joblib';joblib.dump((imp,scaler,model),path)
            im,sc,mo=joblib.load(path);assert np.array_equal(pb,mo.predict_proba(sc.transform(im.transform(z[te]))))
            models.append(dict(model=arm,person=int(p),path=str(path),sha256=sha(path),train_indices=tr.tolist(),weights=w.tolist(),reload_exact=True))
            trainmetrics.append(dict(model=arm,person=int(p),**metric(y[tr],model.predict(x[tr]))))
    summarize(rows,out);write(out/'model_manifest.json',models);write(out/'train_metrics.json',trainmetrics)
    labels=list(csv.DictReader((SOURCE.parent/'inventory/current_O_nonreserve.csv').open(encoding='utf-8-sig')))
    lookup={(r['source_key'],float(r['source_end_seconds'])):int(r['observer_O'][1]) for r in labels}
    subsets=[]
    for i,m in enumerate(meta):
        history=[lookup.get((m['key'],m['end']-k*5)) for k in range(6)]
        kind='mixed_known_labels' if any(v is not None and v!=m['label'] for v in history) else (
           'stable_fully_labelled' if all(v is not None for v in history) else 'incomplete_history_labels')
        subsets.append(dict(index=i,window_id=m['window_id'],subject=m['subject'],kind=kind,history_labels=history))
    table(out/'history_label_subsets.csv',subsets)
    old=list(csv.DictReader((out.parent/'logistic/predictions.csv').open(encoding='utf-8-sig')))
    subsetresults=[]
    for arm in ['baseline_raw30','last5','context30_last5']:
        for kind in sorted({x['kind'] for x in subsets}):
            ids={s['index'] for s in subsets if s['kind']==kind}
            rr=[r for r in old if r['model']==arm and int(r['index']) in ids]
            subsetresults.append(dict(model=arm,kind=kind,**metric([int(r['label']) for r in rr],[int(r['prediction']) for r in rr])))
    write(out/'history_subset_results.json',subsetresults)
    write(out/'verification.json',dict(train_only_weights=True,no_synthetic_labels=True,reloads=12,all_reloads_exact=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT/'person_balance');main(p.parse_args().out)
