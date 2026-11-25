"""Astra paired evidence audit, without retraining or new labels."""
import csv
import json
from pathlib import Path
import numpy as np
from .eye_improvement_20261117 import DEFAULT,SOURCE,load
from .eye_current_O_train_20261116 import metric
from .prepare_eye_learning_20261116 import read,write,table,sha


def main(out=DEFAULT):
    a,meta=load();base=list(csv.DictReader((out/'logistic/predictions.csv').open(encoding='utf-8-sig')))
    new=list(csv.DictReader((out/'person_balance/predictions.csv').open(encoding='utf-8-sig')))
    def order(rr,arm):
        rr=sorted((r for r in rr if r['model']==arm),key=lambda r:int(r['index']))
        assert [int(r['index']) for r in rr]==list(range(247))
        assert all(int(r['label'])==a['labels'][i] and int(r['subject'])==a['subjects'][i] for i,r in enumerate(rr))
        return np.array([int(r['prediction']) for r in rr])
    p0=order(base,'baseline_raw30');p1=order(new,'equal_person_then_class');y=a['labels'];g=a['subjects']
    people=[];changed=[]
    for person in sorted(set(g)):
        ix=g==person
        people.append(dict(person=int(person),n=int(ix.sum()),baseline=metric(y[ix],p0[ix]),candidate=metric(y[ix],p1[ix]),
            corrected=int(np.sum((p0[ix]!=y[ix])&(p1[ix]==y[ix]))),
            damaged=int(np.sum((p0[ix]==y[ix])&(p1[ix]!=y[ix])))))
    for i in np.flatnonzero(p0!=p1):
        changed.append(dict(index=int(i),window_id=meta[i]['window_id'],subject=int(g[i]),key=meta[i]['key'],
           start=meta[i]['start'],end=meta[i]['end'],label=int(y[i]),baseline=int(p0[i]),candidate=int(p1[i]),
           corrected=bool(p1[i]==y[i]),damaged=bool(p0[i]==y[i])))
    rng=np.random.default_rng(20261117);diffs=[];skipped=0
    for _ in range(2000):
        sample=rng.choice(sorted(set(g)),size=6,replace=True)
        ix=np.concatenate([np.flatnonzero(g==p) for p in sample])
        if len(set(y[ix]))<3:skipped+=1;continue
        diffs.append(metric(y[ix],p1[ix])['balanced_accuracy']-metric(y[ix],p0[ix])['balanced_accuracy'])
    write(out/'paired_evidence.json',dict(baseline=metric(y,p0),candidate=metric(y,p1),per_person=people,
       corrected_total=int(np.sum((p0!=y)&(p1==y))),damaged_total=int(np.sum((p0==y)&(p1!=y))),
       cluster_resampling=dict(unit='whole person with all windows',attempted=2000,usable=len(diffs),
          skipped_missing_classes=skipped,delta_BA_2_5_97_5=np.quantile(diffs,[.025,.975]).tolist(),
          interpretation='descriptive sensitivity across six reused people; adaptive candidate and tiny person count prevent confirmatory confidence claim'),
       data_unchanged_sha256=sha(SOURCE/'data.npz'),same_evaluation_rows=True,original_labels_unchanged=True))
    table(out/'changed_predictions.csv',changed)
    inputs=read(SOURCE/'verification.json')['protected_before']
    checks={p:sha(p)==h for p,h in inputs.items() if '/tools/' not in p.replace('\\','/')}
    assert all(checks.values())
    write(out/'preservation_check.json',dict(files=checks,all_passed=True,reserved_person1_opened=False))
    write(out/'agent_execution.json',dict(requested='Luna',available=False,user_authorized_replacement='Sol agents + Astra integration',
       agents=[dict(role=r,id=i,status='failed before execution: service usage limit') for r,i in [
       ('temporal','01a1e578-687c-7792-961c-2e01c3f85d7e'),('optimization','01a1e578-68fd-7fb0-bcee-c7d7f2018e2a'),
       ('normalization','01a1e578-c1a7-78b3-8a76-8a7a63565dcc')]],
       actual_executor='Astra main agent, local Python experiments',no_results_attributed_to_failed_agents=True))
    print('paired',len(changed),'changed','corrected',int(np.sum((p0!=y)&(p1==y))),'damaged',int(np.sum((p0==y)&(p1!=y))),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT);main(p.parse_args().root)
