"""Recompute selected saved whole-person intervals from public CSV (NumPy only)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from verify_predictions import HERE, DIAG, RUN, load


def values(rows, repeats):
    people = sorted({r['person'] for r in rows})
    y = np.array([r['y'] for r in rows])
    p = np.array([r['person'] for r in rows])
    s = np.array([r['score'] for r in rows])
    cut = np.array([r['threshold'] for r in rows])
    new = (np.array([r['current_y'] for r in rows]) == 0) & (y == 1)
    masks = [p == person for person in people]
    weights = np.vstack([np.ones(len(people)), np.random.default_rng(20261210).multinomial(
        len(people), np.full(len(people),1/len(people)), size=repeats)])
    pred = s >= cut
    counts = {key:np.array([v[m].sum() for m in masks],float) for key,v in dict(
        pos=y==1, neg=y==0, tp=pred&(y==1), fp=pred&(y==0), new=new,
        hit=pred&new, n=np.ones(len(y)), sq=(s-y)**2).items()}
    totals = {key:weights@v for key,v in counts.items()}
    def div(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
    result = dict(recall=div(totals['tp'],totals['pos']), fpr=div(totals['fp'],totals['neg']),
        new_recall=div(totals['hit'],totals['new']), brier=div(totals['sq'],totals['n']))
    result['new_slow_recall'] = result['new_recall']
    result['ba'] = (result['recall']+1-result['fpr'])/2
    sens=div(counts['tp'],counts['pos']);spec=1-div(counts['fp'],counts['neg'])
    result['person_ba']=(div(weights@np.nan_to_num(sens),weights@np.isfinite(sens))+
                         div(weights@np.nan_to_num(spec),weights@np.isfinite(spec)))/2
    pair=np.zeros((len(people),len(people)))
    for i,a in enumerate(masks):
        for j,b in enumerate(masks):
            delta=s[a&(y==1)][:,None]-s[b&(y==0)][None,:]
            pair[i,j]=(delta>0).sum()+.5*(delta==0).sum()
    result['auc']=div(np.einsum('bi,ij,bj->b',weights,pair,weights),totals['pos']*totals['neg'])
    return result


def verify(root):
    errors=[];checked=0
    def check(sequence,row,estimate,low,high,count):
        nonlocal checked
        finite=sequence[1:][np.isfinite(sequence[1:])]
        actual=[sequence[0],*np.quantile(finite,[.025,.975]),len(finite)]
        expected=[float(row[k]) for k in (estimate,low,high,count)]
        if not np.allclose(actual,expected,rtol=1e-10,atol=1e-10):
            errors.append(dict(method=row['method'],metric=row['metric'],actual=actual,expected=expected))
        if row.get('primary4_family_low'):
            family=np.quantile(finite,[.05/8,1-.05/8])
            if not np.allclose(family,[float(row['primary4_family_low']),float(row['primary4_family_high'])],atol=1e-10):
                errors.append({'family_interval':row['method']})
        checked+=1
    massoz={m:values(rows,10000) for m,rows in load(HERE/'evidence/massoz215_predictions.csv').items()}
    for name in ['metric_intervals.csv','paired_differences.csv']:
        with (root/RUN/name).open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                sequence=massoz[row['method']][row['metric']]
                if 'reference' in row: sequence=sequence-massoz[row['reference']][row['metric']]
                check(sequence,row,'difference' if 'reference' in row else 'estimate','low','high','valid_resamples')
    selected=['CAM36_LR','CONTROL_NUISANCE_LR',*[f'TRUE_{t}_LR_0.25' for t in ['EEG','EOG','PVT','KSS']]]
    original=load(HERE/'evidence/main_predictions.csv')
    old={m:values(original[m],20000) for m in selected}
    with (root/DIAG/'main/paired_differences.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['method'] in old and row['reference']=='CAM36_LR':
                check(old[row['method']][row['metric']]-old['CAM36_LR'][row['metric']],row,
                      'estimate','ci95_low','ci95_high','bootstrap_valid')
    return dict(passed=not errors,intervals_checked=checked,errors=errors,new_training=False,
        scope='All Massoz intervals/differences; original four LR teacher comparisons and nuisance control vs CAM36, including reported family-adjusted BA intervals. Conditional on fixed predictions.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parents[1]);p.add_argument('--output',type=Path)
    args=p.parse_args();result=verify(args.root.resolve())
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:args.output.write_text(text,encoding='utf-8')
    print(text);raise SystemExit(0 if result['passed'] else 1)
