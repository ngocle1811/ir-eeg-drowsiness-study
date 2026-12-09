"""Source-signal ablation within the unchanged original nested selection procedure.

Zeroing columns removes information while retaining the original candidate and
teacher-branch counts. An all-zero teacher branch becomes an intercept-only
predictor, so this tests dependence on information under this specific procedure.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np


def modules(source):
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(Path(source) / 'original'))
    import runtime
    runtime.install_train()
    import distill as d
    import verify as v
    return d, v


def task(bags_path, source, output, signal, subject):
    d, v = modules(source)
    bags = pickle.loads(Path(bags_path).read_bytes())
    names = []
    if signal in ('remove_pvt', 'remove_both'):
        names += d.PVT_FEATURES
    if signal in ('remove_eeg', 'remove_both'):
        names += d.EEG_FEATURES
    for b in bags:
        b['X'] = b['X'].copy()
        b['X'][:, d.cols(names)] = 0
    start = time.time()
    s, cfg, pred = v._fold((bags, v.T_CFGS, subject))
    result = dict(branch=signal, subject=int(s), config=list(cfg),
                  predictions={str(k):np.asarray(p).tolist() for k,p in pred.items()}, seconds=time.time()-start)
    path = Path(output) / 'folds' / f'{signal}_{subject}.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    tmp.replace(path)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags', type=Path, required=True)
    ap.add_argument('--source-v2', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--branches', default='original,remove_pvt,remove_eeg,remove_both')
    args = ap.parse_args()
    d,v = modules(args.source_v2)
    import scipy, sklearn
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score, log_loss, brier_score_loss, confusion_matrix
    bags = pickle.loads(args.bags.read_bytes())
    meta = json.loads(args.bags.with_suffix('.provenance.json').read_text(encoding='utf-8'))
    assert meta['trusted_local'] and not meta['synthetic'] and meta['evaluation_signature_matches']
    assert hashlib.sha256(args.bags.read_bytes()).hexdigest() == meta['bags_sha256']
    assert meta['feature_names'] == d.ALL
    assert len(bags)==36 and len({b['subject'] for b in bags})==14
    branches = args.branches.split(',')
    assert len(set(branches))==len(branches) and set(branches)<= {'original','remove_pvt','remove_eeg','remove_both'}
    fingerprints = {str(p.relative_to(args.source_v2)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (args.source_v2/'original').glob('*.py')}
    config=dict(data=meta['bags_sha256'], code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source=fingerprints,
                versions=[np.__version__,scipy.__version__,sklearn.__version__],branches=branches,
                method='original inner and outer leave-one-person-out; 18 original teacher configs; constant-column source ablation')
    args.out.mkdir(parents=True,exist_ok=True);(args.out/'folds').mkdir(exist_ok=True)
    signature=args.out/'signature.json'
    if signature.exists():
        assert json.loads(signature.read_text())==config,'Stale cache: choose another output directory'
    else:
        signature.write_text(json.dumps(config,indent=2),encoding='utf-8')
    subjects=sorted({int(b['subject']) for b in bags})
    todo=[(str(args.bags),str(args.source_v2),str(args.out),sig,s) for sig in branches for s in subjects
          if not (args.out/'folds'/f'{sig}_{s}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed([pool.submit(task,*t) for t in todo]):
            row=future.result();print('LEGACY',row['branch'],row['subject'],round(row['seconds'],1),'s',flush=True)
    y=np.array([b['y'] for b in bags]);people=np.array([b['subject'] for b in bags]);records=[];metrics=[];allpred={}
    for branch in branches:
        probs=np.full((36,2),np.nan)
        for s in subjects:
            row=json.loads((args.out/'folds'/f'{branch}_{s}.json').read_text())
            for i,p in row['predictions'].items():
                assert bags[int(i)]['subject']==s
                probs[int(i)]=p
        assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
        pred=probs.argmax(1);allpred[branch]=pred
        metrics.append(dict(branch=branch,bacc=float(balanced_accuracy_score(y,pred)),auc=float(roc_auc_score(y,probs[:,1])),
                            log_loss=float(log_loss(y,probs)),brier=float(brier_score_loss(y,probs[:,1])),confusion=confusion_matrix(y,pred).tolist()))
        records += [dict(branch=branch,key=f"{b['subject']}-{b['test']}",subject=b['subject'],y=int(y[i]),p_high=float(probs[i,1]),pred=int(pred[i])) for i,b in enumerate(bags)]
    rng=np.random.default_rng(0);comparisons=[]
    if 'original' in allpred:
        for branch in branches:
            if branch=='original':continue
            ds=[]
            for _ in range(2000):
                ix=np.concatenate([np.flatnonzero(people==s) for s in rng.choice(subjects,len(subjects))])
                if len(np.unique(y[ix]))==2:
                    ds.append(100*(balanced_accuracy_score(y[ix],allpred[branch][ix])-balanced_accuracy_score(y[ix],allpred['original'][ix])))
            comparisons.append(dict(comparison=branch+' minus original',delta_pp=100*(balanced_accuracy_score(y,allpred[branch])-balanced_accuracy_score(y,allpred['original'])),
                                    ci95_pp=np.percentile(ds,[2.5,97.5]).tolist(),method='paired subject resampling of fixed outer predictions; exploratory'))
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (args.out/'comparisons.json').write_text(json.dumps(comparisons,indent=2),encoding='utf-8')
    with (args.out/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    print('LEGACY_COMPLETE',json.dumps(metrics),flush=True)


if __name__=='__main__':
    main()
