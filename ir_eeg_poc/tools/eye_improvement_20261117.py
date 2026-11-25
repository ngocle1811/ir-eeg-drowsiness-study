"""Three bounded, preregistered follow-ups; previously inspected development data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import joblib
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .eye_current_O_train_20261116 import Net,statistics,metric,input_arrays,probs,statehash
from .prepare_eye_learning_20261116 import ROOT,read,write,table,sha

SOURCE=ROOT/'outputs/eye_learning_20261117_run02/current_O_final'
DEFAULT=ROOT/'outputs/eye_improvement_20261117_run01'
SEEDS=[11,29,47]


def load():
    a=dict(np.load(SOURCE/'data.npz'));meta=read(SOURCE/'windows.json')
    assert set(a['subjects'])=={2,4,6,7,9,11}
    return a,meta


def record(rows,arm,seed,ix,pb,a,meta,scope='heldout',epoch=None):
    for i,p in zip(ix,pb):
        rows.append(dict(model=arm,seed=seed,index=int(i),subject=int(a['subjects'][i]),
          window_id=meta[i]['window_id'],label=int(a['labels'][i]),prediction=int(p.argmax()),
          p_O0=float(p[0]),p_O1=float(p[1]),p_O2=float(p[2]),scope=scope,epoch=epoch))


def summarize(rows,out):
    result=[];people=[]
    for arm,seed in sorted({(r['model'],r['seed']) for r in rows}):
        rr=[r for r in rows if r['model']==arm and r['seed']==seed]
        assert sorted(r['index'] for r in rr)==list(range(247))
        result.append(dict(model=arm,seed=seed,**metric([r['label'] for r in rr],[r['prediction'] for r in rr])))
        for p in sorted({r['subject'] for r in rr}):
            sub=[r for r in rr if r['subject']==p]
            people.append(dict(model=arm,seed=seed,subject=p,**metric([r['label'] for r in sub],[r['prediction'] for r in sub])))
    write(out/'results.json',result);write(out/'per_person.json',people)
    table(out/'predictions.csv',rows);table(out/'results.csv',result)
    summary=[]
    for arm in sorted({r['model'] for r in result}):
        rr=[r for r in result if r['model']==arm]
        summary.append(dict(model=arm,seeds=[r['seed'] for r in rr],n_per_seed=247,
           BA_mean=float(np.mean([r['balanced_accuracy'] for r in rr])),
           BA_min=min(r['balanced_accuracy'] for r in rr),BA_max=max(r['balanced_accuracy'] for r in rr),
           macro_f1_mean=float(np.mean([r['macro_f1'] for r in rr]))))
    write(out/'summary.json',summary);print(json.dumps(summary),flush=True)
    return result


def logistic(out):
    out.mkdir(parents=True,exist_ok=False);(out/'models').mkdir()
    a,meta=load();raw,_=statistics(a['raw'],a['source_missing']);rel,_=statistics(a['relative'],a['source_missing'])
    last,_=statistics(a['raw'][:,-25:],a['source_missing'][:,-25:])
    features={'baseline_raw30':raw,'baseline_relative30':rel,'last5':last,
       'context30_last5':np.concatenate([raw,last],1),
       'raw_relative':np.concatenate([raw,rel],1),
       'raw_relative_reference':np.concatenate([raw,rel,np.nanmedian(a['reference'],axis=1)],1)}
    write(out/'protocol.json',dict(arms={k:v.shape[1] for k,v in features.items()},C=1.,class_weight='balanced',
       seeds='deterministic logistic one fit/fold',split='identical six whole-person LOPO folds',
       selection='no outcome-driven choice; report all four candidates and two controls',
       source_sha256=sha(SOURCE/'data.npz'),no_new_labels=True,normalization='train-only imputation/scaler',
       source_reference='existing causal per-eye q90; absolute input retained only in specified candidates'))
    rows=[];manifest=[];splits=[]
    for person in sorted(set(a['subjects'])):
        tr=np.flatnonzero(a['subjects']!=person);te=np.flatnonzero(a['subjects']==person)
        splits.append(dict(heldout=int(person),train_indices=tr.tolist(),test_indices=te.tolist()))
        for arm,z in features.items():
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
              LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,solver='lbfgs',random_state=0))
            model.fit(z[tr],a['labels'][tr]);pb=model.predict_proba(z[te]);record(rows,arm,0,te,pb,a,meta)
            path=out/'models'/f'{arm}_hold{person}.joblib';joblib.dump(model,path)
            delta=float(np.max(abs(joblib.load(path).predict_proba(z[te])-pb)));assert delta==0
            manifest.append(dict(model=arm,heldout=int(person),path=str(path),sha256=sha(path),
                train_people=sorted(set(a['subjects'][tr].tolist())),reload_difference=delta))
    write(out/'splits.json',splits);write(out/'model_manifest.json',manifest)
    result=summarize(rows,out)
    old=read(SOURCE/'training_run01/results.json')
    for arm,oldarm in [('baseline_raw30','stats16_raw'),('baseline_relative30','stats16_relative')]:
        x=next(r for r in result if r['model']==arm);y=next(r for r in old if r['model']==oldarm)
        assert x['confusion_matrix']==y['confusion_matrix']
    write(out/'verification.json',dict(all_36_model_reloads_exact=True,old_control_confusions_match=True,
        same247rows_allarms=True,all_train_only=True,data_sha256_after=sha(SOURCE/'data.npz')))


def optimization(out):
    out.mkdir(parents=True,exist_ok=False);(out/'models').mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    a,meta=load();y=torch.tensor(a['labels'],dtype=torch.long)
    write(out/'protocol.json',dict(arms=['seq_raw','image_E30'],epochs=[15,60],seeds=SEEDS,
       rule='fixed60, compare fixed15 and60; never select epochs from heldout scores',
       batch_size=32,lr=.001,class_weights='n_train/(3*train_class_count)',
       architecture='unchanged G30/E30 three-class heads',source_sha256=sha(SOURCE/'data.npz'),
       statistical_scope='reused development data; not independent final evaluation'))
    old=list(csv.DictReader((SOURCE/'training_run01/predictions.csv').open(encoding='utf-8-sig')))
    rows=[];learning=[];manifest=[];baseline_checks=[]
    for person in sorted(set(a['subjects'])):
        tr=np.flatnonzero(a['subjects']!=person);te=np.flatnonzero(a['subjects']==person)
        weights=torch.tensor(len(tr)/(3*np.bincount(a['labels'][tr],minlength=3)),dtype=torch.float32)
        for arm in ['seq_raw','image_E30']:
            x,missing,norm=input_arrays(a,arm,tr)
            for seed in SEEDS:
                start=time.perf_counter();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                net=Net(arm=='image_E30');init=statehash(net)
                optimizer=torch.optim.Adam(net.parameters(),lr=.001)
                g=torch.Generator().manual_seed(seed);orderhash=hashlib.sha256()
                for epoch in range(1,61):
                    net.train();order=tr[torch.randperm(len(tr),generator=g).numpy()];orderhash.update(order.tobytes());total=0.
                    for b in np.array_split(order,int(np.ceil(len(order)/32))):
                        optimizer.zero_grad();logits=net(x[b],None if missing is None else missing[b])
                        loss=(torch.nn.functional.cross_entropy(logits,y[b],reduction='none')*weights[y[b]]).mean()
                        loss.backward();optimizer.step();total+=float(loss.detach())*len(b)
                    learning.append(dict(person=int(person),model=arm,seed=seed,epoch=epoch,train_weighted_loss=total/len(tr)))
                    if epoch not in [15,60]:continue
                    pb=probs(net,x,missing,te);trainpb=probs(net,x,missing,tr)
                    record(rows,arm+f'_e{epoch}',seed,te,pb,a,meta,epoch=epoch)
                    mtrain=metric(a['labels'][tr],trainpb.argmax(1))
                    path=out/'models'/f'{arm}_hold{person}_seed{seed}_e{epoch}.pt'
                    ck=dict(state_dict=net.state_dict(),normalizer=norm,train_indices=tr.tolist(),heldout=int(person),
                            epoch=epoch,seed=seed,arm=arm,initial_hash=init,batch_order_hash=orderhash.hexdigest())
                    torch.save(ck,path);loaded=torch.load(path,weights_only=False);rep=Net(arm=='image_E30');rep.load_state_dict(loaded['state_dict'])
                    delta=float(np.max(abs(probs(rep,x,missing,te)-pb)));assert delta==0
                    manifest.append(dict(model=arm,seed=seed,person=int(person),epoch=epoch,path=str(path),
                       sha256=sha(path),normalizer=norm,train_people=sorted(set(a['subjects'][tr].tolist())),
                       train_metrics=mtrain,reload_difference=delta))
                    if epoch==15:
                        expected=np.array([[float(r['p_O0']),float(r['p_O1']),float(r['p_O2'])] for i in te for r in old
                            if r['model']==arm and int(r['seed'])==seed and int(r['index'])==i])
                        diff=float(np.max(abs(pb-expected)));assert diff < 1e-6,diff
                        baseline_checks.append(dict(model=arm,seed=seed,person=int(person),max_abs_diff=diff))
                print('fit60',int(person),arm,seed,round(time.perf_counter()-start,1),flush=True)
                write(out/'model_manifest.json',manifest);table(out/'learning_curves.csv',learning)
    summarize(rows,out)
    write(out/'verification.json',dict(baseline15_matches=baseline_checks,all_checkpoint_reloads_exact=True,
        model_files=len(manifest),train_fits=36,same247rows_allarms=True,no_heldout_selection=True))


def diagnose(out):
    out.mkdir(parents=True,exist_ok=True);a,meta=load();inventory=SOURCE.parent/'inventory/current_O_nonreserve.csv'
    labels=list(csv.DictReader(inventory.open(encoding='utf-8-sig')))
    write(out/'label_schema_sample.json',labels[0])
    # Class/person support and conditional metric interpretation without new truth.
    counts=[]
    for p in sorted(set(a['subjects'])):
        ix=a['subjects']==p
        counts.append(dict(person=int(p),windows=int(ix.sum()),class_counts=np.bincount(a['labels'][ix],minlength=3).tolist(),
            remaining_training_class_counts=np.bincount(a['labels'][~ix],minlength=3).tolist()))
    write(out/'person_support.json',counts)
    coverage=[]
    for p in sorted(set(a['subjects'])):
        ix=a['subjects']==p
        for e in range(2):
            z=a['reference'][ix,:,e]
            coverage.append(dict(person=int(p),eye=e,reference_min=float(np.nanmin(z)),reference_max=float(np.nanmax(z)),
                raw_median=float(np.nanmedian(a['raw'][ix,:,e])),relative_median=float(np.nanmedian(a['relative'][ix,:,e]))))
    write(out/'reference_by_person.json',coverage)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['logistic','optimization','diagnose'],required=True)
    p.add_argument('--out',type=Path);args=p.parse_args()
    globals()[args.mode](args.out or DEFAULT/args.mode)
