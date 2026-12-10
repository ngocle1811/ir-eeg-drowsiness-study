"""Finite locked comparison. The outer person's targets never enter fit()."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import torch
from torch import nn
from data import ROOT,PREP,POC,OLD,read,dump,sha
sys.path.insert(0,str(POC/"tools/forecast36_diagnosis"))
from engine import weights,groups,threshold,fit as fit_camera
sys.path.insert(0,str(PREP))
from massoz_models import MassozInspiredForecast120

def preprocessing(train):
    # No evaluation data, targets, or future observations enter these estimates.
    mean=np.nanmean(train,axis=(0,2)).astype(np.float32)
    std=np.nanstd(train,axis=(0,2)).astype(np.float32)
    std=np.maximum(std,.001)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    return mean,std

def transform(x,mean,std):
    z=(x-mean[None,:,None])/std[None,:,None]
    return np.where(np.isfinite(z),z,0).astype(np.float32)

def seed_for(people):
    return int(np.random.SeedSequence([106,*sorted(map(int,np.unique(people)))]).generate_state(1)[0])

def train_network(x,y,people,xe,validation=None,epochs=None):
    p=read(ROOT/"protocol.json")["training"]
    seed=seed_for(people)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=MassozInspiredForecast120(dropout=p["dropout"])
    mean,std=preprocessing(x)
    a=torch.from_numpy(transform(x,mean,std))
    b=torch.from_numpy(transform(xe,mean,std))
    target=torch.from_numpy(np.asarray(y,np.float32))
    weight=torch.from_numpy(weights(y,people).astype(np.float32))
    if validation is not None:
        vy,vpeople=validation
        vy=torch.from_numpy(np.asarray(vy,np.float32))
        vw=torch.from_numpy(weights(validation[0],vpeople).astype(np.float32))
    optimizer=torch.optim.Adam(model.parameters(),lr=p["learning_rate"])
    criterion=nn.BCEWithLogitsLoss(reduction="none")
    best=float("inf");best_epoch=0;best_state=None;history=[]
    count=epochs or p["maximum_epochs"]
    for epoch in range(1,count+1):
        model.train();total=0.
        for indices in np.array_split(rng.permutation(len(a)),max(1,int(np.ceil(len(a)/p["batch_size"])))):
            optimizer.zero_grad(set_to_none=True)
            output=model(a[indices])
            loss=(criterion(output,target[indices])*weight[indices]).mean()
            if not torch.isfinite(loss):raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),p["gradient_norm_cap"])
            optimizer.step();total+=float(loss.detach())*len(indices)
        row=dict(epoch=epoch,train_loss=total/len(a))
        if validation is not None:
            model.eval()
            with torch.no_grad():
                logits=torch.cat([model(chunk) for chunk in b.split(32)])
                val=float((criterion(logits,vy)*vw).mean())
            row["validation_loss"]=val
            if val<best:
                best=val;best_epoch=epoch
                best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            if epoch-best_epoch>=p["early_stop_patience"]:
                history.append(row);break
        history.append(row)
    if validation is not None:
        assert best_state is not None
        model.load_state_dict(best_state)
    else:best_epoch=count
    model.eval()
    with torch.no_grad():
        score=torch.cat([model(chunk).sigmoid() for chunk in b.split(32)]).numpy().astype(np.float64)
    assert np.isfinite(score).all()
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    meta=dict(seed=seed,best_epoch=best_epoch,epochs_run=len(history),mean=mean,std=std,history=history,
              train_people=np.unique(people),train_n=len(y),train_positive=int(y.sum()))
    return score,state,meta

def run_fold(person,arms):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    d=dict(np.load(ROOT/"dataset.npz",allow_pickle=False))
    allowed=d["eligible"];subjects=d["subjects"];y=d["y"]
    tr=np.flatnonzero(allowed&(subjects!=person));ev=np.flatnonzero(allowed&(subjects==person))
    assert not set(subjects[tr])&set(subjects[ev])
    folder=ROOT/"folds";folder.mkdir(exist_ok=True)
    started=time.monotonic()
    for arm in arms:
        target=folder/f"{arm}_{person}.npz"
        if target.exists() and target.with_suffix(".json").exists():continue
        inner=np.full(len(y),np.nan);audits=[];epochs=[]
        field={"GEOMETRIC":"X_GEOMETRIC","AUTHORSEQ":"X_AUTHORSEQ","CAM36":"X36"}[arm]
        for group in groups(subjects[tr]):
            learn=tr[~np.isin(subjects[tr],group)]
            val=tr[np.isin(subjects[tr],group)]
            assert not set(subjects[learn])&set(subjects[val])
            if arm=="CAM36":
                inner[val]=fit_camera(d[field][learn],y[learn],subjects[learn],d[field][val])
                meta={}
            else:
                inner[val],_,meta=train_network(d[field][learn],y[learn],subjects[learn],
                    d[field][val],validation=(y[val],subjects[val]))
                epochs.append(meta["best_epoch"])
            meta.update(train=learn,validation=val,validation_people=np.unique(subjects[val]))
            audits.append(meta)
            dump(folder/f"progress_{person}.json",dict(person=person,arm=arm,inner_done=len(audits),inner_total=3,
                                                      elapsed_s=time.monotonic()-started))
        cut=threshold(y[tr],inner[tr])
        strict_tr=tr[d["strict_sync"][tr]]
        strict_cut=threshold(y[strict_tr],inner[strict_tr])
        if arm=="CAM36":
            score=fit_camera(d[field][tr],y[tr],subjects[tr],d[field][ev])
            outer={}
        else:
            final_epochs=int(np.median(epochs))
            score,state,outer=train_network(d[field][tr],y[tr],subjects[tr],d[field][ev],epochs=final_epochs)
            torch.save(dict(state_dict=state,mean=outer["mean"].tolist(),std=outer["std"].tolist(),
                            epochs=final_epochs,person=int(person),arm=arm),
                       folder/f"{arm}_{person}.pt")
        np.savez_compressed(target,train=tr,ev=ev,score=score,inner=inner,
                            threshold=np.array(cut),strict_threshold=np.array(strict_cut))
        dump(target.with_suffix(".json"),dict(person=int(person),arm=arm,inner=audits,outer=outer,
            outer_train_people=np.unique(subjects[tr]),outer_eval_people=np.unique(subjects[ev]),
            protocol_sha256=sha(ROOT/"protocol.json"),elapsed_s=time.monotonic()-started))
        print(json.dumps(dict(person=int(person),arm=arm,completed=True,elapsed_s=round(time.monotonic()-started,1))),flush=True)
    return int(person)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--arms",nargs="+",default=["CAM36","GEOMETRIC","AUTHORSEQ"])
    args=parser.parse_args()
    checks=read(ROOT/"preflight.json")
    assert checks["passed"]
    for path,expected in read(ROOT/"source_hashes.json").items():assert sha(path)==expected,path
    for path,expected in checks["code_hashes"].items():assert sha(path)==expected,path
    d=np.load(ROOT/"dataset.npz",allow_pickle=False)
    people=list(map(int,np.unique(d["subjects"][d["eligible"]])))
    dump(ROOT/"running.json",dict(state="running",people=people,arms=args.arms,pid=os.getpid()))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_fold,p,args.arms) for p in people]
        for job in as_completed(jobs):job.result()
    dump(ROOT/"training_completion.json",dict(state="completed",people=people,arms=args.arms))

if __name__=="__main__":
    main()
