"""Five locked current-O configurations; leave one whole person out, offline CPU."""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import random
import time
import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from .prepare_eye_learning_20261116 import ROOT, read, write, table, sha

ARMS=['stats16_raw','stats16_relative','seq_raw','seq_relative','image_E30']
SEEDS=[11,29,47]
CFG=dict(arms=ARMS,seeds=SEEDS,epochs=15,batch_size=32,learning_rate=.001,cpu_threads=4,
   split='leave one person out; all other people train; no separate validation or tuning',
   selection='none; fixed epochs and argmax across three logits; no held-out labels used for selection',
   logistic_C=1.,logistic_class_weight='balanced',neural_loss='mean(class_weight[y] * cross_entropy)',
   neural_class_weights='n_train/(3*count_train_class)',classes=['O0','O1','O2'],
   calibration='precomputed causal per-eye opening proxy; independent from training standardization',
   train_normalization='fit imputation/mean/std only on training people in each fold',
   paired_raw_relative='same architecture, initial state and minibatch order for corresponding seeds',
   image_architecture='historical E30 encoder+temporal; three-class output; trained from scratch',
   stopping='fixed15epochs for all networks, no outcome-driven early stopping',
   evidence='exploratory current state, not forecasting and not independent final evaluation')


def metric(y,p):
    y=np.asarray(y,int);p=np.asarray(p,int);cm=np.zeros((3,3),int)
    np.add.at(cm,(y,p),1)
    support=cm.sum(1);pred=cm.sum(0);tp=np.diag(cm)
    recall=np.divide(tp,support,out=np.full(3,np.nan),where=support>0)
    f1=np.divide(2*tp,support+pred,out=np.zeros(3,float),where=(support+pred)>0)
    return dict(n=int(len(y)),confusion_matrix=cm.tolist(),support=support.tolist(),correct=tp.tolist(),
      recall_per_class=[float(x) if np.isfinite(x) else None for x in recall],
      balanced_accuracy=float(np.nanmean(recall)),macro_f1=float(f1.mean()),
      balanced_accuracy_scope='mean recalls of observed true classes; pooled rows contain all3',
      accuracy=float(tp.sum()/len(y)))


def statistics(x,source_missing):
    values=[];names=[]
    for j,eye in enumerate(['left','right']):
        z=x[:,:,j]
        for name,fn in [('mean',np.nanmean),('std',np.nanstd),('min',np.nanmin),('max',np.nanmax),
                        ('q10',lambda x,axis:np.nanquantile(x,.1,axis=axis)),('q50',np.nanmedian),
                        ('q90',lambda x,axis:np.nanquantile(x,.9,axis=axis))]:
            values.append(fn(z,axis=1));names.append(eye+'_'+name)
        values.append(source_missing[:,:,j].mean(1));names.append(eye+'_missing_fraction')
    return np.stack(values,1),names


class Net(nn.Module):
    def __init__(self,image=False):
        super().__init__();self.image=image
        if image:
            self.encoder=nn.Sequential(nn.Conv2d(1,4,3,2,1),nn.ReLU(),nn.Conv2d(4,8,3,2,1),nn.ReLU(),
                nn.Conv2d(8,8,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            self.adapter=nn.Sequential(nn.Linear(18,16),nn.ReLU())
        else:
            self.adapter=nn.Sequential(nn.Linear(4,16),nn.ReLU())
        self.temporal=nn.Sequential(nn.Conv1d(16,8,5,2,2),nn.ReLU(),nn.Conv1d(8,16,5,2,2),nn.ReLU())
        self.head=nn.Linear(16,3)

    def forward(self,x,missing=None):
        if self.image:
            b,t,e,h,w=x.shape
            z=torch.cat([self.encoder(c) for c in x.reshape(-1,1,h,w).split(512)]).reshape(b,t,e,8)
            z=z*(1-missing[...,None])
            z=self.adapter(torch.cat([z.flatten(2),missing],-1))
        else:
            z=self.adapter(x)
        return self.head(self.temporal(z.transpose(1,2)).mean(-1))


def input_arrays(a,arm,tr):
    if arm=='image_E30':
        z=a['eye_images'].astype(np.float32)/255;valid=a['eye_valid']
        pixel=z[tr][valid[tr]];mean=float(pixel.mean(dtype=np.float64));std=max(float(pixel.std(dtype=np.float64)),1e-6)
        x=(z-mean)/std;x[~valid]=0
        return torch.from_numpy(x),torch.from_numpy((~valid).astype(np.float32)),dict(mean=mean,std=std,kind='valid training eye pixels')
    z=a['relative'] if arm=='seq_relative' else a['raw'];missing=~np.isfinite(z)
    mean=np.nanmean(z[tr],axis=(0,1));std=np.maximum(np.nanstd(z[tr],axis=(0,1)),1e-6)
    x=(np.where(missing,mean,z)-mean)/std
    return torch.from_numpy(np.concatenate([x,missing.astype(np.float32)],-1).astype(np.float32)),None,dict(
       mean=mean.tolist(),std=std.tolist(),kind='per-eye valid training EAR values; missing imputed at training mean')


def probs(net,x,missing,ix):
    net.eval();rows=[]
    with torch.no_grad():
        for b in np.array_split(np.asarray(ix),max(1,int(np.ceil(len(ix)/32)))):
            rows.append(net(x[b],None if missing is None else missing[b]).softmax(-1).numpy())
    return np.concatenate(rows)


def statehash(net):
    h=hashlib.sha256()
    for x in net.state_dict().values():h.update(x.numpy().tobytes())
    return h.hexdigest()


def train_net(a,arm,tr,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    x,missing,norm=input_arrays(a,arm,tr);net=Net(arm=='image_E30');init=statehash(net)
    optimizer=torch.optim.Adam(net.parameters(),lr=CFG['learning_rate'])
    y=torch.tensor(a['labels'],dtype=torch.long);counts=np.bincount(a['labels'][tr],minlength=3)
    weights=torch.tensor(len(tr)/(3*counts),dtype=torch.float32)
    generator=torch.Generator().manual_seed(seed);orderhash=hashlib.sha256();history=[]
    for epoch in range(CFG['epochs']):
        net.train();total=0.
        order=tr[torch.randperm(len(tr),generator=generator).numpy()];orderhash.update(order.tobytes())
        for b in np.array_split(order,int(np.ceil(len(order)/CFG['batch_size']))):
            optimizer.zero_grad();logits=net(x[b],None if missing is None else missing[b])
            loss=(nn.functional.cross_entropy(logits,y[b],reduction='none')*weights[y[b]]).mean()
            loss.backward();optimizer.step();total+=float(loss.detach())*len(b)
        history.append(dict(epoch=epoch+1,training_loss=total/len(tr)))
    return net,x,missing,norm,dict(initial_state_sha256=init,batch_order_sha256=orderhash.hexdigest(),history=history)


def run(data_dir,out):
    assert not (out/'results.json').exists(),'Refuse to overwrite completed model run'
    out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
    torch.set_num_threads(CFG['cpu_threads']);torch.use_deterministic_algorithms(True)
    start=time.perf_counter();a=dict(np.load(data_dir/'data.npz'));meta=read(data_dir/'windows.json')
    y=a['labels'];groups=a['subjects'];assert set(groups)=={2,4,6,7,9,11}
    write(out/'protocol.json',dict(**CFG,data_sha256=sha(data_dir/'data.npz'),source_sha256=sha(Path(__file__))))
    sraw,names=statistics(a['raw'],a['source_missing']);srel,names2=statistics(a['relative'],a['source_missing'])
    assert names==names2 and np.array_equal(sraw[:,[7,15]],srel[:,[7,15]])
    write(out/'feature_names.json',names)
    predictions=[];runs=[];splits=[];models=[];reloads=[];pairchecks=[]
    def record(arm,seed,person,te,pb):
        p=pb.argmax(1)
        for i,pr,prob in zip(te,p,pb):
            predictions.append(dict(model=arm,seed=int(seed),held_out_person=int(person),index=int(i),
                window_id=meta[i]['window_id'],key=meta[i]['key'],score_time_s=meta[i]['end'],
                subject=int(groups[i]),label=int(y[i]),prediction=int(pr),p_O0=float(prob[0]),p_O1=float(prob[1]),p_O2=float(prob[2])))
        runs.append(dict(model=arm,seed=int(seed),held_out_person=int(person),**metric(y[te],p)))
    for person in sorted(set(groups)):
        tr=np.flatnonzero(groups!=person);te=np.flatnonzero(groups==person)
        trainpeople=sorted(set(groups[tr].tolist()));assert person not in trainpeople and set(y[tr])=={0,1,2}
        splits.append(dict(held_out_person=int(person),train_people=trainpeople,evaluation_people=[int(person)],
          train_indices=tr.tolist(),evaluation_indices=te.tolist(),
          train_window_ids=a['window_ids'][tr].tolist(),evaluation_window_ids=a['window_ids'][te].tolist(),
          train_class_counts=np.bincount(y[tr],minlength=3).tolist(),evaluation_class_counts=np.bincount(y[te],minlength=3).tolist()))
        majority=int(np.bincount(y[tr],minlength=3).argmax());pb=np.zeros((len(te),3));pb[:,majority]=1
        record('majority',0,person,te,pb)
        for arm,stats in [('stats16_raw',sraw),('stats16_relative',srel)]:
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,solver='lbfgs',random_state=0))
            model.fit(stats[tr],y[tr]);pb=model.predict_proba(stats[te]);record(arm,0,person,te,pb)
            path=out/'models'/f'{arm}_hold{person}.joblib';joblib.dump(model,path)
            re=joblib.load(path).predict_proba(stats[te[:3]]);delta=float(np.max(np.abs(re-pb[:3])))
            assert delta==0;reloads.append(dict(model=arm,person=int(person),seed=0,max_abs_diff=delta))
            models.append(dict(path=str(path.resolve()),sha256=sha(path),model=arm,seed=0,train_people=trainpeople,
               held_out_person=int(person),training_indices=tr.tolist(),normalizer='pipeline trained only on train_indices'))
        savedpairs={}
        for arm in ['seq_raw','seq_relative','image_E30']:
            for seed in SEEDS:
                tick=time.perf_counter();net,x,missing,norm,audit=train_net(a,arm,tr,seed)
                pb=probs(net,x,missing,te);record(arm,seed,person,te,pb)
                path=out/'models'/f'{arm}_hold{person}_seed{seed}.pt'
                ck=dict(state_dict=net.state_dict(),arm=arm,seed=seed,normalizer=norm,train_people=trainpeople,
                  training_indices=tr.tolist(),held_out_person=int(person),config=CFG,**audit)
                torch.save(ck,path)
                loaded=torch.load(path,map_location='cpu',weights_only=False)
                replay=Net(arm=='image_E30');replay.load_state_dict(loaded['state_dict'])
                # Identical batch layout avoids CPU convolution roundoff changing
                # merely because a 24-frame batch was reduced to three rows.
                re=probs(replay,x,missing,te);delta=float(np.max(np.abs(re-pb)))
                assert delta==0;reloads.append(dict(model=arm,person=int(person),seed=seed,max_abs_diff=delta))
                models.append(dict(path=str(path.resolve()),sha256=sha(path),model=arm,seed=seed,normalizer=norm,
                   train_people=trainpeople,held_out_person=int(person),training_indices=tr.tolist(),
                   parameters=sum(v.numel() for v in net.parameters()),seconds=time.perf_counter()-tick,
                   initial_state_sha256=audit['initial_state_sha256'],batch_order_sha256=audit['batch_order_sha256']))
                if arm.startswith('seq_'):savedpairs[arm,seed]=audit
                print('trained',int(person),arm,seed,'seconds',round(time.perf_counter()-tick,2),flush=True)
                del net,replay,x,missing
        for seed in SEEDS:
            r=savedpairs['seq_raw',seed];n=savedpairs['seq_relative',seed]
            for field in ['initial_state_sha256','batch_order_sha256']:assert r[field]==n[field]
            pairchecks.append(dict(held_out_person=int(person),seed=seed,same_initial_state=True,same_batch_order=True))
        write(out/'splits.json',splits);table(out/'predictions.csv',predictions)
        write(out/'per_subject.json',runs);write(out/'model_manifest.json',models)
    pooled=[]
    for arm,seed in sorted({(x['model'],x['seed']) for x in predictions}):
        pp=[x for x in predictions if x['model']==arm and x['seed']==seed]
        assert sorted(x['index'] for x in pp)==list(range(len(y)))
        pooled.append(dict(model=arm,seed=seed,people=len(set(groups)),**metric([x['label'] for x in pp],[x['prediction'] for x in pp])))
    summary=[]
    for arm in ['majority',*ARMS]:
        pp=[x for x in pooled if x['model']==arm]
        summary.append(dict(model=arm,n_per_seed=len(y),people=len(set(groups)),seeds=[x['seed'] for x in pp],
            balanced_accuracy_mean=float(np.mean([x['balanced_accuracy'] for x in pp])),
            balanced_accuracy_std=float(np.std([x['balanced_accuracy'] for x in pp])),
            balanced_accuracy_range=[min(x['balanced_accuracy'] for x in pp),max(x['balanced_accuracy'] for x in pp)],
            macro_f1_mean=float(np.mean([x['macro_f1'] for x in pp])),
            note='initialization variation on the same people, not confidence interval across new people'))
    write(out/'results.json',pooled);table(out/'results.csv',pooled);write(out/'summary.json',summary)
    table(out/'per_subject.csv',runs);write(out/'verification.json',dict(reloads=reloads,
       all_reload_differences_zero=all(x['max_abs_diff']==0 for x in reloads),same_eval_rows_all_models=True,
       source_missing_fraction_unchanged=True,paired_sequence_audits=pairchecks,
       no_heldout_person_in_training_or_standardization=True,no_threshold_selection=True,
       original_data_sha256=sha(data_dir/'data.npz'),protocol_written_before_any_predictions=True,
       seconds=time.perf_counter()-start,model_count=len(models),neural_fits=54,logistic_fits=12,
       device='cpu',torch_version=torch.__version__,no_person1=True))
    print(json.dumps(summary),flush=True)


def verify_only(data_dir,out):
    torch.set_num_threads(CFG['cpu_threads']);a=dict(np.load(data_dir/'data.npz'))
    import csv
    pp=list(csv.DictReader((out/'predictions.csv').open(encoding='utf-8-sig')));checks=[]
    for m in read(out/'model_manifest.json'):
        path=Path(m['path']);assert sha(path)==m['sha256'];arm=m['model'];seed=m['seed'];p=m['held_out_person']
        ix=np.flatnonzero(a['subjects']==p);tr=np.array(m['training_indices'])
        expected=np.array([[float(r['p_O0']),float(r['p_O1']),float(r['p_O2'])] for i in ix
            for r in pp if r['model']==arm and int(r['seed'])==seed and int(r['index'])==i])
        if arm.startswith('stats'):
            z,_=statistics(a['relative'] if arm.endswith('relative') else a['raw'],a['source_missing'])
            got=joblib.load(path).predict_proba(z[ix])
        else:
            x,missing,norm=input_arrays(a,arm,tr);ck=torch.load(path,map_location='cpu',weights_only=False)
            assert norm==ck['normalizer'];net=Net(arm=='image_E30');net.load_state_dict(ck['state_dict'])
            got=probs(net,x,missing,ix)
        delta=float(np.max(np.abs(expected-got)));assert delta==0
        checks.append(dict(model=arm,seed=seed,person=p,max_abs_diff=delta))
    write(out/'independent_reload_verification.json',dict(checks=checks,all_passed=True,models=len(checks)))
    print('reload_models',len(checks),'max_difference',max(x['max_abs_diff'] for x in checks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify-only',action='store_true');args=p.parse_args()
    (verify_only if args.verify_only else run)(args.data_dir,args.out)
