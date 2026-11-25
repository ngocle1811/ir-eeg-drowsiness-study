"""Paired A_seq/C_seq, same camera input; EEG is used only for train targets."""
import copy
import hashlib
import importlib.metadata
import json
import platform
import random
import time

import joblib
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupKFold

from common import ROOT, OUT, save_json, save_csv, metrics
from train import teacher
from sequence_features import DEST, SCFG, FEATURES, sha

TRAIN = DEST/'training'


def fit_normalizer(camera, indices):
    a=camera[indices].reshape(-1,len(FEATURES))
    mean=np.nanmean(a,axis=0).astype('float32')
    std=np.maximum(np.nanstd(a,axis=0),1e-6).astype('float32')
    if not np.isfinite(mean).all(): raise ValueError('Feature has no training measurements')
    return mean,std


def transform_camera(camera, mean, std):
    missing=~np.isfinite(camera)
    z=(np.where(missing,mean,camera)-mean)/std
    # First two channels are values, next two indicate missingness (1=missing).
    return np.concatenate([z,missing.astype('float32')],axis=-1).transpose(0,2,1).copy()


class TinySequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(2*len(FEATURES),8,5,stride=2,padding=2),nn.ReLU(),
                                nn.Conv1d(8,16,5,stride=2,padding=2),nn.ReLU())
        self.head=nn.Linear(16,2)

    def forward(self, camera):
        return self.head(self.conv(camera).mean(dim=-1))


def probabilities(model, x):
    model.eval()
    with torch.no_grad(): return torch.cat([model(b).softmax(-1)[:,1] for b in x.split(128)]).numpy()


def best_threshold(y, prob):
    return max((metrics(y,prob>=t)['macro_f1'],-abs(t-.5),t) for t in SCFG['threshold_candidates'])[2]


def state_hash(model):
    h=hashlib.sha256()
    for p in model.state_dict().values(): h.update(p.numpy().tobytes())
    return h.hexdigest()


def fit_camera(x,y,tr,va,soft_target,seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=TinySequence(); init_hash=state_hash(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=SCFG['learning_rate'])
    targets=torch.tensor(np.stack([1-soft_target,soft_target],axis=1),dtype=torch.float32)
    labels=torch.tensor(y,dtype=torch.long)
    counts=np.bincount(y[tr],minlength=2)
    weights=torch.tensor(len(tr)/(2*counts),dtype=torch.float32)
    generator=torch.Generator().manual_seed(seed); history=[]; saved=None; best=(-1.,-1.)
    order_hash=hashlib.sha256(); begin=time.perf_counter()
    for epoch in range(SCFG['epochs']):
        model.train(); total=0
        order=tr[torch.randperm(len(tr),generator=generator).numpy()]; order_hash.update(order.tobytes())
        for ix in np.array_split(order,int(np.ceil(len(order)/SCFG['batch_size']))):
            optimizer.zero_grad(); logits=model(x[ix])
            loss=(-(targets[ix]*logits.log_softmax(-1)).sum(-1)*weights[labels[ix]]).mean()
            loss.backward(); optimizer.step(); total+=float(loss.detach())*len(ix)
        prob=probabilities(model,x[va]); threshold=best_threshold(y[va],prob)
        m=metrics(y[va],prob>=threshold)
        history.append(dict(epoch=epoch+1,loss=total/len(tr),threshold=threshold,validation=m))
        rank=(m['macro_f1'],m['balanced_accuracy'])
        if rank>best:
            best=rank; saved=dict(state_dict=copy.deepcopy(model.state_dict()),threshold=threshold,
                                 epoch=epoch+1,validation=m)
    model.load_state_dict(saved['state_dict'])
    saved.update(initial_state_sha256=init_hash,batch_order_sha256=order_hash.hexdigest(),
                 seconds=time.perf_counter()-begin,epochs_run=SCFG['epochs'])
    return model,saved,history


def main():
    start=time.perf_counter(); TRAIN.mkdir(exist_ok=True)
    torch.set_num_threads(SCFG['cpu_threads']); torch.use_deterministic_algorithms(True)
    cache=np.load(DEST/'sequences.npz'); assert str(cache['config_sha256'])==sha(ROOT/'sequence_config.json')
    raw=cache['camera']; e=cache['eeg']; y=cache['labels']; groups=cache['subjects']
    meta=json.loads((DEST/'windows.json').read_text())
    original=json.loads((OUT/'training/splits.json').read_text())
    splits=[]; results=[]; predictions=[]; per_subject=[]
    for old in original:
        fold=old['fold']
        tr,va,te=[np.flatnonzero(np.isin(groups,old[f'{name}_subjects'])) for name in ['train','validation','test']]
        sets=[set(groups[ix]) for ix in (tr,va,te)]
        assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        assert all(len(np.unique(y[ix]))==2 for ix in (tr,va,te))
        split={k:old[k] for k in ('fold','train_subjects','validation_subjects','test_subjects')}
        split.update(train_indices=tr.tolist(),validation_indices=va.tolist(),test_indices=te.tolist())
        splits.append(split); save_json(TRAIN/'splits.json',splits)
        mean,std=fit_normalizer(raw,tr)
        x=torch.from_numpy(transform_camera(raw,mean,std))
        save_json(TRAIN/f'normalizer_fold{fold}.json',dict(feature_names=FEATURES,mean=mean.tolist(),std=std.tolist(),
            fit_indices=tr.tolist(),fit_subjects=split['train_subjects'],missing_imputation='training_mean_after_mask',
            channels=FEATURES+[k+'_missing' for k in FEATURES]))
        candidates=[]
        for c in SCFG['teacher_C_candidates']:
            b=teacher(c).fit(e[tr],y[tr]); p=b.predict_proba(e[va])[:,1]
            th=best_threshold(y[va],p)
            candidates.append((metrics(y[va],p>=th)['macro_f1'],-c,c,th,b))
        _,_,c,bth,b=max(candidates,key=lambda v:v[:2]); joblib.dump(b,TRAIN/f'B_seq_fold{fold}.joblib')
        save_json(TRAIN/f'B_seq_fold{fold}.json',dict(C=c,threshold=bth,fit_subjects=split['train_subjects'],
            scaler_mean=b[0].mean_.tolist(),scaler_scale=b[0].scale_.tolist(),
            eeg_input='mean of six contiguous 5-second 25-feature EEG vectors; 30-second coverage',
            selection='validation macro-F1 only'))
        oof=np.full(len(y),np.nan,dtype='float32'); oof_audit=[]
        for ot,oh in GroupKFold(n_splits=min(3,len(sets[0]))).split(e[tr],y[tr],groups[tr]):
            ti=tr[ot]; hi=tr[oh]; assert not set(groups[ti])&set(groups[hi])
            fallback=len(np.unique(y[ti]))<2
            if fallback: oof[hi]=float(y[ti].mean())
            else: oof[hi]=teacher(c).fit(e[ti],y[ti]).predict_proba(e[hi])[:,1]
            oof_audit.append(dict(fit_indices=ti.tolist(),heldout_indices=hi.tolist(),
                fit_subjects=sorted(map(int,set(groups[ti]))),heldout_subjects=sorted(map(int,set(groups[hi]))),
                single_class_constant_fallback=fallback))
        assert np.isfinite(oof[tr]).all() and np.isnan(oof[va]).all() and np.isnan(oof[te]).all()
        save_json(TRAIN/f'teacher_oof_fold{fold}.json',oof_audit)
        save_csv(TRAIN/f'teacher_oof_fold{fold}.csv',[dict(index=int(i),subject=int(groups[i]),probability=float(oof[i])) for i in tr])

        def record(name,seed,prob,threshold):
            pred=(prob>=threshold).astype(int); m=metrics(y[te],pred)
            results.append(dict(fold=fold,model=name,seed=seed,threshold=float(threshold),**m))
            for i,p,pb in zip(te,pred,prob):
                predictions.append(dict(fold=fold,model=name,seed=seed,**meta[i],probability=float(pb),prediction=int(p)))
            for g in sorted(set(groups[te])):
                mask=groups[te]==g
                per_subject.append(dict(fold=fold,model=name,seed=seed,subject=int(g),**metrics(y[te][mask],pred[mask])))
            print(fold,name,seed,json.dumps(m),flush=True)

        record('B_seq',0,b.predict_proba(e[te])[:,1],bth)
        majority=int(np.bincount(y[tr],minlength=2).argmax())
        record('majority',0,np.full(len(te),majority),.5)
        for seed in SCFG['training_seeds']:
            pair=[]
            for name in ('A_seq','C_seq'):
                target=y.astype('float32').copy()
                if name=='C_seq':
                    alpha=SCFG['distillation_weight']; target[tr]=(1-alpha)*y[tr]+alpha*oof[tr]
                model,saved,history=fit_camera(x,y,tr,va,target,seed)
                saved.update(fold=fold,seed=seed,model=name,normalizer_mean=mean,normalizer_std=std,
                             config=SCFG,train_subjects=split['train_subjects'],input_channels=2*len(FEATURES))
                torch.save(saved,TRAIN/f'{name}_fold{fold}_seed{seed}.pt')
                save_json(TRAIN/f'{name}_fold{fold}_seed{seed}_history.json',history)
                # Camera inference has no EEG argument and no access to teacher model.
                record(name,seed,probabilities(model,x[te]),saved['threshold']); pair.append(saved)
            assert pair[0]['initial_state_sha256']==pair[1]['initial_state_sha256']
            assert pair[0]['batch_order_sha256']==pair[1]['batch_order_sha256']
    save_json(TRAIN/'results.json',results)
    save_csv(TRAIN/'results.csv',[{**r,'confusion_matrix':json.dumps(r['confusion_matrix'])} for r in results])
    save_csv(TRAIN/'predictions.csv',predictions); save_json(TRAIN/'per_subject.json',per_subject)
    save_csv(TRAIN/'per_subject.csv',[{**r,'confusion_matrix':json.dumps(r['confusion_matrix'])} for r in per_subject])
    summary={}
    for name in ('majority','B_seq','A_seq','C_seq'):
        rr=[r for r in results if r['model']==name]
        summary[name]={k:dict(mean=float(np.mean([r[k] for r in rr])),std=float(np.std([r[k] for r in rr])),n=len(rr))
            for k in ('macro_f1','balanced_accuracy','high_recall','false_alarm_rate')}
    paired=[]
    for a in results:
        if a['model']=='A_seq':
            c=next(c for c in results if c['model']=='C_seq' and c['fold']==a['fold'] and c['seed']==a['seed'])
            paired.append(dict(fold=a['fold'],seed=a['seed'],
                **{'delta_'+k:c[k]-a[k] for k in ('macro_f1','balanced_accuracy','high_recall','false_alarm_rate')}))
    save_json(TRAIN/'summary.json',dict(models=summary,paired_C_minus_A=paired,
        note='Mean/std across 3 reused subject splits x 2 seeds; descriptive, not independent replicates'))
    capture_environment(time.perf_counter()-start)
    print('training_seconds',time.perf_counter()-start,flush=True)


def capture_environment(elapsed=None):
    import importlib
    packages={}
    for module in ['torch','numpy','scipy','sklearn','cv2','pyedflib','onnx','onnxruntime','esp_ppq']:
        m=importlib.import_module(module)
        version=getattr(m,'__version__',None)
        if version is None:
            try:version=importlib.metadata.version(module.replace('_','-'))
            except importlib.metadata.PackageNotFoundError:pass
        packages[module]=dict(version=version,path=m.__file__)
    save_json(DEST/'environment.json',dict(python=platform.python_version(),executable=__import__('sys').executable,
        platform=platform.platform(),processor=platform.processor(),packages=packages,
        elapsed_training_seconds=elapsed,device='cpu',torch_threads=SCFG['cpu_threads'],
        config=SCFG,source_hashes={p.name:sha(p) for p in ROOT.glob('sequence*.py')}))
    import subprocess,sys
    (DEST/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')


if __name__=='__main__':
    import sys
    if '--environment-only' in sys.argv: capture_environment()
    else: main()
