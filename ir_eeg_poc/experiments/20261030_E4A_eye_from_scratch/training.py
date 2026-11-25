# Training loop copied unchanged from E0-E2 (setup/probabilities/state_hash/fit).
import copy
import hashlib
import importlib.metadata
import platform
import random
import sys
import time

import joblib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import Dataset
from networks import CameraScreening
from utils import CFG,HERE,read,save,csvsave,sha,metric,threshold,memory

MODELS=['E30']


def setup():
    torch.set_num_threads(CFG['cpu_threads'])
    torch.use_deterministic_algorithms(True)


def probabilities(model,d,indices,mode,norm):
    model.eval();result=[]
    with torch.inference_mode():
        for ix in np.array_split(np.asarray(indices),max(1,int(np.ceil(len(indices)/CFG['batch_size'])))):
            x,m=d.batch(ix,mode,norm)
            result.append(model(x,m).softmax(-1)[:,1].numpy())
    return np.concatenate(result)


def state_hash(model):
    h=hashlib.sha256()
    for p in model.state_dict().values():
        h.update(p.numpy().tobytes())
    return h.hexdigest()


def fit(d,mode,tr,va,seed,max_epochs,save_to=None):
    tr=np.asarray(tr);va=np.asarray(va) if va is not None else None
    start=time.perf_counter();before=memory()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    norm=d.fit_normalizer(tr,mode)
    model=CameraScreening(mode);initial=state_hash(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=CFG['learning_rate'])
    counts=np.bincount(d.y[tr],minlength=2)
    assert (counts>0).all()
    weights=torch.tensor(len(tr)/(2*counts),dtype=torch.float32)
    generator=torch.Generator().manual_seed(seed)
    history=[];best=(-1.,-1.);saved=None;stale=0
    order_hash=hashlib.sha256();max_ws=before['working_set_bytes']
    for epoch in range(1,max_epochs+1):
        model.train();total=0.;epoch_start=time.perf_counter()
        order=tr[torch.randperm(len(tr),generator=generator).numpy()];order_hash.update(order.tobytes())
        for ix in np.array_split(order,max(1,int(np.ceil(len(order)/CFG['batch_size'])))):
            x,m=d.batch(ix,mode,norm)
            y=torch.tensor(d.y[ix],dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss=(torch.nn.functional.cross_entropy(model(x,m),y,reduction='none')*weights[y]).mean()
            assert torch.isfinite(loss)
            loss.backward();optimizer.step();total+=float(loss.detach())*len(ix)
            max_ws=max(max_ws,memory()['working_set_bytes'])
        rec=dict(epoch=epoch,train_loss=total/len(tr),seconds=time.perf_counter()-epoch_start)
        if va is not None:
            prob=probabilities(model,d,va,mode,norm);th=threshold(d.y[va],prob);met=metric(d.y[va],prob>=th)
            rank=(met['balanced_accuracy'],met['macro_f1'])
            rec.update(validation=met,threshold=th)
            if rank>best:
                best=rank;stale=0;saved=dict(state=copy.deepcopy(model.state_dict()),epoch=epoch,threshold=th,
                                            validation=met,validation_probabilities=prob.tolist())
            else:
                stale+=1
        history.append(rec)
        if save_to:
            save(save_to.with_suffix('.progress.json'),dict(mode=mode,seed=seed,epochs_completed=epoch,latest=rec))
        if va is not None and stale>=CFG['patience_epochs']:
            break
    if va is not None:
        model.load_state_dict(saved['state']);saved={k:v for k,v in saved.items() if k!='state'}
    else:
        saved=dict(epoch=max_epochs)
    info=dict(mode=mode,seed=seed,normalizer=norm,fit_indices=tr.tolist(),fit_subjects=sorted(set(d.groups[tr].tolist())),
              validation_indices=va.tolist() if va is not None else [],initial_state_sha256=initial,
              batch_order_sha256=order_hash.hexdigest(),parameters=sum(p.numel() for p in model.parameters()),
              float32_weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
              epochs_run=len(history),training_seconds=time.perf_counter()-start,
              sampled_max_working_set_bytes=max_ws,memory_before=before,memory_after=memory(),**saved)
    if save_to:
        torch.save(dict(state_dict=model.state_dict(),info=info,config_sha256=sha(HERE/'protocol.json')),save_to)
        save(save_to.with_suffix('.json'),info);save(save_to.with_name(save_to.stem+'_history.json'),history)
    return model,info,history


def pilot(out):
    assert not (out/'pilot.json').exists()
    assert read(out/'preflight.json')['passed']
    setup();d=Dataset(out);f=read(out/'splits.json')[0]['inner'][0]
    def subset(ix,n):
        a=np.asarray(ix);return np.concatenate([a[d.y[a]==k][:n] for k in [0,1]])
    tr,va=subset(f['train'],16),subset(f['validation'],8)
    _,info,h=fit(d,'E30',tr,va,11,2,out/'pilot_model.pt')
    assert all(np.isfinite(r['train_loss']) for r in h)
    splits=read(out/'splits.json');work=sum(sum(len(s['train'])+len(s['validation']) for s in f['inner'])+len(f['development'])*3 for f in splits)
    estimate=info['training_seconds']/2*work/(len(tr)+len(va))*CFG['max_epochs']
    save(out/'pilot.json',dict(train_windows=len(tr),validation_windows=len(va),epochs_run=len(h),
         seconds=info['training_seconds'],parameters=info['parameters'],memory=info['memory_after'],
         estimated_conservative_full_seconds=estimate,excluded_from_scientific_results=True,
         budget_decision=dict(time_utc=__import__('utils').now(),max_epochs=30,patience=5,seeds=CFG['evaluation_seeds'],
                              decision='keep complete original screening budget before external scoring')))
    print('pilot_complete','seconds',info['training_seconds'],'estimated_full_minutes',estimate/60,flush=True)


def select(out):
    assert read(out/'pilot.json')['excluded_from_scientific_results']
    assert read(out/'preflight.json')['passed']
    assert not (out/'evaluation_started.json').exists(),'No selection changes after external evaluation'
    setup();d=Dataset(out);dest=out/'selection';dest.mkdir(exist_ok=True);selected=[]
    for fold in read(out/'splits.json'):
        oof=np.full(len(d.y),np.nan);epochs=[]
        for inner in fold['inner']:
            path=dest/f"fold{fold['fold']}_E30_inner{inner['inner']}_seed11.pt"
            if path.exists():info=read(path.with_suffix('.json'))
            else:_,info,_=fit(d,'E30',inner['train'],inner['validation'],11,CFG['max_epochs'],path)
            oof[inner['validation']]=info['validation_probabilities'];epochs.append(info['epoch'])
            print('selected_inner',fold['fold'],inner['inner'],'best_epoch',info['epoch'],'epochs_run',info['epochs_run'],
                  'seconds',round(info['training_seconds'],2),flush=True)
        dev=np.asarray(fold['development']);assert np.isfinite(oof[dev]).all() and np.isnan(oof[fold['test']]).all()
        th=threshold(d.y[dev],oof[dev]);epoch=int(np.floor(np.median(epochs)+.5))
        selected.append(dict(fold=fold['fold'],model='E30',refit_epochs=epoch,inner_best_epochs=epochs,
             threshold=th,low_far_threshold=threshold(d.y[dev],oof[dev],True),selection_seed=11,
             pooled_inner_metrics=metric(d.y[dev],oof[dev]>=th)))
        csvsave(dest/f"fold{fold['fold']}_E30_oof.csv",[dict(window_id=d.rows[i]['window_id'],subject=int(d.groups[i]),label=int(d.y[i]),probability=float(oof[i])) for i in dev])
    save(out/'selected_configurations.json',selected)
    save(out/'selection_complete.json',dict(time_utc=__import__('utils').now(),selection_sha256=sha(out/'selected_configurations.json'),
        protocol_sha256=sha(HERE/'protocol.json'),code_hashes={p.name:sha(p) for p in HERE.glob('*.py')},
        new_external_predictions_accessed=False,old_DROZY_results_already_known=True))
    print('selection_complete',selected,flush=True)


def evaluate(out):
    from utils import now
    setup();d=Dataset(out);selected=read(out/'selected_configurations.json');frozen=read(out/'selection_complete.json')
    assert frozen['selection_sha256']==sha(out/'selected_configurations.json')
    assert frozen['protocol_sha256']==sha(HERE/'protocol.json')
    for name in ['training.py','data.py','networks.py','utils.py']:
        assert frozen['code_hashes'][name]==sha(HERE/name),'Training/input code changed after selection'
    if not (out/'evaluation_started.json').exists():
        save(out/'evaluation_started.json',dict(time_utc=now(),selection_sha256=sha(out/'selected_configurations.json'),seeds=CFG['evaluation_seeds']))
    dest=out/'evaluation';dest.mkdir(exist_ok=True)
    for fold in read(out/'splits.json'):
        dev=np.asarray(fold['development']);te=np.asarray(fold['test']);fid=fold['fold'];conf=next(s for s in selected if s['fold']==fid)
        for seed in CFG['evaluation_seeds']:
            prefix=dest/f'fold{fid}_E30_seed{seed}'
            if prefix.with_suffix('.done.json').exists():continue
            start=time.perf_counter();path=prefix.with_suffix('.pt')
            if path.exists():
                payload=torch.load(path,weights_only=False,map_location='cpu');info=payload['info'];m=CameraScreening();m.load_state_dict(payload['state_dict'])
            else:m,info,_=fit(d,'E30',dev,None,seed,conf['refit_epochs'],path)
            t=time.perf_counter();prob=probabilities(m,d,te,'E30',info['normalizer']);seconds=time.perf_counter()-t
            for _ in range(3):probabilities(m,d,te[:1],'E30',info['normalizer'])
            timings=[]
            for i in te[:15]:
                t=time.perf_counter();probabilities(m,d,np.array([i]),'E30',info['normalizer']);timings.append((time.perf_counter()-t)*1000)
            info.update(inference_total_seconds=seconds,inference_windows=len(te),single_window_ms_median=float(np.median(timings)),
                single_window_ms_p95=float(np.quantile(timings,.95)),benchmark_scope='cached eyes -> normalization -> shared CNN -> temporal -> KSS; excludes decode/crop/detector/landmark inference')
            th=conf['threshold'];op=conf['low_far_threshold'];pred=(prob>=th).astype(int);rows=[]
            for i,p,pb in zip(te,pred,prob):
                r=d.rows[i];rows.append(dict(fold=fid,model='E30',seed=seed,window_id=r['window_id'],subject=r['subject'],session=r['session'],
                   key=r['key'],score_time_s=r['score_time_s'],kss=r['kss'],label=r['label'],probability=float(pb),prediction=int(p),
                   threshold=th,low_far_threshold=op,low_far_prediction=int(pb>=op) if op is not None else None))
            save(prefix.with_suffix('.predictions.json'),rows);csvsave(prefix.with_suffix('.predictions.csv'),rows)
            result=dict(fold=fid,model='E30',seed=seed,threshold=th,low_far_threshold=op,metrics=metric(d.y[te],pred),
                low_far_metrics=metric(d.y[te],prob>=op) if op is not None else None,resources=info,wall_seconds=time.perf_counter()-start)
            save(prefix.with_suffix('.done.json'),result)
            print('evaluated',fid,seed,'BA',round(result['metrics']['balanced_accuracy'],4),'train_seconds',round(info['training_seconds'],2),flush=True)
    packages={k:importlib.metadata.version(k) for k in ['numpy','torch','scipy','scikit-learn','joblib','Pillow']}
    import cv2
    packages['cv2']=cv2.__version__
    save(out/'environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),processor=platform.processor(),
        packages=packages,device='cpu',threads=CFG['cpu_threads'],memory=memory()))
    save(out/'evaluation_complete.json',dict(expected_runs=9,actual_runs=len(list(dest.glob('*.done.json'))),seeds=CFG['evaluation_seeds']))

