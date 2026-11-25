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

MODELS=['I5','G5','I30','G30']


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


def logistic(c):
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
        LogisticRegression(C=c,class_weight='balanced',max_iter=2000,random_state=CFG['selection_seed']))


def pilot(out):
    assert not (out/'pilot.json').exists()
    setup();d=Dataset(out);f=read(out/'splits.json')[0]['inner'][0]
    def subset(ix,n):
        a=np.asarray(ix)
        return np.concatenate([a[d.y[a]==k][:n] for k in [0,1]])
    tr,va=subset(f['train'],16),subset(f['validation'],8)
    result=[]
    for mode in MODELS:
        model,info,h=fit(d,mode,tr,va,11,2)
        result.append(dict(model=mode,train_windows=len(tr),validation_windows=len(va),epochs_run=2,
                           seconds=info['training_seconds'],parameters=info['parameters'],
                           max_working_set_bytes=info['sampled_max_working_set_bytes'],
                           finite_losses=all(np.isfinite(r['train_loss']) for r in h)))
        print('pilot',result[-1],flush=True)
    # Extrapolate training+validation work, per split/model, without looking at external scores.
    splits=read(out/'splits.json');estimated=0.
    for r in result:
        for fold in splits:
            for inner in fold['inner']:
                estimated+=r['seconds']/2*(len(inner['train'])+len(inner['validation']))/(len(tr)+len(va))*CFG['max_epochs']
            estimated+=r['seconds']/2*len(fold['development'])/(len(tr)+len(va))*CFG['max_epochs']*len(CFG['evaluation_seeds'])
    save(out/'pilot.json',dict(runs=result,estimated_conservative_full_seconds=estimated,
        excluded_from_scientific_results=True,estimate_note='linear extrapolation from 2 epochs/32 train+16 validation; includes normalizer overhead; early stopping not credited',
        budget_decision=dict(max_epochs=CFG['max_epochs'],patience=CFG['patience_epochs'],seeds=CFG['evaluation_seeds'],
                             candidates_per_neural_model=1,decision='keep full predefined screening budget for all models before external scoring')))
    print('pilot_estimated_full_minutes',estimated/60,flush=True)


def select(out):
    assert read(out/'pilot.json')['excluded_from_scientific_results']
    assert read(out/'preflight.json')['passed']
    assert not (out/'evaluation_started.json').exists(), 'Do not change selection after external evaluation'
    setup();d=Dataset(out);splits=read(out/'splits.json');dest=out/'selection';dest.mkdir(exist_ok=True)
    selected=[]
    for fold in splits:
        for mode in MODELS:
            oof=np.full(len(d.y),np.nan);best_epochs=[];scores=[]
            for inner in fold['inner']:
                path=dest/f"fold{fold['fold']}_{mode}_inner{inner['inner']}_seed11.pt"
                if path.exists():
                    info=read(path.with_suffix('.json'))
                else:
                    _,info,_=fit(d,mode,inner['train'],inner['validation'],11,CFG['max_epochs'],path)
                oof[inner['validation']]=info['validation_probabilities'];best_epochs.append(info['epoch'])
                scores.append(info['validation']['balanced_accuracy'])
                print('selected_inner',fold['fold'],mode,inner['inner'],'best_epoch',info['epoch'],
                      'epochs_run',info['epochs_run'],'seconds',round(info['training_seconds'],2),flush=True)
            dev=np.asarray(fold['development']);assert np.isfinite(oof[dev]).all() and np.isnan(oof[fold['test']]).all()
            th=threshold(d.y[dev],oof[dev]);oper=threshold(d.y[dev],oof[dev],True)
            epoch=int(np.floor(np.median(best_epochs)+.5))
            selected.append(dict(fold=fold['fold'],model=mode,refit_epochs=epoch,inner_best_epochs=best_epochs,
                threshold=th,low_far_threshold=oper,inner_mean_balanced_accuracy=float(np.mean(scores)),
                pooled_inner_metrics=metric(d.y[dev],oof[dev]>=th),selection_seed=11))
            csvsave(dest/f"fold{fold['fold']}_{mode}_oof.csv",[dict(window_id=d.rows[i]['window_id'],subject=int(d.groups[i]),
                     label=int(d.y[i]),probability=float(oof[i])) for i in dev])
        stats,names=d.statistics();candidates=[]
        for c in CFG['logistic_C_candidates']:
            oof=np.full(len(d.y),np.nan);scores=[]
            for inner in fold['inner']:
                a,b=inner['train'],inner['validation'];m=logistic(c).fit(stats[a],d.y[a]);oof[b]=m.predict_proba(stats[b])[:,1]
                th=threshold(d.y[b],oof[b]);scores.append(metric(d.y[b],oof[b]>=th))
                joblib.dump(m,dest/f"fold{fold['fold']}_logistic_C{c}_inner{inner['inner']}.joblib")
            candidates.append(dict(C=c,mean_BA=float(np.mean([s['balanced_accuracy'] for s in scores])),
                                   mean_F1=float(np.mean([s['macro_f1'] for s in scores])),oof=oof))
        chosen=max(candidates,key=lambda r:(r['mean_BA'],r['mean_F1'],-r['C']))
        oof=chosen['oof'];dev=np.asarray(fold['development']);th=threshold(d.y[dev],oof[dev])
        selected.append(dict(fold=fold['fold'],model='logistic',C=chosen['C'],threshold=th,
            low_far_threshold=threshold(d.y[dev],oof[dev],True),statistics=names,
            candidates=[{k:v for k,v in c.items() if k!='oof'} for c in candidates],
            pooled_inner_metrics=metric(d.y[dev],oof[dev]>=th)))
        csvsave(dest/f"fold{fold['fold']}_logistic_oof.csv",[dict(window_id=d.rows[i]['window_id'],subject=int(d.groups[i]),
                label=int(d.y[i]),probability=float(oof[i])) for i in dev])
    save(out/'selected_configurations.json',selected)
    save(out/'selection_complete.json',dict(protocol_sha256=sha(HERE/'protocol.json'),
        selection_sha256=sha(out/'selected_configurations.json'),code_hashes={p.name:sha(p) for p in HERE.glob('*.py')},
        time_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),test_predictions_accessed=False))
    print('all_selection_complete',flush=True)


def evaluate(out):
    setup();d=Dataset(out);splits=read(out/'splits.json');selected=read(out/'selected_configurations.json')
    frozen=read(out/'selection_complete.json')
    assert frozen['selection_sha256']==sha(out/'selected_configurations.json')
    if not (out/'evaluation_started.json').exists():
        save(out/'evaluation_started.json',dict(protocol_sha256=sha(HERE/'protocol.json'),
            selection_sha256=sha(out/'selected_configurations.json'),seeds=CFG['evaluation_seeds'],
            time_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
    dest=out/'evaluation';dest.mkdir(exist_ok=True)
    stats,names=d.statistics()
    for fold in splits:
        dev=np.asarray(fold['development']);te=np.asarray(fold['test']);fid=fold['fold']
        for mode in MODELS+['logistic','majority']:
            conf=next((r for r in selected if r['fold']==fid and r['model']==mode),None)
            seeds=CFG['evaluation_seeds'] if mode in MODELS else [0]
            for seed in seeds:
                prefix=dest/f'fold{fid}_{mode}_seed{seed}'
                if prefix.with_suffix('.done.json').exists():
                    continue
                start=time.perf_counter()
                if mode in MODELS:
                    path=prefix.with_suffix('.pt')
                    if path.exists():
                        payload=torch.load(path,weights_only=False,map_location='cpu');info=payload['info']
                        m=CameraScreening(mode);m.load_state_dict(payload['state_dict'])
                    else:
                        m,info,_=fit(d,mode,dev,None,seed,conf['refit_epochs'],path)
                    predict_start=time.perf_counter();prob=probabilities(m,d,te,mode,info['normalizer']);seconds=time.perf_counter()-predict_start
                    # Single-window runtime includes fetching cached crops, normalization, frame CNN and temporal network.
                    for _ in range(3):
                        probabilities(m,d,te[:1],mode,info['normalizer'])
                    timings=[]
                    for i in te[:15]:
                        t=time.perf_counter();probabilities(m,d,np.array([i]),mode,info['normalizer']);timings.append((time.perf_counter()-t)*1000)
                    info.update(inference_total_seconds=seconds,inference_windows=len(te),
                                single_window_ms_median=float(np.median(timings)),single_window_ms_p95=float(np.quantile(timings,.95)),
                                benchmark_scope='cached 64x64 crops/EAR -> normalization -> neural score; excludes raw video decode, face detection/landmark inference')
                elif mode=='logistic':
                    m=logistic(conf['C']);t=time.perf_counter();m.fit(stats[dev],d.y[dev]);train_s=time.perf_counter()-t
                    joblib.dump(m,prefix.with_suffix('.joblib'))
                    t=time.perf_counter();prob=m.predict_proba(stats[te])[:,1];seconds=time.perf_counter()-t
                    timings=[]
                    for i in te[:15]:
                        t=time.perf_counter();m.predict_proba(stats[[i]]);timings.append((time.perf_counter()-t)*1000)
                    info=dict(training_seconds=train_s,parameters=int(m[-1].coef_.size+m[-1].intercept_.size),
                              float32_weight_bytes=int(4*(m[-1].coef_.size+m[-1].intercept_.size)),
                              inference_total_seconds=seconds,inference_windows=len(te),
                              single_window_ms_median=float(np.median(timings)),single_window_ms_p95=float(np.quantile(timings,.95)),
                              benchmark_scope='precomputed 16 EAR statistics -> train-fitted imputer/scaler -> logistic score; statistics extraction measured separately',
                              fit_subjects=fold['development_subjects'],C=conf['C'],memory_after=memory())
                else:
                    cls=int(np.bincount(d.y[dev],minlength=2).argmax());prob=np.full(len(te),cls,dtype=float)
                    info=dict(training_seconds=0.,parameters=0,float32_weight_bytes=0,majority_class=cls,
                              fit_subjects=fold['development_subjects'],memory_after=memory())
                th=conf['threshold'] if conf else .5;op=conf['low_far_threshold'] if conf else None
                pred=(prob>=th).astype(int);met=metric(d.y[te],pred)
                prediction_rows=[]
                for i,p,pb in zip(te,pred,prob):
                    r=d.rows[i]
                    prediction_rows.append(dict(fold=fid,model=mode,seed=seed,window_id=r['window_id'],subject=r['subject'],session=r['session'],
                        key=r['key'],score_time_s=r['score_time_s'],kss=r['kss'],label=r['label'],probability=float(pb),prediction=int(p),
                        threshold=th,low_far_threshold=op,low_far_prediction=int(pb>=op) if op is not None else None))
                save(prefix.with_suffix('.predictions.json'),prediction_rows);csvsave(prefix.with_suffix('.predictions.csv'),prediction_rows)
                result=dict(fold=fid,model=mode,seed=seed,threshold=th,low_far_threshold=op,metrics=met,
                            low_far_metrics=metric(d.y[te],prob>=op) if op is not None else None,
                            resources=info,wall_seconds=time.perf_counter()-start)
                save(prefix.with_suffix('.done.json'),result)
                print('evaluated',fid,mode,seed,'BA',round(met['balanced_accuracy'],4),'train_seconds',round(info['training_seconds'],2),flush=True)
    packages={k:importlib.metadata.version(k) for k in ['numpy','torch','scipy','scikit-learn','joblib']}
    import cv2
    packages['cv2']=cv2.__version__
    save(out/'environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),processor=platform.processor(),
                                   packages=packages,device='cpu',threads=CFG['cpu_threads'],memory=memory()))
    save(out/'evaluation_complete.json',dict(expected_runs=3*(4*len(CFG['evaluation_seeds'])+2),
                                           actual_runs=len(list(dest.glob('*.done.json'))),seeds=CFG['evaluation_seeds']))
