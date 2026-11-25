"""Independent final checks; never refit or select a model here."""
import ast
import csv
import re
import time
from pathlib import Path
from urllib.parse import unquote

import joblib
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,f1_score,recall_score

from checks import load_old
from data import Dataset
from networks import CameraScreening
from training import probabilities,setup
from utils import HERE,ROOT,OLD,SOURCE,CFG,read,save,sha,now

def independent(y,p):
    cm=confusion_matrix(y,p,labels=[0,1]);low,high=cm.sum(1)
    return dict(balanced_accuracy=float(balanced_accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=[0,1],average='macro',zero_division=0)),
        high_recall=float(cm[1,1]/high) if high else None,false_alarm_rate=float(cm[0,1]/low) if low else None,
        confusion_matrix=cm.tolist())

def ast_function(path,name):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)

def verify(out):
    start=time.perf_counter();setup();d=Dataset(out);preds=read(out/'predictions.json');runs=read(out/'results.json');summ=read(out/'summary.json')
    assert len(preds)==558*10 and len(runs)==30
    frozen=read(out/'selection_complete.json');evaluation=read(out/'evaluation_started.json');locked=read(out/'crop_rule_locked.json')
    assert locked['time_utc']<frozen['time_utc']<evaluation['time_utc']
    assert locked['code_sha256']==sha(HERE/'data.py')
    assert frozen['selection_sha256']==sha(out/'selected_configurations.json')==evaluation['selection_sha256']
    assert frozen['protocol_sha256']==sha(HERE/'protocol.json')
    for name in ['data.py','networks.py','training.py','utils.py']:
        assert frozen['code_hashes'][name]==sha(HERE/name)
    for name in ['setup','probabilities','state_hash','fit']:
        assert ast_function(HERE/'training.py',name)==ast_function(OLD/'training.py',name)
    metrics_count=0
    for r in runs:
        rr=[p for p in preds if p['model']==r['model'] and p['fold']==r['fold'] and p['seed']==r['seed']]
        assert len(rr)==len({p['window_id'] for p in rr})==r['metrics']['windows']
        assert all(p['prediction']==int(p['probability']>=p['threshold']) and p['threshold']==r['threshold'] for p in rr)
        expected=independent([p['label'] for p in rr],[p['prediction'] for p in rr])
        for k,v in expected.items():
            assert np.allclose(v,r['metrics'][k],atol=1e-12,rtol=0)
        metrics_count+=len(rr)
    for r in read(out/'pooled_metrics.json'):
        rr=[p for p in preds if p['model']==r['model'] and p['seed']==r['seed']]
        assert len(rr)==558
        m=independent([p['label'] for p in rr],[p['prediction'] for p in rr])
        for k in m:assert np.allclose(m[k],r[k],atol=1e-12,rtol=0)
    for r in read(out/'per_subject.json'):
        rr=[p for p in preds if p['model']==r['model'] and p['seed']==r['seed'] and p['subject']==r['subject']]
        y=np.array([p['label'] for p in rr]);p=np.array([p['prediction'] for p in rr]);cm=confusion_matrix(y,p,labels=[0,1])
        assert cm.tolist()==r['confusion_matrix']
        if len(set(y))==1:assert r['balanced_accuracy'] is None
        else:assert abs(balanced_accuracy_score(y,p)-r['balanced_accuracy'])<1e-12
    # Verify every saved inner model provenance and train-only normalizer/weights.
    selection=read(out/'selected_configurations.json');inner_count=0
    for fold in read(out/'splits.json'):
        best=[]
        for inner in fold['inner']:
            prefix=out/'selection'/f"fold{fold['fold']}_E30_inner{inner['inner']}_seed11"
            info=read(prefix.with_suffix('.json'));assert info['fit_indices']==inner['train'] and info['validation_indices']==inner['validation']
            assert set(info['fit_subjects'])==set(inner['train_subjects']) and not set(info['fit_subjects'])&set(inner['validation_subjects'])
            actual=d.fit_normalizer(np.asarray(inner['train']),'E30')
            assert actual==info['normalizer']
            history=read(prefix.with_name(prefix.name+'_history.json'))
            rank=lambda r:(r['validation']['balanced_accuracy'],r['validation']['macro_f1'])
            chosen=max(history,key=rank);assert info['epoch']==chosen['epoch']
            payload=torch.load(prefix.with_suffix('.pt'),weights_only=False,map_location='cpu');m=CameraScreening();m.load_state_dict(payload['state_dict'])
            pp=probabilities(m,d,inner['validation'],'E30',info['normalizer'])
            assert np.max(np.abs(pp-np.array(info['validation_probabilities'])))<1e-6
            best.append(info['epoch']);inner_count+=1
        conf=next(c for c in selection if c['fold']==fold['fold']);assert conf['refit_epochs']==int(np.floor(np.median(best)+.5))
        oof=[]
        with (out/'selection'/f"fold{fold['fold']}_E30_oof.csv").open(encoding='utf-8-sig',newline='') as f:oof=list(csv.DictReader(f))
        y=np.array([int(r['label']) for r in oof]);prob=np.array([float(r['probability']) for r in oof]);options=[]
        for th in CFG['threshold_grid']:
            p=prob>=th;options.append(((balanced_accuracy_score(y,p),f1_score(y,p,average='macro'),-abs(th-.5),-th),th))
        assert max(options)[1]==conf['threshold']
    # Replay all NEW and REUSED test models on exactly the corresponding external people/windows.
    olddata=load_old('data');olddata.CFG=read(OLD/'protocol.json');od=olddata.Dataset(SOURCE)
    oldnet=load_old('networks');oldnet.CFG=read(OLD/'protocol.json')
    stats,_=od.statistics();replays=[]
    for fold in read(out/'splits.json'):
        te=np.array(fold['test']);dev=np.array(fold['development']);fid=fold['fold']
        for mode in ['E30','G30','I30','logistic']:
            norm_expected=(d if mode=='E30' else od).fit_normalizer(dev,mode) if mode!='logistic' else None
            for seed in ([0] if mode=='logistic' else CFG['evaluation_seeds']):
                source=out if mode=='E30' else SOURCE;prefix=source/'evaluation'/f'fold{fid}_{mode}_seed{seed}'
                rr=read(prefix.with_suffix('.predictions.json'));info=read(prefix.with_suffix('.done.json'))['resources']
                assert set(info['fit_subjects'])==set(fold['development_subjects'])
                if mode=='logistic':
                    model=joblib.load(prefix.with_suffix('.joblib'));pp=model.predict_proba(stats[te])[:,1]
                    assert np.allclose(model[0].statistics_,np.nanmedian(stats[dev],axis=0),atol=1e-12,rtol=0)
                    filled=model[0].transform(stats[dev]);assert np.allclose(model[1].mean_,filled.mean(0),atol=1e-12,rtol=0)
                else:
                    for k in ['mean','std']:assert np.allclose(info['normalizer'][k],norm_expected[k],atol=1e-12,rtol=0)
                    assert info['normalizer']['fit_subjects']==norm_expected['fit_subjects']
                    payload=torch.load(prefix.with_suffix('.pt'),weights_only=False,map_location='cpu')
                    model=CameraScreening() if mode=='E30' else oldnet.CameraScreening(mode);model.load_state_dict(payload['state_dict']);model.eval()
                    if mode=='E30':pp=probabilities(model,d,te,mode,info['normalizer'])
                    else:
                        chunks=[]
                        with torch.inference_mode():
                            for ix in np.array_split(te,max(1,int(np.ceil(len(te)/32)))):
                                x,missing=od.batch(ix,mode,info['normalizer']);chunks.append(model(x,missing).softmax(-1)[:,1].numpy())
                        pp=np.concatenate(chunks)
                ids=[d.rows[i]['window_id'] for i in te];assert ids==[r['window_id'] for r in rr]
                diff=float(np.max(np.abs(pp-np.array([r['probability'] for r in rr]))));assert diff<1e-6
                replays.append(dict(model=mode,fold=fid,seed=seed,windows=len(te),max_probability_difference=diff))
    save(out/'checkpoint_replays.json',replays)
    # Independent grouped bootstrap from sklearn confusion matrices; all seeds share subject counts.
    weight=np.load(out/'bootstrap_subject_counts.npy');rng=np.random.default_rng(CFG['bootstrap']['seed'])
    expected=np.array([np.bincount(rng.integers(0,14,14),minlength=14) for _ in range(2000)])
    assert np.array_equal(weight,expected)
    cubes={}
    for mode in ['E30','G30','I30','logistic']:
        cub=[]
        for seed in CFG['evaluation_seeds']:
            ps=[]
            for person in range(1,15):
                rr=[p for p in preds if p['model']==mode and p['seed']==(0 if mode=='logistic' else seed) and p['subject']==person]
                ps.append(confusion_matrix([p['label'] for p in rr],[p['prediction'] for p in rr],labels=[0,1]))
            cub.append(ps)
        cubes[mode]=np.array(cub)
    def stats_cm(cm):
        tn,fp,fn,tp=cm[...,0,0],cm[...,0,1],cm[...,1,0],cm[...,1,1]
        with np.errstate(divide='ignore',invalid='ignore'):
            ba=.5*(tn/(tn+fp)+tp/(tp+fn));f1=.5*(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn))
        return ba,f1
    for row in read(out/'paired_comparisons.json'):
        a,b=row['first'],row['second'];ac=np.einsum('bp,spij->bsij',weight,cubes[a]);bc=np.einsum('bp,spij->bsij',weight,cubes[b])
        aa,af=stats_cm(ac);bb,bf=stats_cm(bc);valid=np.isfinite(aa).all(1)&np.isfinite(bb).all(1)
        assert row['bootstrap_valid']==int(valid.sum())
        assert np.allclose(np.quantile((aa[valid]-bb[valid]).mean(1),[.025,.975]),row['bootstrap_CI95_BA'],atol=1e-12,rtol=0)
        assert np.allclose(np.quantile((af[valid]-bf[valid]).mean(1),[.025,.975]),row['bootstrap_CI95_macro_f1'],atol=1e-12,rtol=0)
        point=(stats_cm(cubes[a].sum(1))[0]-stats_cm(cubes[b].sum(1))[0]).mean()
        assert abs(point-row['delta_pooled_BA'])<1e-12
    # Content hashes and metadata: check every protected old path, never modify it.
    protected=read(out/'protected_before.json');hashes=read(out/'protected_hashes.json');changed=[];missing=[];hashchanges=[]
    for rel,st in protected.items():
        p=ROOT/rel
        if not p.exists():missing.append(rel);continue
        s=p.stat()
        if dict(size=s.st_size,mtime_ns=s.st_mtime_ns)!=st:changed.append(rel)
    for rel,digest in hashes.items():
        if not (ROOT/rel).exists() or sha(ROOT/rel)!=digest:hashchanges.append(rel)
    preservation=dict(passed=not(changed or missing or hashchanges),metadata_files=len(protected),content_hash_files=len(hashes),
        modified_files=changed,missing_files=missing,content_changes=hashchanges,
        limitation='Large video/image/cache content not rehashed; size and mtime_ns checked. Environment and pycache excluded.')
    save(out/'preservation_check.json',preservation);assert preservation['passed']
    # Verify generated report values independently against predictions, then confirm all numeric rows are present.
    reportinfo=read(out/'report_path.json');report=ROOT/reportinfo['path'];content=report.read_text(encoding='utf-8');assert sha(report)==reportinfo['sha256']
    mainrows=[]
    for mode in ['E30','G30','logistic','I30']:
        mets=[]
        for seed in ([0] if mode=='logistic' else CFG['evaluation_seeds']):
            rr=[p for p in preds if p['model']==mode and p['seed']==seed];mets.append(independent([p['label'] for p in rr],[p['prediction'] for p in rr]))
        avg={k:np.mean([r[k] for r in mets]) for k in ['balanced_accuracy','macro_f1','high_recall','false_alarm_rate']}
        for k,v in avg.items():assert abs(v-summ['models'][mode]['pooled'][k]['mean'])<1e-12
        line=f"| {mode} | {100*avg['balanced_accuracy']:.1f} | {avg['macro_f1']:.3f} | {100*avg['high_recall']:.1f} | {100*avg['false_alarm_rate']:.1f} | {100*558/591:.1f} |"
        assert line in content;mainrows.append(line)
    for line in read(out/'report_numeric_rows.json'):assert line in content
    # Build inventories and placeholders so links to final verification artifacts can be checked before final write.
    save(out/'verification.json',dict(passed=False,status='checking_links'))
    created=lambda:[dict(path=p.relative_to(ROOT).as_posix(),size=p.stat().st_size) for p in sorted(HERE.rglob('*')) if p.is_file()]+[dict(path=report.relative_to(ROOT).as_posix(),size=report.stat().st_size)]
    save(out/'created_files.json',created())
    broken=[];linkcount=0
    for p in [report,HERE/'README.md']:
        for url in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if '://' in url or url.startswith('#'):continue
            path=unquote(url.split('#')[0]);linkcount+=1
            if not (p.parent/path).exists():broken.append(dict(file=str(p),link=url))
    assert not broken,broken
    result=dict(passed=True,time_utc=now(),new_external_runs=9,reused_external_runs=21,verified_prediction_rows=metrics_count,
        independent_metric_engine='sklearn.metrics',inner_models_verified=inner_count,
        checkpoint_replays=len(replays),max_checkpoint_probability_difference=max(r['max_probability_difference'] for r in replays),
        independent_bootstrap_comparisons=6000,bootstrap_unit='subject; sessions/windows and all paired seeds stay together',
        train_normalizers_recomputed=True,logistic_imputer_scaler_audited=True,report_main_rows_recomputed=True,
        report_numeric_rows_checked=len(read(out/'report_numeric_rows.json')),internal_links_checked=linkcount,broken_links=broken,
        original_metadata_files_checked=len(protected),original_content_hash_files_checked=len(hashes),preservation_passed=True,
        crop_and_selection_locked_before_evaluation=True,training_core_ast_matches_E0_E2=True,
        code_hashes={p.name:sha(p) for p in HERE.glob('*.py')},protocol_sha256=sha(HERE/'protocol.json'),seconds=time.perf_counter()-start)
    save(out/'verification.json',result);save(out/'created_files.json',created())
    print('verification_passed',result,flush=True)
