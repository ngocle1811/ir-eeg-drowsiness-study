import hashlib
import os
import re
import time
from datetime import datetime

import joblib
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,f1_score

from data import Dataset
from networks import CameraScreening
from training import setup,probabilities
from utils import ROOT,HERE,CFG,read,save,csvsave,sha,metric


def verify(out):
    start=time.perf_counter();setup();d=Dataset(out)
    runs=read(out/'results.json');preds=read(out/'predictions.json');selected=read(out/'selected_configurations.json')
    splits=read(out/'splits.json');summary=read(out/'summary.json');q=read(out/'prepare_summary.json')
    facts=read(out/'report_facts.json');report_path=__import__('pathlib').Path(facts['report_path']);text=report_path.read_text(encoding='utf-8')
    assert len(runs)==42 and len(preds)==7812 and len(d.y)==q['common_windows']==558
    assert sum(d.y==0)==q['low_windows']==292 and sum(d.y==1)==q['high_windows']==266
    assert abs(q['coverage']-558/591)<1e-12
    assert read(out/'frozen_protocol.json')==CFG
    assert read(out/'selection_complete.json')['selection_sha256']==sha(out/'selected_configurations.json')
    assert read(out/'evaluation_started.json')['selection_sha256']==sha(out/'selected_configurations.json')
    assert datetime.fromisoformat(read(out/'selection_complete.json')['time_utc']) < datetime.fromisoformat(read(out/'evaluation_started.json')['time_utc'])
    byid={r['window_id']:i for i,r in enumerate(d.rows)}
    normalizers={};stats,_=d.statistics();replay=[]
    for run in runs:
        model,seed,fid=run['model'],run['seed'],run['fold']
        fold=next(f for f in splits if f['fold']==fid);tr=np.array(fold['development']);te=np.array(fold['test'])
        rr=[r for r in preds if r['model']==model and r['seed']==seed and r['fold']==fid]
        rr=sorted(rr,key=lambda r:byid[r['window_id']]);ix=np.array([byid[r['window_id']] for r in rr])
        assert np.array_equal(ix,te)
        y=np.array([r['label'] for r in rr]);p=np.array([r['prediction'] for r in rr]);prob=np.array([r['probability'] for r in rr])
        assert np.array_equal(y,d.y[te]) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
        assert np.array_equal(p,prob>=run['threshold'])
        # Independent library implementation, not the helper that generated the report.
        assert abs(balanced_accuracy_score(y,p)-run['metrics']['balanced_accuracy'])<1e-12
        assert abs(f1_score(y,p,average='macro',labels=[0,1],zero_division=0)-run['metrics']['macro_f1'])<1e-12
        assert confusion_matrix(y,p,labels=[0,1]).tolist()==run['metrics']['confusion_matrix']
        assert set(run['resources']['fit_subjects'])==set(fold['development_subjects'])
        prefix=out/'evaluation'/f'fold{fid}_{model}_seed{seed}'
        if model in ['I5','G5','I30','G30']:
            saved=torch.load(prefix.with_suffix('.pt'),weights_only=False,map_location='cpu')
            assert saved['config_sha256']==sha(HERE/'protocol.json')
            conf=next(r for r in selected if r['model']==model and r['fold']==fid)
            assert saved['info']['epoch']==conf['refit_epochs'] and run['threshold']==conf['threshold']
            assert saved['info']['fit_indices']==tr.tolist() and not saved['info']['validation_indices']
            key=(fid,model)
            if key not in normalizers:normalizers[key]=d.fit_normalizer(tr,model)
            norm=normalizers[key]
            assert np.allclose(norm['mean'],saved['info']['normalizer']['mean'],atol=1e-12,rtol=0)
            assert np.allclose(norm['std'],saved['info']['normalizer']['std'],atol=1e-12,rtol=0)
            net=CameraScreening(model);net.load_state_dict(saved['state_dict'])
            again=probabilities(net,d,te,model,norm)
        elif model=='logistic':
            net=joblib.load(prefix.with_suffix('.joblib'))
            assert np.allclose(net[1].mean_,stats[tr].mean(0),atol=1e-12,rtol=0)
            again=net.predict_proba(stats[te])[:,1]
        else:
            again=np.full(len(te),int(np.bincount(d.y[tr],minlength=2).argmax()))
        err=float(np.max(abs(again-prob)))
        assert err<1e-6
        replay.append(dict(model=model,seed=seed,fold=fid,windows=len(te),max_probability_difference=err))
    # Every inner held-out person was absent from that model's train fit.
    inner_checks=0
    for fold in splits:
        for inner in fold['inner']:
            for model in ['I5','G5','I30','G30']:
                info=read(out/'selection'/f"fold{fold['fold']}_{model}_inner{inner['inner']}_seed11.json")
                assert info['fit_indices']==inner['train'] and info['validation_indices']==inner['validation']
                assert set(info['normalizer']['fit_subjects'])==set(inner['train_subjects'])
                assert not set(info['normalizer']['fit_subjects'])&set(inner['validation_subjects'])
                assert not set(info['normalizer']['fit_subjects'])&set(fold['test_subjects'])
                inner_checks+=1
    # Initial weights are identical for 5s/30s within a modality and seed.
    init_checks=0
    for fid in range(3):
        for seed in CFG['evaluation_seeds']:
            for mode in ['I','G']:
                a=read(out/'evaluation'/f'fold{fid}_{mode}5_seed{seed}.json')
                b=read(out/'evaluation'/f'fold{fid}_{mode}30_seed{seed}.json')
                assert a['initial_state_sha256']==b['initial_state_sha256']
                init_checks+=1
    # Rebuild summary from independently re-evaluated prediction tables and check printed numeric rows.
    for model,v in summary['models'].items():
        rr=[r for r in runs if r['model']==model]
        for k in ['balanced_accuracy','macro_f1','high_recall','false_alarm_rate']:
            mean=float(np.mean([r['metrics'][k] for r in rr]));std=float(np.std([r['metrics'][k] for r in rr]))
            assert abs(mean-v['fold_seed'][k]['mean'])<1e-12 and abs(std-v['fold_seed'][k]['std'])<1e-12
            assert abs(mean-facts['models'][model][k])<1e-12
        met=v['fold_seed']
        printed=f'| {model} | {100*met["balanced_accuracy"]["mean"]:.1f} ± {100*met["balanced_accuracy"]["std"]:.1f} | {met["macro_f1"]["mean"]:.3f} | {100*met["high_recall"]["mean"]:.1f} | {100*met["false_alarm_rate"]["mean"]:.1f} | {100*q["coverage"]:.1f} |'
        assert printed in text
    pair=read(out/'paired_comparisons.json')
    # Independently resample the actual prediction rows, without grouped confusion tensors/einsum.
    prediction_arrays={}
    for name in ['I5','G5','I30','G30','logistic']:
        a=[]
        for seed in (CFG['evaluation_seeds'] if name!='logistic' else [0]):
            rr=sorted([r for r in preds if r['model']==name and r['seed']==seed],key=lambda r:byid[r['window_id']])
            a.append(np.array([r['prediction'] for r in rr]))
        prediction_arrays[name]=a if name!='logistic' else a*3
    rng=np.random.default_rng(CFG['bootstrap']['seed'])
    boot_indices=[]
    subjects=sorted(set(d.groups))
    for _ in range(CFG['bootstrap']['replicates']):
        people=rng.integers(0,len(subjects),len(subjects))
        boot_indices.append(np.concatenate([np.flatnonzero(d.groups==subjects[j]) for j in people]))
    for r in pair:
        a,b=r['first'],r['second']
        pa=summary['models'][a]['pooled']['balanced_accuracy']['mean'];pb=summary['models'][b]['pooled']['balanced_accuracy']['mean']
        assert abs(pa-pb-r['delta_pooled_BA'])<1e-12
        assert r['bootstrap_valid']+r['bootstrap_missing_class_skipped']==2000
        lo,hi=r['bootstrap_CI95_BA'];assert f'[{100*lo:+.1f}; {100*hi:+.1f}]' in text
        boot=[];boot_f1=[];skipped=0
        for ix in boot_indices:
            y=d.y[ix]
            if len(np.unique(y))<2:
                skipped+=1;continue
            ds=[];dfs=[]
            for pa,pb in zip(prediction_arrays[a],prediction_arrays[b]):
                ma=metric(y,pa[ix]);mb=metric(y,pb[ix])
                ds.append(ma['balanced_accuracy']-mb['balanced_accuracy'])
                dfs.append(ma['macro_f1']-mb['macro_f1'])
            boot.append(np.mean(ds));boot_f1.append(np.mean(dfs))
        assert skipped==r['bootstrap_missing_class_skipped']
        assert np.allclose(np.quantile(boot,[.025,.975]),r['bootstrap_CI95_BA'],atol=1e-12,rtol=0)
        assert np.allclose(np.quantile(boot_f1,[.025,.975]),r['bootstrap_CI95_macro_f1'],atol=1e-12,rtol=0)
    assert read(out/'E0_summary.json')['unique_test_windows']==461
    assert len(read(out/'E0_checkpoint_replay.json'))==6
    # Link checks include README, report, and image paths. Generated verification/manifest files are written below.
    save(out/'verification.json',dict(status='verification_in_progress'))
    save(out/'created_files.json',dict(status='manifest_in_progress'))
    broken=[];links=0
    for doc in [report_path,HERE/'README.md']:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            if target.startswith(('http:','https:','#')):continue
            target=target.split('#')[0]
            p=(doc.parent/target).resolve();links+=1
            if not p.exists():broken.append(dict(document=str(doc),target=target))
    assert not broken,broken
    # Protect every pre-existing file by size/mtime, with stronger content hashes for reports/code/checkpoints.
    before=read(out/'protected_before.json');changed=[];missing=[]
    for rel,info in before.items():
        p=ROOT/rel
        if not p.is_file():missing.append(rel);continue
        st=p.stat()
        if st.st_size!=info['size'] or st.st_mtime_ns!=info['mtime_ns']:changed.append(rel)
    hashes=read(out/'protected_hashes.json');hashchanges=[rel for rel,h in hashes.items() if sha(ROOT/rel)!=h]
    assert not changed and not missing and not hashchanges,(changed,missing,hashchanges)
    # The only post-selection training-source fix was replacing package metadata capture for OpenCV.
    frozen_code=read(out/'selection_complete.json')['code_hashes'];changed_source={}
    for name,oldhash in frozen_code.items():
        now=sha(HERE/name)
        if now!=oldhash:changed_source[name]=dict(before=oldhash,after=now)
    if 'training.py' in changed_source:
        source=(HERE/'training.py').read_text(encoding='utf-8')
        replacement="    packages={k:importlib.metadata.version(k) for k in ['numpy','torch','scipy','scikit-learn','joblib']}\n    import cv2\n    packages['cv2']=cv2.__version__"
        original="    packages={k:importlib.metadata.version(k) for k in ['numpy','torch','opencv-python','scipy','scikit-learn','joblib']}"
        reconstructed=source.replace(replacement,original)
        assert reconstructed!=source and hashlib.sha256(reconstructed.encode('utf-8')).hexdigest()==frozen_code['training.py']
    assert not set(changed_source)&{'data.py','networks.py','utils.py','historical.py','run.py'}
    created=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    created.append(dict(path=report_path.relative_to(ROOT).as_posix(),bytes=report_path.stat().st_size))
    save(out/'created_files.json',dict(created=created,modified_preexisting_files=[],
        note='All files under this dated experiment plus the new report. __pycache__ generated by Python is excluded. This manifest and verification file sizes may change when finalized.'))
    result=dict(passed=True,verified_outer_runs=len(runs),verified_prediction_rows=len(preds),
        independent_metric_engine='sklearn.metrics',checkpoint_replays=replay,
        max_checkpoint_replay_error=max(r['max_probability_difference'] for r in replay),
        verified_inner_training_partitions=inner_checks,identical_5s_30s_initializations_checked=init_checks,
        report_main_numeric_rows_match=True,paired_deltas_and_intervals_match=True,
        independently_recomputed_person_bootstrap_comparisons=5*2000,internal_links_checked=links,broken_links=broken,
        original_files_metadata_checked=len(before),original_files_content_hash_checked=len(hashes),
        modified_original_files=changed,missing_original_files=missing,content_hash_changes=hashchanges,
        post_selection_source_changes=changed_source,training_change_proven_environment_metadata_only=True,
        code_hashes={p.name:sha(p) for p in HERE.glob('*.py')},protocol_sha256=sha(HERE/'protocol.json'),
        seconds=time.perf_counter()-start)
    save(out/'verification.json',result)
    print('verification_passed',dict(runs=len(runs),predictions=len(preds),original_files=len(before),links=links,
                                     replay_max_error=result['max_checkpoint_replay_error'],seconds=result['seconds']),flush=True)
