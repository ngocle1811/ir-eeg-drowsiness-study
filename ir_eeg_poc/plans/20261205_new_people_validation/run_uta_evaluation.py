"""Frozen-model cross-dataset UTA evaluation; known-alert enrollment condition.

All target feature extraction is performed before probabilities are locked and
labels are joined. This is exploratory external validation, not a KSS replay.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse, csv, hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,log_loss,confusion_matrix
from predict_features import predict
from uta_video_features import extract

TECHNICAL=[17,31,45]
EVALUATION=[s for s in range(1,22) if s!=17]


def worker(task):
    path,out,*settings=task
    device,batch_size,device_id=settings or ['cpu',1,0]
    if out.exists() and out.with_suffix('.json').exists():
        note=json.loads(out.with_suffix('.json').read_text())
        source=Path(__file__).with_name('uta_video_features.py')
        if note['code_sha256']!=hashlib.sha256(source.read_bytes()).hexdigest():raise ValueError('Changed extraction code')
        if note['features_sha256']!=hashlib.sha256(out.read_bytes()).hexdigest():raise ValueError('Changed feature file')
        runtime=Path(__file__).with_name('uta_gpu_runtime.py')
        if note.get('runtime_code_sha256')!=hashlib.sha256(runtime.read_bytes()).hexdigest():raise ValueError('Changed inference code')
        if note.get('device')!=device or note.get('batch_size')!=(1 if device=='cpu' else batch_size):
            raise ValueError('Changed extraction device/batch configuration')
        return note
    return extract(path,out,device=device,batch_size=batch_size,device_id=device_id)


def score(root,protocol):
    with (root/'predictions_locked.csv').open(encoding='utf-8') as f:
        pred=list(csv.DictReader(f))
    results={};probs={}
    subjects=sorted(set(int(r['session_key'].split('/')[0]) for r in pred))
    keys=sorted({r['session_key'] for r in pred},key=lambda k:tuple(map(int,k.split('/'))))
    y=np.array([int(k.split('/')[1]!='0') for k in keys]);people=np.array([int(k.split('/')[0]) for k in keys])
    for name in ['M0','M1','M2','M3']:
        values={r['session_key']:float(r['p_high']) for r in pred if r['model']==name}
        assert set(values)==set(keys);p=np.array([values[k] for k in keys]);decision=p>.5
        probs[name]=p
        results[name]=dict(balanced_accuracy=float(balanced_accuracy_score(y,decision)),
            confusion_low_high=confusion_matrix(y,decision,labels=[0,1]).tolist(),
            wrong_sessions=int(sum(decision!=y)),auc=float(roc_auc_score(y,p)),
            brier=float(np.mean((p-y)**2)),log_loss=float(log_loss(y,p)),
            recall_by_uta_label={c:float(np.mean(decision[np.array([k.split('/')[1]==c for k in keys])]==(c!='0')))
                                 for c in ['0','5','10']})
    rng=np.random.default_rng(0);draws=rng.choice(subjects,(5000,len(subjects)))
    weights=(draws[:,:,None]==people[None,None,:]).sum(1)
    def boot(p):return ((weights[:,y==0]@(p[y==0]<=.5))/weights[:,y==0].sum(1)+(weights[:,y==1]@(p[y==1]>.5))/weights[:,y==1].sum(1))/2
    contrasts=[]
    for a,b,kind in [('M1','M0','primary'),('M3','M2','secondary')]:
        sample=boot(probs[a])-boot(probs[b]);changes=[]
        for i,k in enumerate(keys):
            if (probs[a][i]>.5)!=(probs[b][i]>.5):
                changes.append(dict(key=k,target=int(y[i]),p_a=float(probs[a][i]),p_b=float(probs[b][i]),
                                    corrected=bool((probs[a][i]>.5)==y[i])))
        contrasts.append(dict(a=a,b=b,kind=kind,delta_percentage_points=100*(results[a]['balanced_accuracy']-results[b]['balanced_accuracy']),
                              ci95_percentage_points=(100*np.percentile(sample,[2.5,97.5])).tolist(),changes=changes))
    report=dict(status='complete',scope='Exploratory UTA transfer with known-alert enrollment, no UTA model fitting',
                evaluated_subjects=subjects,eligible_sessions=keys,metrics=results,comparisons=contrasts,
                label='UTA 0 vs 5+10; not numeric measured KSS',calibration=protocol['calibration'],
                pristine_test_claim=False,technical_subjects=TECHNICAL)
    (root/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('RESULT',json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--videos',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--role',choices=['technical','evaluation'],required=True)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--device-id',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--gpu-check',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.device=='cuda':
        if not a.gpu_check:raise ValueError('--gpu-check parity report is required for CUDA')
        check=json.loads(a.gpu_check.read_text())
        if not check.get('passed') or not check.get('gpu_tested') or check.get('technical_people')!=TECHNICAL:
            raise ValueError('GPU technical parity check did not pass')
        if check.get('batch_size')!=a.batch_size or check.get('device_id')!=a.device_id:
            raise ValueError('GPU device/batch differs from parity check')
        for field,name in [('feature_code_sha256','uta_video_features.py'),('runtime_code_sha256','uta_gpu_runtime.py'),
                           ('validator_code_sha256','validate_uta_gpu.py')]:
            if check.get(field)!=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest():
                raise ValueError('Code changed after GPU parity check')
        if check.get('model_sha256')!={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.models.glob('M*.json')}:
            raise ValueError('Models changed after GPU parity check')
    selected=TECHNICAL if a.role=='technical' else EVALUATION
    files=sorted(v for v in a.videos.rglob('*') if v.suffix.lower() in ['.mp4','.mov'] and v.parent.name.isdigit() and int(v.parent.name) in selected)
    by={s:{} for s in selected}
    for v in files:
        if v.stem not in ['0','5','10']:raise ValueError('Fragmented sessions require separate timeline adapter')
        s=int(v.parent.name)
        if v.stem in by[s]:raise ValueError('Duplicate UTA subject/class')
        by[s][v.stem]=v
    if any(set(v)!= {'0','5','10'} for v in by.values()):raise ValueError('Incomplete declared cohort')
    protocol=dict(version=1,role=a.role,subjects=selected,technical_subjects=TECHNICAL,
        target='0 vs 5+10, additionally report each original UTA class',
        calibration='Known-alert video 0: median first3 windows at [0,60],[30,90],[60,120], reused for all three sessions; chronology is not assumed. Alert reference required at deployment.',
        session_duration='first600s; full60s windows stride30; retain >=10 valid windows per video',
        quality='unchanged V2 >=50% face per window; all3 baseline windows required; person eligibility needs all3sessions',
        threshold=.5,tie_class=0,model_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.models.glob('M*.json')},
        execution=dict(device=a.device,device_id=a.device_id,batch_size=1 if a.device=='cpu' else a.batch_size,
                       gpu_check_sha256=hashlib.sha256(a.gpu_check.read_bytes()).hexdigest() if a.device=='cuda' else None),
        limitations=['New people relative to DROZY classifier training; prior UTA use in project prevents pristine-independent-test claim without full usage audit.',
                     'Known-alert baseline and sensor/task differ from DROZY. UTA targets are participant categories, not individual numeric KSS.'])
    marker=a.out/'protocol_locked.json'
    if marker.exists() and json.loads(marker.read_text())!=protocol:raise ValueError('Protocol changed; new OUT required')
    marker.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    tasks=[(v,a.out/'features'/str(int(v.parent.name))/(v.stem+'.npz'),a.device,a.batch_size,a.device_id) for v in files]
    failures=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures={pool.submit(worker,t):t for t in tasks}
        for fut in as_completed(futures):
            try:fut.result()
            except Exception as e:failures.append(dict(video=str(futures[fut][0]),error=str(e)))
    keys=[];means=[];exclusions=[];feature_names=None
    failed_videos={item['video'] for item in failures}
    for s,videos in by.items():
        try:
            if any(str(v) in failed_videos for v in videos.values()):
                raise ValueError('Extraction or cache verification failed; exclude entire person')
            matrices={}
            for label in ['0','5','10']:
                path=a.out/'features'/str(s)/(label+'.npz')
                with np.load(path,allow_pickle=False) as data:
                    if len(data['X'])<10:raise ValueError(f'{label}: fewer than10valid windows')
                    names=data['feature_names'].tolist()
                    if feature_names is None:feature_names=names
                    assert names==feature_names
                    matrices[label]=(data['X'],data['edges'])
            baseline_x,baseline_edges=matrices['0']
            expected=np.array([[0,60],[30,90],[60,120]])
            if not np.array_equal(baseline_edges[:3],expected):raise ValueError('Missing first3 alert baseline windows')
            baseline=np.median(baseline_x[:3],0)
            for label in ['0','5','10']:
                keys.append(f'{s}/{label}');means.append((matrices[label][0]-baseline).mean(0))
        except Exception as e:exclusions.append(dict(subject=s,error=str(e)))
    (a.out/'coverage.json').write_text(json.dumps(dict(expected_people=len(selected),expected_sessions=3*len(selected),
        eligible_people=len(keys)//3,eligible_sessions=len(keys),excluded_people=exclusions,extraction_failures=failures),indent=2),encoding='utf-8')
    if not keys:raise ValueError('No eligible people')
    feature_file=a.out/'enrolled_session_means.npz'
    if feature_file.exists():
        with np.load(feature_file,allow_pickle=False) as old:
            assert np.array_equal(old['session_key'],np.array(keys))
            assert np.array_equal(old['feature_names'],np.array(feature_names))
            assert np.array_equal(old['enrolled_session_mean'],np.array(means))
    else:np.savez(feature_file,session_key=np.array(keys),feature_names=np.array(feature_names),enrolled_session_mean=np.array(means))
    prediction_path=a.out/'predictions_locked.csv'
    if not prediction_path.exists():predict(a.models,feature_file,prediction_path)
    else:
        meta=json.loads(prediction_path.with_suffix('.manifest.json').read_text())
        if meta['feature_sha256']!=hashlib.sha256(feature_file.read_bytes()).hexdigest():raise ValueError('Feature inputs changed after predictions locked')
        if meta['predictions_sha256']!=hashlib.sha256(prediction_path.read_bytes()).hexdigest():raise ValueError('Predictions changed')
    if a.role=='evaluation':score(a.out,protocol)
    else:print('TECHNICAL_COMPLETE',len(keys),'sessions; no study metrics exported',flush=True)


if __name__=='__main__':main()
