"""Technical-only CPU/GPU parity and wall-time gate before target scoring."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import expit
from uta_gpu_runtime import pfld_session,run_batch,sha
from uta_video_features import extract,V2

TECHNICAL=[17,31,45]


def compare(cpu,gpu,models):
    with np.load(cpu.with_name(cpu.stem+'.landmarks.npz')) as a,np.load(gpu.with_name(gpu.stem+'.landmarks.npz')) as b:
        for name in ['t','frame','face','box']:
            if not np.array_equal(a[name],b[name],equal_nan=True):raise ValueError(f'Changed {name}')
        error=float(np.nanmax(abs(a['pts']-b['pts'])))
        if error>.05:raise ValueError(f'Landmark drift {error}px exceeds0.05px')
    with np.load(cpu) as a,np.load(gpu) as b:
        if not np.array_equal(a['edges'],b['edges']):raise ValueError('Changed valid windows')
        if not np.array_equal(a['feature_names'],b['feature_names']):raise ValueError('Changed feature order')
        if len(a['X'])<3:raise ValueError('First120seconds need3valid windows')
        names=a['feature_names'].tolist();xa=a['X'];xb=b['X']
        details=[]
        for path in sorted(models.glob('M[0-3].json')):
            m=json.loads(path.read_text());cols=[names.index(n) for n in m['input_features']]
            normalized_error=float(np.max(abs((xa[:,cols]-xb[:,cols])/m['scale'])))
            aa=(xa-np.median(xa[:3],0)).mean(0)[cols]
            bb=(xb-np.median(xb[:3],0)).mean(0)[cols]
            def probability(x):return float(expit(((x-m['mean'])/m['scale'])@np.array(m['coef'])[0]+m['intercept'][0]))
            pa,pb=probability(aa),probability(bb)
            if normalized_error>.02 or abs(pa-pb)>.002 or (pa>.5)!=(pb>.5):
                raise ValueError(f'{path.stem}: GPU parity gate failed')
            details.append(dict(model=path.stem,max_error_in_training_std=normalized_error,probability_error=abs(pa-pb),decision_unchanged=True))
    return dict(max_landmark_error_px=error,models=details)


def main():
    p=argparse.ArgumentParser();p.add_argument('--videos',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=32);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    report=dict(passed=False,gpu_tested=False,technical_people=TECHNICAL,seconds_per_video=120,
                no_target_accuracy_used=True,batch_size=a.batch_size,device_id=0,records=[])
    try:
        session=pfld_session(V2/'models/pfld_pruned16.onnx','cuda',profile=True)
        run_batch(session,list(np.random.default_rng(7).random((a.batch_size,3,112,112),dtype=np.float32)))
        profile=Path(session.end_profiling());events=json.loads(profile.read_text())
        cuda_nodes=[e for e in events if e.get('args',{}).get('provider')=='CUDAExecutionProvider']
        if not cuda_nodes:raise RuntimeError('No actual CUDA kernels recorded')
        report.update(gpu_tested=True,cuda_kernel_events=len(cuda_nodes),providers=session.get_providers())
        profile.replace(a.out/'cuda_kernel_profile.json');del session
        for subject in TECHNICAL:
            matches=[v for v in a.videos.rglob('*') if v.suffix.lower() in ['.mp4','.mov']
                     and v.parent.name.isdigit() and int(v.parent.name)==subject and v.stem=='0']
            if len(matches)!=1:raise ValueError(f'Missing/duplicate technical video{subject}/0')
            notes={};paths={}
            for device in ['cpu','cuda']:
                paths[device]=a.out/device/str(subject)/'0.npz'
                notes[device]=extract(matches[0],paths[device],120,device,a.batch_size)
            parity=compare(paths['cpu'],paths['cuda'],a.models)
            report['records'].append(dict(subject=subject,parity=parity,
                cpu_seconds=notes['cpu']['seconds'],gpu_seconds=notes['cuda']['seconds']))
        cpu=sum(r['cpu_seconds'] for r in report['records']);gpu=sum(r['gpu_seconds'] for r in report['records'])
        report.update(passed=True,total_cpu_seconds=cpu,total_gpu_seconds=gpu,measured_speedup=cpu/gpu,
            model_sha256={p.name:sha(p) for p in a.models.glob('M*.json')},
            feature_code_sha256=sha(Path(__file__).with_name('uta_video_features.py')),
            runtime_code_sha256=sha(Path(__file__).with_name('uta_gpu_runtime.py')),
            validator_code_sha256=sha(__file__),
            note='CPU decode and YuNet retained; GPU batches PFLD. Speed measured on3technical clips, not a fullcohort promise.')
    except Exception as exc:
        report['error']=str(exc);raise
    finally:
        (a.out/'gpu_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('GPU_VALIDATION',json.dumps(report),flush=True)


if __name__=='__main__':main()
