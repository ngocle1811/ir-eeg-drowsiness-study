from shared import *
import csv
import pyedflib
from scipy import signal

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'protocol.json').exists()
    meta=read(CAM/'extraction_manifest.json'); keys=[x['key'] for x in meta['results']]
    with (EEG/'eeg_audit/alignment.csv').open(encoding='utf-8-sig',newline='') as f: align=list(csv.DictReader(f))
    offsets={}
    for row in align:
        key=row['key']; off=float(row['cam_offset_ms'])/1000
        assert float(row['resp_p95_ms'])<=30 and float(row['resp_match_fraction'])>=.95
        assert abs(off)<=.03
        if key in offsets: assert offsets[key]==off
        offsets[key]=off
    paired=[k for k in keys if k in offsets]
    assert len(keys)==36 and len(paired)==29
    people=np.array([int(k.split('-')[0]) for k in paired])
    folds=folds_for(people); scopes,requested=B.make_scopes(folds)
    order=np.array([int(k.split('-')[1]) for k in paired])
    for allowed in requested: B.make_mapping(people,order,allowed)
    paths=[CAM/'extraction_manifest.json',CAM/'data_checks.json',EEG/'eeg_audit/alignment.csv',EEG/'eeg_audit/audit.json',
        POC/'data/DROZY/KSS.txt',POC/'tools/kss_causal_prefix/build_data.py',
        POC/'tools/kss_causal_prefix/run_extract.py',POC/'tools/kss_future_combination/common.py',
        K.ORIGINAL/'features.py',EEG/'past_distill/run_family_b.py',
        POC/'outputs/recall_ba_20261206_run02/code/threshold_rules.py']
    paths += [CAM/'raw'/f'{k}.npz' for k in keys]
    paths += [POC/'data/DROZY/psg'/f'{k}.edf' for k in paired]
    for item in meta['results']: assert sha(CAM/'raw'/f"{item['key']}.npz")==item['output_sha']
    dump(OUT/'protected_before.json',{str(p):sha(p) for p in paths})
    dump(OUT/'protocol.json',dict(date='2026-12-09',status='registered_before_new_features_and_results',
       hypothesis='A teacher with three EEG band ratios may help a cold-start 60-second camera KSS student.',
       endpoint='Pre-session self-reported KSS <=5 vs >=6; no true second-by-second KSS and no future-PVT endpoint.',
       cohort=dict(camera_sessions=keys,paired_sessions=paired,offsets=offsets,
           sync_rule='Reuse accepted original248 camera alignment and response p95<=30ms,match>=.95. Older November25 flag also required stimulus edges; do not relabel it as passed.',
           stricter_old_flag_false=sorted(set(r['key'] for r in align if r['nov25_joint_sync_ok']!='True')),
           exclusions=[dict(key=k,reason='Not in historical accepted joint-sync cohort; no guessed alignment') for k in keys if k not in paired]),
       camera='Nine Phong dynamic raw features; remove yawn_frac requiring mouth baseline. No personal enrollment. First window [0,60). Rolling [60,120),[120,180) use frozen first-window model and thresholds. Causal smoothing may retain earlier observed frames.',
       EEG='Cz,C3,C4,Pz; past [30,60), camera->EDF offsets from accepted audit; causal 1-45Hz at512Hz, decimate128Hz. Welch Hann256 overlap128. Median across four channels of log(delta/beta),log(theta/beta),log(alpha/beta); bands1-4,4-8,8-13,13-30Hz; +1e-12 denominator/numerator.',
       EOG='Matched 3-feature ocular control: log variance EOG-V, log variance EOG-H, absolute Pearson correlation; same past30seconds and filter.',
       teachers=TEACHERS,students=STUDENTS,models='All fixed logistic C=.3 float64, weights equal person/class then session; no hyperparameter search.',
       targets='Student .7 true KSS + .3 teacher out-of-person probability; SMOOTH .7y+.15. Each teacher ancestor excludes student validation and outer-heldout people.',
       thresholds='Primary maximum session-balanced accuracy selected on inner person-held-out predictions; fixed .5 diagnostic only.',
       primary='CAM_EEG3 student vs CAM teacher student, HARD, SMOOTH, CAM_SHUFFLE3; report CAM_EOG3 without neural-specific claim.',
       advance='Exploratory candidate only if primary sessionBA gain >=.05 vs HARD, no extra false negatives or false positives; no BA loss or extraFN vs CAM,SMOOTH,SHUFFLE; gain positive after dropping each single person; frozen rolling windows must not add FP vs HARD at the same time. Never external confirmation.',
       fit_budget=dict(teacher_scopes=len(requested),student_scopes=len(scopes),
           teachers=len(requested)*5,students=len(scopes)*6,all36_camera_only=len(keys)*0+14*4),
       limitations=['Historically exposed people','29 EEG-paired vs36 camera-only sessions','One bounded family only','No independent agents','Short-window state classification, not future-event lead time']))
    dump(OUT/'folds.json',dict(paired=folds))
    dump(OUT/'status.json',dict(status='running',stage='registered'))
    print('REGISTERED',len(requested)*5,'teacher fits;',len(scopes)*6,'student fits',flush=True)

def ratios(segment):
    freq,power=signal.welch(np.asarray(segment,dtype=float),fs=128,nperseg=256,noverlap=128,window='hann',detrend='constant',axis=-1)
    bands=[power[:,(freq>=a)&(freq<b)].sum(-1)*.5 for a,b in [(1,4),(4,8),(8,13),(13,30)]]
    return np.median(np.stack([np.log((v+1e-12)/(bands[3]+1e-12)) for v in bands[:3]],axis=1),axis=0)
def eye_features(x):
    var=np.var(x,axis=1)
    corr=np.corrcoef(x)[0,1] if np.all(var>0) else 0.
    return np.array([np.log(var[0]+1e-12),np.log(var[1]+1e-12),abs(corr)])
def camera(raw,end):
    S=K.series(raw,end); f=K.window(S,end-60,end,0)
    assert f is not None
    return np.array([f[n] for n in K.NAMES if n!='yawn_frac'])
def build():
    p=read(OUT/'protocol.json'); assert not (OUT/'data.npz').exists()
    keys=p['cohort']['camera_sessions']; paired=p['cohort']['paired_sessions']
    table=np.loadtxt(POC/'data/DROZY/KSS.txt',dtype=int)
    subjects=np.array([int(k.split('-')[0]) for k in keys]); order=np.array([int(k.split('-')[1]) for k in keys])
    kss=table[subjects-1,order-1]; assert np.all(kss>0)
    cam=np.empty((3,len(keys),9)); checks=[]
    for j,key in enumerate(keys):
        raw=load(CAM/'raw'/f'{key}.npz')
        for i,end in enumerate(TIMES):
            cam[i,j]=camera(raw,end)
            mask=raw['t']<end
            short={k:(v[mask] if v.ndim and len(v)==len(mask) else v) for k,v in raw.items()}
            poison={k:v.copy() for k,v in raw.items()}
            for k in ['pts','box','mar_pfld']: poison[k][~mask]=1e8
            poison['face'][~mask]=False
            np.testing.assert_array_equal(cam[i,j],camera(short,end))
            np.testing.assert_array_equal(cam[i,j],camera(poison,end))
            checks.append(dict(key=key,end=end,truncation=True,future_poison=True))
    eeg=[]; eog=[]; eeg_checks=[]; sos=np.vstack([
        signal.butter(4,1,fs=512,btype='highpass',output='sos'),
        signal.butter(8,45,fs=512,btype='lowpass',output='sos')])
    for key in paired:
        path=POC/'data/DROZY/psg'/f'{key}.edf'
        assert sha(path)==read(OUT/'protected_before.json')[str(path)]
        with pyedflib.EdfReader(str(path)) as f:
            labels=f.getSignalLabels(); cols=[labels.index(k) for k in ['Cz','C3','C4','Pz','EOG-V','EOG-H']]
            assert all(f.getSampleFrequency(c)==512 for c in cols)
            raw=np.stack([f.readSignal(c) for c in cols])
        off=p['cohort']['offsets'][key]; end=int(np.floor((60+off)*128)); start=end-3840
        cut=int(np.floor((60+off)*512))
        def extract(r):
            window=signal.sosfilt(sos,r,axis=-1)[:,::4][:,start:end]
            assert window.shape==(6,3840) and np.isfinite(window).all()
            return ratios(window[:4]),eye_features(window[4:])
        ev,ov=extract(raw); eeg.append(ev);eog.append(ov)
        poisoned=raw.copy();poisoned[:,cut:]=1e6
        for variant in [raw[:,:cut],poisoned]:
            a,b=extract(variant);np.testing.assert_array_equal(a,ev);np.testing.assert_array_equal(b,ov)
        eeg_checks.append(dict(key=key,cut_raw=cut,window_start=start,window_end=end,causal=True))
        print('FEATURES',key,flush=True)
    paired_idx=np.array([keys.index(k) for k in paired])
    np.savez_compressed(OUT/'data.npz',camera=cam,keys=keys,subjects=subjects,session_order=order,
        y=(kss>=6).astype(int),kss=kss,paired_index=paired_idx,eeg3=np.array(eeg),eog3=np.array(eog),
        feature_names=[n for n in K.NAMES if n!='yawn_frac'],times=TIMES)
    dump(OUT/'data_audit.json',dict(status='passed',camera_checks=checks,eeg_checks=eeg_checks,
        primary_n=len(paired),primary_positive=int((kss[paired_idx]>=6).sum()),
        all36_positive=int((kss>=6).sum()),data_sha=sha(OUT/'data.npz'),
        source_code={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}))
    print('DATA READY',len(paired),'paired;',int((kss[paired_idx]>=6).sum()),'high',flush=True)
if __name__=='__main__':
    if '--register' in sys.argv: register()
    elif '--build' in sys.argv: build()
    else: raise ValueError('Use --register or --build')
