"""Pair frozen causal camera features and past physiological sources."""
from common import *
import csv
from scipy.signal import butter,sosfilt,find_peaks
import pyedflib
PVT=POC/'outputs/brow_mouth_eye_forecast_20261206_run01'
ROLL=POC/'outputs/kss_rolling_runtime_20261209_run01'
TEACHERS=['CAMERA','EEG','EOG','PVT','EMG','ECG','ECG_QUALITY','KSS','NUISANCE','EEG_PVT','CAM_EEG','EEG_EOG_EMG']

def ecg(q):
    q=q-np.median(q);pol=1 if np.quantile(q,.995)>=-np.quantile(q,.005) else -1
    q=q*pol;amp=np.quantile(q,.995)
    peaks=find_peaks(q,distance=38,height=.45*amp,prominence=max(.4*amp,1e-9))[0] if amp>1e-6 else np.array([])
    rr=np.diff(peaks)/128;valid=(rr>=.3)&(rr<=2);quality=float(valid.mean()) if len(rr) else 0.
    if valid.sum()<6 or quality<.8:return np.array([0,0,0,0,0,quality,0.])
    good=rr[valid];pairs=valid[1:]&valid[:-1]
    rms=np.sqrt(np.mean(np.diff(rr)[pairs]**2)) if pairs.any() else 0.
    return np.array([60/np.median(good),good.std(),rms,np.quantile(good,.9)-np.quantile(good,.1),np.log(np.mean(q*q)+1e-6),quality,1.])

def main():
    out=OUT/'pvt';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'dataset.npz').exists()
    dump(out/'protocol.json',dict(status='locked_before_fit',target='mean RT >=450ms, >=3 valid stim>=t+30,response<t+60,RT>=100ms',
        history='trailing120s enrolled10 plus retained personal/initial-mouth references',grid_s=60,teachers=TEACHERS,
        student='same10 logistic C=.3',alpha=.25,teacher='LR C=.3; CAMERA exact historical LR+256 trees recipe',
        split='outer leave-person-out, inner3 person groups, teacher crossfit3 INSIDE each student scope',
        policy='inner OOF FPR<=.20; maximize recall, then specificity, then threshold',
        weights='equal class then equal people within each class; mean sample weight1',shuffle='one deterministic permutation within training scope; marginal preserved, no session matching',
        hypothesis='Can teacher information transfer into same camera10?',scope='exploratory development, fixed finite arms, no independent confirmation',
        agent_execution='three CLI launches rejected upstream before work; implemented by primary agent'))
    a=load(PVT/'dataset.npz');b=load(ROLL/'rolling_dataset.npz')
    c=load(POC/'outputs/recall_ba_20261206_run02/context_dataset.npz')
    e=load(POC/'outputs/eeg_teacher_external_20261206_run04/eeg_audit/aligned_past.npz')
    for k in ('sample_ids','subjects','keys','t','y'):
        np.testing.assert_array_equal(a[k],c[k]);np.testing.assert_array_equal(a[k],e[k])
    look={(str(k),int(t)):i for i,(k,t) in enumerate(zip(b['key'],b['t'])) if b['available'][i]}
    ix=np.array([i for i,(k,t) in enumerate(zip(a['keys'],a['t'])) if (str(k),int(t)) in look])
    ri=np.array([look[(str(a['keys'][i]),int(a['t'][i]))] for i in ix])
    d={k:a[k][ix] for k in ('y','subjects','keys','t','sample_ids','PVT')}
    d.update(X=b['x'][ri],cam_base=a['X1'][ix],cam_context=c['Xcontext40'][ix],EEG=e['EEG_no_fz_unipolar_log_power_24'][ix],EOG=e['EOG'][ix],KSS=b['kss'][ri,None])
    d['NUISANCE']=np.c_[d['t'],[int(k.split('-')[1]) for k in d['keys']]]
    d['current_y']=(d['PVT'][:,0]>=.450).astype(int)
    manifest=read(PVT/'sample_manifest.json')
    rt={}
    with (POC/'outputs/camera_eeg_target_study_20261125_run01/s0_dev_rt_events.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):rt.setdefault(r['key'],[]).append([float(r[x]) for x in ('stim_s','resp_s','local_rt')])
    for j,i in enumerate(ix):
        t=d['t'][j];v=np.array(rt[str(d['keys'][j])]);m=(v[:,0]>=t+30)&(v[:,1]<t+60)&(v[:,2]>=.1)
        assert m.sum()>=3 and int(v[m,2].mean()>=.450)==d['y'][j]
        assert manifest[i]['past_pvt_max_response_s']<t
    offsets={r['session']:r['offset_s'] for r in read(POC/'outputs/machine_event_forecast_20261207_run01/rows.json')}
    d['ECG']=np.zeros((len(ix),7));d['EMG']=np.zeros((len(ix),5));checks=[];sources={}
    for key in np.unique(d['keys']):
        path=POC/'data/DROZY/psg'/f'{key}.edf';sources[str(path)]=sha(path)
        with pyedflib.EdfReader(str(path)) as f:
            names=f.getSignalLabels();raw=np.stack([f.readSignal(names.index(k)) for k in ('ECG','EMG')])
            assert all(f.getSampleFrequency(names.index(k))==512 for k in ('ECG','EMG'))
        filters=[butter(4,band,fs=512,btype='bandpass',output='sos') for band in ([5,25],[20,45])]
        waves=[sosfilt(sos,q)[::4] for sos,q in zip(filters,raw)]
        for i in np.flatnonzero(d['keys']==key):
            end=int(np.floor((d['t'][i]+offsets[str(key)])*128));assert end>=7680 and end<=len(waves[0])
            d['ECG'][i]=ecg(waves[0][end-7680:end]);q=waves[1][end-1280:end]
            d['EMG'][i]=[np.log(np.mean(q*q)+1e-6),np.log(np.mean(np.abs(q))+1e-6),np.log(np.quantile(np.abs(q),.95)+1e-6),np.mean(np.diff(np.sign(q))!=0),float(q.std()>1e-6)]
        cut=int((120+offsets[str(key)])*512)
        for j in range(2):
            poison=raw[j].copy();poison[cut:]=12345
            np.testing.assert_array_equal(sosfilt(filters[j],poison)[:cut:4],waves[j][:len(range(0,cut,4))])
        checks.append(dict(key=str(key),cut_source_sample=cut,filter_future_poison=True))
        print('signals',key,flush=True)
    d['ECG_QUALITY']=d['ECG'][:,5:];d['EEG_PVT']=np.c_[d['EEG'],d['PVT']]
    d['CAM_EEG']=np.c_[d['X'],d['EEG']];d['EEG_EOG_EMG']=np.c_[d['EEG'],d['EOG'],d['EMG']]
    np.savez_compressed(out/'dataset.npz',**d)
    for p in [PVT/'dataset.npz',ROLL/'rolling_dataset.npz',ROLL/'data_checks.json',POC/'outputs/recall_ba_20261206_run02/context_dataset.npz',POC/'outputs/eeg_teacher_external_20261206_run04/eeg_audit/aligned_past.npz',Path(__file__)]:sources[str(p)]=sha(p)
    dump(out/'data_audit.json',dict(n=len(ix),positive=int(d['y'].sum()),people=np.unique(d['subjects']),sessions=len(np.unique(d['keys'])),
        at120=dict(n=int((d['t']==120).sum()),positive=int(d['y'][d['t']==120].sum())),raw_label_rechecks=len(ix),filter_checks=checks,
        ecg_usable=int(d['ECG'][:,-1].sum()),ecg_limit='R-peak heuristic not externally beat-validated; quality-only control required',
        sources=sources,excluded_original_ids=a['sample_ids'][~np.isin(np.arange(len(a['y'])),ix)],dataset_sha=sha(out/'dataset.npz')))
if __name__=='__main__':main()
