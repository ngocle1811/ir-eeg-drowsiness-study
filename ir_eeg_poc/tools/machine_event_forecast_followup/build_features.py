from common import *
from scipy.signal import butter, sosfilt, find_peaks
from scipy.special import logsumexp
import pyedflib

def ecg_features(x):
    a=np.abs(x-np.median(x))
    mad=np.median(np.abs(a-np.median(a)))
    peaks,_=find_peaks(a,distance=38,prominence=max(2*mad,1e-6),
                       height=max(np.quantile(a,.85),1e-6))
    rr=np.diff(peaks)/128
    valid=(rr>=.3)&(rr<=2)
    quality=float(valid.mean()) if len(rr) else 0.
    if valid.sum()<6 or quality<.8:
        return np.array([0,0,0,0,0,quality,0.])
    good=rr[valid]
    pair=valid[1:]&valid[:-1]
    rmssd=np.sqrt(np.mean(np.diff(rr)[pair]**2)) if pair.any() else 0
    return np.array([60/np.median(good),good.std(),rmssd,np.quantile(good,.9)-np.quantile(good,.1),
                     np.log(np.mean(x*x)+1e-6),quality,1.])

def main():
    rows,events,d=dataset(); n=len(rows)
    xecg=np.zeros((n,7)); xemg=np.zeros((n,5)); sources={}; checks=[]; quality={}
    ecg_filter=butter(4,[5,25],btype='bandpass',fs=512,output='sos')
    emg_filter=butter(4,[20,45],btype='bandpass',fs=512,output='sos')
    for key in sorted(set(d['session'])):
        path=ROOT/'data/DROZY/psg'/f'{key}.edf'; sources[str(path)]=digest(path)
        with pyedflib.EdfReader(str(path)) as f:
            labels=f.getSignalLabels()
            assert f.getSampleFrequency(labels.index('ECG'))==512
            assert f.getSampleFrequency(labels.index('EMG'))==512
            raw=np.stack([f.readSignal(labels.index(k)) for k in ('ECG','EMG')])
        a=sosfilt(ecg_filter,raw[0])[::4]
        b=sosfilt(emg_filter,raw[1])[::4]
        if len(checks)<3:
            cut=120*512; changed=raw.copy(); changed[:,cut:]=5000
            ac=sosfilt(ecg_filter,changed[0])[::4]
            bc=sosfilt(emg_filter,changed[1])[::4]
            err=max(float(np.max(np.abs(a[:cut//4]-ac[:cut//4]))),float(np.max(np.abs(b[:cut//4]-bc[:cut//4]))))
            assert err==0
            checks.append(dict(session=key,changed_after_s=120,causal_prefix_error=err))
        ix=np.flatnonzero(d['session']==key)
        for i in ix:
            end=rows[i]['eeg_end_exclusive']
            assert (end-1)/128-rows[i]['offset_s']<rows[i]['t_s']
            if end<=len(a) and end>=60*128:
                xecg[i]=ecg_features(a[end-60*128:end])
            if end<=len(b) and end>=10*128:
                q=b[end-10*128:end]
                if np.isfinite(q).all() and q.std()>1e-6:
                    xemg[i]=[np.log(np.mean(q*q)+1e-6),np.log(np.mean(np.abs(q))+1e-6),
                             np.log(np.quantile(np.abs(q),.95)+1e-6),np.mean(np.diff(np.sign(q))!=0),1]
        quality[key]=dict(rows=len(ix),ecg_usable=int(xecg[ix,-1].sum()),emg_usable=int(xemg[ix,-1].sum()))
        print('raw features',key,quality[key],flush=True)
    eeg=d['eeg'][:,6:].reshape(n,4,6)
    # Relative band composition removes overall amplitude; still not proof of neural origin.
    eeg=(eeg-logsumexp(eeg,axis=2,keepdims=True)).reshape(n,-1)
    eog=d['eog']
    features={'camera10':d['camera']}
    for name,x in [('camera_long',d['camera']),('eeg',eeg),('eog',eog),('ecg',xecg),('emg',xemg)]:
        features[name]=past_summary(x,d['session'],d['time'])
    features['fusion']=np.column_stack([features[k] for k in ('camera_long','eeg','eog','ecg','emg')])
    for x in features.values(): assert np.isfinite(x).all()
    # Prefix equality on actual rows, same sessions, including missing-input intervals.
    for key in sorted(set(d['session'])):
        ix=np.flatnonzero(d['session']==key); cut=ix[len(ix)//2]+1
        pre=past_summary(d['camera'][:cut],d['session'][:cut],d['time'][:cut])
        assert np.array_equal(pre[-1],features['camera_long'][cut-1])
    np.savez_compressed(RUN/'features.npz',**features)
    write(RUN/'feature_audit.json',dict(shapes={k:list(v.shape) for k,v in features.items()},
        raw_sources=sources,raw_prefix_checks=checks,feature_prefix_checks=len(set(d['session'])),
        quality=quality,raw_history_max_s=70,ecg_history_with_rolling_max_s=120,
        missing_history='available previous rows only, coverage indicators; no future fill',
        ecg_limit='Simple unvalidated R-peak heuristic; time-domain estimates only, not clinical HRV',
        eeg='Cz C3 C4 Pz, relative log bands, Fz excluded'))

if __name__=='__main__': main()
