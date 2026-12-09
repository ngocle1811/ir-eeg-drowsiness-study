from core import *
import pyedflib
from scipy.signal import butter,sosfilt

def main():
    path=ROOT/'data/DROZY/psg/2-1.edf'
    channels=['Fz','Cz','C3','C4','Pz','EOG-V','EOG-H']
    with pyedflib.EdfReader(str(path)) as f:
        labels=f.getSignalLabels()
        assert all(f.getSampleFrequency(labels.index(c))==512 for c in channels)
        raw=np.stack([f.readSignal(labels.index(c)) for c in channels])
    eeg_filter=np.vstack([butter(4,1,btype='highpass',fs=512,output='sos'),
        butter(8,45,btype='lowpass',fs=512,output='sos')])
    eog_filter=butter(4,[.25,15],btype='bandpass',fs=512,output='sos')
    cut=120*512
    errors=[]
    full=[]
    for x,sos in ((raw[:5],eeg_filter),(raw[5:],eog_filter)):
        a=sosfilt(sos,x,axis=-1)[:,::4].astype(np.float32)
        changed=x.copy(); changed[:,cut:]=5000
        b=sosfilt(sos,changed,axis=-1)[:,::4].astype(np.float32)
        errors.append(float(np.max(np.abs(a[:,:cut//4]-b[:,:cut//4]))))
        full.append(a)
    waves,offsets,_=load_waves()
    joined=np.concatenate(full)
    cached=waves['2-1']
    n=min(cached.shape[1],joined.shape[1])
    assert not np.isfinite(cached[:,n:]).any()
    mask=np.isfinite(cached[:,:n])
    difference=float(np.max(np.abs(cached[:,:n][mask]-joined[:,:n][mask])))
    report=dict(session='2-1',future_changed_after_source_eeg_s=120,
        causal_prefix_errors=errors,cache_reconstruction_max_error=difference,
        raw_source_sha256=digest(path),all_passed=max(errors)==0 and difference<1e-5,
        limitation='Checks this cached preprocessing and alignment on one session, not physical onset validity.')
    write(RUN/'wave_cache_verification.json',report)
    assert report['all_passed'],report
    print(json.dumps(report))

if __name__=='__main__':
    main()
