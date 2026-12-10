from shared import *
import csv, itertools
import pyedflib
from scipy import signal
CHANNELS=['Cz','C3','C4','Pz']
BANDS=[(1,4),(4,8),(8,10),(10,13),(13,20),(20,30)]
PAIRS=list(itertools.combinations(range(4),2))

def filters():
    return np.vstack([signal.butter(4,1,fs=512,btype='highpass',output='sos'),
                      signal.butter(8,45,fs=512,btype='lowpass',output='sos')])

def ic_features(segment):
    x=np.asarray(segment,dtype=float)
    assert x.shape==(4,3840) and np.isfinite(x).all()
    settings=dict(fs=128,nperseg=256,noverlap=128,window='hann',detrend='constant')
    freq,psd=signal.welch(x,axis=-1,**settings)
    values=[]
    for a,b in PAIRS:
        f,cross=signal.csd(x[a],x[b],**settings)
        assert np.array_equal(f,freq)
        denom=np.sqrt(psd[a]*psd[b])
        coher=np.divide(cross,denom,out=np.zeros_like(cross),where=denom>0)
        value=np.abs(coher.imag)
        assert np.max(value)<=1+1e-9
        values.extend(float(np.mean(value[(freq>=lo)&(freq<hi)])) for lo,hi in BANDS)
    return np.asarray(values)

def power24(segment):
    x=segment.reshape(4,10,384).transpose(1,0,2).astype(float)
    freq,psd=signal.welch(x,fs=128,nperseg=256,noverlap=128,axis=-1)
    power=np.stack([psd[:,:,(freq>=a)&(freq<b)].sum(-1)*.5 for a,b in BANDS],axis=-1)
    return np.log(power+1e-6).mean(0).reshape(-1).astype(np.float32)

def window(fe,t,offset):
    end=int(np.floor((t+offset)*128)); start=end-3840
    assert start>=0 and end<=fe.shape[1]
    return fe[:,start:end]

def main():
    assert (OUT/'protocol.json').exists()
    if (OUT/'features.npz').exists(): raise RuntimeError('Features exist')
    d,_,_,_=B.load_inputs(); data=np.full((248,36),np.nan)
    path=POC/'outputs/v3_2_pc_first_20261128/v2_ref_snapshot/sample_manifest_v2.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    offsets={}
    for row in rows:
        if row['task']=='M1a_assess' and row['eligible_joint_eeg_mode0']=='True':
            k=row['key']; off=float(row['cam_offset_ms'])/1000
            if k in offsets: assert off==offsets[k]
            offsets[k]=off
    checks=[]; source={}; maxima=[]; sos=filters()
    for key in np.unique(d['keys']):
        path=POC/'data/DROZY/psg'/f'{key}.edf'
        assert sha(path)==read(OUT/'protected_before.json')[str(path)]
        with pyedflib.EdfReader(str(path)) as f:
            labels=f.getSignalLabels(); cols=[labels.index(c) for c in CHANNELS]
            assert all(f.getSampleFrequency(i)==512 for i in cols)
            raw=np.stack([f.readSignal(i) for i in cols])
        assert np.isfinite(raw).all()
        fe=signal.sosfilt(sos,raw,axis=-1)[:,::4].astype(np.float32)
        ix=np.flatnonzero(d['keys']==key); offset=offsets[key]
        for i in ix:
            seg=window(fe,d['t'][i],offset)
            p=power24(seg); expected=d['eeg24'][i]
            np.testing.assert_allclose(p,expected,atol=2e-6,rtol=0)
            maxima.append(float(np.max(np.abs(p-expected))))
            data[i]=ic_features(seg)
        for i in [ix[0],ix[-1]]:
            t=int(d['t'][i]); cut=int(np.floor((t+offset)*512))
            shorter=signal.sosfilt(sos,raw[:,:cut],axis=-1)[:,::4].astype(np.float32)
            changed=raw.copy(); changed[:,cut:]=12345
            poisoned=signal.sosfilt(sos,changed,axis=-1)[:,::4].astype(np.float32)
            for other in [shorter,poisoned]:
                np.testing.assert_array_equal(ic_features(window(other,t,offset)),data[i])
            checks.append(dict(key=key,t=t,truncation=True,future_poison=True))
        source[key]=dict(path=str(path),sha256=sha(path),offset_s=offset,
                        samples=len(ix),channels=CHANNELS,fs=512)
        print('FEATURES',key,len(ix),flush=True)
    assert np.isfinite(data).all()
    names=[f'abs_imag_coherency__{CHANNELS[a]}_{CHANNELS[b]}__{lo}_{hi}' for a,b in PAIRS for lo,hi in BANDS]
    np.savez_compressed(OUT/'features.npz',IC36=data,names=names,**{k:d[k] for k in B.IDENTITY})
    dump(OUT/'feature_audit.json',dict(status='passed',rows=248,power_replays=248,
        max_power_error=max(maxima),causal_checks=checks,sources=source,
        feature_sha=sha(OUT/'features.npz'),code_sha=sha(Path(__file__)),
        limitation='Phase-based association is not proof of neural coupling or removal of ocular/common-reference artifacts.'))

if __name__=='__main__': main()
