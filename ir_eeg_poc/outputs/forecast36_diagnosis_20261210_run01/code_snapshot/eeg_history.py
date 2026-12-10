from run import *
import pyedflib
from scipy import signal

BANDS=((1,4),(4,8),(8,10),(10,13),(13,20),(20,30))

def feature30(wave,end):
    start=end-3840
    q=wave[:,max(0,start):end]
    if start<0: q=np.pad(q,((0,0),(-start,0)),mode='edge')
    assert q.shape==(4,3840)
    blocks=q.reshape(4,10,384).transpose(1,0,2).astype(np.float64)
    f,p=signal.welch(blocks,fs=128,nperseg=256,noverlap=128,axis=-1)
    power=np.stack([p[:,:,(f>=a)&(f<b)].sum(axis=-1)*(f[1]-f[0]) for a,b in BANDS],axis=-1)
    return np.log(power+1e-6).mean(axis=0).reshape(-1).astype(np.float32)

def prepare_history():
    d=load(OUT/'common217.npz')
    sync_path=POC/'outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv'
    with sync_path.open(encoding='utf-8-sig') as handle:
        sync={r['key']:r for r in csv.DictReader(handle)}
    filters=np.vstack([signal.butter(4,1,fs=512,btype='highpass',output='sos'),
                       signal.butter(8,45,fs=512,btype='lowpass',output='sos')])
    all_blocks=np.empty((len(d['y']),4,24),np.float32)
    checks=[];sources={};max_error=0.
    for key in np.unique(d['keys']):
        path=POC/'data/DROZY/psg'/(str(key)+'.edf');sources[str(path)]=sha(path)
        with pyedflib.EdfReader(str(path)) as reader:
            names=reader.getSignalLabels()
            raw=np.stack([reader.readSignal(names.index(ch)) for ch in ('Cz','C3','C4','Pz')])
            assert all(reader.getSampleFrequency(names.index(ch))==512 for ch in ('Cz','C3','C4','Pz'))
        wave=signal.sosfilt(filters,raw,axis=-1)[:,::4].astype(np.float32)
        offset=float(sync[str(key)]['cam_med_ms'])/1000
        ids=np.flatnonzero(d['keys']==key)
        for i in ids:
            end=int(np.floor((float(d['t'][i])+offset)*128))
            for j in range(4): all_blocks[i,j]=feature30(wave,end-(3-j)*3840)
            np.testing.assert_array_equal(all_blocks[i,-1],d['EEG'][i])
        cut=int(np.floor((float(d['t'][ids[0]])+offset)*128))*4
        poisoned=raw.copy();poisoned[:,cut:]=1e8
        altered=signal.sosfilt(filters,poisoned,axis=-1)[:,::4].astype(np.float32)
        np.testing.assert_array_equal(wave[:,:cut//4],altered[:,:cut//4])
        checks.append(dict(key=str(key),future_poison_pass=True,rows=len(ids),max_initial_pad_samples=2))
        print('EEG120 prepared',key,flush=True)
    d['EEG120_MEAN']=all_blocks.mean(axis=1);d['EEG120_ORDER']=all_blocks.reshape(len(d['y']),96)
    np.savez_compressed(OUT/'eeg_history_dataset.npz',**d)
    dump(OUT/'eeg_history_preparation.json',dict(checks=checks,original_30s_exact_replays=len(d['y']),sources=sources,
        recipe='Four ordered 30s blocks, each 24 no-explicit-Fz log powers; pooled24 and ordered96.',
        boundary='At t120, repeat 1-2 first samples at 128Hz if shifted source start is slightly negative; no future samples used.'))
    return d

def main(workers):
    arms=[a for a in registry() if a['name'] in ('CAM36_LR','TRUE_EEG_LR_0.25')]
    for teacher in ('EEG120_MEAN','EEG120_ORDER','EEG120_TREE'):
        for mode in ('true','shuffle'):
            arms.append(dict(name=mode.upper()+'_'+teacher+'_LR_0.25',model='LR',feature='X36',
                             teacher=teacher,alpha=.25,mode=mode))
    dump(OUT/'eeg_history_protocol.json',dict(before_history_fits=True,arms=arms,
        rationale='Test whether 30s versus 120s history explains weak EEG teacher; same causal signal recipe and people.',
        amendment='Added after main diagnostics, exploratory. All results reported, no test-based selection.'))
    d=load(OUT/'eeg_history_dataset.npz') if (OUT/'eeg_history_dataset.npz').exists() else prepare_history()
    run_group('eeg_history',d,arms,workers)
    from analyze import analyze_group
    analyze_group(OUT/'eeg_history')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4)
    main(p.parse_args().workers)
