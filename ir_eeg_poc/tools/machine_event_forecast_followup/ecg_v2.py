from common import *
from scipy.signal import butter,sosfilt,find_peaks
import pyedflib

def peaks_v2(x):
    x=x-np.median(x)
    polarity=1 if np.quantile(x,.995)>=-np.quantile(x,.005) else -1
    oriented=x*polarity
    amplitude=np.quantile(oriented,.995)
    if amplitude<1e-6:return np.array([],int)
    peaks,_=find_peaks(oriented,distance=38,height=.45*amplitude,prominence=.4*amplitude)
    return peaks

def ecg_v2(x):
    peaks=peaks_v2(x);rr=np.diff(peaks)/128
    valid=(rr>=.3)&(rr<=2);quality=float(valid.mean()) if len(rr) else 0.
    if valid.sum()<6 or quality<.8:return np.array([0,0,0,0,0,quality,0.])
    good=rr[valid];pair=valid[1:]&valid[:-1]
    rmssd=np.sqrt(np.mean(np.diff(rr)[pair]**2)) if pair.any() else 0
    return np.array([60/np.median(good),good.std(),rmssd,np.quantile(good,.9)-np.quantile(good,.1),
                     np.log(np.mean(x*x)+1e-6),quality,1.])

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows,events,d=dataset();x=np.zeros((len(rows),7));checks=[];plotted=0
    fig,axs=plt.subplots(3,1,figsize=(12,8),constrained_layout=True)
    sos=butter(4,[5,25],fs=512,btype='bandpass',output='sos')
    for key in sorted(set(d['session'])):
        with pyedflib.EdfReader(str(ROOT/'data/DROZY/psg'/f'{key}.edf')) as f:
            raw=f.readSignal(f.getSignalLabels().index('ECG'))
        wave=sosfilt(sos,raw)[::4]
        for i in np.flatnonzero(d['session']==key):
            end=rows[i]['eeg_end_exclusive']
            if end<=len(wave) and end>=7680:x[i]=ecg_v2(wave[end-7680:end])
        if key in ['2-2','7-3','14-3']:
            a=wave[90*128:150*128];p=peaks_v2(a);p=p[p>=50*128]
            ax=axs[plotted];plotted+=1;t=np.arange(1280)/128+140;q=a[-1280:]
            ax.plot(t,q,color='#197269',lw=.8);ax.scatter(p/128+90,a[p],c='#bc472d',s=22)
            ax.set_title(f'Phiên {key}: sửa chọn đỉnh cùng cực tính, ngưỡng theo 60 giây quá khứ')
            ax.set_ylabel('µV');ax.grid(alpha=.2)
        q=wave[90*128:150*128];p=peaks_v2(q)
        checks.append(dict(session=key,peaks_in_60s=len(p),rr_median_s=float(np.median(np.diff(p)/128)) if len(p)>1 else None))
    axs[-1].set_xlabel('Giây theo tín hiệu điện sinh lý gốc')
    fig.savefig(RUN/'ecg_visual_check_v2.png',dpi=150);plt.close(fig)
    with np.load(RUN/'features.npz',allow_pickle=False) as z:features={k:z[k] for k in z.files}
    features['ecg']=past_summary(x,d['session'],d['time'])
    features['fusion']=np.column_stack([features[k] for k in ('camera_long','eeg','eog','ecg','emg')])
    np.savez_compressed(RUN/'features_ecg_v2.npz',**features)
    valid=x[:,-1]==1
    write(RUN/'ecg_v2_audit.json',dict(reason='Visual QA found double-counted secondary peaks in initial absolute-peak heuristic. Initial ECG-dependent runs are provisional and superseded.',
        feature_file='features_ecg_v2.npz',usable_rows=int(valid.sum()),invalid_rows=int((~valid).sum()),
        heart_rate_quantiles_bpm=np.quantile(x[valid,0],[0,.05,.5,.95,1]).tolist(),spotchecks=checks,
        unchanged_features=['camera10','camera_long','eeg','eog','emg'],external_beat_validation=False))
    print(read(RUN/'ecg_v2_audit.json'))

if __name__=='__main__':main()
