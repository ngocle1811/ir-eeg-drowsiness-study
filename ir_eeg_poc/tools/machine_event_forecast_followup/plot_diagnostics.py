from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter,sosfilt,find_peaks
import pyedflib

def main():
    fig,axes=plt.subplots(3,1,figsize=(12,8),constrained_layout=True)
    for ax,key in zip(axes,['2-2','7-3','14-3']):
        with pyedflib.EdfReader(str(ROOT/'data/DROZY/psg'/f'{key}.edf')) as f:
            raw=f.readSignal(f.getSignalLabels().index('ECG'))
        x=sosfilt(butter(4,[5,25],fs=512,btype='bandpass',output='sos'),raw)[::4]
        q=x[140*128:150*128];a=np.abs(q-np.median(q));mad=np.median(np.abs(a-np.median(a)))
        peaks,_=find_peaks(a,distance=38,prominence=max(2*mad,1e-6),height=max(np.quantile(a,.85),1e-6))
        t=np.arange(len(q))/128+140
        ax.plot(t,q,color='#197269',lw=.8);ax.scatter(t[peaks],q[peaks],s=22,c='#bc472d')
        ax.set_title(f'Phiên {key}: ECG đã lọc; dấu đỏ = đỉnh máy chọn trong đoạn minh họa')
        ax.set_ylabel('µV');ax.grid(alpha=.2)
    axes[-1].set_xlabel('Giây theo tín hiệu điện sinh lý gốc')
    fig.savefig(RUN/'ecg_visual_check.png',dpi=150)
    plt.close(fig)
    with np.load(RUN/'features.npz',allow_pickle=False) as z:
        x=z['ecg'][:,:7]
    quality=x[:,-1]==1
    write(RUN/'ecg_summary.json',dict(usable_rows=int(quality.sum()),total_rows=len(x),
        heart_rate_quantiles_bpm=np.quantile(x[quality,0],[0,.05,.5,.95,1]).tolist(),
        invalid_rows=int((~quality).sum()),notes='Visual spot-check and heuristic plausibility only; not validated beat annotations.'))

if __name__=='__main__':main()
