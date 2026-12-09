"""Exploratory event forecasting against machine-derived targets."""
from __future__ import annotations
import json, csv, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/machine_event_forecast_20261207_run01'
OLD = ROOT / 'outputs/fullface_eeg_distill_v2_20261126_run01'
PLAN = ROOT / 'plans/20261207_webcam_eeg_next_stage'
SEED = 20261207
HISTORY = 10.0
HORIZON = 10.0
GAP = 0.20

def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))

def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def csvrows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def blocks(trace):
    t, p, status = (trace[k] for k in ('source_s','p_closed_pair','status_code'))
    valid = (status == 0) & np.isfinite(p) & (p >= 0) & (p <= 1)
    valid &= np.isfinite(trace['p_closed_36']) & np.isfinite(trace['p_closed_42'])
    ids = np.flatnonzero(valid)
    if not len(ids):
        return []
    breaks = (np.diff(ids) != 1) | (np.diff(t[ids]) > GAP+1e-9)
    breaks |= np.diff(trace['frame_index'][ids]) != int(trace['stride'])
    return np.split(ids, np.flatnonzero(breaks)+1)

def events_from_trace(key, trace):
    t, p = trace['source_s'], trace['p_closed_pair']
    out = []
    for block in blocks(trace):
        ids = block[p[block] >= .20]
        if not len(ids):
            continue
        for seq in np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1):
            a,b = int(seq[0]),int(seq[-1])
            duration = float(t[b]-t[a])
            if len(seq)<2 or duration < .12-1e-9 or p[seq].max()<.35:
                continue
            out.append(dict(id=f'{key}-E{len(out)+1:04d}',session=key,
                subject=int(key.split('-')[0]),start_s=float(t[a]),end_s=float(t[b]),
                duration_s=duration,complete=bool(a>block[0] and b<block[-1]),
                onset_bracket_s=[float(t[a-1]),float(t[a])] if a>block[0] else None,
                source='machine_rule',human_label=None,human_boundaries_confirmed=False))
    return out

def eye_features(trace, t):
    times=trace['source_s']
    lo,hi=np.searchsorted(times,[t-HISTORY,t],side='left')
    if hi-lo<2 or times[lo]>t-HISTORY+GAP or times[hi-1]<t-GAP:
        return None
    ids=np.arange(lo,hi)
    p=trace['p_closed_pair'][ids]
    if np.any(trace['status_code'][ids]!=0) or not np.isfinite(p).all():
        return None
    if np.any(np.diff(times[ids])>GAP+1e-9) or np.any(np.diff(trace['frame_index'][ids])!=int(trace['stride'])):
        return None
    recent=times[ids]>=t-2
    p36,p42=trace['p_closed_36'][ids],trace['p_closed_42'][ids]
    values=[p.mean(),p.std(),np.quantile(p,.9),p.max(),np.mean(p>=.2),
        np.mean(p>=.35),p[recent].mean(),p[~recent].mean(),
        p[recent].mean()-p[~recent].mean(),p[-1],p36.mean(),p42.mean(),
        np.abs(p36-p42).mean()]
    return np.asarray(values) if np.isfinite(values).all() else None

def signal_features(x, eeg=True):
    from scipy.signal import welch
    bands=[(1,4),(4,8),(8,10),(10,13),(13,20),(20,30)] if eeg else [(0.3,1.5),(1.5,8),(8,15)]
    f,p=welch(x.astype(float),fs=128,nperseg=512,noverlap=256,axis=-1)
    power=np.stack([p[:,(f>=a)&(f<b)].sum(axis=-1)*(f[1]-f[0]) for a,b in bands],axis=-1)
    return np.log(power+1e-6).reshape(-1)

def target_rows(rows, events, minimum=1.0):
    by={}
    for e in events:
        by.setdefault(e['session'],[]).append(e)
    y=np.full(len(rows),-2,dtype=int)
    negative=np.zeros(len(rows),dtype=bool)
    for i,r in enumerate(rows):
        if not r['future_observed']:
            continue
        t=r['t_s']; es=by.get(r['session'],[])
        if any(not e['complete'] and e['start_s']-10 <= t <= e['end_s'] for e in es):
            continue
        long=[e for e in es if e['complete'] and e['duration_s']>=minimum-1e-9]
        if any(e['start_s']<=t<=e['end_s'] for e in long):
            y[i]=-1
            continue
        y[i]=int(any(0<e['start_s']-t<=10 for e in long))
        negative[i]=y[i]==0 and not any(e['start_s']-10<=t<=e['end_s']+10 for e in long)
    return y,negative

def load_waves():
    manifest=ROOT/'outputs/v3_2_pc_first_20261128/v2_ref_snapshot/sample_manifest_v2.csv'
    table={r['sample_id']:r for r in csvrows(manifest)}
    path=OLD/'p3_eeg_teacher/drozy_m1a_eeg_psg_v2.npz'
    with np.load(path,allow_pickle=False) as z:
        keys=z['keys']; ids=z['sample_ids']; eeg=z['X_eeg_raw']; eog=z['X_eog_raw']
    waves={}; offsets={}; overlaps=0
    for key in sorted(set(keys)):
        assert int(key.split('-')[0]) in range(2,15)
        these=[table[sid] for sid,k in zip(ids,keys) if k==key]
        off=float(these[0]['cam_offset_ms'])/1000
        offsets[str(key)]=off
        n=int((max(float(r['input_end_s']) for r in these)+off)*128)+2
        waves[str(key)]=np.full((7,n),np.nan,dtype=np.float32)
    for i,(sid,key) in enumerate(zip(ids,keys)):
        r=table[sid]; arr=waves[str(key)]; off=offsets[str(key)]
        assert r['eligible_joint_eeg_mode0']=='True'
        for half in (0,1):
            end=int(np.floor((float(r['input_end_s'])-30*(1-half)+off)*128))
            start=end-3840
            assert start>=0
            x=np.concatenate([eeg[i,half].transpose(1,0,2).reshape(5,-1),eog[i,half].transpose(1,0,2).reshape(2,-1)])
            if r['eligible_joint_psg_mode0']!='True':
                x[5:]=np.nan
            prev=arr[:,start:end]
            common=np.isfinite(prev)&np.isfinite(x)
            if common.any():
                assert np.array_equal(prev[common],x[common])
                overlaps+=int(common.sum())
            keep=np.isfinite(x)
            prev[keep]=x[keep]
    return waves,offsets,{'overlap_samples_checked':overlaps,'sources':[str(path),str(manifest)]}
