"""Second development experiment: root causes and causal teacher probes."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'machine_event_forecast'))
import core as old
from evaluate import make_context, alarm_metrics, choose_threshold
ROOT = old.ROOT
PREV = old.RUN
RUN = ROOT/'outputs/machine_event_forecast_20261207_run02'
RUN.mkdir(parents=True, exist_ok=True)
read, write, digest = old.read, old.write, old.digest
SEED = 20261207

def dataset():
    rows=read(PREV/'rows.json'); events=read(PREV/'machine_events.json')
    with np.load(PREV/'features.npz',allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    return rows, events, data

def past_summary(x, session, times):
    """Summarize only current/past 10-second inputs: up to 70 s raw history."""
    out=[]
    for i,(key,t) in enumerate(zip(session,times)):
        parts=[x[i]]
        for seconds in (20,60):
            ix=np.flatnonzero((session==key)&(times<t)&(times>=t-seconds))
            avg=x[ix].mean(axis=0) if len(ix) else x[i]
            sd=x[ix].std(axis=0) if len(ix)>1 else np.zeros(x.shape[1])
            parts.extend([avg,x[i]-avg,sd,np.array([len(ix)/seconds])])
        out.append(np.concatenate(parts))
    return np.asarray(out)
