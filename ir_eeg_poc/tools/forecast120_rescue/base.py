"""Shared causal feature access; preserve original research outputs."""
import sys, importlib.util
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'forecast120_research'))
from common import *
from camera import Cached
sys.stdout.reconfigure(encoding='utf-8')
OLD=POC/'outputs/forecast120_research_20261209_run01'
OUT=POC/'outputs/forecast120_label_rescue_20261209_run02'
spec=importlib.util.spec_from_file_location('machine_core',POC/'tools/machine_event_forecast/core.py')
MC=importlib.util.module_from_spec(spec);spec.loader.exec_module(MC)

class Features:
    def __init__(self):
        self.roll=POC/'outputs/kss_rolling_runtime_20261209_run01'
        self.refs=read(self.roll/'references.json');self.caches={};self.traces={}
        self.e=load(OLD/'events/dataset.npz');self.p=load(OLD/'pvt/dataset.npz')
        self.audit=[];self.hashes={}
    def cache(self,key):
        if key not in self.caches:
            path=self.roll/'raw'/f'{key}.npz'
            if not path.exists() or key.split('-')[0] not in self.refs:return None
            ref=self.refs[key.split('-')[0]]
            self.caches[key]=Cached(load(path),ref,key!=ref['key']);self.hashes[str(path)]=sha(path)
        return self.caches[key]
    def trace(self,key):
        if key not in self.traces:
            p=POC/'outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces'/f'{key}.npz'
            if not p.exists():return None
            self.traces[key]=load(p);self.hashes[str(p)]=sha(p)
        return self.traces[key]
    def vector(self,key,t):
        assert int(key.split('-')[0])!=1
        c=self.cache(key)
        if c is None:return None
        x=c.vector(t)
        if x is None:return None
        ordered=np.concatenate([c.windows[z]-np.asarray(c.ref['baseline']) for z in (t-60,t-30,t)])
        tr=self.trace(key);eye=MC.eye_features(tr,t) if tr is not None else None
        v=dict(X=x,CAM43=np.r_[ordered,eye if eye is not None else np.full(13,np.nan)],
               EYE=eye if eye is not None else np.full(13,np.nan),NUISANCE=np.array([t,float(key.split('-')[1])]))
        ii=np.flatnonzero((self.e['keys']==key)&(self.e['t']<=t)&(self.e['t']>=t-1.001))
        for name in ['EEG','EOG','EMG','ECG','PVT','PHYSIO']:
            v[name]=self.e[name][ii[-1]] if len(ii) else np.full(self.e[name].shape[1],np.nan)
        jj=np.flatnonzero(self.p['keys']==key)
        v['KSS']=self.p['KSS'][jj[0]] if len(jj) else np.array([np.nan])
        return v
    def verify(self,key,t):
        c=self.cache(key);c.verify(t)
        tr=self.trace(key)
        if tr is not None:
            cutoff=np.searchsorted(tr['source_s'],t)
            prefix={k:(v[:cutoff] if v.ndim==1 and len(v)==len(tr['source_s']) else v) for k,v in tr.items()}
            a=MC.eye_features(tr,t);b=MC.eye_features(prefix,t)
            assert (a is None)==(b is None)
            if a is not None:np.testing.assert_array_equal(a,b)
        self.audit.append(dict(key=key,t=float(t),prefix_and_camera_poison_checked=True))

def pack(rows,vectors,path):
    if not rows:
        dump(path.with_suffix('.json'),dict(status='no_eligible_rows'));return
    d={k:np.array([r[k] for r in rows]) for k in rows[0] if not isinstance(rows[0][k],(dict,list))}
    d.update({k:np.stack([v[k] for v in vectors]) for k in vectors[0]})
    np.savez_compressed(path,**d)
    dump(path.with_suffix('.json'),dict(rows=len(rows),people=np.unique(d['subjects']),positive_people=np.unique(d['subjects'][d['y']==1]),
        positive=int((d['y']==1).sum()),negative=int((d['y']==0).sum()),feature_dimensions={k:v.shape[1] for k,v in d.items() if v.ndim==2},
        metadata=rows))
