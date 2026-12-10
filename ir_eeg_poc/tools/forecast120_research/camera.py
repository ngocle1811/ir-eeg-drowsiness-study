"""Load exact camera functions without legacy import/output side effects."""
from common import *
import ast,runpy
from types import SimpleNamespace

def functions(path,names,namespace):
    parsed=ast.parse(path.read_text(encoding='utf-8'))
    nodes=[n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return SimpleNamespace(**namespace)

fpath=POC/'plans/20261203_phong_kaggle_full_v2/original/features.py'
F=SimpleNamespace(**runpy.run_path(str(fpath)))
NAMES=F.FEATURE_SETS['dynamic']
K=functions(POC/'tools/kss_causal_prefix/build_data.py',['series','window','prefix'],dict(np=np,F=F,NAMES=NAMES))
QUALITY=dict(edge_tolerance_s=.25,maximum_sample_gap_s=1.,minimum_observed_per_60s=360,minimum_valid_fraction=.5)
R=functions(POC/'tools/kss_rolling_runtime/feature_engine.py',['coverage','reference_from','rolling_vector'],dict(np=np,K=K,QUALITY=QUALITY))

class Cached:
    def __init__(self,raw,reference,retained):
        self.raw=raw;self.ref=reference;self.retained=retained
        self.S=K.series(raw,float(raw['t'][-1])+1);self.windows={}
        valid=np.flatnonzero(self.S['valid'])
        self.ready=float(self.S['t'][valid[719]]) if len(valid)>=720 else np.inf
        self.base=float(np.nanmedian(self.S['mar'][valid[:720]])) if len(valid)>=720 else np.nan
    def vector(self,t):
        if t<120 or self.ready>=t or (not self.retained and self.ref['ready_s']>t):return None
        rows=[]
        for stop in (t-60,t-30,t):
            if stop not in self.windows:
                f=K.window(self.S,stop-60,stop,self.base) if R.coverage(self.S,stop-60,stop)['ok'] else None
                self.windows[stop]=np.array([f[k] for k in NAMES]) if f else None
            if self.windows[stop] is None:return None
            rows.append(self.windows[stop])
        x=np.mean(rows,axis=0)-np.asarray(self.ref['baseline'])
        return x if np.isfinite(x).all() else None
    def verify(self,t):
        full=R.rolling_vector(self.raw,t,self.ref,self.retained)
        mask=self.raw['t']<t
        short={k:(v[mask] if v.ndim and len(v)==len(mask) else v) for k,v in self.raw.items()}
        poison={k:v.copy() for k,v in self.raw.items()}
        for k in ('pts','box','mar_pfld'):poison[k][~mask]=1e8
        poison['face'][~mask]=False
        for raw in (short,poison):
            r=R.rolling_vector(raw,t,self.ref,self.retained);assert r['available']==full['available']
            if r['available']:np.testing.assert_array_equal(r['x'],full['x'])
        cached=self.vector(t);assert (cached is not None)==full['available']
        if cached is not None:np.testing.assert_array_equal(cached,full['x'])

