import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,importlib.util
from pathlib import Path
import numpy as np
from scipy.special import expit
POC=Path(__file__).resolve().parents[2]
OUT=POC/'outputs/kss_rolling_runtime_20261209_run01'
PREFIX=POC/'outputs/kss_causal_prefix_20261208_run02'
BASE=POC/'outputs/kss_stability_20261208_run03'
sys.path[:0]=[str(POC/'tools/kss_causal_prefix'),str(POC/'tools/kss_stability')]
import run_extract as E
import build_data as K
import audit_common as A
from common import session_weights,split_groups,rates
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):A.dump(p,v)
def score(m,x):return expit(np.asarray(x)@np.asarray(m['beta'])+m['intercept'])
def frozen_models():
    return {f['heldout_person']:f for f in read(BASE/'models_and_folds.json')
            if f['arm']=='enrolled10' and f['train_time']==120}
def raw_prefix(raw,end):
    keep=raw['t']<end
    return {k:(v[keep] if v.ndim and len(v)==len(keep) else v) for k,v in raw.items()}
