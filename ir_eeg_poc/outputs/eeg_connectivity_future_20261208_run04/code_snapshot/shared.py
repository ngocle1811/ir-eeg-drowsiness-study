import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,hashlib,importlib.util,warnings
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning

POC=Path(__file__).resolve().parents[2]
OUT=POC/'outputs/eeg_connectivity_future_20261208_run04'
PREV=POC/'outputs/eeg_teacher_external_20261206_run04'
R1=POC/'outputs/brow_mouth_eye_forecast_20261206_run01'
R2=POC/'outputs/recall_ba_20261206_run02'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def load(p):
    with np.load(p,allow_pickle=False) as z: return dict(z)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,d):
    def cv(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,Path): return str(x)
        raise TypeError(type(x).__name__)
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,default=cv,allow_nan=False),encoding='utf-8')
spec=importlib.util.spec_from_file_location('legacy_b',PREV/'past_distill/run_family_b.py')
B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
from run_new_candidates import fit_predict,policy_result
from threshold_rules import choose_threshold
from evaluate_tabular import score_predictions
ARMS=['POWER24','POWER_IC36','POWER_IC36_SHUFFLE','POWER_EOG17']
def fit(x,y,s,xe,soft=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning)
        result=fit_predict(x,y,s,xe,'C_weighted',soft=soft)
    if any(issubclass(a.category,ConvergenceWarning) for a in w):
        raise RuntimeError('Convergence audit required')
    p,model=result
    median=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in x.T])
    model['impute_median']=median.tolist()
    model['input_dtype']=str(np.where(np.isfinite(x),x,median).dtype)
    return p,model
def replay(m,x):
    dtype=np.dtype(m['input_dtype'])
    median=np.asarray(m['impute_median'],dtype=dtype)
    z=np.where(np.isfinite(x),x,median).astype(dtype,copy=True)
    # StandardScaler transforms in-place, preserving float32 rounding where used.
    z-=np.asarray(m['scaler_mean'],dtype=dtype)
    z/=np.asarray(m['scaler_scale'],dtype=dtype)
    coef=np.asarray(m['coef_standardized'],dtype=dtype).reshape(-1,1)
    value=z@coef+np.asarray([m['intercept']],dtype=dtype)
    return expit(value).reshape(-1)
