"""E4A utilities. All writes are confined to this new experiment/report."""
import csv
import ctypes
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/'experiments/20261028_camera_screening_v1'
SOURCE = OLD/'artifacts'
CFG = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
sys.dont_write_bytecode = True
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def save(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def csvsave(p, rows):
    rows = list(rows)
    with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def memory():
    class C(ctypes.Structure):
        _fields_ = [('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(x,ctypes.c_size_t) for x in
          ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
           'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    c=C(); c.cb=ctypes.sizeof(c)
    handle=ctypes.windll.kernel32.GetCurrentProcess; handle.restype=ctypes.c_void_p
    fn=ctypes.windll.psapi.GetProcessMemoryInfo; fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not fn(handle(),ctypes.byref(c),c.cb): raise ctypes.WinError()
    return dict(working_set_bytes=int(c.WorkingSetSize),peak_working_set_bytes=int(c.PeakWorkingSetSize),
                private_commit_bytes=int(c.PagefileUsage),peak_commit_bytes=int(c.PeakPagefileUsage))

def metric(y,p):
    y,p=np.asarray(y),np.asarray(p)
    cm=np.array([[np.sum((y==a)&(p==b)) for b in (0,1)] for a in (0,1)])
    recall=[cm[i,i]/cm[i].sum() if cm[i].sum() else None for i in (0,1)]
    f1=[2*cm[i,i]/(cm[i].sum()+cm[:,i].sum()) if cm[i].sum()+cm[:,i].sum() else 0. for i in (0,1)]
    return dict(balanced_accuracy=float(np.mean([r for r in recall if r is not None])),macro_f1=float(np.mean(f1)),
                high_recall=float(recall[1]) if recall[1] is not None else None,
                false_alarm_rate=float(1-recall[0]) if recall[0] is not None else None,
                confusion_matrix=cm.tolist(),windows=len(y),present_classes=sum(r is not None for r in recall))

def threshold(y,prob,low_far=False):
    options=[]
    for t in CFG['threshold_grid']:
        m=metric(y,prob>=t)
        if low_far:
            if m['false_alarm_rate'] is None or m['false_alarm_rate']>.1+1e-12: continue
            rank=(m['high_recall'],m['balanced_accuracy'],-abs(t-.5),-t)
        else: rank=(m['balanced_accuracy'],m['macro_f1'],-abs(t-.5),-t)
        options.append((rank,t))
    return max(options)[1] if options else None

def longest(a):
    best=run=0
    for v in a:
        run=run+1 if v else 0;best=max(best,run)
    return best

def freeze(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'protected_before.json').exists():
        assert read(out/'frozen_protocol.json')==CFG
        return
    meta={}; hashes={}
    for p in ROOT.rglob('*'):
        if not p.is_file() or HERE in p.parents or any(x.startswith('.venv') or x=='__pycache__' for x in p.parts): continue
        st=p.stat();rel=p.relative_to(ROOT).as_posix()
        meta[rel]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns)
        # Hash all old model code/config/weights/predictions/reports and numeric sources;
        # large raw images/videos/cache are protected by size+mtime metadata.
        if p.suffix.lower() in {'.py','.json','.csv','.md','.txt','.pt','.joblib','.ps1'}:
            hashes[rel]=sha(p)
    save(out/'protected_before.json',meta);save(out/'protected_hashes.json',hashes)
    save(out/'frozen_protocol.json',CFG)
    save(out/'started.json',dict(time_utc=now(),protocol_sha256=sha(HERE/'protocol.json'),metadata_files=len(meta),hashed_files=len(hashes)))
