import csv, json, time, sys
from pathlib import Path
import numpy as np
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
DATA = ROOT/CFG['data_root']
OUT = ROOT/'outputs'
OUT.mkdir(exist_ok=True)
(ROOT/'reports').mkdir(exist_ok=True)

def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def save_csv(path, rows):
    if not rows: return
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def nearest_indices(ref, query):
    if len(ref)<2: raise ValueError('Need at least two reference timestamps')
    j=np.clip(np.searchsorted(ref,query),1,len(ref)-1)
    return np.where(abs(ref[j-1]-query)<=abs(ref[j]-query),j-1,j)

def metrics(y,p):
    from sklearn.metrics import confusion_matrix, f1_score
    y=np.asarray(y); p=np.asarray(p); cm=confusion_matrix(y,p,labels=[0,1])
    return dict(macro_f1=float(f1_score(y,p,labels=[0,1],average='macro',zero_division=0)),
                balanced_accuracy=float(np.mean([cm[i,i]/cm[i].sum() for i in range(2) if cm[i].sum()])),
                high_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else None,
                false_alarm_rate=float(cm[0,1]/cm[0].sum()) if cm[0].sum() else None,
                confusion_matrix=cm.tolist(), windows=len(y))

def report(name,text):
    (ROOT/'reports'/name).write_text(text,encoding='utf-8')
