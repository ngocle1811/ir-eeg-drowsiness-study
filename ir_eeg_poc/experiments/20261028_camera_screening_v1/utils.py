import csv
import ctypes
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csvsave(path, rows):
    if not rows:
        Path(path).write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                     for k, v in r.items()} for r in rows)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def memory():
    # Windows process counters: current working set and process-lifetime peaks.
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
            (x, ctypes.c_size_t) for x in ['PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage']]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not fn(handle(), ctypes.byref(c), c.cb):
        raise ctypes.WinError()
    return dict(working_set_bytes=int(c.WorkingSetSize), peak_working_set_bytes=int(c.PeakWorkingSetSize),
                private_commit_bytes=int(c.PagefileUsage), peak_commit_bytes=int(c.PeakPagefileUsage))


def metric(y, p):
    y, p = np.asarray(y), np.asarray(p)
    cm = np.array([[np.sum((y == a) & (p == b)) for b in (0, 1)] for a in (0, 1)])
    recalls = [cm[i, i] / cm[i].sum() if cm[i].sum() else None for i in (0, 1)]
    f1 = [2 * cm[i, i] / (cm[i].sum() + cm[:, i].sum())
          if cm[i].sum() + cm[:, i].sum() else 0. for i in (0, 1)]
    return dict(balanced_accuracy=float(np.mean([r for r in recalls if r is not None])),
                macro_f1=float(np.mean(f1)), high_recall=float(recalls[1]) if recalls[1] is not None else None,
                false_alarm_rate=float(1 - recalls[0]) if recalls[0] is not None else None,
                confusion_matrix=cm.tolist(), windows=len(y), present_classes=int(sum(r is not None for r in recalls)))


def threshold(y, prob, low_far=False):
    options = []
    for t in CFG['threshold_grid']:
        m = metric(y, prob >= t)
        if low_far:
            if m['false_alarm_rate'] is None or m['false_alarm_rate'] > .1 + 1e-12:
                continue
            rank = (m['high_recall'], m['balanced_accuracy'], -abs(t - .5), -t)
        else:
            rank = (m['balanced_accuracy'], m['macro_f1'], -abs(t - .5), -t)
        options.append((rank, t))
    return max(options)[1] if options else None


def longest(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def inventory():
    result = {}
    for p in ROOT.rglob('*'):
        if not p.is_file() or '.venv' in p.parts or '__pycache__' in p.parts or HERE in p.parents:
            continue
        st = p.stat()
        result[p.relative_to(ROOT).as_posix()] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    return result


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'frozen_protocol.json'
    if target.exists():
        assert read(target) == CFG, 'Protocol changed; use a new --out directory'
    else:
        save(target, CFG)
        save(out / 'protected_before.json', inventory())
        paths = list(ROOT.glob('*.py')) + list(ROOT.glob('*.json')) + list((ROOT/'reports').glob('*.md'))
        paths += list((ROOT/'outputs/training').glob('*.pt')) + list((ROOT/'outputs/sequence_extension/training').glob('*.pt'))
        paths += [ROOT/'data/DROZY/KSS.txt']
        save(out/'protected_hashes.json', {p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
