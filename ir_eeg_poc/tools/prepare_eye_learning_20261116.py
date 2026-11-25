"""Build current-O histories without opening reserved subject 1 media/points."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .eye_reference_20261116 import CONFIG, causal_reference, verify_reference

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/eye_learning_20261116_run01'
OLD = ROOT / 'experiments/20261028_camera_screening_v1/artifacts'
EYE = ROOT / 'experiments/20261030_E4A_eye_from_scratch/artifacts'


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')


def table(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def longest(a):
    best = run = 0
    for x in a:
        run = run + 1 if x else 0; best = max(best, run)
    return best


def acceptable(valid):
    return bool(np.all(valid.mean(0) >= .9 - 1e-12) and
                all(longest(~valid[:, e]) <= 5 for e in range(2)))


def bounds(p):
    if not np.isfinite(p).all() or not ((p >= 0).all() and (p[:, 0] < 512).all() and (p[:, 1] < 424).all()):
        return False
    lo, hi = p.min(0), p.max(0)
    centre, side = (lo + hi)/2, max(hi-lo)*1.25
    x0, y0 = np.maximum((centre-side/2).astype(int), 0)
    x1, y1 = np.minimum((centre+side/2).astype(int), [512, 424])
    return min(x1-x0, y1-y0) >= 8


def measure(p):
    v = []
    for a, b in [(42, 45), (36, 39)]:
        width = np.linalg.norm(p[a]-p[b])
        x = np.mean([np.linalg.norm(p[a+1]-p[a+5]), np.linalg.norm(p[a+2]-p[a+4])])/width if width > 1e-6 else np.nan
        v.append(x if 0 <= x <= 1.5 else np.nan)
    return v


def eye_box(p, a, b):
    q = p[a:a+6]; width = np.linalg.norm(p[a]-p[b]); c = (p[a]+p[b])/2
    if not np.isfinite(q).all() or not np.isfinite(width) or width < 2:
        return None
    h = max(4, int(np.ceil(width))); x = int(np.floor(c[0]-h)); y = int(np.floor(c[1]-h/2))
    box = [x, y, x+2*h, y+h]
    if x < 0 or y < 0 or box[2] > 512 or box[3] > 424:
        return None
    if not ((q[:, 0] >= x)&(q[:, 0] < box[2])&(q[:, 1] >= y)&(q[:, 1] < box[3])).all():
        return None
    return box


def labels():
    src = ROOT/'outputs/early_warning_01_20261111_run01'
    catalog = list(csv.DictReader((src/'source_catalog.csv').open(encoding='utf-8-sig')))
    mapping = {x['session_id']: x['source_key'] for x in catalog if x['session_id']}
    rows = []
    for x in csv.DictReader((src/'current_O_targets.csv').open(encoding='utf-8-sig')):
        if int(x['subject_id']) in (1, 5):
            continue
        if x['annotation_status'] != 'completed' or x['label_precheck_usable'] != 'True' or x['observer_O'] not in ('O0','O1','O2'):
            continue
        rows.append(dict(window_id=x['task_id'], subject=int(x['subject_id']), key=mapping[x['session_id']],
                         session_id=x['session_id'], start=float(x['source_start_seconds']), end=float(x['source_end_seconds']),
                         label=int(x['observer_O'][1]), provenance='effective_original_plus_latest_completed_supplemental_O',
                         label_file=str(src/'current_O_targets.csv')))
    src2 = ROOT/'outputs/real_data_03_20261111_run02/review_export.json'
    for x in read(src2)['observer_O_records']:
        if x['status'] != 'completed' or x['value'] not in ('O0','O1','O2'):
            continue
        p = int(x['session_id'][1:])
        if p in (1,5):
            continue
        rows.append(dict(window_id=x['task_id'], subject=p, key=f'{p}-3', session_id=x['session_id'],
                         start=float(x['start']), end=float(x['end']), label=int(x['value'][1]),
                         provenance='explicit_user_O_selection_plan03', label_file=str(src2)))
    assert len({(x['key'], x['start'], x['end']) for x in rows}) == len(rows)
    assert {x['subject'] for x in rows} == {2,4,6,7,9,11}
    assert all(x['start'] % 5 == 0 and x['end']-x['start']==5 for x in rows)
    return rows


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    allrows = labels()
    write(out/'protocol.json', dict(task='current observer O0/O1/O2; completed [t-5,t)', history='[t-30,t)',
          sampling_hz=5, score_stride_s=5, label_names=['O0','O1','O2'], reserved_subject=1, practice_excluded_subject=5,
          status='exploratory previously inspected data; six people, not independent final evaluation',
          normalization=CONFIG, raw_relative_same_auto68_coordinates=True,
          image_crop='unchanged historical E30 auto68 2:1 32x16; not current YuNet/EyeCropNet crop',
          histories_may_overlap_within_person=True, subject_split_required=True,
          no_future=True, head_mouth_EEG_inputs=False, no_new_labels=True))
    files = [ROOT/'tools/eye_reference_20261116.py', Path(__file__),
             ROOT/'outputs/early_warning_01_20261111_run01/current_O_targets.csv',
             ROOT/'outputs/real_data_03_20261111_run02/review_export.json', OLD/'master_windows.json',
             EYE/'eye_valid.npy']
    protected = {str(p): sha(p) for p in files}
    oldmeta = [x for x in read(OLD/'master_windows.json') if x['subject'] != 1 and x['cache_index'] is not None]
    oldsessions = {x['key']:x for x in read(OLD/'session_inventory.json')}
    images_old = np.load(EYE/'eyes_uint8.npy', mmap_mode='r')
    valid_old = np.load(EYE/'eye_valid.npy', mmap_mode='r')
    sessions = {x['key']: x for x in read(ROOT/'outputs/sessions.json') if x['subject'] != 1}
    arrays = collections.defaultdict(list); retained = []; traces = []; fulltrace = []
    source_audit = []; raw_cache_max_diff = []
    for key in sorted({x['key'] for x in allrows}):
        s = sessions[key]; assert int(s['subject']) != 1
        assert oldsessions[key]['hashes']['landmarks'] == sha(ROOT/s['landmarks'])
        assert oldsessions[key]['hashes']['timestamp'] == sha(ROOT/s['timestamp'])
        ts = np.loadtxt(ROOT/s['timestamp'])[:, -1]/1000
        points = np.loadtxt(ROOT/s['landmarks']).reshape(-1, 68, 2)
        assert len(ts) == len(points) and np.all(np.diff(ts) > 0)
        n = int(np.floor((ts[-1]-.1)*5))+1
        target = .1 + np.arange(n)/5
        fi = np.searchsorted(ts, target, side='right')-1
        actual = np.where(fi >= 0, ts[np.maximum(fi,0)], np.nan)
        time_ok = (fi >= 0)&(target-actual <= .1+1e-9)&(actual <= target)
        raw = np.full((n,2), np.nan, np.float32); eyevalid = np.zeros((n,2), bool)
        pixels = np.zeros((n,2,16,32), np.uint8)
        cached = {}
        cache_hash=hashlib.sha256()
        session_cache_rows=[]
        for m in oldmeta:
            if m['key'] != key:
                continue
            session_cache_rows.append(m['cache_index'])
            cache_hash.update(np.ascontiguousarray(images_old[m['cache_index']]).tobytes())
            for j, t in enumerate(m['targets_30_s']):
                cached[int(round((t-.1)*5))] = (m['cache_index'], j, m['frame_indices_30'][j])
        boxes = {}; needed = {}
        for j in np.flatnonzero(time_ok):
            p = points[fi[j]]
            if not bounds(p):
                continue
            raw[j] = measure(p)
            for e, (a,b) in enumerate([(42,45),(36,39)]):
                box = eye_box(p,a,b)
                if box is None:
                    continue
                eyevalid[j,e] = True
                if j in cached and cached[j][2] == fi[j] and bool(valid_old[cached[j][0],cached[j][1],e]):
                    c,k,frame = cached[j]
                    pixels[j,e] = images_old[c,k,e]
                else:
                    boxes[j,e] = box; needed.setdefault(int(fi[j]), []).append((j,e))
        # Reuse historical pixels wherever available; decode only absent tail samples.
        if needed:
            cap = cv2.VideoCapture(str(ROOT/s['video']))
            # Sequential decode makes frame identity independent of seek support.
            for f in range(max(needed)+1):
                assert cap.grab(), (key,f)
                if f not in needed:
                    continue
                ok, im = cap.retrieve(); assert ok
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                for j,e in needed[f]:
                    x,y,x1,y1 = boxes[j,e]
                    pixels[j,e] = cv2.resize(gray[y:y1,x:x1], (32,16), interpolation=cv2.INTER_LINEAR)
            cap.release()
        ref = causal_reference(target, raw, fi)
        prefix = min(777,n)
        check = causal_reference(target[:prefix], raw[:prefix], fi[:prefix])
        assert np.array_equal(ref['relative'][:prefix], check['relative'], equal_nan=True)
        source_audit.append(dict(key=key, subject=s['subject'], coordinate_source=s['landmarks'],
          coordinate_sha256=sha(ROOT/s['landmarks']), timestamp_source=s['timestamp'],timestamp_sha256=sha(ROOT/s['timestamp']),
          version='DROZY supplied automatic 68 points; estimator version not specified by source metadata',
          selected_cache_rows=session_cache_rows,selected_cache_pixel_sha256=cache_hash.hexdigest(),
          cached_coordinate_timestamp_hashes_verified=True,
          reused_cache_samples=len(cached), decoded_tail_frames=len(needed), valid_time_samples=int(time_ok.sum()),
          source_samples=n, no_future_frames=bool(np.all(actual[time_ok] <= target[time_ok]))))
        for j in range(n):
            fulltrace.append(dict(key=key, subject=s['subject'], target_s=float(target[j]), frame_index=int(fi[j]),
               actual_s=float(actual[j]) if np.isfinite(actual[j]) else None,
               **{f'{name}_{e}': float(a[j,e]) if np.isfinite(a[j,e]) else None
                  for name,a in [('raw',raw),('relative',ref['relative']),('reference',ref['reference'])] for e in range(2)},
               reason_left=str(ref['reason'][j,0]), reason_right=str(ref['reason'][j,1])))
        for x in [v for v in allrows if v['key'] == key]:
            end=x['end']; begin=end-30
            # t=.1,.3,...; integer history start maps exactly start*5.
            start_index=int(round(begin*5)); ix=np.arange(start_index,start_index+150)
            good_context = begin >= 0 and ix.min() >= 0 and ix.max() < n
            x.update(history_start=begin, history_end=end, cache_index=None)
            if not good_context:
                x.update(valid_raw=False,valid_relative=False,valid_image=False,common=False,reason='insufficient_30s_source_history')
                traces.append(x);continue
            assert np.all(target[ix] >= begin) and np.all(target[ix] < end)
            observed = np.isfinite(raw[ix]).any(1) | eyevalid[ix].any(1)
            assert np.all(actual[ix][observed] >= begin) and np.all(actual[ix][observed] < end)
            sourcevalid=np.isfinite(raw[ix]); rv=acceptable(sourcevalid)
            nv=acceptable(np.isfinite(ref['relative'][ix])); iv=acceptable(eyevalid[ix])
            reasons=[]
            if not rv: reasons.append('raw_source_missing_over_limit')
            if not nv: reasons.append('relative_uncalibrated_or_missing_over_limit')
            if not iv: reasons.append('image_missing_over_limit')
            x.update(valid_raw=rv,valid_relative=nv,valid_image=iv,common=rv and nv and iv,reason=';'.join(reasons) or 'ok')
            if x['common']:
                x['cache_index']=len(retained);retained.append(x.copy())
                for k,z in [('raw',raw[ix]),('relative',ref['relative'][ix]),('reference',ref['reference'][ix]),
                            ('eye_images',pixels[ix]),('eye_valid',eyevalid[ix]),('source_missing',~sourcevalid),
                            ('calibrated',ref['calibrated'][ix]),('frame_indices',fi[ix]),
                            ('sample_times',target[ix]),('actual_times',actual[ix])]:
                    arrays[k].append(z)
            traces.append(x)
        print('prepared_O',key,'labels',sum(x['key']==key for x in allrows),'tail_frames',len(needed), flush=True)
    payload={k:np.asarray(v) for k,v in arrays.items()}
    payload.update(labels=np.array([x['label'] for x in retained]), subjects=np.array([x['subject'] for x in retained]),
                   window_ids=np.array([x['window_id'] for x in retained]))
    assert set(payload['subjects'])=={2,4,6,7,9,11}
    for p in set(payload['subjects']):
        assert set(payload['labels'][payload['subjects']!=p])=={0,1,2}
    np.savez_compressed(out/'data.npz',**payload)
    write(out/'windows.json',retained); table(out/'all_label_windows.csv',traces)
    table(out/'reference_trace.csv',fulltrace); write(out/'coordinate_source_manifest.json',source_audit)
    coverage=dict(labelled_windows=len(allrows), common_windows=len(retained),
                  by_branch={k:sum(x[k] for x in traces) for k in ['valid_raw','valid_relative','valid_image']},
                  by_person={str(p):dict(labelled=sum(x['subject']==p for x in traces),common=sum(x['subject']==p for x in retained),
                     labels=dict(collections.Counter('O'+str(x['label']) for x in retained if x['subject']==p)))
                     for p in sorted({x['subject'] for x in allrows})},
                  exclusions=dict(collections.Counter(x['reason'] for x in traces if not x['common'])),
                  total_30s_windows_not_independent=True, physical_visibility_confirmed=False,
                  reserved_person_1_opened=False, no_new_HTML=True)
    write(out/'coverage.json',coverage)
    write(out/'verification.json',dict(reference=verify_reference(), no_future_source_frames=True,
          all_input_samples_strictly_before_score=True, split_train_all_three_classes=True,
          original_sources_unchanged=all(sha(p)==h for p,h in protected.items()), protected_before=protected,
          data_sha256=sha(out/'data.npz'), reserved_person_1_opened=False))
    print(json.dumps(coverage),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=BASE/'current_O')
    main(parser.parse_args().out)
