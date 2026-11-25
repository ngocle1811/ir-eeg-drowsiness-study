"""Small, person-separated crop calibration. Does not train eyelid landmarks.

python -m ir_eeg_poc.tools.crop_adapter_20261115 freeze|collect|fit|evaluate|report
All writes go to a fresh CROP_ADAPTER_OUT directory. Historical files are read-only.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np

from . import run_pfld_eye_20261113 as legacy
from .run_pfld_fix_20261114 import classifier
from .synthetic_video_workbench.pfld_reference import yunet_eye_pair

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/pfld_eye_20261113_run01'
FIX = ROOT / 'outputs/pfld_fix_20261114_run01'
OUT = Path(os.environ.get('CROP_ADAPTER_OUT', str(ROOT / 'outputs/crop_adapter_20261115_run01')))
FEATURES = ['nose_x', 'nose_y', 'mouth0_x', 'mouth0_y', 'mouth1_x', 'mouth1_y',
            'box_center_x', 'box_center_y', 'box_width_over_eye_distance', 'box_height_over_eye_distance']


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(name, value):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def frame(face):
    p = np.asarray(face, dtype=float)[4:14].reshape(5, 2)
    origin = (p[0] + p[1]) / 2
    d = np.linalg.norm(p[1] - p[0])
    if not np.isfinite(p).all() or d < 4:
        raise ValueError('invalid_intereye_distance')
    u = (p[1] - p[0]) / d
    basis = np.array([u, [-u[1], u[0]]])
    return p, origin, d, basis


def features(face):
    p, o, d, b = frame(face)
    box = np.asarray(face[:4], dtype=float)
    c = box[:2] + box[2:] / 2
    return np.r_[((p[2:] - o) @ b.T / d).ravel(), (c - o) @ b.T / d, box[2:] / d]


def reference(points, face):
    """Automatic reference: floating corner midpoint and span, NOT manual labels."""
    _, o, d, b = frame(face)
    y, boxes = [], []
    for a, z in [(42, 45), (36, 39)]:
        q = points[a:a+6]
        center = (points[a] + points[z]) / 2
        span = float(np.linalg.norm(points[a] - points[z]))
        if not np.isfinite(q).all() or span < 2:
            raise ValueError('invalid_reference')
        box = make_box(center, span)
        if box[0] < 0 or box[1] < 0 or box[2] > 512 or box[3] > 424:
            raise ValueError('reference_outside_frame')
        if not ((q[:, 0] >= box[0]) & (q[:, 0] < box[2]) &
                (q[:, 1] >= box[1]) & (q[:, 1] < box[3])).all():
            raise ValueError('reference_points_outside_box')
        y.extend([*((center - o) @ b.T / d), np.log(span / d)])
        boxes.append(box)
    return np.asarray(y), boxes


def make_box(center, span):
    h = max(4, int(np.ceil(span)))
    x = int(np.floor(center[0] - h))
    y = int(np.floor(center[1] - h / 2))
    return [x, y, x + 2*h, y + h]


def fit_model(x, y, kind, weights):
    mean = np.average(x, axis=0, weights=weights)
    std = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    std = np.maximum(std, .001)
    z = np.column_stack([np.ones(len(x)), (x-mean)/std])
    if kind == 'constant':
        coef = np.zeros((z.shape[1], y.shape[1]))
        coef[0] = np.average(y, axis=0, weights=weights)
    else:
        penalty = np.eye(z.shape[1]) * 10.
        penalty[0, 0] = 0
        coef = np.linalg.solve(z.T @ (weights[:, None]*z) + penalty,
                               z.T @ (weights[:, None]*y))
    return dict(kind=kind, mean=mean.tolist(), std=std.tolist(), coef=coef.tolist())


def predict(model, x):
    z = (np.atleast_2d(x)-np.asarray(model['mean'])) / np.asarray(model['std'])
    return np.column_stack([np.ones(len(z)), z]) @ np.asarray(model['coef'])


def geometry_loss(y, p):
    e = (np.asarray(p)-np.asarray(y)).reshape(-1, 2, 3)
    return (np.linalg.norm(e[:, :, :2], axis=2) + .25*np.abs(e[:, :, 2])).mean(axis=1)


def calibrated_pair(gray, face, model):
    _, o, d, b = frame(face)
    y = predict(model, features(face))[0].reshape(2, 3)
    boxes, crops = [], []
    # Fixed plausibility bounds, independent of eye-state scores.
    for q in y:
        ratio = float(np.exp(np.clip(q[2], -10, 5)))
        if not .10 <= ratio <= .90:
            return None, boxes, 'predicted_span_outside_fixed_bounds'
        center = o + q[:2] @ b * d
        box = make_box(center, ratio*d)
        boxes.append(box)
        x0, y0, x1, y1 = box
        if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0]:
            return None, boxes, 'predicted_box_outside_frame'
        crops.append(cv2.resize(gray[y0:y1, x0:x1], (32, 16), interpolation=cv2.INTER_LINEAR))
    return np.asarray(crops), boxes, 'ok'


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/'protocol.json').exists(), 'Use a fresh output directory.'
    protocol = dict(train_subjects=[6, 7, 9, 12, 13], evaluation_subjects=[2, 4, 11],
        new_processing_excluded_subjects=[1], frames_per_training_source=30,
        frame_selection='round(linspace(60,n-61,30)); exclude +-30 frames around historical labels',
        candidates=['constant', 'ridge_alpha10'], ridge_alpha=10., feature_names=FEATURES,
        weighting='Each training person has equal total weight; weights sum to frame count.',
        selection='Mean across held-out training people of center_error/intereye_distance + .25*abs(log_span_ratio_error), averaged over both eyes. No eye-state scores used.',
        reference='DROZY annotations-auto 68 points; weak automatic crop reference, not manual eyelid coordinates.',
        classifier='Existing A models, seeds 11,29,47, old person-disjoint folds; unchanged weights/normalization/threshold .5.',
        crop='E4A source-axis-aligned: h=max(4,ceil(predicted corner span)); width=2h; height=h; floor origin; resize 32x16 linear.',
        missing='No face or invalid crop stays missing; no cache/landmark fallback.',
        scope='Open/closed image classification only; no claim of accurate eyelid landmarks.',
        success='On held-out people 2,4,11: improve closed recall over YuNet (1/5), without increasing false alarms or missing among 19 open frames. Also compare PFLD and ELG; report all failures.',
        evaluation_known='Historical 5 difficult closed examples were already examined in earlier work. This is a diagnostic set, not an untouched independent test.')
    save('protocol.json', protocol)
    sources = read(OLD/'sources.json')
    master = read(ROOT/'experiments/20261028_camera_screening_v1/artifacts/master_windows.json')
    bysid = {r['key']:r for r in master}
    samples = read(FIX/'sample_manifest.json')
    attempts, provenance = [], []
    for sid, s in sources.items():
        if s.get('subject_id') is None or int(s['subject_id']) not in protocol['train_subjects']:
            continue
        m = bysid[sid]
        lp, tp = ROOT/m['source_landmarks'], ROOT/m['source_timestamp']
        points = np.loadtxt(lp).reshape(-1, 68, 2)
        ts = np.loadtxt(tp)[:, -1]/1000
        assert len(points) == len(ts)
        blocked = [r['frame_index'] for r in samples if r['source_id'] == sid and r['label_scope']=='exact_historical_pair_frame']
        for i in np.rint(np.linspace(60, len(points)-61, 30)).astype(int):
            if any(abs(i-j) <= 30 for j in blocked):
                continue
            attempts.append(dict(source_id=sid, subject_id=int(s['subject_id']), frame_index=int(i),
                source_seconds=float(ts[i]), reference_points=points[i].tolist()))
        assert sha(s['path']) == s['sha256']
        provenance.append(dict(source_id=sid, video=s['path'], video_sha256=s['sha256'],
            automatic_landmarks=str(lp), automatic_landmarks_sha256=sha(lp), timestamps=str(tp), timestamps_sha256=sha(tp)))
    save('training_attempts.json', attempts)
    save('training_provenance.json', provenance)
    save('sample_manifest.json', samples)
    protected = {}
    for folder in [OLD, FIX, ROOT/'outputs/elg_eye_20261115_run01']:
        for p in folder.glob('*.json'):
            protected[str(p)] = sha(p)
        for p in folder.glob('*.csv'):
            protected[str(p)] = sha(p)
    for m in read(OLD/'model_manifest.json')['historical_eye_models']:
        if m['arm']=='A':
            protected[m['source']] = sha(m['source'])
            assert protected[m['source']] == m['sha256']
    save('protected_before.json', protected)
    save('frozen_inputs.json', {n:sha(OUT/n) for n in ['protocol.json','training_attempts.json','training_provenance.json','sample_manifest.json']})
    print('FROZEN', len(attempts), 'training attempts;', len(samples), 'evaluation/context frames', flush=True)


def collect():
    assert not (OUT/'training_rows.json').exists()
    protocol = read(OUT/'protocol.json')
    assert protocol['evaluation_subjects'] == [2,4,11]
    sources = read(OLD/'sources.json')
    attempts = read(OUT/'training_attempts.json')
    model = legacy.detector()
    rows = []
    (OUT/'training_source').mkdir(exist_ok=True)
    for sid in sorted({r['source_id'] for r in attempts}):
        wanted = {r['frame_index']:r for r in attempts if r['source_id']==sid}
        found = 0
        with av.open(sources[sid]['path']) as video:
            for i, f in enumerate(video.decode(video=0)):
                if i > max(wanted): break
                if i not in wanted: continue
                r = dict(wanted[i]); points = np.asarray(r.pop('reference_points'))
                bgr = f.to_ndarray(format='bgr24')
                face, count = legacy.detect(model, bgr)
                r.update(face_count=count, capture_seconds=float(f.pts*f.time_base), pts_ticks=f.pts, time_base=str(f.time_base))
                r['image'] = f'training_source/{sid}_{i}.png'
                assert cv2.imwrite(str(OUT/r['image']), bgr)
                r['image_sha256'] = sha(OUT/r['image'])
                try:
                    if face is None: raise ValueError('not_exactly_one_face')
                    y, boxes = reference(points, face)
                    r.update(status='ok', face=face.tolist(), features=features(face).tolist(), target=y.tolist(), reference_boxes=boxes)
                except ValueError as e:
                    r.update(status=str(e), face=face.tolist() if face is not None else None)
                rows.append(r); found += 1
        assert found == len(wanted)
        save('collection_progress.json', dict(last_source=sid, counts=dict(Counter(r['status'] for r in rows))))
        print('COLLECTED', sid, found, dict(Counter(r['status'] for r in rows if r['source_id']==sid)), flush=True)
    save('training_rows.json', rows)


def person_weights(subjects):
    counts = Counter(subjects)
    return np.array([len(subjects)/(len(counts)*counts[s]) for s in subjects])


def fit():
    assert not (OUT/'adapter.json').exists()
    rows = [r for r in read(OUT/'training_rows.json') if r['status']=='ok']
    x = np.asarray([r['features'] for r in rows]); y = np.asarray([r['target'] for r in rows])
    people = np.array([r['subject_id'] for r in rows])
    assert set(people)=={6,7,9,12,13} and len(rows)>=60
    cv, candidates = [], {}
    for kind in read(OUT/'protocol.json')['candidates']:
        errors = []
        for subject in sorted(set(people)):
            train = people != subject
            model = fit_model(x[train], y[train], kind, person_weights(people[train]))
            pred = predict(model, x[~train])
            loss = float(geometry_loss(y[~train], pred).mean())
            cv.append(dict(candidate=kind, held_out_person=int(subject), frames=int((~train).sum()), geometry_loss=loss))
            errors.append(loss)
        candidates[kind] = float(np.mean(errors))
    chosen = min(candidates, key=candidates.get)
    model = fit_model(x, y, chosen, person_weights(people))
    model.update(feature_names=FEATURES, output_order=['image_right_cx','image_right_cy','image_right_log_span','image_left_cx','image_left_cy','image_left_log_span'],
        training_people=sorted(map(int,set(people))), training_frames=len(rows), selection_scores=candidates,
        protocol_sha256=sha(OUT/'protocol.json'), coordinate_unit='YuNet intereye distance in its rotated coordinate frame')
    save('geometry_cross_validation.json', cv)
    save('adapter.json', model)
    save('model_locked_before_evaluation.json', dict(adapter_sha256=sha(OUT/'adapter.json'),
        training_rows_sha256=sha(OUT/'training_rows.json'), selected=chosen, candidates=candidates))
    print('FIT', len(rows), chosen, candidates, flush=True)


def state(score):
    return 'missing' if score is None else ('closed' if score >= .5 else 'open')


def metrics(rows, key):
    closed = [r for r in rows if r['label']=='closed']; opened = [r for r in rows if r['label']=='open']
    return dict(closed_total=len(closed), closed_correct=sum(state(r.get(key))=='closed' for r in closed),
        closed_missing=sum(r.get(key) is None for r in closed), open_total=len(opened),
        open_false_alarm=sum(state(r.get(key))=='closed' for r in opened),
        open_missing=sum(r.get(key) is None for r in opened), frames=len(rows))


def evaluate():
    assert not (OUT/'comparison.json').exists()
    lock = read(OUT/'model_locked_before_evaluation.json')
    assert sha(OUT/'adapter.json') == lock['adapter_sha256']
    model = read(OUT/'adapter.json')
    models = legacy.load_eye_models()
    samples = read(OUT/'sample_manifest.json')
    frozen_images = {(r['source_id'],r['frame_index']):r['image_sha256'] for r in read(FIX/'predictions.json')}
    original = {(r['source_id'],r['frame_index']):r for r in read(OLD/'frame_results.json')}
    crops = {(r['source_id'],r['frame_index']):r for r in read(OLD/'crop_sensitivity.json')['frames']}
    fresh_detector = legacy.detector()
    rows, runtimes = [], []
    for sample in samples:
        r = dict(sample); key = (r['source_id'],r['frame_index'])
        source = FIX/r['image']; r['image_sha256'] = frozen_images[key]
        assert sha(source)==r['image_sha256']
        destination = OUT/r['image']; destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, destination)
        bgr = cv2.imread(str(source)); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        old = original.get(key)
        if old is not None:
            face = old['shared_yunet']; r['detection_origin']='exact_cached_YuNet'
        else:
            face, _ = legacy.detect(fresh_detector, bgr)
            if face is not None: face = face.tolist()
            r['detection_origin']='fresh_YuNet_context_only'
        r['face'] = face
        r['evaluation_partition'] = ('held_out_people' if int(r['subject_id'] or -1) in [2,4,11] else 'adapter_training_people')
        r['historical_exact_label'] = r['label_scope']=='exact_historical_pair_frame'
        r['calibrated_boxes'] = []; r['calibrated_score'] = None
        r['raw_yunet_score'] = None; r['raw_yunet_boxes'] = []
        r['calibrated_status'] = 'missing_face'
        if face is not None:
            raw, boxes = yunet_eye_pair(bgr, face)
            r['raw_yunet_score'] = classifier(models, raw, r['subject_id'])
            r['raw_yunet_boxes'] = boxes
            t = time.perf_counter()
            patches, boxes, status_ = calibrated_pair(gray, face, model)
            runtimes.append((time.perf_counter()-t)*1000)
            r.update(calibrated_boxes=boxes, calibrated_status=status_, calibrated_score=classifier(models,patches,r['subject_id']))
            for tag, array in [('raw_yunet',raw),('calibrated',patches)]:
                if array is None: continue
                p = OUT/f'crops/{key[0]}_{key[1]}_{tag}.png';p.parent.mkdir(exist_ok=True)
                assert cv2.imwrite(str(p), np.concatenate(array, axis=1))
        if r['historical_exact_label']:
            c = crops[key]
            for name in ['primary_score','cached_E4A_score','PFLD_E4A_rule_score']:
                r[name] = c[name]
            assert (r['raw_yunet_score'] is None)==(c['primary_score'] is None)
            if r['raw_yunet_score'] is not None:
                assert abs(r['raw_yunet_score']-c['primary_score'])<1e-6
            arrays = np.load(legacy.OLD/f'arrays/{key[0]}.npz')
            j = np.flatnonzero(arrays['frame_indices']==key[1]); assert len(j)==1
            assert arrays['valid'][j[0]]
            ref = arrays['eyes'][j[0]]
            score = classifier(models, ref, r['subject_id'])
            assert abs(score-c['cached_E4A_score'])<1e-6
            p = OUT/f'crops/{key[0]}_{key[1]}_cached_E4A.png';p.parent.mkdir(exist_ok=True)
            assert cv2.imwrite(str(p), np.concatenate(ref, axis=1))
        rows.append(r)
    save('comparison.json', rows)
    hist = [r for r in rows if r['historical_exact_label']]
    result = {}
    for split, group in [('all_historical',hist),('held_out_people',[r for r in hist if r['evaluation_partition']=='held_out_people']),
                         ('adapter_training_people',[r for r in hist if r['evaluation_partition']=='adapter_training_people'])]:
        result[split] = {k:metrics(group,k) for k in ['raw_yunet_score','calibrated_score','PFLD_E4A_rule_score','cached_E4A_score']}
    result['adapter_plus_crop_ms_without_yunet_or_classifier'] = dict(median=float(np.median(runtimes)),p95=float(np.percentile(runtimes,95)),calls=len(runtimes),note='Exploratory per-frame timings, not isolated benchmark.')
    save('metrics.json', result)
    fields = ['source_id','frame_index','subject_id','source_seconds','role','label','label_scope','historical_exact_label','evaluation_partition','calibrated_status','calibrated_score','raw_yunet_score','PFLD_E4A_rule_score','cached_E4A_score','calibrated_boxes','raw_yunet_boxes']
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(list,dict)) else r.get(k) for k in fields})
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['freeze','collect','fit','evaluate'])
    args = parser.parse_args(); globals()[args.stage]()
