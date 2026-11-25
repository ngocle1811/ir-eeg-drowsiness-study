"""Reproducible four-method eye diagnostic; existing labels/probabilities only.

Run from any directory: python tools/eye_state_compare_20261116.py --out PATH
No image decoding, fitting, smoothing, new labels, HTML, or person 1 access.
"""
import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from .eye_reference_20261116 import CONFIG, causal_reference, verify_reference
except ImportError:
    from eye_reference_20261116 import CONFIG, causal_reference, verify_reference

ROOT = Path(__file__).resolve().parents[1]
CLOSE = ROOT / 'outputs/eye_closeout_20261115_run01'
REC = ROOT / 'outputs/face_eye_recovery_20261115_run01'
LOC = ROOT / 'outputs/eye_crop_localizer_20261115_run01'
TRAIN = [2, 4, 5, 6, 7, 9, 11, 12, 13]
EVAL = [3, 8, 10, 14]
ARMS = ['matched_baseline', 'hard_50pct']
METHODS = ['ear_raw', 'ear_normalized'] + ARMS
PRIORITY = ['E02', 'N11', 'OPEN14', 'CLOSE08', 'E03', 'S_TURN']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csvwrite(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(clean(v), ensure_ascii=False) if isinstance(v, (list, dict)) else clean(v)
                        for k, v in row.items()})


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ear(points):
    """DROZY supplied 2D auto68; eye order = indices36:42,42:48 (zero based)."""
    p = np.asarray(points, float).reshape(-1, 68, 2)
    result = np.full((len(p), 2), np.nan)
    reasons = np.full(result.shape, 'source_missing_or_invalid', dtype='<U40')
    for e, start in enumerate((36, 42)):
        q = p[:, start:start + 6]
        width = np.linalg.norm(q[:, 0] - q[:, 3], axis=1)
        height = np.linalg.norm(q[:, 1] - q[:, 5], axis=1) + np.linalg.norm(q[:, 2] - q[:, 4], axis=1)
        valid = (np.isfinite(q).all(axis=(1, 2)) & (q[:, :, 0] >= 0).all(axis=1)
                 & (q[:, :, 0] < 512).all(axis=1) & (q[:, :, 1] >= 0).all(axis=1)
                 & (q[:, :, 1] < 424).all(axis=1) & (width > 1e-8))
        x = np.divide(height, 2 * width, out=np.full(len(q), np.nan), where=valid)
        valid &= np.isfinite(x) & (x >= 0) & (x <= 1.5)
        result[valid, e] = x[valid]
        reasons[valid, e] = 'ok_geometry_visibility_unverified'
    return result, reasons


def native_reference(times, raw):
    """5Hz past source sampling, then past reference mapping to CURRENT native EAR.

    Grid is anchored at first native timestamp. No nearest/future frame sampling.
    Stale native samples beyond1.5 nominal intervals are missing, not held EAR.
    """
    t = np.asarray(times, float)
    assert len(t) and np.isfinite(t).all() and (np.diff(t) > 0).all()
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * 5)) + 1) / 5
    source_index = np.searchsorted(t, grid, side='right') - 1
    nominal = float(np.median(np.diff(t))) if len(t) > 1 else .2
    fresh = (source_index >= 0) & ((grid - t[np.maximum(source_index, 0)]) <= 1.5 * nominal + 1e-10)
    grid_raw = raw[np.maximum(source_index, 0)].copy()
    grid_raw[~fresh] = np.nan
    ref = causal_reference(grid, grid_raw, source_index)
    latest = np.searchsorted(grid, t, side='right') - 1
    reference = ref['reference'][latest]
    valid = np.isfinite(raw) & (raw >= 0) & (raw <= 1.5)
    norm_valid = valid & np.isfinite(reference) & (reference > CONFIG['reference_floor'])
    relative = np.divide(raw, reference, out=np.full_like(raw, np.nan), where=norm_valid)
    reasons = np.full(raw.shape, 'calibration_pending', dtype='<U40')
    reasons[~valid] = 'source_missing_or_invalid'
    reasons[norm_valid] = 'ok_proxy_not_confirmed_open'
    assert np.all(grid[latest] <= t)
    assert np.all(t[source_index] <= grid)
    assert np.isnan(relative[~valid]).all()
    assert np.isnan(relative[t < t[0] + 9.8 - 1e-8]).all()
    return dict(times=t, raw=raw, reference=reference, relative=relative,
                raw_valid=valid, normalized_valid=norm_valid,
                calibrated=np.isfinite(reference), normalized_reason=reasons,
                reference_grid_index=latest, reference_time=grid[latest],
                reference_source_index=source_index[latest], reference_source_time=t[source_index[latest]],
                grid_times=grid, grid_source_index=source_index, grid_source_fresh=fresh,
                grid_raw=grid_raw, grid_reference=ref['reference'], grid_reason=ref['reason'],
                grid_candidate=ref['candidate'], nominal_interval=np.asarray(nominal))


def pair(array):
    a = np.asarray(array, float)
    return float(np.mean(a)) if np.isfinite(a).all() else None


def prediction(score, method, thresholds):
    if score is None or not np.isfinite(score):
        return None
    if method in ARMS:
        return int(score >= .5)
    threshold = thresholds[method]['selected_threshold']
    return int(score <= threshold) if threshold is not None else None


def counts(rows, method, thresholds, ids=None):
    selected = [r for r in rows if ids is None or r['id'] in ids]
    c = dict(TP=0, FN=0, FP=0, TN=0, missing=0, missing_closed=0, missing_open=0)
    for r in selected:
        y = r['label']
        p = prediction(r['scores'].get(method), method, thresholds)
        if p is None:
            c['missing'] += 1
            c['missing_closed' if y else 'missing_open'] += 1
        else:
            c['TP' if y and p else 'FN' if y else 'FP' if p else 'TN'] += 1
    tp, fn, fp, tn = (c[k] for k in ('TP', 'FN', 'FP', 'TN'))
    pos, neg = tp + fn, tn + fp
    closed_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
    open_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.
    c.update(total=len(selected), supported=len(selected) - c['missing'],
             closed_total=sum(r['label'] for r in selected), open_total=sum(not r['label'] for r in selected),
             coverage=(len(selected) - c['missing']) / len(selected) if selected else None,
             balanced_accuracy=(tp / pos + tn / neg) / 2 if pos and neg else None,
             macro_f1=(closed_f1 + open_f1) / 2 if selected and pos + neg else None,
             metric_scope='supported_only;missing retained separately;closed positive')
    return c


def select_thresholds(rows):
    # Same exact TRAIN IDs for both EAR arms; pending and missing retained in coverage.
    selected = [r for r in rows if r['subject_id'] in TRAIN and all(r['scores'][m] is not None for m in METHODS[:2])]
    assert not set(r['subject_id'] for r in selected) & set(EVAL + [1])
    assert {r['label'] for r in selected} == {0, 1}, 'TRAIN needs both exact-frame classes'
    thresholds = {}
    for m in METHODS[:2]:
        scores = [r['scores'][m] for r in selected]
        candidates = np.quantile(scores, np.arange(1, 20) / 20)
        trials = []
        for q, threshold in zip(np.arange(1, 20) / 20, candidates):
            trial = {m: dict(selected_threshold=float(threshold))}
            metric = counts(selected, m, trial)
            trials.append(dict(quantile=float(q), threshold=float(threshold), **metric))
        # Last deterministic tie keeps the first (lower quantile) of equal BA/macroF1.
        best = max(range(19), key=lambda i: (trials[i]['balanced_accuracy'], trials[i]['macro_f1'], -i))
        thresholds[m] = dict(selected_threshold=float(candidates[best]), selected_quantile=trials[best]['quantile'],
            budget=19, quantiles=(np.arange(1, 20) / 20).tolist(), unique_thresholds=len(set(candidates)),
            selection='maximize TRAIN balanced_accuracy; tie macro_f1; tie first quantile',
            training_ids=[r['id'] for r in selected], training_people=sorted(set(r['subject_id'] for r in selected)),
            training_closed=sum(r['label'] for r in selected), training_open=sum(not r['label'] for r in selected),
            trials=trials, eval_used=False, score='mean of both valid eyes;closed if score<=threshold')
    return thresholds


def metric_group(rows, thresholds):
    common2 = {r['id'] for r in rows if all(r['scores'].get(m) is not None for m in METHODS[:2])}
    common4 = {r['id'] for r in rows if all(r['scores'].get(m) is not None for m in METHODS)}
    full = {m: counts(rows, m, thresholds) for m in METHODS}
    return dict(ids=[r['id'] for r in rows], full_group_individual_coverage=full,
        ear_common_ids=sorted(common2), ear_common={m: counts(rows, m, thresholds, common2) for m in METHODS[:2]},
        four_method_common_ids=sorted(common4), four_method_common={m: counts(rows, m, thresholds, common4) for m in METHODS},
        per_person={str(person): {m: counts([r for r in rows if r['subject_id'] == person], m, thresholds) for m in METHODS}
                    for person in sorted(set(r['subject_id'] for r in rows))},
        per_person_ear_common={str(person): {m: counts([r for r in rows if r['subject_id'] == person], m, thresholds, common2) for m in METHODS[:2]}
                    for person in sorted(set(r['subject_id'] for r in rows))},
        per_person_four_method_common={str(person): {m: counts([r for r in rows if r['subject_id'] == person], m, thresholds, common4) for m in METHODS}
                    for person in sorted(set(r['subject_id'] for r in rows))})


def raw_runs(times, scores, method, threshold, end, nominal):
    """Prior closeout timing convention: last closed timestamp + nominal interval.

    Coverage is separately clipped to next timestamp/segment end. Event timing
    uses the same nominal support as the accepted prior event_comparison.
    """
    runs = []
    active = None
    for i, (t, score) in enumerate(zip(times, scores)):
        support = nominal
        closed = score is not None and (score >= .5 if method in ARMS else threshold is not None and score <= threshold)
        if active is not None and (not closed or t - active['last_time'] > 1.5 * nominal + 1e-9):
            runs.append(active)
            active = None
        if closed:
            if active is None:
                active = dict(start=float(t), end=float(t + support), last_time=float(t), samples=1)
            else:
                active.update(end=float(t + support), last_time=float(t), samples=active['samples'] + 1)
    if active is not None:
        runs.append(active)
    return runs


def event_diagnostics(segment, method, runs, accepted):
    sid = {'7-3': 'N07', '9-3': 'N09', '4-2': 'S04'}.get(segment['source_id'])
    labels = [e for e in accepted if e['session_id'] == sid and e['start'] < segment['end'] and e['end'] > segment['start']]
    matrix = np.zeros((len(labels), len(runs) + len(labels)))
    for i, e in enumerate(labels):
        for j, p in enumerate(runs):
            matrix[i, j] = max(0., min(e['end'], p['end']) - max(e['start'], p['start']))
    assignment = dict(zip(*linear_sum_assignment(matrix, maximize=True))) if labels else {}
    result = []
    for i, e in enumerate(labels):
        j = assignment[i]
        p = runs[j] if j < len(runs) and matrix[i, j] > 0 else None
        result.append(dict(segment=segment['id'], method=method, event_id=e['id'],
            label_start=e['start'], label_end=e['end'], label_side=e.get('side', 'unknown'),
            label_scope='accepted_event_side_unknown_temporal_overlap_only',
            boundary_source=e.get('boundary_source'), boundary_uncertainty_seconds=None,
            temporal_overlap_observed=p is not None, overlap_seconds=float(matrix[i, j]) if p else 0.,
            predicted_run=p, onset_deviation_seconds=p['start'] - e['start'] if p else None,
            offset_deviation_seconds=p['end'] - e['end'] if p else None,
            duration_deviation_seconds=(p['end'] - p['start']) - (e['end'] - e['start']) if p else None,
            pair_event_recall=None, independent_final=False,
            interpretation='Timing diagnostic only;side unknown,boundary uncertainty unspecified,visibility unverified.'))
    return result


def verify_local():
    result = verify_reference()
    t = np.arange(450) / 30 + .012
    raw = np.full((len(t), 2), .3)
    raw[400:410, 0] = np.nan
    a = native_reference(t, raw)
    b = native_reference(t[:401], raw[:401])
    for key in ('raw', 'reference', 'relative', 'normalized_valid', 'normalized_reason', 'reference_time'):
        if a[key].dtype.kind == 'f':
            assert np.array_equal(a[key][:401], b[key], equal_nan=True), key
        else:
            assert np.array_equal(a[key][:401], b[key]), key
    assert np.isnan(a['relative'][400:410, 0]).all()
    assert np.isfinite(a['relative'][400:410, 1]).all()
    mutated = raw.copy()
    mutated[401:] = .9
    c = native_reference(t, mutated)
    assert np.array_equal(a['relative'][:401], c['relative'][:401], equal_nan=True)
    # Numeric EAR formula fixture, one eye invalid must not invalidate the other.
    points = np.ones((2, 68, 2)) * 100
    q = np.array([[0, 0], [1, -1], [3, -1], [4, 0], [3, 1], [1, 1]]) + 100
    points[:, 36:42] = q
    points[:, 42:48] = q + 30
    points[1, 36:42] = np.nan
    v, _ = ear(points)
    assert np.allclose(v[0], .5) and np.isnan(v[1, 0]) and v[1, 1] == .5
    # Changing evaluation labels/scores cannot change a TRAIN selection.
    toy = [dict(id=str(i), subject_id=2, label=int(i < 2), scores=dict(ear_raw=.1 + .1 * i, ear_normalized=.2 + .2 * i)) for i in range(6)]
    hold = dict(id='eval', subject_id=3, label=1, scores=dict(ear_raw=0., ear_normalized=0.))
    s1 = select_thresholds(toy + [hold])
    hold.update(label=0, scores=dict(ear_raw=100., ear_normalized=100.))
    assert s1 == select_thresholds(toy + [hold])
    result.update(native_prefix_invariance=True, future_mutation_invariance=True,
                  native_missing_not_forward_filled=True, per_eye_missing_independent=True,
                  ear_numeric_fixture=True, eval_mutation_cannot_change_thresholds=True)
    return result


def main(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print('START eye-state comparison: existing labels and probabilities; output=' + str(out), flush=True)
    verification = verify_local()
    inputs = [REC / n for n in ('real_samples.json', 'reader_predictions.json', 'reader_runs.json', 'protocol.json', 'verification.json')]
    inputs += [CLOSE / n for n in ('segments.json', 'frames.json', 'accepted_events.json', 'event_comparison.json', 'model_manifest.json', 'source_inventory.json', 'verification.json')]
    inputs += [LOC / 'samples.json', Path(__file__).with_name('eye_reference_20261116.py')]
    originals = {str(p): sha(p) for p in inputs}
    real = read(REC / 'real_samples.json')
    assert len(real) == 87 and sum(x['label'] for x in real) == 8
    assert all(type(x['label']) is int and x['label'] in (0, 1) and x['subject_id'] != 1 for x in real)
    assert len({x['id'] for x in real}) == len(real)
    assert all(x['id'] == f"{x['source_id']}_{x['frame_index']:06d}" for x in real)
    segments = read(CLOSE / 'segments.json')
    frames = read(CLOSE / 'frames.json')
    accepted = read(CLOSE / 'accepted_events.json')
    models = read(CLOSE / 'model_manifest.json')
    runs = read(REC / 'reader_runs.json')
    predictions = read(REC / 'reader_predictions.json')
    coords = read(LOC / 'samples.json')
    assert read(REC / 'verification.json')['passed'] and read(CLOSE / 'verification.json')['passed']
    for split, manifest in models.items():
        for model in manifest['models']:
            assert sha(model['path']) == model['sha256']
            if split == 'original_fold0':
                assert model['training_people'] == TRAIN and model['evaluation_people'] == EVAL
    sources = set(x['source_id'] for x in real)
    sources.update(s['source_id'] for s in segments if s['source'].get('dataset') == 'DROZY')
    assert all(s.split('-')[0] != '1' for s in sources)
    source_audit = []
    sequences = {}
    for source_id in sorted(sources):
        assert int(source_id.split('-')[0]) != 1
        time_file = ROOT / f'data/DROZY/timestamps/{source_id}.txt'
        landmark_file = ROOT / f'data/DROZY/annotations-auto/{source_id}-s2.txt'
        originals[str(time_file)] = sha(time_file)
        t = np.loadtxt(time_file)[:, -1] / 1000
        if landmark_file.exists():
            originals[str(landmark_file)] = sha(landmark_file)
            pts = np.loadtxt(landmark_file)
            assert pts.shape == (len(t), 136), (source_id, pts.shape, len(t))
            raw, reason = ear(pts)
            missing_source = False
        else:
            raw = np.full((len(t), 2), np.nan)
            reason = np.full(raw.shape, 'no_eyelid_points', dtype='<U40')
            missing_source = True
        a = native_reference(t, raw)
        a['raw_reason'] = reason
        a['normalized_reason'][reason == 'no_eyelid_points'] = 'no_eyelid_points'
        a['frame_index'] = np.arange(len(t))
        sequences[source_id] = a
        np.savez_compressed(out / f'native_{source_id}.npz', **a)
        source_audit.append(dict(source_id=source_id, person=int(source_id.split('-')[0]), frames=len(t),
            time_file=str(time_file), landmark_file=str(landmark_file), missing_landmark_source=missing_source,
            time_sha256=originals[str(time_file)], landmark_sha256=originals.get(str(landmark_file)),
            raw_both_valid=int(a['raw_valid'].all(axis=1).sum()), normalized_both_valid=int(a['normalized_valid'].all(axis=1).sum()),
            raw_missing_per_eye=(~a['raw_valid']).sum(axis=0), normalized_missing_per_eye=(~a['normalized_valid']).sum(axis=0),
            first_reference_seconds=[float(t[np.flatnonzero(a['normalized_valid'][:, e])[0]]) if a['normalized_valid'][:, e].any() else None for e in range(2)],
            no_future=bool(np.all(a['reference_time'] <= t) and np.all(a['reference_source_time'] <= a['reference_time'])),
            artifact=f'native_{source_id}.npz'))
        print(f"SOURCE {source_id}: native={len(t)} raw_pair={source_audit[-1]['raw_both_valid']} norm_pair={source_audit[-1]['normalized_both_valid']}", flush=True)
    exact = []
    for x in real:
        a = sequences[x['source_id']]
        i = x['frame_index']
        exact.append(dict(id=x['id'], source_id=x['source_id'], frame_index=i, subject_id=x['subject_id'],
            source_seconds=float(a['times'][i]), label=x['label'], label_scope=x['label_origin'],
            cohort='original_fold0_eval' if x['subject_id'] in EVAL else 'train',
            raw_eyes=a['raw'][i].tolist(), reference_eyes=a['reference'][i].tolist(), relative_eyes=a['relative'][i].tolist(),
            raw_valid=a['raw_valid'][i].tolist(), normalized_valid=a['normalized_valid'][i].tolist(),
            raw_reason=a['raw_reason'][i].tolist(), normalized_reason=a['normalized_reason'][i].tolist(),
            reference_time=float(a['reference_time'][i]), reference_source_frame=int(a['reference_source_index'][i]),
            scores=dict(ear_raw=pair(a['raw'][i]), ear_normalized=pair(a['relative'][i])), reader_provenance={}))
    thresholds = select_thresholds(exact)
    # Lock before accessing any evaluation outcome; no reader threshold fitting.
    write(out / 'thresholds_train_only.json', thresholds)
    exact_by_id = {r['id']: r for r in exact}
    for p in predictions:
        if p['arm'] not in ARMS or p['stage'] != 'evaluation':
            continue
        assert p['split'] in ('original_fold0', 'person11')
        r = exact_by_id[p['id']]
        assert p['subject_id'] == r['subject_id'] and (p['label'] == 'closed') == bool(r['label'])
        assert p['arm'] not in r['reader_provenance'], 'duplicate exact reader ID'
        score = p['score'] if p['status'] == 'ok' else None
        if score is not None:
            assert 0 <= score <= 1 and np.isclose(score, np.mean(p['seed_scores']), atol=1e-7)
        r['scores'][p['arm']] = score
        r['reader_provenance'][p['arm']] = dict(split=p['split'], stage=p['stage'], status=p['status'],
            source='reader_predictions.json', threshold=.5, seed_scores=p['seed_scores'])
    for r in exact:
        for m in METHODS:
            r['scores'].setdefault(m, None)
        r['predictions'] = {m: prediction(r['scores'][m], m, thresholds) for m in METHODS}
    eval_rows = [r for r in exact if r['subject_id'] in EVAL]
    eleven_rows = [r for r in exact if r['subject_id'] == 11]
    assert (len(eval_rows), sum(r['label'] for r in eval_rows)) == (30, 3)
    assert (len(eleven_rows), sum(r['label'] for r in eleven_rows)) == (9, 1)
    metrics = dict(original_fold0_eval=metric_group(eval_rows, thresholds),
        person11_diagnostic=metric_group(eleven_rows, thresholds),
        train_diagnostic=metric_group([r for r in exact if r['subject_id'] in TRAIN], thresholds),
        all_exact_human_87_diagnostic=metric_group(exact, thresholds),
        interpretation='Four independent measurement arms,EAR shares auto68 coordinates;readers reuse frozen probabilities. No pooled independence claim across split/person exposures.',
        false_alarms_per_hour=None, reason_no_far='No fully rated negative intervals.', smoothing='none;sparse exact labels')
    write(out / 'metrics.json', metrics)
    write(out / 'exact_frame_comparison.json', exact)
    csvwrite(out / 'exact_frame_comparison.csv', exact)
    perperson = []
    groupcounts = []
    for group, value in metrics.items():
        if isinstance(value, dict) and 'per_person' in value:
            for scope in ('per_person', 'per_person_ear_common', 'per_person_four_method_common'):
                for person, table in value[scope].items():
                    for method, stat in table.items():
                        perperson.append(dict(group=group, scope=scope, person=person, method=method, **stat))
            for scope in ('full_group_individual_coverage', 'ear_common', 'four_method_common'):
                for method, stat in value[scope].items():
                    groupcounts.append(dict(group=group, scope=scope, method=method, **stat))
    csvwrite(out / 'per_person_counts.csv', perperson)
    csvwrite(out / 'counts.csv', groupcounts)
    coord_keys = {(x['source_id'], x['frame_index']): x for x in coords}
    intersection = [dict(id=r['id'], label=r['label'], subject_id=r['subject_id'], source_id=r['source_id'],
        frame_index=r['frame_index'], coordinate_split=coord_keys[r['source_id'], r['frame_index']]['split'],
        coordinate_scope='manual_coordinates_only_no_eye_state') for r in exact if (r['source_id'], r['frame_index']) in coord_keys]
    assert len(intersection) == 5 and sum(r['label'] for r in intersection) == 2
    label_audit = dict(total_pairs=87, open_pairs=79, closed_pairs=8,
        train=dict(pairs=57, closed=5, open=52), original_fold0_eval=dict(pairs=30, closed=3, open=27),
        person11=dict(pairs=9, closed=1, open=8, overlaps_train_for_ear_threshold=True),
        coordinate_intersection=dict(pairs=5, open=3, closed=2, rows=intersection),
        corrections=['87 total has8closed;5closed is TRAIN count,not total.',
                     'Coordinate intersection has3open2closed;closed IDs4-2_000000 and10-3_000002;prior4open1closed narrative is incorrect.'],
        original_reports_modified=False, exact_numeric_labels_verified=True,
        no_label_expansion='Eye-pair labels used once per exact frame,never duplicated per eye or propagated over events.')
    write(out / 'label_audit_corrections.json', label_audit)
    exposure = []
    original_index = {x['id']: i for i, x in enumerate(real)}
    for r in exact:
        active = [x for x in runs if x['stage'] == 'evaluation' and x['arm'] in ARMS]
        exposure.append(dict(id=r['id'], subject_id=r['subject_id'], ear_threshold_selection=r['id'] in thresholds['ear_raw']['training_ids'],
            reader_exact_fit_exposures=[f"{x['split']}:{x['arm']}:seed{x['seed']}" for x in active if original_index[r['id']] in x['training_indices']],
            reader_person_fit_exposures=[f"{x['split']}:{x['arm']}:seed{x['seed']}" for x in active if r['subject_id'] in x['training_people']],
            reader_prediction_sets=r['reader_provenance'],
            localizer_person_fit=r['subject_id'] in models['original_fold0']['localizer_fit_people'],
            localizer_person_selection=r['subject_id'] in models['original_fold0']['localizer_selection_people'],
            detector_person_selection=r['subject_id'] in read(REC / 'protocol.json')['detector_selection_people'],
            exact_coordinate_split=coord_keys.get((r['source_id'], r['frame_index']), {}).get('split'),
            already_examined_development_data=True, independent_final=False))
    write(out / 'exposure_audit.json', dict(exact_frames=exposure, model_manifest=models,
        prior_source_inventory=read(CLOSE / 'source_inventory.json'),
        ear_source='DROZY provided auto68,NOT EyeCropNet/PFLD;coordinate fitting provenance of supplied auto68 not certified here.',
        caution='Original fold excludes evaluation people from reader fitting;localizer/detector and prior examination exposures remain. Person11 is in EAR threshold TRAIN;person11 comparison is diagnostic only.'))
    timelines, coverage, event_rows, event_runs = [], [], [], []
    prior_events = read(CLOSE / 'event_comparison.json')
    for segment in sorted(segments, key=lambda s: PRIORITY.index(s['id']) if s['id'] in PRIORITY else len(PRIORITY)):
        sid, name = segment['source_id'], segment['id']
        old = [r for r in frames if r['segment_id'] == name]
        assert old and all(r['source_id'] == sid for r in old)
        shard = CLOSE / f'video/{name}/frames.json'
        if shard.exists():
            originals[str(shard)] = sha(shard)
            saved = read(shard)
            assert len(saved) == len(old)
            assert [(x['frame_index'], x['source_seconds'], x['scores']) for x in saved] == [(x['frame_index'], x['source_seconds'], x['scores']) for x in old]
        assert all(b['source_seconds'] > a['source_seconds'] for a, b in zip(old, old[1:]))
        if sid in sequences:
            a = sequences[sid]
            expected = np.flatnonzero((a['times'] >= segment['start']) & (a['times'] < segment['end']))
            assert [x['frame_index'] for x in old] == expected.tolist(), name
        rows = []
        for r in old:
            i, t = r['frame_index'], r['source_seconds']
            if sid in sequences:
                assert abs(a['times'][i] - t) < 1e-8
                raw, ref, rel = a['raw'][i], a['reference'][i], a['relative'][i]
                rawmask, normmask = a['raw_valid'][i], a['normalized_valid'][i]
                rawreason, normreason = a['raw_reason'][i].tolist(), a['normalized_reason'][i].tolist()
                rt, ri = float(a['reference_time'][i]), int(a['reference_source_index'][i])
            else:
                raw = ref = rel = np.full(2, np.nan)
                rawmask = normmask = np.zeros(2, bool)
                rawreason = normreason = ['no_eyelid_points'] * 2
                rt, ri = None, None
            scores = dict(ear_raw=pair(raw), ear_normalized=pair(rel))
            for m in ARMS:
                score = r['scores'].get(m, {}).get('mean') if r['status'] == 'ok' else None
                if score is not None:
                    assert np.isclose(score, np.mean(r['scores'][m]['per_seed']), atol=1e-7)
                scores[m] = score
            rows.append(dict(segment=name, source_id=sid, frame_index=i, source_seconds=t,
                raw_eyes=raw.tolist(), reference_eyes=ref.tolist(), relative_eyes=rel.tolist(),
                raw_valid=rawmask.tolist(), normalized_valid=normmask.tolist(),
                raw_reason=rawreason, normalized_reason=normreason, reference_time=rt, reference_source_frame=ri,
                ear_raw=scores['ear_raw'], ear_normalized=scores['ear_normalized'],
                matched_baseline=scores['matched_baseline'], hard_50pct=scores['hard_50pct'],
                states={m: ('unknown' if prediction(scores[m], m, thresholds) is None else 'closed' if prediction(scores[m], m, thresholds) else 'open') for m in METHODS},
                reader_status=r['status'], reader_model_split=r['model_split'],
                visibility='unverified', exact_human_label=exact_by_id.get(f'{sid}_{i:06d}', {}).get('label'),
                accepted_event_label_not_propagated=True))
        csvwrite(out / f'timeline_{name}.csv', rows)
        timelines.extend(rows)
        times = [r['source_seconds'] for r in rows]
        support = np.maximum(0., np.minimum.reduce([np.full(len(rows), segment['nominal_interval']),
            np.diff(times + [segment['end']]), segment['end'] - np.asarray(times)]))
        common = np.asarray([all(r[m] is not None for m in METHODS) for r in rows])
        common2 = np.asarray([all(r[m] is not None for m in METHODS[:2]) for r in rows])
        for m in METHODS:
            valid = np.asarray([r[m] is not None for r in rows])
            reason_counts = collections.Counter()
            for r in rows:
                if r[m] is None:
                    reason = '|'.join(r['raw_reason'] if m == 'ear_raw' else r['normalized_reason']) if m in METHODS[:2] else r['reader_status']
                    reason_counts[reason] += 1
            threshold = thresholds[m]['selected_threshold'] if m in METHODS[:2] else .5
            predicted = raw_runs(times, [r[m] for r in rows], m, threshold, segment['end'], segment['nominal_interval'])
            event_runs.extend(dict(segment=name, method=m, **p) for p in predicted)
            event_rows.extend(event_diagnostics(segment, m, predicted, accepted))
            coverage.append(dict(segment=name, source_id=sid, method=m, reader_split=segment['model_split'],
                frames=len(rows), supported_frames=int(valid.sum()), missing_frames=int((~valid).sum()),
                frame_coverage=float(valid.mean()), segment_seconds=segment['end'] - segment['start'],
                supported_seconds=float(support[valid].sum()), unknown_seconds=float(segment['end'] - segment['start'] - support[valid].sum()),
                raw_norm_common_frames=int(common2.sum()), four_method_common_frames=int(common.sum()),
                raw_norm_common_seconds=float(support[common2].sum()), four_method_common_seconds=float(support[common].sum()),
                missing_reasons=dict(reason_counts), fully_rated_negative=False,
                visibility_confirmed_seconds=0., independent_final=False))
        print(f'SEGMENT {name}: {len(rows)} native frames, four-common={int(common.sum())}', flush=True)
    write(out / 'timelines.json', timelines)
    write(out / 'coverage.json', coverage)
    csvwrite(out / 'coverage.csv', coverage)
    write(out / 'event_overlap_diagnostics.json', event_rows)
    csvwrite(out / 'event_overlap_diagnostics.csv', event_rows)
    write(out / 'raw_score_runs.json', event_runs)
    # Verify reused readers retain the prior timing results too.
    lookup = {(x['segment'], x['method'], x['event_id']): x for x in event_rows if x['method'] in ARMS}
    for p in prior_events:
        q = lookup[p['segment'], p['arm'], p['event_id']]
        assert p['temporal_overlap_observed'] == q['temporal_overlap_observed']
        for k, other in [('overlap_seconds', 'overlap_seconds'), ('start_delta_seconds', 'onset_deviation_seconds'), ('end_delta_seconds', 'offset_deviation_seconds')]:
            assert p[k] is None and q[other] is None or p[k] is not None and q[other] is not None and np.isclose(p[k], q[other], atol=1e-8), (p, q)
    assert all(r['ear_raw'] is None and r['ear_normalized'] is None and r['raw_reason'] == ['no_eyelid_points'] * 2 for r in timelines if r['segment'] == 'S_TURN')
    assert len([r for r in timelines if r['segment'] == 'S_TURN']) > 0
    assert all(sha(p) == digest for p, digest in originals.items()), 'input changed during run'
    verification.update(passed=True, full_native_sequences=True, native_sources=len(sequences),
        native_frames=sum(len(a['times']) for a in sequences.values()),
        no_future_all_native=all(x['no_future'] for x in source_audit),
        same_current_raw_for_both_ear=True, no_new_labels=True, person1_not_read=True,
        equal_train_threshold_budget_19=True, original_fold0_counts_30_3_27=True, person11_counts_9_1_8=True,
        readers_reused_no_fit=True, reader_probabilities_verified=True, prior_event_reader_results_reproduced=True,
        missing_synthetic_eyelids_stay_unknown=True, input_hashes_preserved=True,
        exact_numeric_label_and_coordinate_counts_verified=True,
        source_missing_raw_vs_calibration_pending_separate=True, no_far_per_hour=True,
        no_smoothing=True, no_html=True)
    write(out / 'verification.json', verification)
    write(out / 'source_audit.json', source_audit)
    write(out / 'input_manifest.json', dict(files=[dict(path=p, sha256=h) for p, h in originals.items()],
        evaluator_sha256=sha(__file__), reference_config=CONFIG, training_people=TRAIN, evaluation_people=EVAL,
        priority_segments=PRIORITY, grid_hz=5, native_ear_source='DROZY supplied auto68 2D',
        reference_mapping='latest grid_time<=native_time;grid source latest source_time<=grid_time;native EAR always current frame',
        npz_schema='Per-eye arrays order36:42,42:48. times/frame_index/raw/reference/relative/raw_valid/normalized_valid/reasons;grid_* calibration audit. NaN=unknown;never closed.',
        label_counts=label_audit, reader_threshold=.5, far_per_hour=None,
        events='one-to-one maximum positive overlap;accepted side unknown;no pair recall;uncertainty unspecified;end=last closed timestamp+nominal interval matches prior closeout;coverage separately clipped'))
    report(out, metrics, thresholds, label_audit, source_audit, event_rows, verification)
    print('DONE ' + json.dumps(clean(dict(output=str(out), verification_passed=True,
        thresholds={m: thresholds[m]['selected_threshold'] for m in METHODS[:2]},
        original_fold0=metrics['original_fold0_eval']['four_method_common'])), ensure_ascii=True), flush=True)


def report(out, metrics, thresholds, audit, sources, events, verification):
    lines = ['# Đối chiếu trạng thái mắt — kết quả đã chạy', '',
        'Đã giữ nguyên nhãn và báo cáo gốc. Không tạo HTML, không đọc người 1, không huấn luyện bộ đọc, không chạy O/LOPO/KSS.', '',
        f"Nhãn thật: **87 cặp = 79 mở + 8 nhắm**. TRAIN (nhóm chọn ngưỡng): 57 cặp, 5 nhắm. Nhóm đánh giá original_fold0: 30 cặp, 3 nhắm/27 mở. Person11: 9 cặp, 1 nhắm/8 mở; người11 thuộc TRAIN của ngưỡng EAR, vì vậy bảng này chỉ là chẩn đoán.", '',
        'Đính chính mới: giao nhãn tọa độ có 5 cặp, 3 mở/2 nhắm. Hai cặp nhắm là `4-2_000000`, `10-3_000002`. Tọa độ không được biến thành nhãn trạng thái mắt.', '',
        'EAR (Eye Aspect Ratio) là tỷ lệ khoảng cách dọc mí trên độ rộng mắt, không có đơn vị. EAR thấp được dự đoán nhắm. Bản chuẩn hóa lấy EAR hiện tại chia mức tham chiếu của từng mắt. Hai bản dùng cùng tọa độ auto68 có sẵn của DROZY; đây không phải đầu ra EyeCropNet/PFLD.', '',
        'Tham chiếu lấy phân vị90% trong600giây trước/hiện tại, 5mẫu/giây, tối thiểu50mẫu trải9,8giây, cập nhật1giây/lần, chỉ tăng, đặt lại sau khoảng thiếu>30giây. Mẫu chưa đủ tham chiếu giữ unknown (chưa biết). Đây là mức mở đại diện không cần nhãn, chưa được xác nhận là mức mở sinh lý bình thường.', '',
        f"Đã tính đủ {sum(s['frames'] for s in sources):,} khung hình gốc của {len(sources)} phiên cần dùng. Tham chiếu lấy từ thời điểm gần nhất không vượt thời điểm khung hiện tại; EAR thô luôn của chính khung đó. `native_*.npz` lưu toàn chuỗi, gồm cả giá trị thiếu và nguyên nhân. `timeline_*.csv` và `timelines.json` giữ tất cả khung trong đoạn, kể cả S_TURN không có điểm mí (`no_eyelid_points`).", '',
        'Mỗi bản EAR được thử đúng19ngưỡng tại các phân vị5%,10%,…,95% của cùng tập ảnh TRAIN có đủ cả hai mắt và đủ tham chiếu. Chọn độ chính xác cân bằng cao nhất, hòa thì F1 trung bình hai lớp cao nhất. Nhóm đánh giá không tham gia chọn ngưỡng. Nhãn cặp dùng một lần trên trung bình hai mắt, không nhân thành hai nhãn riêng.', '']
    for m in METHODS[:2]:
        x = thresholds[m]
        lines.append(f"- `{m}`: ngưỡng **{x['selected_threshold']:.8f}**; chọn từ {len(x['training_ids'])} ảnh TRAIN ({x['training_closed']} nhắm/{x['training_open']} mở); chi tiết19lần thử trong `thresholds_train_only.json`.")
    for group, title in [('original_fold0_eval', 'Nhóm đánh giá chính original_fold0'), ('person11_diagnostic', 'Nhóm person11 — chẩn đoán')]:
        g = metrics[group]
        lines += ['', f'## {title}', '',
            'TP = nhắm nhận đúng; FN = nhắm bị đoán mở; FP = mở bị đoán nhắm; TN = mở nhận đúng. Thiếu đầu ra được đếm riêng. BA là trung bình tỷ lệ nhận đúng nhắm và mở, chỉ tính trên ảnh có đầu ra.', '',
            f"So sánh công bằng trên cùng **{len(g['four_method_common_ids'])} mã ảnh** mà cả4phương pháp hỗ trợ:", '',
            '| Phương pháp | TP | FN | FP | TN | BA | F1 trung bình |', '|---|---:|---:|---:|---:|---:|---:|']
        for m, s in g['four_method_common'].items():
            ba = f"{s['balanced_accuracy']:.4f}" if s['balanced_accuracy'] is not None else 'không đủ lớp'
            f1 = f"{s['macro_f1']:.4f}" if s['macro_f1'] is not None else '—'
            lines.append(f"| {m} | {s['TP']} | {s['FN']} | {s['FP']} | {s['TN']} | {ba} | {f1} |")
        lines += ['', 'Trên toàn nhóm, giữ độ phủ riêng (số ảnh có đầu ra/tổng ảnh):', '',
            '| Phương pháp | Có đầu ra/tổng | Thiếu nhắm | Thiếu mở | TP/FN/FP/TN |', '|---|---:|---:|---:|---|']
        for m, s in g['full_group_individual_coverage'].items():
            lines.append(f"| {m} | {s['supported']}/{s['total']} | {s['missing_closed']} | {s['missing_open']} | {s['TP']}/{s['FN']}/{s['FP']}/{s['TN']} |")
    lines += ['', '## Chồng lấn sự kiện và giới hạn', '',
        'Nhãn sự kiện đã được chấp nhận chưa xác định bên mắt. Chỉ đo chồng lấn thời gian, không báo khả năng nhận đúng sự kiện của cả cặp mắt. Sai lệch bắt đầu/kết thúc/thời lượng tính bằng giây so với mốc đã nhận; độ bất định mốc chưa được cung cấp. Các chuỗi dự đoán không làm mượt, ngắt khi thiếu hoặc có khoảng trống thời gian.', '',
        '| Đoạn | Phương pháp | Chồng lấn (giây) | Lệch bắt đầu | Lệch kết thúc | Lệch thời lượng |', '|---|---|---:|---:|---:|---:|']
    for e in events:
        if e['segment'] in ('E02', 'E03'):
            fmt = lambda v: '—' if v is None else f'{v:.3f}'
            lines.append('| ' + ' | '.join([e['segment'], e['method']] + [fmt(e[k]) for k in ('overlap_seconds', 'onset_deviation_seconds', 'offset_deviation_seconds', 'duration_deviation_seconds')]) + ' |')
    lines += ['',
        'Không tính FAR/hr (số báo nhầm mỗi giờ): chưa có khoảng âm được chấm đầy đủ. Không dùng các khung lân cận nhãn thưa làm nhãn mới. Độ phủ kỹ thuật không xác nhận mắt nhìn rõ.', '',
        'Các nguồn đã từng được xem trong phát triển. Bộ đọc bỏ người đánh giá khỏi huấn luyện của chính bộ chia đó, nhưng bộ định vị mắt và bước chọn bộ phát hiện có tiếp xúc người đánh giá theo manifest hiện tại. Xem `exposure_audit.json`; không coi đây là bộ đánh giá cuối độc lập. Không kết luận phương pháp thắng chung từ số ảnh nhắm ít và độ phủ khác nhau.', '',
        f"Kiểm tra tự chạy: **{'đạt' if verification['passed'] else 'chưa đạt'}**. Có kiểm tra tiền tố thời gian và thay đổi tương lai, thiếu từng mắt, đủ9,8giây, nguồn synthetic thiếu điểm mí vẫn unknown,19ngưỡng TRAIN mỗi bản, đối chiếu lại kết quả sự kiện bộ đọc cũ, và mã băm nguồn không đổi.", '',
        'Tệp chính: `metrics.json`, `per_person_counts.csv`, `exact_frame_comparison.json`, `coverage.json`, `event_overlap_diagnostics.json`, `verification.json`, `input_manifest.json`.', '',
        'Chạy lại bằng Python trong `.venv`: `python tools/eye_state_compare_20261116.py --out outputs/eye_learning_20261116_run01/eye`.', '']
    (out / 'KET_QUA.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/eye_learning_20261116_run01/eye')
    args = parser.parse_args()
    main(args.out)
