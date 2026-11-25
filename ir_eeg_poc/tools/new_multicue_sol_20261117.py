"""Repurposed eye-input reliability audit. No fitting, fusion, or video access.

python -B -m tools.new_multicue_sol_20261117 --out <new-directory>
The historical filename retains the assigned write scope only.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/eye_learning_20261117_run02/current_O_final'
QUALITY = ROOT / 'outputs/feature_quality_05_20261111_run01'
DEFAULT = ROOT / 'outputs/eye_new_directions_20261117_run01/multicue'
PEOPLE = {2, 4, 6, 7, 9, 11}
EYE_FIELDS = ['ear_left', 'ear_right', 'eye0_native_width', 'eye0_native_height',
              'eye1_native_width', 'eye1_native_height', 'eye0_contrast',
              'eye1_contrast', 'eye0_laplacian_variance', 'eye1_laplacian_variance']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def table(path, rows):
    if not rows:
        return
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def number(value):
    return float(value) if value not in ('', None) else np.nan


def quantile(values):
    z = np.asarray(values, float); z = z[np.isfinite(z)]
    return dict(n=int(len(z)), q10_q50_q90=np.quantile(z, [.1, .5, .9]).tolist() if len(z) else None)


def run(out):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    predfile = ROOT / 'outputs/eye_alarm_20261117_run01/decision/predictions.csv'
    reviewfile = ROOT / 'outputs/eye_detail_ab_20261109_run01/old_labels.json'
    obsfile = ROOT / 'outputs/eye_fast_review_20261117_run01/machine_observations.json'
    auditfile = ROOT / 'outputs/e4a_human_ear_e30_audit_20261101/label_ear_join.json'
    sourcefiles = [DATA/'data.npz', DATA/'windows.json', DATA/'coordinate_source_manifest.json',
                   predfile, reviewfile, obsfile, auditfile, QUALITY/'features_with_quality.csv',
                   QUALITY/'source_inventory.csv', QUALITY/'source_provenance.json']
    before = {str(p.relative_to(ROOT)): sha(p) for p in sourcefiles}
    with np.load(DATA/'data.npz') as z:
        a = {k: z[k] for k in ['raw', 'source_missing', 'eye_valid', 'frame_indices',
                              'sample_times', 'actual_times', 'subjects', 'labels', 'window_ids']}
    meta = read(DATA/'windows.json')
    assert len(meta) == 247 and set(a['subjects']) == PEOPLE
    assert np.bincount(a['labels'], minlength=3).tolist() == [100, 65, 82]
    with predfile.open(encoding='utf-8-sig') as f:
        predictions = sorted(csv.DictReader(f), key=lambda x: int(x['index']))
    assert len(predictions) == 247
    for i, (m, p) in enumerate(zip(meta, predictions, strict=True)):
        assert int(p['index']) == i and p['window_id'] == m['window_id'] == a['window_ids'][i]
        assert int(p['subject']) == m['subject'] == a['subjects'][i]
        assert int(p['label']) == m['label'] == a['labels'][i]
        assert np.all(a['actual_times'][i] <= a['sample_times'][i] + 1e-9)
        assert np.all(a['actual_times'][i] >= m['history_start'] - 1e-9)
        assert np.all(a['sample_times'][i] < m['end'])
    needed = {(m['key'], int(fi)) for i, m in enumerate(meta) for fi in a['frame_indices'][i]}
    keys = {m['key'] for m in meta}
    with (QUALITY/'source_inventory.csv').open(encoding='utf-8-sig') as f:
        inv = {x['source_id']: x for x in csv.DictReader(f) if x['source_id'] in keys}
    protected = read(QUALITY/'source_provenance.json')['protected_files']
    provenance = []
    for s in read(DATA/'coordinate_source_manifest.json'):
        assert int(s['subject']) in PEOPLE
        for field, digest in [('coordinate_source', 'coordinate_sha256'),
                              ('timestamp_source', 'timestamp_sha256')]:
            path = ROOT / s[field]
            assert sha(path) == s[digest] == protected[str(path)], str(path)
        provenance.append(dict(key=s['key'], subject=s['subject'],
                               coordinate_sha256=s['coordinate_sha256'],
                               timestamp_sha256=s['timestamp_sha256']))
    # Exact (source, frame) lookup; the older full-face grid is never used as an eye-grid row index.
    # Do not import mouth, head, image-model predictions, observer O or KSS from this table.
    measured = {}; scanned = collections.Counter()
    with (QUALITY/'features_with_quality.csv').open(encoding='utf-8-sig', newline='') as f:
        for z in csv.DictReader(f):
            if z['source_id'] not in keys or z['dataset'] != 'DROZY':
                continue
            key = z['source_id']; scanned[key] += 1
            identity = (key, int(z['frame_index']))
            if identity not in needed:
                continue
            assert int(z['subject_id']) in PEOPLE and int(key.split('-')[0]) == int(z['subject_id'])
            assert z['source_sha256'] == inv[key]['sha256']
            assert identity not in measured
            measured[identity] = dict(source_seconds=float(z['source_seconds']),
                                      **{k: number(z[k]) for k in EYE_FIELDS})
    assert needed == set(measured), 'Missing exact frame: stop; no approximate substitution.'
    raw_diff = []; time_diff = []; quality_by_window = []; rows = []
    for i, m in enumerate(meta):
        selected = [measured[(m['key'], int(fi))] for fi in a['frame_indices'][i]]
        times = np.array([z['source_seconds'] for z in selected])
        td = np.abs(times - a['actual_times'][i]); time_diff.extend(td)
        assert np.all(td <= 1e-9)
        ear = np.array([[z['ear_left'], z['ear_right']] for z in selected])
        finite = np.isfinite(a['raw'][i]) & np.isfinite(ear)
        delta = np.abs(a['raw'][i][finite] - ear[finite]); raw_diff.extend(delta)
        assert np.all(delta < 1e-6)
        assert np.array_equal(~np.isfinite(a['raw'][i]), a['source_missing'][i])
        # Technical measurements are retained descriptively; no invented blur/visibility threshold.
        q = {k: float(np.nanmedian([z[k] for z in selected])) for k in EYE_FIELDS[2:]}
        quality_by_window.append(q)
        p = predictions[i]
        rows.append(dict(index=i, window_id=m['window_id'], subject=m['subject'], source_key=m['key'],
                         target_start_s=m['start'], target_end_s=m['end'], label=m['label'],
                         original_prediction=int(p['original_threeclass_prediction']),
                         binary_alert=int(p['B_binary_logistic']),
                         mean_raw30=float(np.nanmean(a['raw'][i])),
                         mean_raw_last5=float(np.nanmean(a['raw'][i, -25:])),
                         missing_eye_samples30=int(a['source_missing'][i].sum()),
                         missing_eye_samples_last5=int(a['source_missing'][i, -25:].sum()),
                         invalid_crop_eye_samples30=int((~a['eye_valid'][i]).sum()), **q))
    summaries = []
    for person, label in [(6, 0), (6, 1), (4, 0), (4, 1), (4, 2)]:
        for kind in ['all', 'alert_error', 'alert_correct']:
            ix = [i for i, r in enumerate(rows) if r['subject'] == person and r['label'] == label
                  and (kind == 'all' or ((r['binary_alert'] != int(label > 0)) == (kind == 'alert_error')))]
            if not ix:
                continue
            z = a['raw'][ix]; missing = a['source_missing'][ix]
            summaries.append(dict(person=person, label=label, kind=kind, n=len(ix),
                total_eye_samples30=int(z.size), missing_eye_samples30=int(missing.sum()),
                windows_no_missing30=int((~missing.any((1, 2))).sum()),
                windows_no_missing_last5=int((~missing[:, -25:].any((1, 2))).sum()),
                original_correct=sum(rows[i]['original_prediction'] == label for i in ix),
                binary_alert_count=sum(rows[i]['binary_alert'] for i in ix),
                mean_raw30=quantile([rows[i]['mean_raw30'] for i in ix]),
                mean_raw_last5=quantile([rows[i]['mean_raw_last5'] for i in ix]),
                native_crop_width=quantile([quality_by_window[i]['eye0_native_width'] for i in ix]),
                native_contrast=quantile([quality_by_window[i]['eye0_contrast'] for i in ix]),
                native_laplacian_variance=quantile([quality_by_window[i]['eye0_laplacian_variance'] for i in ix])))
    old = [z for z in read(reviewfile)['records'].values() if int(z['subject']) in {4, 6}]
    joins = {(z['key'], z['frame_index_0based'], z['eye']): z for z in read(auditfile)
             if int(z['subject']) in {4, 6}}
    matches = []
    for z in old:
        for i, m in enumerate(meta):
            if m['key'] != z['key']:
                continue
            for j in np.flatnonzero(a['frame_indices'][i] == z['frame_index']):
                assert abs(a['actual_times'][i, j] - z['actual_time_s']) < 1e-9
                matches.append(dict(sample_id=z['sample_id'], key=z['key'], frame=z['frame_index'],
                    source_seconds=z['actual_time_s'], index=i, window_id=m['window_id'],
                    subject=m['subject'], label=m['label'], in_target_final5=bool(j >= 125),
                    left_state=z['left_state'], right_state=z['right_state'],
                    raw_left=float(a['raw'][i, j, 0]), raw_right=float(a['raw'][i, j, 1]),
                    human_review_completed=z['human_review_completed'],
                    blur=bool(z['left_blur'] or z['right_blur']),
                    occluded=bool(z['left_occluded'] or z['right_occluded']),
                    wrong_crop=bool(z['left_wrong_crop'] or z['right_wrong_crop']),
                    historical_cache_pixel_match=all(joins[(z['key'], z['frame_index'], eye)]['cache_pixel_match']
                                                     for eye in ['left', 'right'])))
    observations = [z for z in read(obsfile) if int(z['subject']) in {4, 6}]
    write(out/'scope_correction.json', dict(request='User stopped head/nodding and mouth fusion.',
        executed_scope='eye-input reliability diagnostic only', model_fits=0, fullvideo_processing=0,
        new_generation=0, uploads=0, head_mouth_features_imported=0, person1_sources_opened=0,
        note='Mixed historical index files are filtered; person1 images/videos/landmarks/timestamps are never opened.'))
    write(out/'protocol.json', dict(no_new_models=True, no_new_thresholds=True,
        identity='exact source_key + frame_index; assert source timestamp to 1e-9 seconds',
        outer_results='existing predictions only, no selection/tuning; diagnostic development data',
        no_relative_or_nonlinear_experiment=True, quality='descriptive, not human visibility truth',
        source_sha256=before, script_sha256=sha(Path(__file__))))
    write(out/'source_inventory.json', dict(eye_sources=provenance, fullface_rows_for_allowed_keys=dict(scanned),
        exact_unique_frames=len(measured), eye_sample_appearances=247*150,
        max_timestamp_difference_seconds=float(max(time_diff)),
        max_raw_EAR_difference=float(max(raw_diff)), video_decode_count=0,
        excluded_features='mouth, head, pose, KSS, historical learned image outputs'))
    write(out/'group_summaries.json', summaries)
    table(out/'window_reliability.csv', rows)
    table(out/'prior_human_exact_matches.csv', matches)
    write(out/'prior_machine_observations.json', observations)
    write(out/'review_coverage.json', dict(
        unique_human_frames_matched=len({(z['key'], z['frame']) for z in matches}),
        matched_frame_appearances=len(matches),
        unique_human_frames_person6=len({(z['key'], z['frame']) for z in matches if z['subject'] == 6}),
        unique_human_frames_person4=len({(z['key'], z['frame']) for z in matches if z['subject'] == 4}),
        person4_O0_target_human_frames=len({(z['key'], z['frame']) for z in matches
            if z['subject'] == 4 and z['label'] == 0 and z['in_target_final5']}),
        machine_observations=len(observations),
        machine_observations_human_confirmed=sum(bool(z.get('human_confirmed')) for z in observations),
        label_caution='O is not frame eye-state truth; repeated overlapping histories do not add reviewed frames.'))
    unchanged = {str(p.relative_to(ROOT)): sha(p) == before[str(p.relative_to(ROOT))] for p in sourcefiles}
    assert all(unchanged.values())
    write(out/'verification.json', dict(original_inputs_unchanged=unchanged, passed=True,
        model_fits=0, all_37050_samples_exact_identity=True, original_labels_edited=0,
        elapsed_seconds=round(time.perf_counter()-start, 2)))
    print(json.dumps(dict(out=str(out), summaries=summaries,
                         coverage=read(out/'review_coverage.json')), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT)
    run(p.parse_args().out)
