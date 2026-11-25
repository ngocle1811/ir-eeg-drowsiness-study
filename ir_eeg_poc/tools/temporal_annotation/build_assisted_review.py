"""Build a local assisted-review list from a rating snapshot and DROZY geometry."""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from core import atomic_json, file_hash, require

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from sequence_features import calibration, geometry, pose

POLICY = dict(eye_baseline_quantile=.75, eye_baseline_fraction=.62, eye_min_seconds=.8,
              mouth_floor=.34, mouth_above_median=.18, mouth_min_seconds=.8,
              pitch_prominence_degrees=9, pitch_min_seconds=.25, pitch_max_seconds=2.5)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def session_candidates(session, mapping, files, camera, distortion):
    frames = mapping['frames']
    times = np.array([f['source_seconds'] for f in frames])
    require(np.array_equal(np.loadtxt(files['timestamps'], dtype=int)[:, -1] / 1000, times),
            'Mốc thời gian không khớp bảng ảnh nguồn.')
    shapes = np.loadtxt(files['landmarks']).reshape(-1, 68, 2)
    require(len(shapes) == len(frames), 'Số dòng điểm mặt không khớp số ảnh nguồn.')
    valid = np.isfinite(shapes).all(axis=(1, 2)) & (shapes >= 0).all(axis=(1, 2))
    valid &= (shapes < [512, 424]).all(axis=(1, 2))
    ratios = np.full((len(times), 3), np.nan)
    pitch = np.full(len(times), np.nan)
    for i in np.flatnonzero(valid):
        ratios[i] = geometry(shapes[i])
        pitch[i] = pose(shapes[i], camera, distortion)[0][0]
    ratios[(ratios < 0) | (ratios > 1.5)] = np.nan
    eye = np.nanquantile(ratios[:, :2], POLICY['eye_baseline_quantile'], axis=0)
    mouth = max(POLICY['mouth_floor'], np.nanmedian(ratios[:, 2]) + POLICY['mouth_above_median'])
    eye_threshold = eye * POLICY['eye_baseline_fraction']
    cuts = [0, *sorted({g['after_frame'] for g in mapping['missing_ranges']}), len(times)]
    items = []

    def add(kind, start, end, evidence):
        if not 0 <= start < end < len(times):
            return
        sid = session['id']
        items.append(dict(id=f'{sid}:{kind}:{start}:{end}', session_id=sid, type=kind,
                          start=float(times[start]), end=float(times[end]), onset_frame=int(start),
                          offset_frame=int(end), origin='geometry_rule', evidence=evidence))

    def contiguous(mask, left, right, minimum, kind, evidence):
        for a, b in runs(mask[left:right]):
            start, end = a + left, b + left
            # Only use an end frame observed within this same uninterrupted segment.
            if end < right and times[end] - times[start] >= minimum:
                add(kind, start, end, evidence)

    low_eyes = (ratios[:, :2] < eye_threshold).all(axis=1)
    open_mouth = ratios[:, 2] >= mouth
    for left, right in zip(cuts, cuts[1:]):
        contiguous(low_eyes, left, right, POLICY['eye_min_seconds'], 'eye_closed',
                   f'Hai tỷ lệ mở mắt dưới {eye_threshold[0]:.3f} và {eye_threshold[1]:.3f} liên tiếp.')
        contiguous(open_mouth, left, right, POLICY['mouth_min_seconds'], 'yawn',
                   f'Tỷ lệ mở miệng trên {mouth:.3f} liên tiếp. Cần xem diễn biến để phân biệt ngáp với nói.')
        for a, b in runs(np.isfinite(pitch[left:right])):
            lo, hi = left + a, left + b
            if hi - lo < 5:
                continue
            # Pitch can change in either direction depending on the head/camera geometry.
            smoothed = np.convolve(pitch[lo:hi], np.ones(5) / 5, mode='valid')
            for sign in (-1, 1):
                _, peaks = find_peaks(sign * smoothed, prominence=POLICY['pitch_prominence_degrees'], width=1)
                for l, r, prominence in zip(peaks['left_ips'], peaks['right_ips'], peaks['prominences']):
                    start, end = lo + int(np.floor(l)) + 2, lo + int(np.ceil(r)) + 2
                    if POLICY['pitch_min_seconds'] <= times[end] - times[start] <= POLICY['pitch_max_seconds']:
                        add('head_nod', start, end, f'Góc cúi/ngẩng lệch khoảng {prominence:.1f}° rồi đổi chiều. Có thể là cử động chủ động.')
    stats = dict(frames=len(times), valid_eye_frames=int(np.isfinite(ratios[:, :2]).all(axis=1).sum()),
                 valid_mouth_frames=int(np.isfinite(ratios[:, 2]).sum()), valid_pitch_frames=int(np.isfinite(pitch).sum()),
                 eye_threshold=eye_threshold.tolist(), mouth_threshold=float(mouth),
                 landmark_sha256=file_hash(files['landmarks']))
    return items, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    manifest = json.loads((bundle / 'dataset/manifest.json').read_text('utf-8'))
    audit = json.loads((args.audit / 'audit.json').read_text('utf-8'))
    require(audit['dataset_hash'] == manifest['dataset_hash'] and not audit['structural_issues'],
            'Bản kiểm nhãn không khớp bộ video.')
    snapshot = (args.audit / 'source_snapshot.sqlite3').resolve()
    require(file_hash(snapshot) == audit['snapshot_sha256'], 'Bản chụp nhãn đã thay đổi.')
    regions = [r for r in json.loads((args.audit/'review_queue.json').read_text('utf-8'))['regions'] if r['role'] == 'pilot']
    for r in regions:
        r['id'] = f"{r['session_id']}:region:{r['start']}:{r['end']}"
    selection = json.loads((PROJECT / 'outputs/temporal_annotation_20261104/bundles/coordinator/private/selection.json').read_text('utf-8'))
    keys = {s['session_id']: s['source_key'] for s in selection['selection']}
    data = PROJECT / 'data/DROZY'
    camera, distortion = calibration()
    candidates, stats = [], {}
    sessions = [s for s in manifest['sessions'] if s['role'] == 'pilot']
    for session in sessions:
        sid = session['id']
        key = keys[sid]
        files = dict(video=data/'videos_i8'/f'{key}.mp4', timestamps=data/'timestamps'/f'{key}.txt',
                     landmarks=data/'annotations-auto'/f'{key}-s2.txt')
        for name in ('video', 'timestamps'):
            require(file_hash(files[name]) == session['source_hashes'][name], f'Nguồn {name} không khớp {sid}.')
        map_path = bundle / f'dataset/{sid}.json'
        require(file_hash(map_path) == session['map_sha256'], f'Bảng ảnh nguồn đã đổi {sid}.')
        mapping = json.loads(map_path.read_text('utf-8'))
        found, stats[sid] = session_candidates(session, mapping, files, camera, distortion)
        for c in found:
            overlaps = [r for r in regions if r['session_id'] == sid and r['start'] < c['end'] and r['end'] > c['start']]
            c['priority'] = min((r['priority'] for r in overlaps), default=4)
        candidates.extend(found)
        print(f'{sid}: {len(found)} candidates', flush=True)
    with sqlite3.connect(snapshot.as_uri() + '?mode=ro', uri=True) as db:
        ratings = [json.loads(b) for b, in db.execute("select body from records where kind='rating'")]
    pilot_ids = {s['id'] for s in sessions}
    ratings = [{k: r[k] for k in ('session_id', 'target_start', 'target_end', 'value', 'status', 'needs_review')}
               for r in ratings if r['scale_type'] == 'observation' and r['session_id'] in pilot_ids]
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out/'review_data.json'
    require(not destination.exists(), 'Đã có danh sách rà. Chọn thư mục mới để tránh đổi danh sách đang duyệt.')
    atomic_json(destination, dict(schema_version=1, dataset_hash=manifest['dataset_hash'],
                                  snapshot_sha256=audit['snapshot_sha256'], snapshot_time=audit['audited_at_utc'],
                                  policy=POLICY, stats=stats, sessions=sessions, regions=regions, ratings=ratings,
                                  candidates=sorted(candidates, key=lambda c: (c['priority'], c['session_id'], c['start']))))


if __name__ == '__main__':
    main()
