"""Build extra eye-motion proposals for a note-guided search without changing the rating snapshot."""
import argparse
import json
from pathlib import Path

import numpy as np

from build_assisted_review import PROJECT, geometry, runs
from core import atomic_json, digest, file_hash, require

POLICY = dict(open_reference_quantile=.75, closed_ratio=.76, min_blink_seconds=.09,
              min_closure_seconds=.42, cluster_max_separation_seconds=2.0, cluster_min_blinks=3)


def eye_proposals(sid, mapping, landmarks):
    frames = mapping['frames']
    times = np.array([f['source_seconds'] for f in frames])
    points = np.loadtxt(landmarks).reshape(-1, 68, 2)
    require(len(points) == len(frames), 'Số điểm mặt không khớp số ảnh.')
    valid = np.isfinite(points).all(axis=(1, 2)) & (points >= 0).all(axis=(1, 2)) & (points < [512, 424]).all(axis=(1, 2))
    eyes = np.full((len(times), 2), np.nan)
    for i in np.flatnonzero(valid):
        eyes[i] = geometry(points[i])[:2]
    valid &= (eyes > 0).all(axis=1) & (eyes <= 1.5).all(axis=1)
    eyes[~valid] = np.nan
    reference = np.nanquantile(eyes, POLICY['open_reference_quantile'], axis=0)
    require(np.isfinite(reference).all(), 'Không có số đo mắt để tính ngưỡng.')
    relative = eyes / reference
    low = (relative < POLICY['closed_ratio']).all(axis=1)
    cuts = [0, *sorted({g['after_frame'] for g in mapping['missing_ranges']}), len(times)]
    results = []

    def add(kind, a, b, description):
        results.append(dict(type=kind, session_id=sid, onset_frame=int(a), offset_frame=int(b),
                            start=float(times[a]), end=float(times[b]), origin='eye_geometry_v1', evidence=description))

    for left, right in zip(cuts, cuts[1:]):
        blinks = []
        for a, b in runs(low[left:right]):
            a, b = a + left, b + left
            if a == left or b == right or not valid[a-1] or not valid[b]:
                continue
            length = times[b] - times[a]
            if length >= POLICY['min_closure_seconds']:
                add('eye_closed', a, b, 'Hai tỷ lệ mở mắt hạ liên tiếp so với mức tham chiếu của phiên.')
            elif length >= POLICY['min_blink_seconds']:
                if blinks and (times[a] - times[blinks[-1][1]] > POLICY['cluster_max_separation_seconds']
                               or not valid[blinks[-1][1]:a].all()):
                    if len(blinks) >= POLICY['cluster_min_blinks']:
                        add('blink_cluster', blinks[0][0], blinks[-1][1], f'{len(blinks)} lần mí hạ ngắn gần nhau.')
                    blinks = []
                blinks.append((a, b))
        if len(blinks) >= POLICY['cluster_min_blinks']:
            add('blink_cluster', blinks[0][0], blinks[-1][1], f'{len(blinks)} lần mí hạ ngắn gần nhau.')
    return results, reference.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text('utf-8'))
    selection = json.loads((PROJECT/'outputs/temporal_annotation_20261104/bundles/coordinator/private/selection.json').read_text('utf-8'))
    keys = {row['session_id']: row['source_key'] for row in selection['selection']}
    matches, references = {}, {}
    for s in data['sessions']:
        sid = s['id']
        mapping = args.bundle/f'dataset/{sid}.json'
        landmarks = PROJECT/'data/DROZY/annotations-auto'/f'{keys[sid]}-s2.txt'
        require(file_hash(mapping) == s['map_sha256'], f'Bảng thời gian đã đổi ở {sid}.')
        require(file_hash(landmarks) == data['stats'][sid]['landmark_sha256'], f'Dữ liệu điểm mặt đã đổi ở {sid}.')
        matches[sid], references[sid] = eye_proposals(sid, json.loads(mapping.read_text('utf-8')), landmarks)
        print(sid, len(matches[sid]), flush=True)
    atomic_json(args.data.with_name('hint_signals.json'), dict(review_data_hash=digest(data), version='eye_geometry_v1',
                policy=POLICY, reference=references, matches=matches))


if __name__ == '__main__':
    main()
