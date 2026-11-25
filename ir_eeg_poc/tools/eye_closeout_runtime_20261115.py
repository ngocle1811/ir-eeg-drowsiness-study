"""Frozen image/video eye pipeline. No fitting and no inferred visibility labels."""
import argparse
import json
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from . import face_eye_recovery_20261115 as p

ROOT = p.ROOT
ARMS = ['matched_baseline', 'hard_50pct']
SEEDS = [11, 29, 47]
VERSION = 'eye-closeout-20261115-v1'


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')


def model_manifest(split='original_fold0', stage='evaluation'):
    records = p.read(p.OUT / 'reader_runs.json')
    models = []
    for arm in ARMS:
        for seed in SEEDS:
            info = next(x for x in records if (x['split'], x['stage'], x['arm'], x['seed']) == (split, stage, arm, seed))
            path = p.OUT / 'models' / info['checkpoint']
            assert p.sha(path) == info['checkpoint_sha256']
            models.append(dict(path=str(path), sha256=info['checkpoint_sha256'], arm=arm, seed=seed,
                               training_people=info['training_people'], evaluation_people=info['evaluation_people'],
                               synthetic_source_subjects=info['synthetic_source_subjects'], normalizer=info['normalizer']))
    return dict(version=VERSION, split=split, stage=stage, models=models,
                detector=dict(path=str(p.geometry.legacy.DETECTOR), sha256=p.sha(p.geometry.legacy.DETECTOR), threshold=.85),
                localizer=dict(path=str(p.LOCALIZER / 'eye_crop_ensemble.onnx'),
                               sha256=p.sha(p.LOCALIZER / 'eye_crop_ensemble.onnx'),
                               preprocessing=p.read(p.LOCALIZER / 'onnx_export.json')),
                localizer_fit_people=[5, 6, 7, 8, 9, 12, 13, 14], localizer_selection_people=[3, 10],
                threshold=.5, score_scope='eye_pair_not_individual_eyes', seeds=SEEDS)


class Runtime:
    def __init__(self, manifest):
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        for component in ['detector', 'localizer']:
            assert p.sha(manifest[component]['path']) == manifest[component]['sha256']
        self.manifest = manifest
        self.detector = p.create_detector(.85)
        self.localizer = p.create_localizer()
        self.models = {arm: [] for arm in ARMS}
        for record in manifest['models']:
            assert p.sha(record['path']) == record['sha256']
            checkpoint = torch.load(record['path'], map_location='cpu', weights_only=False)
            info = checkpoint['info']
            for key in ['training_people', 'synthetic_source_subjects', 'normalizer', 'arm', 'seed']:
                assert info[key] == record[key], (key, record['path'])
            assert not set(info['training_people']) & set(record['evaluation_people'])
            assert not set(map(str, record['evaluation_people'])) & set(info['synthetic_source_subjects'])
            model = p.architecture()()
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            self.models[record['arm']].append((model, record['normalizer']))

    def scores(self, pairs):
        raw = np.asarray(pairs, dtype=np.float32) / 255
        result = {}
        for arm, items in self.models.items():
            values = []
            for model, norm in items:
                with torch.inference_mode():
                    values.append(model(torch.from_numpy((raw - norm['mean']) / norm['std'])).softmax(-1)[:, 1].numpy())
            result[arm] = np.stack(values, axis=1)
        return result

    def frame(self, image):
        start = time.perf_counter()
        t = start
        faces = p.detect_faces(self.detector, image)
        timings = dict(face_ms=(time.perf_counter() - t) * 1000)
        row = dict(version=VERSION, face_count=len(faces), status='missing_face' if not faces else 'multiple_faces',
                   boxes=[], corners=None, scores={}, visibility='unverified',
                   quality_evidence='geometry_only_not_visibility', model_split=self.manifest['split'],
                   model_stage=self.manifest['stage'])
        pair = None
        timings.update(localize_ms=0., crop_ms=0., reader_ms=0.)
        if len(faces) == 1:
            try:
                t = time.perf_counter()
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                items = [p.geometry.eye_patch(gray, faces[0], eye) for eye in range(2)]
                canonical = np.asarray([x[0] for x in items], dtype=np.float32)[:, None] / 127.5 - 1
                prediction = self.localizer.run(None, {'eye_images': canonical})[0]
                corners = p.geometry.to_source_batch(prediction.reshape(1, 2, 2, 2), np.asarray([x[2] for x in items])[None])[0]
                timings['localize_ms'] = (time.perf_counter() - t) * 1000
                t = time.perf_counter()
                pair, boxes, status = p.geometry.pair_crops(gray, corners, faces[0])
                timings['crop_ms'] = (time.perf_counter() - t) * 1000
                row.update(status=status, face=faces[0], boxes=boxes, corners=corners.tolist())
            except ValueError as exc:
                row.update(status='invalid_geometry', detail=str(exc))
            if pair is not None:
                t = time.perf_counter()
                for arm, values in self.scores(pair[None]).items():
                    values = values[0].tolist()
                    row['scores'][arm] = dict(mean=float(np.mean(values)), per_seed=values,
                                              raw_state='closed' if np.mean(values) >= .5 else 'open')
                timings['reader_ms'] = (time.perf_counter() - t) * 1000
        row['timings'] = timings
        timings['pipeline_ms'] = (time.perf_counter() - start) * 1000
        return row, pair


class Events:
    """Causal raw runs. An unknown sample or source-time gap ends a run."""
    def __init__(self, nominal, gap_limit):
        self.nominal, self.gap_limit = nominal, gap_limit
        self.last = None
        self.active = None
        self.events = []

    def finish(self, reason, detected_at=None):
        if self.active is not None:
            self.active.update(end_observed=self.active['last_closed'],
                               end_support=self.active['last_closed'] + self.nominal,
                               termination=reason, detected_at=detected_at)
            self.events.append(self.active)
            self.active = None

    def step(self, t, score, status='ok'):
        gap = self.last is not None and (t <= self.last or t - self.last > self.gap_limit)
        if gap:
            self.finish('source_time_gap', t)
        if score is None or status != 'ok':
            self.finish(status if status != 'ok' else 'missing_score', t)
            state = 'unknown'
        elif score >= .5:
            if self.active is None:
                self.active = dict(start=t, last_closed=t, samples=0, start_is_boundary_bracket=False)
            self.active['last_closed'] = t
            self.active['samples'] += 1
            state = 'closed'
        else:
            self.finish('open', t)
            state = 'open'
        self.last = t
        return state, gap


def decode_segment(source, start, end):
    """Decode every selected frame. DROZY elapsed time differs from playback PTS."""
    times = np.loadtxt(source['time_file'])[:, -1] / 1000 if source.get('time_file') else None
    with av.open(source['path']) as container:
        stream = container.streams.video[0]
        if times is not None:
            assert len(times) == stream.frames and np.all(np.diff(times) > 0)
            tick = 1 / (stream.average_rate * stream.time_base)
            assert tick.denominator == 1
            first = int(np.searchsorted(times, start))
            container.seek(first * int(tick), stream=stream, backward=True)
        else:
            tick = None
            container.seek(int(start / stream.time_base), stream=stream, backward=True)
        iterator = iter(container.decode(stream))
        while True:
            clock = time.perf_counter()
            try:
                frame = next(iterator)
            except StopIteration:
                break
            playback = float(frame.pts * frame.time_base)
            index = int(frame.pts // int(tick)) if times is not None else int(round(playback * float(stream.average_rate)))
            if times is not None:
                assert frame.pts == index * int(tick)
            t = float(times[index]) if times is not None else playback
            if t >= end:
                break
            if t < start:
                continue
            image = frame.to_ndarray(format='bgr24')
            yield dict(frame_index=index, source_seconds=t, pts_ticks=frame.pts, time_base=str(frame.time_base),
                       playback_seconds=playback), image, (time.perf_counter() - clock) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--subject', type=int, help='Required for identity checks; omit only for an unknown camera identity.')
    parser.add_argument('--split', choices=['original_fold0', 'person11'], default='original_fold0')
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--end', type=float, default=10.)
    parser.add_argument('--timestamps', help='DROZY timestamp table when input is a DROZY video')
    parser.add_argument('--reference-camera', help='Saved camera_smoke.json to verify the fixed image replay')
    args = parser.parse_args()
    if args.subject == 1:
        parser.error('Person 1 remains reserved.')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    manifest = model_manifest(args.split)
    write(out / 'model_manifest.json', manifest)
    runtime = Runtime(manifest)
    source = dict(path=str(Path(args.input).resolve()), sha256=p.sha(args.input))
    if args.timestamps:
        source.update(time_file=args.timestamps, time_file_sha256=p.sha(args.timestamps))
    identity = dict(subject=args.subject, reader_seen=(args.subject in manifest['models'][0]['training_people']) if args.subject is not None else None,
                    localizer_fit_seen=(args.subject in manifest['localizer_fit_people']) if args.subject is not None else None,
                    independent_final_test=False, visibility='unverified')
    write(out / 'source.json', dict(source=source, identity=identity, start=args.start, end=args.end))
    rows = []
    if Path(args.input).suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']:
        image = cv2.imread(args.input)
        if image is None:
            raise ValueError('Cannot decode image')
        row, pair = runtime.frame(image)
        row.update(frame_index=0, source_seconds=None, source_sha256=source['sha256'], identity=identity)
        rows.append(row)
        if pair is not None:
            cv2.imwrite(str(out / 'pair.png'), np.concatenate(pair, axis=1))
        if args.reference_camera:
            reference=next(x for x in p.read(args.reference_camera)['rows'] if x['source_sha256']==source['sha256'])
            error=max(abs(row['scores'][arm]['mean']-reference['scores'][arm]['mean']) for arm in ARMS)
            passed=error<1e-6 and row['boxes']==reference['boxes']
            write(out/'fixed_comparison.json',dict(passed=passed,maximum_mean_score_error=error,
                  source_sha256=source['sha256'],reference_sha256=p.sha(args.reference_camera)))
            assert passed,'Fixed image replay differs from the saved camera result'
    else:
        if not args.timestamps and Path(args.input).parent.name == 'videos_i8':
            raise ValueError('DROZY video requires --timestamps for source time')
        for metadata, image, decode_ms in decode_segment(source, args.start, args.end):
            row, _ = runtime.frame(image)
            row.update(metadata, source_sha256=source['sha256'], identity=identity)
            row['timings']['decode_ms'] = decode_ms
            rows.append(row)
        if len(rows) > 1:
            nominal = float(np.median(np.diff([x['source_seconds'] for x in rows])))
            write(out/'temporal_protocol.json',dict(nominal_interval=nominal,gap_limit=1.5*nominal,
                  threshold=.5,smoothing=False,locked_before_event_calculation=True,
                  physical_visibility='unverified',event_kind='raw_pair_score_runs'))
            events = {}
            for arm in ARMS:
                tracker = Events(nominal, 1.5 * nominal)
                for row in rows:
                    tracker.step(row['source_seconds'], row['scores'].get(arm, {}).get('mean'), row['status'])
                tracker.finish('end_of_input')
                events[arm] = tracker.events
            write(out / 'events.json', events)
    write(out / 'frames.json', rows)
    print(f'Wrote {len(rows)} frames to {out}')


if __name__ == '__main__':
    main()
