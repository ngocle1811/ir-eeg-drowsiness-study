"""Use existing synthetic clips in a source-aware, weak-label A/B experiment."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw, ImageFont

from . import eye_crop_localizer_20261115 as localizer
from . import crop_classifier_adapt_20261115 as classifier_experiment

ROOT = localizer.ROOT
OUT = ROOT / 'outputs/synthetic_eye_addition_20261115_run01'
WORKBENCH = ROOT / 'outputs/synthetic_workbench_20261110_180540_run_54889badb632'
EXPORT = WORKBENCH / 'exports/export_18cd03ed95c4'
LOCALIZER = ROOT / 'outputs/eye_crop_localizer_20261115_run01'
SELECTED = ['clip_815186645835', 'clip_663cfddf6e1e', 'clip_a4fcbf97a141', 'clip_60ece669904c',
            'clip_bc6d4e3a8bde', 'clip_1d279c4884eb', 'clip_aa1944971578', 'clip_c7200930d82d']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exported(name):
    return read(EXPORT / f'{name}.json')['data']


def inventory():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'protocol.json').exists()
    entries = {row['clip_id']: row for row in exported('comparison_manifest')}
    attempts = exported('generation_ledger')
    provider_ids = {clip for row in attempts for clip in row.get('result_ids', [])}
    reviews = {row['clip_id']: row for row in exported('review_records') if row.get('record_kind', 'review') == 'review'}
    clips = []
    for clip_id, row in entries.items():
        if not row['synthetic']:
            continue
        with av.open(row['path']) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base)
            frames = stream.frames
            size = [stream.width, stream.height]
        human = reviews.get(clip_id)
        accepted = bool(human and human['reviewer_type'] == 'human' and human['confirmed'] and human['decision'] in ['accepted_by_human', 'partial_accept'])
        clips.append(dict(clip_id=clip_id, path=row['path'], sha256=row['clip_sha256'],
            provider_original=clip_id in provider_ids, parent_clip_id=row.get('parent_clip_id'),
            frames=frames, duration_seconds=duration, size=size, source_groups=row['source_groups'], subject_ids=row['subject_ids'],
            human_content_accepted=accepted, human_review=human,
            timed_eye_annotation=row.get('content_annotation'), selected=clip_id in SELECTED))
    originals = [row for row in clips if row['provider_original']]
    derived = [row for row in clips if not row['provider_original']]
    summary = dict(provider_originals=len(originals), provider_seconds=sum(row['duration_seconds'] for row in originals),
        provider_frames=sum(row['frames'] for row in originals), local_derivatives=len(derived),
        local_derivative_frames=sum(row['frames'] for row in derived),
        provider_originals_human_accepted=sum(row['human_content_accepted'] for row in originals),
        local_derivatives_human_accepted=sum(row['human_content_accepted'] for row in derived),
        confirmed_timed_eye_annotations=sum(bool(row['timed_eye_annotation'] and row['timed_eye_annotation'].get('confirmed')) for row in clips),
        canonical_training_export_rows=0, selected_originals=len(SELECTED),
        source_subjects=sorted({subject for row in clips for subject in row['subject_ids']}))
    save('inventory.json', clips)
    save('inventory_summary.json', summary)
    for name in ['generation_ledger', 'review_records', 'comparison_manifest', 'content_annotations', 'input_reviews']:
        destination = OUT / 'workbench_export_snapshot' / f'{name}.json'
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes((EXPORT / f'{name}.json').read_bytes())
    protocol = dict(purpose='Measure the incremental effect of existing generated videos on the image eye-state reader using the frozen new eye localizer.',
        selected_originals=SELECTED, selection_basis='Eight existing originals with accepted human content and valid eye intervals, spanning initial and later eye-action generations. Local derivatives remain inventory evidence.',
        synthetic_labels='Exact sampled-frame observations by Codex, kept as weak synthetic labels with image evidence. Existing human content decisions remain their original records.',
        sampling='Each fourth decoded frame,0..188 at24fps. Judge only sampled frames. No inferred blink/event duration.',
        state_scope='Both-open0,both-closed1. Mixed,unclear,occluded or invalid crop excluded with a recorded reason.',
        resolution_control='Native32x16 crops and matched-detail crops: source ROI area-resize20x10,then linear32x16. Fixed for every synthetic frame.',
        real_labels='87 historical manually reviewed real eye pairs,person1excluded. Frozen new crop localizer and YuNet inputs.',
        primary_split=dict(name='original_fold0', evaluation_people=[3,8,10,14]),
        secondary_split=dict(name='person11', evaluation_people=[11]),
        source_rule='Every synthetic source subject must be outside the classifier evaluation people. Full original48 still shown only as source-overlap diagnostics where applicable.',
        arms=['real_only', 'real_plus_synthetic_native', 'real_plus_synthetic_matched'],
        models='Same original954parameter EyePair architecture. Scratch,paired initial states and real draws. Three seeds11,29,47,300updates,Adam.001.',
        normalizer='Real training pixels only,identical across arms within a split.',
        sampling_training='32pairs/update. Control16realopen+16realclosed. Treatment8realopen+8syntheticopen+8realclosed+8syntheticclosed. Synthetic draw uniform clip then uniform frame within state.',
        decision_threshold=.5, selection='No best seed,threshold,update or synthetic mix selection on evaluation. Average all3seeds. Report all arms.',
        limitation='Real labels and development examples were examined in previous experiments. The crop localizer previously used coordinate labels from several primary evaluation people. Person11 remains separate from localizer fitting/selection.',
        review_fields='Synthetic frame labels are synthetic_machine_observed. Original accepted content labels retain their recorded human provenance. No human frame confirmation is inferred.')
    save('protocol.json', protocol)
    protected = {}
    for folder in [LOCALIZER, localizer.PREV, localizer.PREV / 'classifier_adaptation']:
        for path in folder.iterdir():
            if path.is_file() and path.suffix in ['.json', '.csv', '.md', '.html', '.onnx']:
                protected[str(path)] = sha(path)
    for path in (LOCALIZER / 'models').glob('*.pt'):
        protected[str(path)] = sha(path)
    save('protected_before.json', protected)
    save('frozen_inventory.json', {name: sha(OUT / name) for name in ['inventory.json', 'inventory_summary.json', 'protocol.json']})
    print(json.dumps(summary), flush=True)


def prepare_synthetic():
    assert not (OUT / 'synthetic_sampled_frames.json').exists()
    detector = localizer.legacy.detector()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(LOCALIZER / 'eye_crop_ensemble.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    rows = []
    native = []
    matched = []
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 15)
    for clip in [row for row in read(OUT / 'inventory.json') if row['selected']]:
        assert clip['human_content_accepted']
        assert sha(clip['path']) == clip['sha256']
        input_path = OUT / f'review_pack_requests/{clip["clip_id"]}.json'
        input_path.parent.mkdir(exist_ok=True)
        input_path.write_text(json.dumps(dict(clip_id=clip['clip_id'])), encoding='utf-8')
        completed = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), str(ROOT / 'tools/synthetic_video_workbench/cli.py'),
            '--run', str(WORKBENCH), 'action', 'create_review_pack', '--input', str(input_path)], capture_output=True, text=True, encoding='utf-8', check=True)
        pack = json.loads(completed.stdout)
        observation = read(Path(pack['path']) / '01_OBSERVE_FIRST.json')
        save(f'review_packs/{clip["clip_id"]}/01_OBSERVE_FIRST.json', observation)
        clip_rows = []
        with av.open(clip['path']) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index % 4:
                    continue
                bgr = frame.to_ndarray(format='bgr24')
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                face, count = localizer.legacy.detect(detector, bgr)
                record = dict(clip_id=clip['clip_id'], frame_index=index, pts_ticks=frame.pts, time_base=str(frame.time_base),
                    capture_seconds=float(frame.pts * frame.time_base), face_count=count, face=face.tolist() if face is not None else None,
                    clip_sha256=clip['sha256'], source_groups=clip['source_groups'], source_subjects=clip['subject_ids'],
                    native_index=len(rows), status='missing_face', boxes=[], weak_frame_label=None)
                patches = None
                degraded = None
                if face is not None:
                    items = [localizer.eye_patch(gray, face, eye) for eye in range(2)]
                    image = np.asarray([item[0] for item in items]).astype(np.float32)[:, None] / 127.5 - 1
                    prediction = session.run(None, {'eye_images': image})[0]
                    corners = localizer.to_source_batch(prediction.reshape(1, 2, 2, 2), np.asarray([item[2] for item in items])[None])[0]
                    patches, boxes, status = localizer.pair_crops(gray, corners, face)
                    record.update(status=status, boxes=boxes, corners=corners.tolist())
                    if patches is not None:
                        degraded = []
                        for x0, y0, x1, y1 in boxes:
                            small = cv2.resize(gray[y0:y1, x0:x1], (20, 10), interpolation=cv2.INTER_AREA)
                            degraded.append(cv2.resize(small, (32, 16), interpolation=cv2.INTER_LINEAR))
                        degraded = np.asarray(degraded)
                native.append(patches if patches is not None else np.zeros((2, 16, 32), dtype=np.uint8))
                matched.append(degraded if degraded is not None else np.zeros((2, 16, 32), dtype=np.uint8))
                if patches is not None:
                    path = OUT / f'synthetic_crops/{clip["clip_id"]}_{index}.png'
                    path.parent.mkdir(exist_ok=True)
                    assert cv2.imwrite(str(path), np.vstack([np.concatenate(patches, axis=1), np.concatenate(degraded, axis=1)]))
                    record['crop_image'] = str(path.relative_to(OUT))
                    record['crop_image_sha256'] = sha(path)
                rows.append(record)
                clip_rows.append(record)
        sheet = Image.new('RGB', (8 * 224, 6 * 140), '#122036')
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(clip_rows):
            x = (index % 8) * 224
            y = (index // 8) * 140
            draw.text((x + 5, y + 2), f"f{record['frame_index']} · {record['capture_seconds']:.3f}s", fill='white', font=font)
            if record.get('crop_image'):
                image = Image.open(OUT / record['crop_image']).convert('RGB').resize((192, 96), Image.Resampling.NEAREST)
                sheet.paste(image, (x + 5, y + 28))
            else:
                draw.text((x + 5, y + 45), record['status'], fill='#ffcc66', font=font)
        path = OUT / f'review_sheets/{clip["clip_id"]}.png'
        path.parent.mkdir(exist_ok=True)
        sheet.save(path)
        save('synthetic_preparation_progress.json', dict(last_clip=clip['clip_id'], frames=len(rows)))
        print('SYNTHETIC PREPARED', clip['clip_id'], len(clip_rows), dict(Counter(row['status'] for row in clip_rows)), flush=True)
    np.save(OUT / 'synthetic_native_uint8.npy', np.asarray(native))
    np.save(OUT / 'synthetic_matched_uint8.npy', np.asarray(matched))
    save('synthetic_sampled_frames.json', rows)


def attach_observations():
    assert not (OUT / 'weak_synthetic_samples.json').exists()
    observations = read(OUT / 'machine_observations.json')
    frames = read(OUT / 'synthetic_sampled_frames.json')
    by_clip = {row['clip_id']: row for row in observations['records']}
    labels = []
    for row in frames:
        observed = by_clip[row['clip_id']]
        opened = observed['both_open']
        closed = observed['both_closed']
        assert not set(opened) & set(closed)
        label = 0 if row['frame_index'] in opened else 1 if row['frame_index'] in closed else None
        assert label is None or row['status'] == 'ok'
        item = dict(row, label=label, label_origin='synthetic_machine_observed', human_frame_confirmation=False,
                    exclusion_reason=None if label is not None else row['status'] if row['status'] != 'ok' else 'uncertain_transition_or_asymmetry')
        labels.append(item)
    # All observations are fixed before consulting the generation request.
    save('weak_synthetic_samples.json', labels)
    save('weak_labels_locked.json', dict(observations_sha256=sha(OUT / 'machine_observations.json'),
        samples_sha256=sha(OUT / 'weak_synthetic_samples.json'),
        counts=dict(Counter('open' if row['label'] == 0 else 'closed' if row['label'] == 1 else 'excluded' for row in labels)),
        frame_labels_reviewed_by='Codex visual observation of sampled crop images', human_frame_confirmation=False))
    comparisons = []
    for clip_id, observed in by_clip.items():
        candidates = []
        for folder in (WORKBENCH / 'review_packs').iterdir():
            first = folder / '01_OBSERVE_FIRST.json'
            if first.exists() and read(first)['clip_id'] == clip_id:
                candidates.append(folder)
        folder = max(candidates, key=lambda path: path.stat().st_mtime_ns)
        after = read(folder / '02_COMPARE_AFTER_OBSERVATION.json')
        save(f'review_packs/{clip_id}/02_COMPARE_AFTER_OBSERVATION.json', after)
        comparisons.append(dict(clip_id=clip_id, requested_action=after.get('requested_action'),
            sampled_open=len(observed['both_open']), sampled_closed=len(observed['both_closed']),
            note=observed['note'], frame_scope='only explicit sampled frames'))
        evidence_indices = observed['both_open'][:1] + observed['both_closed'][:2]
        evidence = [dict(frame_index=row['frame_index'], pts_ticks=row['pts_ticks']) for row in labels
                    if row['clip_id'] == clip_id and row['frame_index'] in evidence_indices]
        clip_sha = next(row['clip_sha256'] for row in labels if row['clip_id'] == clip_id)
        proposal = dict(clip_id=clip_id, clip_sha256=clip_sha, reviewer_id='codex_sampled_eye_review_20261115',
            proposal=dict(proposed_observed_action='sampled_open_closed_eye_pairs',
                observations=dict(eye_left='unknown', eye_right='unknown'),
                evidence=evidence, task_eligibility=dict(eyes='sampled_frames_only'), valid_intervals={},
                artifacts=[], uncertainty='Anatomical laterality and unsampled transition timing remain unknown.',
                note=observed['note'], decision='proposed_useful', sampled_eye_pair_labels=observed))
        request = OUT / f'review_pack_requests/{clip_id}_proposal.json'
        request.write_text(json.dumps(proposal, ensure_ascii=False), encoding='utf-8')
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), str(ROOT / 'tools/synthetic_video_workbench/cli.py'),
            '--run', str(WORKBENCH), 'action', 'import_proposal', '--input', str(request)],
            capture_output=True, text=True, encoding='utf-8', check=True)
        save(f'review_packs/{clip_id}/imported_machine_proposal.json', json.loads(result.stdout))
    save('after_observation_comparison.json', comparisons)
    print('WEAK SYNTHETIC LABELS', read(OUT / 'weak_labels_locked.json')['counts'], flush=True)


def prepare_real():
    assert not (OUT / 'real_samples.json').exists()
    original = read(classifier_experiment.OUT / 'collected.json')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(LOCALIZER / 'eye_crop_ensemble.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    samples = []
    pixels = []
    for source in original:
        assert source['label_scope'] == 'both_eyes_manually_labelled' and source['subject'] != 1
        path = classifier_experiment.OUT / source['image']
        assert sha(path) == source['image_sha256']
        gray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
        face = source['face']
        patches = None
        boxes = []
        status = 'missing_face'
        if face is not None:
            items = [localizer.eye_patch(gray, face, eye) for eye in range(2)]
            image = np.asarray([item[0] for item in items]).astype(np.float32)[:, None] / 127.5 - 1
            predicted = session.run(None, {'eye_images': image})[0]
            corners = localizer.to_source_batch(predicted.reshape(1, 2, 2, 2), np.asarray([item[2] for item in items])[None])[0]
            patches, boxes, status = localizer.pair_crops(gray, corners, face)
        samples.append(dict(id=source['id'], source_id=source['key'], subject_id=source['subject'], frame_index=source['frame_index'],
            label=source['label'], status=status, boxes=boxes, label_origin='historical_human_real_eye_pair',
            image=str(path), image_sha256=source['image_sha256']))
        pixels.append(patches if patches is not None else np.zeros((2, 16, 32), dtype=np.uint8))
    save('real_samples.json', samples)
    np.save(OUT / 'real_pairs_uint8.npy', np.asarray(pixels))
    save('training_data_hashes.json', {name: sha(OUT / name) for name in ['real_samples.json', 'real_pairs_uint8.npy',
        'weak_synthetic_samples.json', 'synthetic_native_uint8.npy', 'synthetic_matched_uint8.npy', 'machine_observations.json']})
    print('REAL PREPARED', len(samples), dict(Counter(row['status'] for row in samples)), flush=True)


def sample_synthetic(groups, rng, count):
    clips = sorted(groups)
    return np.asarray([rng.choice(groups[clip]) for clip in rng.choice(clips, count, replace=True)], dtype=int)


def train():
    assert not (OUT / 'metrics.json').exists()
    protocol = read(OUT / 'protocol.json')
    rows = read(OUT / 'real_samples.json')
    synthetic = read(OUT / 'weak_synthetic_samples.json')
    valid_synthetic = [row for row in synthetic if row['label'] is not None]
    real_raw = np.load(OUT / 'real_pairs_uint8.npy').astype(np.float32) / 255
    synthetic_raw = {arm: np.load(OUT / filename).astype(np.float32) / 255 for arm, filename in [
        ('real_plus_synthetic_native', 'synthetic_native_uint8.npy'),
        ('real_plus_synthetic_matched', 'synthetic_matched_uint8.npy')]}
    labels = np.asarray([row['label'] for row in rows])
    people = np.asarray([row['subject_id'] for row in rows])
    valid = np.asarray([row['status'] == 'ok' for row in rows])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    architecture = classifier_experiment.architecture()
    predictions = []
    runs = []
    for split in [protocol['primary_split'], protocol['secondary_split']]:
        evaluation_people = split['evaluation_people']
        train_indices = np.flatnonzero(valid & ~np.isin(people, evaluation_people))
        evaluation_indices = np.flatnonzero(np.isin(people, evaluation_people))
        eligible = [row for row in valid_synthetic if not set(map(str, row['source_subjects'])) & set(map(str, evaluation_people))]
        assert len(eligible) == len(valid_synthetic)
        groups = {label: {} for label in [0, 1]}
        for row in eligible:
            groups[row['label']].setdefault(row['clip_id'], []).append(row['native_index'])
        assert all(groups.values())
        real_mean = float(real_raw[train_indices].mean())
        real_std = max(float(real_raw[train_indices].std()), 1e-6)
        real_tensor = torch.from_numpy((real_raw - real_mean) / real_std)
        synthetic_tensor = {arm: torch.from_numpy((pixels - real_mean) / real_std) for arm, pixels in synthetic_raw.items()}
        opens = train_indices[labels[train_indices] == 0]
        closed = train_indices[labels[train_indices] == 1]
        paired = {}
        for arm in protocol['arms']:
            seed_scores = []
            for seed in [11, 29, 47]:
                torch.manual_seed(seed)
                model = architecture()
                initial_hash = hashlib.sha256(b''.join(value.detach().numpy().tobytes() for value in model.state_dict().values())).hexdigest()
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                rng = np.random.default_rng(seed)
                synthetic_rng = np.random.default_rng(seed + 10000)
                real_draw_hash = hashlib.sha256()
                start = time.perf_counter()
                history = []
                for update in range(300):
                    open_indices = rng.choice(opens, 16, replace=True)
                    closed_indices = rng.choice(closed, 16, replace=True)
                    real_draw_hash.update(open_indices.tobytes())
                    real_draw_hash.update(closed_indices.tobytes())
                    if arm == 'real_only':
                        batch = real_tensor[np.r_[open_indices, closed_indices]]
                    else:
                        synthetic_open = sample_synthetic(groups[0], synthetic_rng, 8)
                        synthetic_closed = sample_synthetic(groups[1], synthetic_rng, 8)
                        batch = torch.cat([real_tensor[open_indices[:8]], synthetic_tensor[arm][synthetic_open],
                                           real_tensor[closed_indices[:8]], synthetic_tensor[arm][synthetic_closed]])
                    target = torch.tensor([0] * 16 + [1] * 16)
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.cross_entropy(model(batch), target)
                    assert torch.isfinite(loss)
                    loss.backward()
                    optimizer.step()
                    if (update + 1) % 50 == 0:
                        history.append(dict(update=update + 1, loss=float(loss.detach())))
                model.eval()
                with torch.inference_mode():
                    scores = model(real_tensor[evaluation_indices]).softmax(-1)[:, 1].numpy()
                seed_scores.append(scores)
                info = dict(split=split['name'], arm=arm, seed=seed, training_people=sorted(set(map(int, people[train_indices]))),
                    evaluation_people=evaluation_people, real_training_pairs=len(train_indices), real_training_closed=len(closed),
                    eligible_synthetic_pairs=len(eligible) if arm != 'real_only' else 0,
                    synthetic_source_subjects=sorted({subject for row in eligible for subject in row['source_subjects']}),
                    normalizer=dict(mean=real_mean, std=real_std), initial_hash=initial_hash, real_draw_hash=real_draw_hash.hexdigest(),
                    history=history, seconds=time.perf_counter() - start, parameters=sum(parameter.numel() for parameter in model.parameters()))
                runs.append(info)
                paired.setdefault(seed, []).append((initial_hash, info['real_draw_hash']))
                (OUT / 'models').mkdir(exist_ok=True)
                torch.save(dict(state_dict=model.state_dict(), info=info, protocol_sha256=sha(OUT / 'protocol.json')),
                           OUT / f'models/{split["name"]}_{arm}_seed{seed}.pt')
            averaged = np.mean(seed_scores, axis=0)
            for position, index in enumerate(evaluation_indices):
                row = rows[index]
                predictions.append(dict(split=split['name'], arm=arm, id=row['id'], source_id=row['source_id'],
                    subject_id=row['subject_id'], frame_index=row['frame_index'], label='closed' if row['label'] else 'open',
                    status=row['status'], score=float(averaged[position]) if row['status'] == 'ok' else None,
                    seed_scores=[float(scores[position]) for scores in seed_scores] if row['status'] == 'ok' else None))
            save('training_progress.json', dict(split=split['name'], arm=arm, fitted_models=len(runs)))
            print('TRAINED', split['name'], arm, 'real pairs', len(train_indices), 'real closed', len(closed), flush=True)
        assert all(len(set(values)) == 1 for values in paired.values())
    metrics = {}
    for split in [protocol['primary_split'], protocol['secondary_split']]:
        metrics[split['name']] = {}
        for arm in protocol['arms']:
            selected = [row for row in predictions if row['split'] == split['name'] and row['arm'] == arm]
            item = localizer.state_metrics(selected, 'score')
            item['individual_seeds'] = {str(seed): localizer.state_metrics([dict(row, score=row['seed_scores'][index] if row['seed_scores'] else None) for row in selected], 'score') for index, seed in enumerate([11, 29, 47])}
            metrics[split['name']][arm] = item
    save('training_runs.json', runs)
    save('predictions.json', predictions)
    save('metrics.json', metrics)
    print('METRICS', json.dumps(metrics), flush=True)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['inventory', 'prepare_synthetic', 'attach_observations', 'prepare_real', 'train'])
    args = parser.parse_args()
    globals()[args.stage]()
