"""Select face recovery on development coordinates, then test hard eye inputs."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from . import eye_crop_localizer_20261115 as geometry
from . import synthetic_eye_addition_20261115 as previous
from .crop_classifier_adapt_20261115 import architecture

ROOT = geometry.ROOT
OUT = Path(os.environ.get('FACE_EYE_RECOVERY_OUT', str(ROOT / 'outputs/face_eye_recovery_20261115_run01')))
LOCALIZER = ROOT / 'outputs/eye_crop_localizer_20261115_run01'
SYNTHETIC = ROOT / 'outputs/synthetic_eye_addition_20261115_run01'
ARMS = ['matched_baseline', 'hard_50pct', 'hard_25pct']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def create_localizer():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(LOCALIZER / 'eye_crop_ensemble.onnx'), sess_options=options,
                               providers=['CPUExecutionProvider'])


def create_detector(threshold):
    return cv2.FaceDetectorYN.create(str(geometry.legacy.DETECTOR), '', (640, 360), threshold, .30, 5000)


def detect_faces(detector, image):
    resized = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
    _, detected = detector.detect(resized)
    if detected is None:
        return []
    faces = detected.astype(np.float64)
    faces[:, :14:2] *= image.shape[1] / 640
    faces[:, 1:14:2] *= image.shape[0] / 360
    return faces.tolist()


def face_location_match(face, manual_points):
    points = np.asarray(manual_points)
    x, y, width, height = face[:4]
    predicted_box = [x, y, x + width, y + height]
    reference_box = [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]
    overlap = geometry.iou(predicted_box, reference_box)
    eye_center = points[36:48].mean(axis=0)
    nose = points[30]
    anchors_inside = all(x <= point[0] <= x + width and y <= point[1] <= y + height
                         for point in [eye_center, nose])
    return bool(overlap >= .3 and anchors_inside), float(overlap)


def crop_from_face(session, gray, face):
    items = [geometry.eye_patch(gray, face, eye) for eye in range(2)]
    image = np.asarray([item[0] for item in items]).astype(np.float32)[:, None] / 127.5 - 1
    predicted = session.run(None, {'eye_images': image})[0]
    inverse = np.asarray([item[2] for item in items])[None]
    corners = geometry.to_source_batch(predicted.reshape(1, 2, 2, 2), inverse)[0]
    patches, boxes, status = geometry.pair_crops(gray, corners, face)
    return patches, boxes, corners, status


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'protocol.json').exists()
    protocol = dict(
        stage1='Select YuNet confidence threshold from manual-coordinate development people3,10,then evaluate159coordinate images and87historical eye-state pairs.',
        detector_threshold_candidates=[.90, .85, .80, .75, .70, .60],
        face_policy='Exactly one detected face is required. Multiple candidates retain an ambiguous status.',
        detector_selection='Among thresholds with no additional wrong single-face locations versus.90,maximize correct single-face locations,then prefer the highest threshold.',
        face_location_evidence='Derived rectangle around68manual points,IoU>=.30,manual eye midpoint and nose inside predicted rectangle. Location check is derived from landmark labels.',
        detector_selection_people=[3, 10], detector_evaluation_people=[2, 4, 11],
        stage1_classification='Replay all three previous reader arms with their saved weights on new crops. Measure face-policy effect before retraining.',
        stage2='Nested person-separated validation for hard eye augmentation using the selected detector and frozen eye-crop localizer.',
        splits=[dict(name='original_fold0', evaluation_people=[3, 8, 10, 14], validation_people=[11]),
                dict(name='person11', evaluation_people=[11], validation_people=[8, 10])],
        arms=ARMS, seeds=[11, 29, 47], updates=300, optimizer='Adam', learning_rate=.001,
        baseline='Real plus matched-detail synthetic,50percent synthetic per batch.',
        hard_augmentation='70percent of pairs receive same per-eye roll+-8degrees,translation+-1.5horizontal/+-1vertical inputpixels,contrast.60..1.05,gain.85..1.10,bias+-8/255. Half receive Gaussian sigma.3...7. Detail sizes16x8,20x10,24x12,32x16. Noise sigma0..1/255.',
        synthetic_ratios=dict(matched_baseline=.5, hard_50pct=.5, hard_25pct=.25),
        batch='32pairs,16open16closed. Same real random draws and initialization across arms. Synthetic sampling uniform clip then frame within class.',
        classifier_normalization='Real fitting images only,shared across arms for each fit. Decision threshold.5.',
        arm_selection='On inner validation people,average3seed probabilities. Permit no additional false alarms over baseline,then maximize closed recall,then minimize false alarms,then prefer simpler arm order.',
        refit='Fit all3arms on outer training people and report each. Selected arm is determined only by its inner validation. Evaluation metrics never change selection.',
        label_provenance='Historical real human eye-pair labels and existing321synthetic_machine_observed frame labels from8clips. All uncertain synthetic frames retain their exclusion.',
        synthetic_source_subjects=['2', '4', '6'], excluded_people=[1],
        scope='Diagnostic development data already examined in earlier turns,including person8and14 failures. Detector selection uses coordinate labels from3,10. Reader models exclude their own evaluation people. Person11 remains separate from localizer fitting and synthetic sources.',
        success='Report closed recognition,false alarms,missing outputs,face-location errors and augmentation selection. All failed or unchanged results retained.'
    )
    save('protocol.json', protocol)
    protected = {}
    for folder in [LOCALIZER, SYNTHETIC]:
        for path in folder.iterdir():
            if path.is_file() and path.suffix in ['.json', '.csv', '.md', '.html', '.onnx', '.npy']:
                protected[str(path)] = sha(path)
        for path in (folder / 'models').glob('*.pt'):
            protected[str(path)] = sha(path)
    protected[str(geometry.legacy.DETECTOR)] = sha(geometry.legacy.DETECTOR)
    save('protected_before.json', protected)
    save('protocol_lock.json', dict(protocol_sha256=sha(OUT / 'protocol.json')))
    print('FROZEN', len(protected), 'protected files', flush=True)


def select_detector():
    assert not (OUT / 'selected_detector.json').exists()
    protocol = read(OUT / 'protocol.json')
    rows = [row for row in read(LOCALIZER / 'samples.json') if row['split'] == 'selection']
    assert len(rows) == 103 and {row['subject_id'] for row in rows} == {3, 10}
    images = {row['id']: cv2.imread(str(LOCALIZER / row['image'])) for row in rows}
    summary = []
    details = []
    for threshold in protocol['detector_threshold_candidates']:
        detector = create_detector(threshold)
        counts = Counter()
        for row in rows:
            faces = detect_faces(detector, images[row['id']])
            overlap = None
            if len(faces) == 1:
                matches, overlap = face_location_match(faces[0], row['manual_points'])
                status = 'correct_single' if matches else 'wrong_single'
            else:
                status = 'missing' if not faces else 'multiple'
            counts[status] += 1
            details.append(dict(id=row['id'], source_id=row['source_id'], frame_index=row['frame_index'],
                                subject_id=row['subject_id'], threshold=threshold, status=status,
                                faces=faces, manual_box_iou=overlap))
        item = dict(threshold=threshold, total=len(rows), correct_single=counts['correct_single'],
                    wrong_single=counts['wrong_single'], missing=counts['missing'], multiple=counts['multiple'])
        summary.append(item)
        print('DETECTOR DEVELOPMENT', item, flush=True)
    baseline = next(row for row in summary if row['threshold'] == .9)
    eligible = [row for row in summary if row['wrong_single'] <= baseline['wrong_single']]
    selected = max(eligible, key=lambda row: (row['correct_single'], row['threshold']))
    save('detector_development_details.json', details)
    save('detector_development_metrics.json', summary)
    save('selected_detector.json', dict(**selected, selection_people=[3, 10],
        protocol_sha256=sha(OUT / 'protocol.json'), candidates_sha256=sha(OUT / 'detector_development_metrics.json')))
    print('SELECTED DETECTOR', selected, flush=True)


def evaluate_detector():
    assert not (OUT / 'detector_evaluation.json').exists()
    selected = read(OUT / 'selected_detector.json')['threshold']
    detector = create_detector(selected)
    session = create_localizer()
    output = []
    for row in [row for row in read(LOCALIZER / 'samples.json') if row['split'] == 'evaluation']:
        image = cv2.imread(str(LOCALIZER / row['image']))
        faces = detect_faces(detector, image)
        result = dict(id=row['id'], source_id=row['source_id'], frame_index=row['frame_index'],
                      previous_face_count=row['face_count'], previous_status=row['status'],
                      face_count=len(faces), faces=faces, status='missing' if not faces else 'multiple',
                      corner_error_px=None, location_matches=None)
        if len(faces) == 1:
            result['location_matches'], result['manual_box_iou'] = face_location_match(faces[0], row['manual_points'])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            patches, boxes, corners, status = crop_from_face(session, gray, faces[0])
            truth = np.array([np.asarray(row['manual_points'])[list(group)] for _, group, _ in geometry.EYES])
            result.update(status=status, boxes=boxes, corners=corners.tolist(),
                          corner_error_px=float(np.linalg.norm(corners - truth, axis=-1).mean()))
        output.append(result)
    available = [row for row in output if row['corner_error_px'] is not None]
    save('detector_evaluation_details.json', output)
    save('detector_evaluation.json', dict(total=len(output), predicted=len(available),
        missing=sum(row['face_count'] == 0 for row in output), multiple=sum(row['face_count'] > 1 for row in output),
        wrong_single=sum(row['location_matches'] is False for row in output),
        mean_corner_error_px=float(np.mean([row['corner_error_px'] for row in available])),
        recovered=sum(row['previous_status'] != 'ok' and row['status'] == 'ok' for row in output),
        newly_lost=sum(row['previous_status'] == 'ok' and row['status'] != 'ok' for row in output)))
    real_rows = []
    pixels = []
    for old in read(SYNTHETIC / 'real_samples.json'):
        image = cv2.imread(old['image'])
        assert sha(old['image']) == old['image_sha256']
        faces = detect_faces(detector, image)
        row = dict(old, previous_status=old['status'], faces=faces, face_count=len(faces), status='missing_face' if not faces else 'multiple_faces',
                   boxes=[], corners=None)
        patches = None
        if len(faces) == 1:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            patches, boxes, corners, status = crop_from_face(session, gray, faces[0])
            row.update(status=status, boxes=boxes, corners=corners.tolist())
        real_rows.append(row)
        pixels.append(patches if patches is not None else np.zeros((2, 16, 32), dtype=np.uint8))
    np.save(OUT / 'real_pairs_uint8.npy', np.asarray(pixels))
    save('real_samples.json', real_rows)
    save('real_preparation_summary.json', dict(total=len(real_rows), by_status=dict(Counter(row['status'] for row in real_rows)),
        recovered=[row['id'] for row in real_rows if row['previous_status'] != 'ok' and row['status'] == 'ok'],
        newly_lost=[row['id'] for row in real_rows if row['previous_status'] == 'ok' and row['status'] != 'ok']))
    replay_previous_readers(real_rows, np.asarray(pixels))
    save('data_lock.json', {name: sha(OUT / name) for name in ['selected_detector.json', 'real_samples.json', 'real_pairs_uint8.npy']})
    print('DETECTOR EVALUATION', read(OUT / 'detector_evaluation.json'), flush=True)
    print('REAL PREPARATION', read(OUT / 'real_preparation_summary.json'), flush=True)


def replay_previous_readers(rows, pixels):
    model_type = architecture()
    torch.set_num_threads(2)
    predictions = []
    for split in read(SYNTHETIC / 'protocol.json')['primary_split'], read(SYNTHETIC / 'protocol.json')['secondary_split']:
        indices = [index for index, row in enumerate(rows) if row['subject_id'] in split['evaluation_people']]
        raw = pixels[indices].astype(np.float32) / 255
        for arm in ['real_only', 'real_plus_synthetic_native', 'real_plus_synthetic_matched']:
            scores = []
            for seed in [11, 29, 47]:
                checkpoint = torch.load(SYNTHETIC / f'models/{split["name"]}_{arm}_seed{seed}.pt', map_location='cpu', weights_only=False)
                model = model_type()
                model.load_state_dict(checkpoint['state_dict'])
                model.eval()
                norm = checkpoint['info']['normalizer']
                with torch.inference_mode():
                    scores.append(model(torch.from_numpy((raw - norm['mean']) / norm['std'])).softmax(-1)[:, 1].numpy())
            for position, index in enumerate(indices):
                row = rows[index]
                predictions.append(dict(split=split['name'], arm=arm, id=row['id'], subject_id=row['subject_id'],
                    label='closed' if row['label'] else 'open', status=row['status'],
                    score=float(np.mean(scores, axis=0)[position]) if row['status'] == 'ok' else None,
                    seed_scores=[float(value[position]) for value in scores] if row['status'] == 'ok' else None))
    save('detector_reader_predictions.json', predictions)
    save('detector_reader_metrics.json', {split: {arm: geometry.state_metrics([row for row in predictions if row['split'] == split and row['arm'] == arm], 'score')
        for arm in ['real_only', 'real_plus_synthetic_native', 'real_plus_synthetic_matched']}
        for split in ['original_fold0', 'person11']})


def augment_pair(pair, rng):
    if rng.random() >= .7:
        return pair
    angle = rng.uniform(-8, 8)
    shift_x = rng.uniform(-1.5, 1.5)
    shift_y = rng.uniform(-1, 1)
    affine = cv2.getRotationMatrix2D((15.5, 7.5), angle, 1.)
    affine[:, 2] += [shift_x, shift_y]
    width, height = [(16, 8), (20, 10), (24, 12), (32, 16)][int(rng.integers(4))]
    contrast = rng.uniform(.60, 1.05)
    gain = rng.uniform(.85, 1.10)
    bias = rng.uniform(-8 / 255, 8 / 255)
    sigma = rng.uniform(.3, .7) if rng.random() < .5 else 0.
    noise = rng.uniform(0, 1 / 255)
    output = []
    for eye in pair:
        image = cv2.warpAffine(eye, affine, (32, 16), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        image = cv2.resize(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), (32, 16), interpolation=cv2.INTER_LINEAR)
        if sigma:
            image = cv2.GaussianBlur(image, (3, 3), sigma)
        image = (image - image.mean()) * contrast + image.mean()
        image = image * gain + bias + rng.normal(0, noise, image.shape)
        output.append(np.clip(image, 0, 1).astype(np.float32))
    return np.asarray(output)


def fit_reader(raw, labels, train_indices, synthetic_raw, groups, arm, seed):
    mean = float(raw[train_indices].mean())
    std = max(float(raw[train_indices].std()), 1e-6)
    torch.manual_seed(seed)
    model = architecture()()
    initial_hash = hashlib.sha256(b''.join(value.detach().numpy().tobytes() for value in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    synthetic_rng = np.random.default_rng(seed + 10000)
    augment_rng = np.random.default_rng(seed + 30000)
    opens = train_indices[labels[train_indices] == 0]
    closed = train_indices[labels[train_indices] == 1]
    assert len(opens) and len(closed)
    synthetic_count = 4 if arm == 'hard_25pct' else 8
    real_count = 16 - synthetic_count
    draw_hash = hashlib.sha256()
    history = []
    started = time.perf_counter()
    for step in range(300):
        open_indices = rng.choice(opens, 16, replace=True)
        closed_indices = rng.choice(closed, 16, replace=True)
        draw_hash.update(open_indices.tobytes())
        draw_hash.update(closed_indices.tobytes())
        synth_open = previous.sample_synthetic(groups[0], synthetic_rng, 8)[:synthetic_count]
        synth_closed = previous.sample_synthetic(groups[1], synthetic_rng, 8)[:synthetic_count]
        batch = np.concatenate([raw[open_indices[:real_count]], synthetic_raw[synth_open],
                                raw[closed_indices[:real_count]], synthetic_raw[synth_closed]])
        if arm != 'matched_baseline':
            batch = np.asarray([augment_pair(pair, augment_rng) for pair in batch])
        image = torch.from_numpy((batch - mean) / std)
        target = torch.tensor([0] * 16 + [1] * 16)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(image), target)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        if (step + 1) % 50 == 0:
            history.append(dict(update=step + 1, loss=float(loss.detach())))
    model.eval()
    with torch.inference_mode():
        scores = model(torch.from_numpy((raw - mean) / std)).softmax(-1)[:, 1].numpy()
    return model, scores, dict(normalizer=dict(mean=mean, std=std), initial_hash=initial_hash,
        real_draw_hash=draw_hash.hexdigest(), history=history, seconds=time.perf_counter() - started,
        training_indices=train_indices.tolist(), real_training_pairs=len(train_indices),
        real_training_closed=int(labels[train_indices].sum()), parameters=sum(parameter.numel() for parameter in model.parameters()))


def train_readers():
    assert not (OUT / 'reader_metrics.json').exists()
    protocol = read(OUT / 'protocol.json')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    rows = read(OUT / 'real_samples.json')
    raw = np.load(OUT / 'real_pairs_uint8.npy').astype(np.float32) / 255
    labels = np.asarray([row['label'] for row in rows])
    people = np.asarray([row['subject_id'] for row in rows])
    valid = np.asarray([row['status'] == 'ok' for row in rows])
    synthetic_rows = [row for row in read(SYNTHETIC / 'weak_synthetic_samples.json') if row['label'] is not None]
    synthetic_raw = np.load(SYNTHETIC / 'synthetic_matched_uint8.npy').astype(np.float32) / 255
    runs = []
    predictions = []
    selections = []
    (OUT / 'models').mkdir(exist_ok=True)
    for split in protocol['splits']:
        test_people = split['evaluation_people']
        validation_people = split['validation_people']
        groups = {label: {} for label in [0, 1]}
        for row in synthetic_rows:
            assert not set(row['source_subjects']) & set(map(str, test_people + validation_people))
            groups[row['label']].setdefault(row['clip_id'], []).append(row['native_index'])
        inner_train = np.flatnonzero(valid & ~np.isin(people, test_people + validation_people))
        validation = np.flatnonzero(np.isin(people, validation_people))
        outer_train = np.flatnonzero(valid & ~np.isin(people, test_people))
        outer_test = np.flatnonzero(np.isin(people, test_people))
        validation_metrics = {}
        for stage, training, evaluation in [('validation', inner_train, validation), ('evaluation', outer_train, outer_test)]:
            paired = {}
            for arm in ARMS:
                seed_scores = []
                for seed in [11, 29, 47]:
                    model, scores, info = fit_reader(raw, labels, training, synthetic_raw, groups, arm, seed)
                    info.update(split=split['name'], stage=stage, arm=arm, seed=seed,
                                training_people=sorted(set(map(int, people[training]))),
                                evaluation_people=sorted(set(map(int, people[evaluation]))),
                                synthetic_source_subjects=['2', '4', '6'])
                    path = OUT / f'models/{split["name"]}_{stage}_{arm}_seed{seed}.pt'
                    torch.save(dict(state_dict=model.state_dict(), info=info, protocol_sha256=sha(OUT / 'protocol.json')), path)
                    info.update(checkpoint=path.name, checkpoint_sha256=sha(path))
                    runs.append(info)
                    seed_scores.append(scores)
                    paired.setdefault(seed, []).append((info['initial_hash'], info['real_draw_hash']))
                averaged = np.mean(seed_scores, axis=0)
                current = []
                for index in evaluation:
                    row = rows[index]
                    record = dict(split=split['name'], stage=stage, arm=arm, id=row['id'], subject_id=row['subject_id'],
                        label='closed' if row['label'] else 'open', status=row['status'],
                        score=float(averaged[index]) if valid[index] else None,
                        seed_scores=[float(value[index]) for value in seed_scores] if valid[index] else None)
                    predictions.append(record)
                    current.append(record)
                if stage == 'validation':
                    validation_metrics[arm] = geometry.state_metrics(current, 'score')
                print('FIT', split['name'], stage, arm, 'real pairs', len(training), flush=True)
                save('training_progress.json', dict(models=len(runs), split=split['name'], stage=stage, arm=arm))
            assert all(len(set(values)) == 1 for values in paired.values())
            if stage == 'validation':
                baseline = validation_metrics['matched_baseline']
                eligible = [arm for arm in ARMS if validation_metrics[arm]['open_false_alarm'] <= baseline['open_false_alarm']]
                selected = max(eligible, key=lambda arm: (validation_metrics[arm]['closed_correct'] / validation_metrics[arm]['closed_total'],
                    -validation_metrics[arm]['open_false_alarm'], -ARMS.index(arm)))
                selections.append(dict(split=split['name'], selected_arm=selected, validation_people=validation_people,
                                       validation_metrics=validation_metrics))
                save('reader_selections.json', selections)
    metrics = {}
    for split in protocol['splits']:
        metrics[split['name']] = {}
        for arm in ARMS:
            selected = [row for row in predictions if row['split'] == split['name'] and row['stage'] == 'evaluation' and row['arm'] == arm]
            result = geometry.state_metrics(selected, 'score')
            result['individual_seeds'] = {str(seed): geometry.state_metrics([dict(row, score=row['seed_scores'][index] if row['seed_scores'] is not None else None)
                for row in selected], 'score') for index, seed in enumerate([11, 29, 47])}
            metrics[split['name']][arm] = result
    save('reader_runs.json', runs)
    save('reader_predictions.json', predictions)
    save('reader_metrics.json', metrics)
    print('READER METRICS', json.dumps(metrics), flush=True)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['freeze', 'select_detector', 'evaluate_detector', 'train_readers'])
    args = parser.parse_args()
    globals()[args.stage]()
