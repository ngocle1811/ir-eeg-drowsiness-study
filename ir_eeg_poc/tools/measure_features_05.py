"""Versioned, read-only source measurement and label audit for plan 05."""
import argparse
import csv
import hashlib
import html
import importlib.util
import json
import math
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RESERVED = {3, 5, 8, 10, 14}
SEEDS = [11, 29, 47]
VERSION = 'camera_measurements_05_v1'


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def csvsave(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def snapshot_database(source, target):
    with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True)) as src:
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)
    with closing(sqlite3.connect(target)) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'


def temporal_records(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        history = db.execute('SELECT seq,body FROM history ORDER BY seq').fetchall()
    return list({json.loads(body)['id']: json.loads(body) for _, body in history}.values()), len(history)


def event_bounds(event):
    start = event.get('start')
    end = event.get('end')
    return (event.get('proposed_start') if start is None else start,
            event.get('proposed_end') if end is None else end)


def ratio(points, pairs, horizontal):
    denominator = len(pairs)*float(np.linalg.norm(points[horizontal[0]]-points[horizontal[1]]))
    if denominator <= 1e-8:
        return None
    value = sum(float(np.linalg.norm(points[a]-points[b])) for a, b in pairs)/denominator
    return value if math.isfinite(value) and 0 <= value <= 1.5 else None


def pixel_quality(patch):
    return dict(mean=float(patch.mean()), contrast=float(patch.std()),
                laplacian_variance=float(cv2.Laplacian(patch, cv2.CV_64F).var()),
                dark_fraction=float((patch <= 5).mean()), bright_fraction=float((patch >= 250).mean()))


def background_shift(gray, face_box, previous):
    small = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    mask = np.ones_like(small)
    if face_box:
        x0, y0, x1, y1 = face_box
        x0, x1 = int(max(0, x0)*64/gray.shape[1]), int(min(gray.shape[1], x1)*64/gray.shape[1])+1
        y0, y1 = int(max(0, y0)*48/gray.shape[0]), int(min(gray.shape[0], y1)*48/gray.shape[0])+1
        mask[y0:y1, x0:x1] = 0
    shift, response = None, None
    if previous is not None:
        old, old_mask = previous
        common = old_mask*mask
        if common.mean() >= .15:
            value, response = cv2.phaseCorrelate(old*common, small*common)
            if all(math.isfinite(v) for v in [*value, response]):
                shift = float(np.linalg.norm(value))
    return shift, response, (small, mask)


def binary_metrics(labels, predictions):
    values = [(a, b) for a, b in zip(labels, predictions) if b is not None]
    result = dict(labelled=len(labels), scored=len(values), unknown=len(labels)-len(values))
    for name, a, b in [('tn',0,0), ('fp',0,1), ('fn',1,0), ('tp',1,1)]:
        result[name] = sum(x == a and y == b for x, y in values)
    result['closed_recall'] = result['tp']/(result['tp']+result['fn']) if result['tp']+result['fn'] else None
    result['open_false_positive_rate'] = result['fp']/(result['tn']+result['fp']) if result['tn']+result['fp'] else None
    result['coverage'] = len(values)/len(labels) if labels else None
    return result


def geometry_thresholds(old, joins):
    """Leave the measured person out of threshold calibration, using development only."""
    by_sample = defaultdict(list)
    for row in joins:
        by_sample[row['sample_id']].append(row)
    usable = []
    for ident, row in old.items():
        if row['subject'] in RESERVED or row['left_state'] != row['right_state'] or row['left_state'] not in ('open','closed'):
            continue
        if any(row[f'{eye}_{flag}'] for eye in ('left','right') for flag in ('occluded','wrong_crop','missing_image')):
            continue
        pair = by_sample[ident]
        if len(pair) == 2 and all(item['technical_valid'] for item in pair):
            usable.append(dict(id=ident, subject=row['subject'], label=int(row['left_state']=='closed'),
                               value=max(item['ear_recomputed'] for item in pair)))
    thresholds = {}
    for subject in sorted({row['subject'] for row in old.values()}-RESERVED):
        training = [row for row in usable if row['subject'] != subject]
        best = None
        for threshold in np.linspace(.05, .6, 112):
            score = binary_metrics([row['label'] for row in training], [int(row['value'] < threshold) for row in training])
            if score['closed_recall'] is None or score['open_false_positive_rate'] is None:
                continue
            balanced = (score['closed_recall']+1-score['open_false_positive_rate'])/2
            if best is None or balanced > best[0]:
                best = (balanced, float(threshold))
        thresholds[subject] = dict(threshold=best[1] if best else None,
                                   calibration_subjects=sorted({row['subject'] for row in training}),
                                   calibration_ids=[row['id'] for row in training],
                                   objective='balanced_accuracy_on_old_development_pairs',
                                   grid=[.05,.6,112], tie_break='lowest_threshold')
    return thresholds


def runs(mask, times, gap_before, minimum):
    """Use observed timestamp spans. A gap always ends the current candidate."""
    result = []
    start = None
    for index in range(len(times)):
        if gap_before[index] or not mask[index]:
            if start is not None and times[index-1]-times[start] >= minimum:
                result.append((start,index-1))
            start = None
        if mask[index] and start is None:
            start = index
    if start is not None and times[-1]-times[start] >= minimum:
        result.append((start,len(times)-1))
    return result


def load_models(out):
    directory = ROOT/'outputs/eye_detail_ab_20261109_run01'
    spec = importlib.util.spec_from_file_location('eye_detail_frozen', directory/'run_frozen.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result, manifest = {}, []
    target = out/'detector_v1'
    target.mkdir()
    for fold in [0,1,2]:
        for arm in ['A','B']:
            for seed in SEEDS:
                path = directory/f'fold{fold}_{arm}_seed{seed}.pt'
                checkpoint = torch.load(path, map_location='cpu', weights_only=False)
                model = module.EyePair()
                model.load_state_dict(checkpoint['state_dict'])
                model.eval()
                info = checkpoint['info']
                result[fold,arm,seed] = (model, info)
                shutil.copy2(path, target/path.name)
                manifest.append(dict(file=path.name, source=str(path), sha256=sha(path), fold=fold, arm=arm,
                                     seed=seed, normalizer=info['normalizer'], training_subjects=info['training_subjects'],
                                     evaluation_subjects=info['test_subjects']))
    shutil.copy2(directory/'run_frozen.py', target/'historical_eye_model.py')
    save(target/'manifest.json', dict(version=VERSION, models=manifest, trained_in_this_run=False,
         prediction_unit='ordered_eye_pair', threshold=.5, diagnostic_unknown_band=[.4,.6],
         geometry_event_min_observed_span_seconds=.2, mouth_open_candidate_min_observed_span_seconds=.8,
         head_nod_detector_status='unvalidated_no_behavior_decision', synthetic_crop_status='prototype_pending_human_crop_review'))
    return result


def predict_pairs(patches, valid, models, fold):
    result = {}
    selected = np.flatnonzero(valid)
    with torch.inference_mode():
        for arm in ['A','B']:
            for seed in SEEDS:
                model, info = models[fold,arm,seed]
                values = np.full(len(patches), np.nan)
                for start in range(0,len(selected),512):
                    ix = selected[start:start+512]
                    raw = patches[ix].astype(np.float32)/255
                    normalized = (raw-info['normalizer']['mean'])/info['normalizer']['std']
                    values[ix] = torch.softmax(model(torch.from_numpy(normalized)),dim=1)[:,1].numpy()
                result[arm,seed] = values
    return result


def make_tile(gray, boxes, record, path):
    canvas = Image.new('RGB',(1000,250),'#f4f5f7')
    draw = ImageDraw.Draw(canvas)
    draw.text((8,5),f"{record['source_id']} frame={record['frame_index']} t={record['source_seconds']:.3f}s",fill='black')
    context = Image.fromarray(gray).convert('RGB')
    overlay = ImageDraw.Draw(context)
    for box in boxes:
        if box:
            overlay.rectangle(box,outline='#13cb6e',width=2)
    context.thumbnail((340,210))
    canvas.paste(context,(6,30))
    draw.text((355,32),'Source eye patches / actual 32x16 input',fill='black')
    for eye, box in enumerate(boxes):
        y = 60+eye*90
        draw.text((355,y),f'channel {eye}  box={box}',fill='black')
        if box:
            x0,y0,x1,y1 = box
            patch = gray[y0:y1,x0:x1]
            native = Image.fromarray(patch)
            native.thumbnail((230,55))
            canvas.paste(native,(355,y+18))
            resized = cv2.resize(patch,(32,16),interpolation=cv2.INTER_LINEAR if record['dataset']=='DROZY' else cv2.INTER_AREA)
            canvas.paste(Image.fromarray(resized),(620,y+18))
            canvas.paste(Image.fromarray(resized).resize((160,80),Image.Resampling.NEAREST),(700,y+5))
    canvas.save(path,quality=92)


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workspace',type=Path,default=ROOT)
    args = parser.parse_args()
    ROOT = args.workspace.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'source_snapshot').mkdir()
    (out/'gallery').mkdir()
    (out/'arrays').mkdir()
    sys.stdout.reconfigure(encoding='utf-8',line_buffering=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    sys.path.insert(0,str(ROOT/'experiments/20261030_E4A_eye_from_scratch'))
    from data import eye_box, crop
    old_dir = ROOT/'outputs/eye_detail_ab_20261109_run01'
    plan03 = ROOT/'outputs/real_data_03_20261111_run01'
    workbench = ROOT/('outputs/'+(ROOT/'tools/synthetic_video_workbench/latest_run.txt').read_text('utf-8').strip().replace('\\','/').split('/')[-1])
    snapshots = {}
    for name,path in [('plan02',ROOT/'outputs/assisted_review_02_20261111_run01/work/assisted_decisions.sqlite3'),
                      ('plan03',plan03/'new_subject_review/work/assisted_decisions.sqlite3'),
                      ('workbench',workbench/'workbench.sqlite3')]:
        target = out/f'source_snapshot/{name}.sqlite3'
        snapshot_database(path,target)
        snapshots[name] = dict(source=str(path), snapshot=str(target.relative_to(out)), sha256=sha(target))
    preserved = {}
    for path,name in [(old_dir/'old_labels.json','old_eye_labels.json'),
                      (ROOT/'outputs/e4a_human_ear_e30_audit_20261101/label_ear_join.json','old_eye_geometry.json'),
                      (ROOT/'outputs/early_warning_01_20261111_run01/effective_records.json','old_O_records.json'),
                      (ROOT/'plans/20261110_canh_bao_som/TASK_STATUS.csv','TASK_STATUS_before.csv')]:
        shutil.copy2(path,out/'source_snapshot'/name)
        preserved[str(path)] = sha(path)
    old = read(out/'source_snapshot/old_eye_labels.json')['records']
    joins = read(out/'source_snapshot/old_eye_geometry.json')
    thresholds = geometry_thresholds(old,joins)
    save(out/'geometry_thresholds.json',thresholds)
    sources_mapping = read(plan03/'source_snapshot/source_mapping.json')['private_selection']
    sessions = {row['session_id']:dict(key=row['source_key'],subject=row['subject'],map=Path('D:/ChamnhanA/review_A')/f"dataset/{row['session_id']}.json")
                for row in sources_mapping if row['role']=='pilot'}
    for sid, key in [('N07','7-3'),('N09','9-3'),('N11','11-3')]:
        sessions[sid] = dict(key=key,subject=int(key.split('-')[0]),map=plan03/f'review_bundle/dataset/{sid}.json')
    records02, count02 = temporal_records(out/'source_snapshot/plan02.sqlite3')
    records03, count03 = temporal_records(out/'source_snapshot/plan03.sqlite3')
    records = records02+records03
    eye_events = [row for row in records if row['kind']=='event' and row['status']=='confirmed' and row['type']=='eye_closed']
    yawn_events = [row for row in records if row['kind']=='event' and row['status']=='confirmed' and row['type']=='yawn']
    rejected = [row for row in records if row['kind']=='event' and row['status']=='rejected']
    ratings = read(out/'source_snapshot/old_O_records.json') + [row for row in records03 if row['kind']=='observer_O' and row['status']=='completed']
    with closing(sqlite3.connect(out/'source_snapshot/workbench.sqlite3')) as db:
        synthetic = {kind:[json.loads(body) for body, in db.execute('SELECT body FROM records WHERE kind=? ORDER BY id',(kind,))]
                     for kind in ['clip','review','task','scenario','profile']}
    save(out/'source_snapshot/workbench_records.json',synthetic)
    save(out/'review_labels.json',dict(records=records, O_records=ratings, plan02_history=count02, plan03_history=count03,
                                      eye_events=eye_events,yawn_events=yawn_events,rejected_events=rejected))
    contract = dict(version=VERSION, created_at=datetime.now(timezone.utc).isoformat(),
        extraction_scope='all decoded frames of nine temporal development sessions; old labelled frame samples elsewhere; all eligible local synthetic clips',
        source_time=dict(DROZY='PVT elapsedtime/1000 matched to decoded frame and original PTS',
                         synthetic='decoded PTS * time_base; explicit dropped-source-frame map retained',
                         gap_policy='do not interpolate; reset candidate and derivative at gap; final frame support never extrapolated for real data'),
        eyes=dict(real_crop='existing E4A eye_box 68 landmarks, gray cv2.INTER_LINEAR 32x16',
                  synthetic_crop='existing YuNet .90*intereye by .45*intereye prototype, gray cv2.INTER_AREA 32x16',
                  pair_order='DROZY 42..47 then 36..41; YuNet left_eye_as_api then right_eye_as_api',
                  anatomical_laterality_verified=False, visibility='unknown unless explicit human frame quality label',
                  image_model='frozen EyePair models from 20261109; person-held-out historical fold; three paired seeds A/B',
                  geometry='EAR vertical distances over horizontal span; threshold fitted on old development people excluding target person',
                  probabilities='uncalibrated model scores',quality_unknown_band=[.4,.6]),
        mouth=dict(real_ratio='mean inner lip distances / corner width', synthetic_ratio=None,
                   synthetic_limitation='five detected points include corners but no inner-lip aperture',
                   yawn_label='unknown; .34 ratio / .8 second is a mouth-opening proposal only'),
        head=dict(features='relative 2D nose offset / eye separation, eye-line roll, time derivative',
                  physical_yaw_pitch_degrees=None, drowsy_nod_label='unknown',
                  camera_motion='masked-background phase shift is an uncalibrated diagnostic; source camera motion may confound head motion'),
        quality=dict(metrics=['native_crop_size','contrast','laplacian_variance','dark_fraction','bright_fraction'],
                     semantic_visibility='unknown outside reviewed human frame labels',
                     blur_and_reflection_thresholds_calibrated=False, technical_valid_is_human_visible=False),
        labels=dict(layers=['frame_eye_state','event','observation_hint','observer_O','self_reported_KSS','machine_proposal'],
                    blanks='unknown', eye_events='pair-level event bounds accepted by user; no inherited independent per-eye truth',
                    synthetic_O=None,synthetic_KSS=None, original_O2_5s_target_preserved=True),
        comparisons=dict(primary='individually reviewed old development frame pairs by subject and quality',
                         event_overlap='descriptive against accepted machine-generated boundaries, not independent timing validation',
                         synthetic='diagnostic inference only until crop quality and temporal expression labels are sufficient',
                         new_training=False, true_vs_true_plus_synthetic_training='pending verified crop/label support'),
        grouping='all real sessions, crops and synthetic source/persona/parent relationships in the same source-connected component',
        reserved_DROZY_people=sorted(RESERVED), forecast_configuration=dict(history_seconds=60,horizon_seconds=30,update_seconds=5))
    save(out/'feature_contract.json',contract)
    models = load_models(out)
    protected = dict(preserved)
    all_rows, inventory, time_audit, tiles, candidates, event_comparison = [], [], [], [], [], []
    old_by_key = defaultdict(dict)
    for ident,row in old.items():
        if row['subject'] not in RESERVED:
            old_by_key[row['key']][row['frame_index']] = dict(row,id=ident)
    full_by_key = {row['key']:(sid,row) for sid,row in sessions.items()}
    model_manifests = read(out/'detector_v1/manifest.json')['models']
    for key in sorted(set(full_by_key)|set(old_by_key)):
        subject = int(key.split('-')[0])
        assert subject not in RESERVED
        sid = full_by_key[key][0] if key in full_by_key else key
        source = ROOT/f'data/DROZY/videos_i8/{key}.mp4'
        tsfile = ROOT/f'data/DROZY/timestamps/{key}.txt'
        lmfile = ROOT/f'data/DROZY/annotations-auto/{key}-s2.txt'
        for path in [source,tsfile,lmfile]:
            protected[str(path)] = sha(path)
        times = np.loadtxt(tsfile)[:,-1]/1000
        points = np.loadtxt(lmfile).reshape(-1,68,2)
        assert len(times)==len(points) and np.all(np.diff(times)>0)
        mapping = read(full_by_key[key][1]['map']) if key in full_by_key else None
        if mapping:
            assert np.array_equal(times,np.array([row['source_seconds'] for row in mapping['frames']]))
            protected[str(full_by_key[key][1]['map'])] = sha(full_by_key[key][1]['map'])
        wanted = None if mapping else set(old_by_key[key])
        duration = float(times[-1])
        kss = int(np.loadtxt(ROOT/'data/DROZY/KSS.txt')[subject-1,int(key.split('-')[1])-1])
        fold = next(row['fold'] for row in model_manifests if row['arm']=='A' and row['seed']==11 and subject in row['evaluation_subjects'])
        assert all(subject not in info['training_subjects'] for (f,a,s),(model,info) in models.items() if f==fold)
        rowset, crops, valid_pair = [], [], []
        tile_indices = set(old_by_key[key])
        for event in eye_events+yawn_events+rejected:
            if event['session_id']==sid:
                start, end = event_bounds(event)
                middle = (start+end)/2
                tile_indices.add(min(len(times)-1,int(np.searchsorted(times,middle))))
        for region in read(plan03/'review_data.json')['regions']:
            if region['session_id']==sid:
                tile_indices.add(int(np.searchsorted(times,(region['start']+region['end'])/2)))
        gap_intervals = mapping['missing_ranges'] if mapping else []
        gap_before = np.zeros(len(times),bool)
        for gap in gap_intervals:
            gap_before[gap['after_frame']] = True
        previous_bg = None
        previous_nose, previous_time = None, None
        print('REAL',key,'full' if mapping else 'old labelled frames',flush=True)
        with av.open(str(source)) as video:
            video.streams.video[0].codec_context.thread_count = 1
            decoded = 0
            for index, frame in enumerate(video.decode(video=0)):
                decoded = index+1
                if wanted is not None and index not in wanted:
                    if index>max(wanted):
                        break
                    continue
                assert index<len(times) and not frame.is_corrupt and frame.pts is not None
                if mapping:
                    expected = mapping['frames'][index]
                    assert frame.pts==expected['original_pts_ticks'] and str(frame.time_base)==expected['original_time_base']
                gray = cv2.cvtColor(frame.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY)
                assert gray.shape==(424,512)
                p = points[index]
                good = bool(np.isfinite(p).all() and (p>=[0,0]).all() and (p<[512,424]).all())
                boxes = [eye_box(p,a,b)[0] for a,b in [(42,45),(36,39)]] if good else [None,None]
                face_box = [float(p[:,0].min()),float(p[:,1].min()),float(p[:,0].max()),float(p[:,1].max())] if good else None
                current = dict(source_id=key,dataset='DROZY',session_id=sid,subject_id=subject,
                    frame_index=index,source_seconds=float(times[index]),pts_ticks=frame.pts,time_base=str(frame.time_base),
                    source_video=str(source),source_sha256=protected[str(source)],
                    extraction_scope='full_session' if mapping else 'old_labelled_frame',crop_version='E4A_68_linear_v1',
                    anatomical_side_verified=False,landmark_valid=good,gap_before=bool(gap_before[index]),
                    ear_left=ratio(p,[(43,47),(44,46)],(42,45)) if good else None,
                    ear_right=ratio(p,[(37,41),(38,40)],(36,39)) if good else None,
                    mouth_ratio=ratio(p,[(61,67),(62,66),(63,65)],(60,64)) if good else None,
                    mouth_behavior='unknown',head_behavior='unknown',physical_pitch_degrees=None,physical_yaw_degrees=None,
                    self_reported_KSS=kss,KSS_scope='session',observer_O=None,O_source_id=None,
                    image_fold=fold,model_person_disjoint=True,eye_pair_visibility='unknown',mouth_visibility='unknown',head_visibility='unknown')
                reference = old_by_key[key].get(index)
                current.update(old_sample_id=reference['id'] if reference else None,
                    old_pair_label=int(reference['left_state']=='closed') if reference and reference['left_state']==reference['right_state'] and reference['left_state'] in ('open','closed') else None,
                    old_left_state=reference['left_state'] if reference else None,old_right_state=reference['right_state'] if reference else None,
                    human_glasses=(reference.get('glasses') or 'unknown') if reference else 'unknown',
                    human_pose=(reference.get('pose') or 'unknown') if reference else 'unknown',
                    human_blur=bool(reference['left_blur'] or reference['right_blur']) if reference else None,
                    human_occluded=bool(reference['left_occluded'] or reference['right_occluded']) if reference else None,
                    human_wrong_crop=bool(reference['left_wrong_crop'] or reference['right_wrong_crop']) if reference else None,
                    human_missing_image=bool(reference['left_missing_image'] or reference['right_missing_image']) if reference else None)
                if reference:
                    current['eye_pair_visibility'] = 'human_quality_flagged' if any(current[f'human_{name}'] for name in ['occluded','wrong_crop','missing_image']) else 'human_no_occlusion_or_crop_failure_flag'
                for rating in ratings:
                    if rating['session_id']==sid and rating['status']=='completed' and rating.get('target_start',rating.get('start')) <= times[index] < rating.get('target_end',rating.get('end')):
                        current.update(observer_O=rating['value'],O_source_id=rating['id'])
                        break
                eye_patches = []
                for channel,box in enumerate(boxes):
                    current[f'eye{channel}_box'] = box
                    current[f'eye{channel}_native_width'] = box[2]-box[0] if box else None
                    current[f'eye{channel}_native_height'] = box[3]-box[1] if box else None
                    quality = pixel_quality(gray[box[1]:box[3],box[0]:box[2]]) if box else {}
                    for name in ['mean','contrast','laplacian_variance','dark_fraction','bright_fraction']:
                        current[f'eye{channel}_{name}'] = quality.get(name)
                    eye_patches.append(crop(gray,box) if box else np.zeros((16,32),np.uint8))
                valid_pair.append(all(box is not None for box in boxes))
                crops.append(eye_patches)
                distance = float(np.linalg.norm(p[45]-p[36])) if good else 0
                nose = (p[30]-(p[36]+p[45])/2)/distance if distance>1 else None
                current.update(head_x_ratio=float(nose[0]) if nose is not None else None,
                    head_y_ratio=float(nose[1]) if nose is not None else None,
                    eye_line_roll_degrees=float(np.degrees(np.arctan2(*(p[45]-p[36])[::-1]))) if distance>1 else None,
                    head_speed_ratio_per_second=float(np.linalg.norm(nose-previous_nose)/(times[index]-previous_time))
                        if nose is not None and previous_nose is not None and not gap_before[index] and times[index]>previous_time else None)
                shift,response,previous_bg = background_shift(gray,face_box,None if gap_before[index] else previous_bg)
                current.update(background_shift_64x48_px=shift,background_phase_response=response,
                               camera_motion_status='review_proxy_shift' if shift is not None and shift>2 else 'unverified')
                previous_nose, previous_time = nose,times[index]
                threshold = thresholds[subject]['threshold']
                values = [current['ear_left'],current['ear_right']]
                current['geometry_pair_closed'] = int(max(values)<threshold) if threshold is not None and all(value is not None for value in values) else None
                current['geometry_threshold'] = threshold
                for name,value in zip(['left','right'],values):
                    current[f'geometry_{name}_state'] = ('closed' if value<threshold else 'open') if value is not None and threshold is not None else 'unknown'
                rowset.append(current)
                if index in tile_indices:
                    name = f'real_{key}_{index}.jpg'
                    make_tile(gray,boxes,current,out/'gallery'/name)
                    tiles.append(dict(file='gallery/'+name,source_id=key,session_id=sid,frame_index=index,seconds=float(times[index]),dataset='DROZY',row_index=len(all_rows)+len(rowset)-1))
        if mapping:
            assert decoded==len(times)
        raw = np.asarray(crops,dtype=np.uint8)
        predictions = predict_pairs(raw,valid_pair,models,fold)
        np.savez_compressed(out/f'arrays/{key}.npz',eyes=raw,valid=np.array(valid_pair),frame_indices=np.array([row['frame_index'] for row in rowset]))
        for index,row in enumerate(rowset):
            for arm in ['A','B']:
                values = [float(predictions[arm,seed][index]) for seed in SEEDS]
                for seed,value in zip(SEEDS,values):
                    row[f'image_{arm}_seed{seed}'] = value if math.isfinite(value) else None
                average = float(np.mean(values))
                row[f'image_{arm}_mean'] = average if math.isfinite(average) else None
                row[f'image_{arm}_raw_closed'] = int(average>=.5) if math.isfinite(average) else None
                row[f'image_{arm}_quality_state'] = 'unknown'
                if math.isfinite(average) and row['eye_pair_visibility']=='human_no_occlusion_or_crop_failure_flag':
                    row[f'image_{arm}_quality_state'] = 'closed' if average>.6 else 'open' if average<.4 else 'unknown'
        source_times = np.array([row['source_seconds'] for row in rowset])
        source_gaps = np.array([row['gap_before'] for row in rowset])
        if mapping:
            for method,mask,minimum in [('geometry_eye',[row['geometry_pair_closed']==1 for row in rowset],.2),
                    ('image_A_eye',[row['image_A_raw_closed']==1 for row in rowset],.2),
                    ('image_B_eye',[row['image_B_raw_closed']==1 for row in rowset],.2),
                    ('mouth_open',[row['mouth_ratio'] is not None and row['mouth_ratio']>=.34 for row in rowset],.8)]:
                for a,b in runs(mask,source_times,source_gaps,minimum):
                    candidates.append(dict(source_id=key,session_id=sid,method=method,start=float(source_times[a]),end=float(source_times[b]),
                                           onset_frame=rowset[a]['frame_index'],last_observed_frame=rowset[b]['frame_index'],label_status='machine_proposal'))
            for event in [item for item in eye_events+yawn_events+rejected if item['session_id']==sid]:
                start,end = event_bounds(event)
                for method in ['geometry_eye','image_A_eye','image_B_eye'] if event['type']=='eye_closed' else ['mouth_open'] if event['type']=='yawn' else []:
                    matched = [item for item in candidates if item['session_id']==sid and item['method']==method and item['start']<end and start<item['end']]
                    event_comparison.append(dict(event_id=event['id'],subject_id=subject,source_id=key,type=event['type'],human_status=event['status'],
                        method=method,start=start,end=end,matched=bool(matched),candidate_overlaps=len(matched),
                        reference_level='human_accepted_machine_bounds_descriptive_only',unlabelled_time_is_negative=False))
        all_rows.extend(rowset)
        inventory.append(dict(source_id=key,dataset='DROZY',subject_id=subject,path=str(source),sha256=protected[str(source)],
            source_frames=len(times),decoded_frames_this_pass=decoded,feature_rows=len(rowset),duration_seconds=duration,
            scope='full_session' if mapping else 'old_labelled_frames_only',crop_version='E4A_68_linear_v1',
            status='measured',human_crop_contract_verified='historical_sample_checks_only',training_ready=False))
        time_audit.append(dict(source_id=key,source_frames=len(times),feature_rows=len(rowset),
            all_source_frames_measured=bool(mapping),original_PTS_checked_against_map=bool(mapping),source_times_strict=True,
            missing_ranges=gap_intervals,leading_unobserved=mapping.get('leading_unobserved') if mapping else None,
            final_observed_source_seconds=duration))
    save(out/'real_stage_complete.json',dict(rows=len(all_rows),sources=len(inventory)))
    # YuNet provides eye centers and mouth corners, not eyelid or inner-lip landmarks.
    model_path = ROOT/'outputs/research_execution_20261105/dmd/eye_pilot_03/face_detection_yunet_2026may.onnx'
    assert sha(model_path)=='ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0'
    protected[str(model_path)] = sha(model_path)
    detector = cv2.FaceDetectorYN.create(str(model_path),'',(640,360),.90,.30,5000)
    review_by_id = {row['clip_id']:row for row in synthetic['review']}
    synthetic_summary = []
    for clip in synthetic['clip']:
        ident = clip['id']
        source = Path(clip['path'])
        excluded = clip.get('fixture') or clip['origin']=='local_import_unverified'
        if any(str(person) in {'3','8','10','14'} for person in clip.get('subject_ids',[])):
            excluded = True
        if excluded:
            inventory.append(dict(source_id=ident,dataset='synthetic',subject_id='',path=str(source),sha256=clip['sha256'],source_frames=clip['technical'].get('decoded_frames'),
                decoded_frames_this_pass=0,feature_rows=0,duration_seconds=clip['technical'].get('duration_s'),scope='metadata_only',
                crop_version='',status='excluded_unverified_or_reserved_source',human_crop_contract_verified=False,training_ready=False))
            continue
        assert sha(source)==clip['sha256']
        protected[str(source)] = clip['sha256']
        review = review_by_id.get(ident,{})
        rowset,crops,valid_pair = [],[],[]
        previous_bg = None
        previous_time,previous_nose = None,None
        print('SYNTHETIC',ident,clip['origin'],flush=True)
        with av.open(str(source)) as video:
            video.streams.video[0].codec_context.thread_count = 1
            for index,frame in enumerate(video.decode(video=0)):
                assert frame.pts is not None and not frame.is_corrupt
                t = float(frame.pts*frame.time_base)
                bgr = frame.to_ndarray(format='bgr24')
                gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
                small = cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA)
                _,faces = detector.detect(small)
                unique = faces is not None and len(faces)==1
                points,boxes,face_box = None,[None,None],None
                if unique:
                    face = faces[0].astype(float)
                    face[:14:2] *= bgr.shape[1]/640
                    face[1:14:2] *= bgr.shape[0]/360
                    points = face[4:14].reshape(5,2)
                    face_box = [face[0],face[1],face[0]+face[2],face[1]+face[3]]
                    distance = float(np.linalg.norm(points[1]-points[0]))
                    if distance>=16:
                        for channel,center in enumerate([points[1],points[0]]):
                            box = [math.floor(center[0]-.45*distance),math.floor(center[1]-.225*distance),
                                   math.ceil(center[0]+.45*distance),math.ceil(center[1]+.225*distance)]
                            if 0<=box[0]<box[2]<=gray.shape[1] and 0<=box[1]<box[3]<=gray.shape[0]:
                                boxes[channel] = box
                gap = previous_time is not None and t-previous_time > 1.5*clip['technical']['median_frame_interval_s']
                row = dict(source_id=ident,dataset='synthetic',session_id=ident,subject_id=None,
                    frame_index=index,source_seconds=t,pts_ticks=frame.pts,time_base=str(frame.time_base),source_video=str(source),source_sha256=clip['sha256'],
                    extraction_scope='full_clip',crop_version='YuNet5_area_v1',anatomical_side_verified=False,landmark_valid=bool(unique),gap_before=gap,
                    ear_left=None,ear_right=None,mouth_ratio=None,mouth_behavior='unknown',head_behavior='unknown',
                    physical_pitch_degrees=None,physical_yaw_degrees=None,self_reported_KSS=None,KSS_scope=None,observer_O=None,O_source_id=None,
                    image_fold=0,model_person_disjoint=False,eye_pair_visibility='unknown',mouth_visibility='unknown',head_visibility='unknown',
                    old_sample_id=None,old_pair_label=None,old_left_state=None,old_right_state=None,human_glasses='unknown',human_pose='unknown',
                    human_blur=None,human_occluded=None,human_wrong_crop=None,human_missing_image=None,
                    geometry_pair_closed=None,geometry_threshold=None,geometry_left_state='unknown',geometry_right_state='unknown',
                    observed_action=review.get('observed_action'),human_content_decision=review.get('decision'),
                    source_groups=clip.get('source_groups',[]),parent_clip_id=clip.get('parent_clip_id'),synthetic_origin=clip['origin'],
                    detector_faces=0 if faces is None else len(faces),crop_human_review_status='pending_specific_crop_contract')
                patches = []
                for channel,box in enumerate(boxes):
                    row[f'eye{channel}_box'] = box
                    row[f'eye{channel}_native_width'] = box[2]-box[0] if box else None
                    row[f'eye{channel}_native_height'] = box[3]-box[1] if box else None
                    metrics = pixel_quality(gray[box[1]:box[3],box[0]:box[2]]) if box else {}
                    for name in ['mean','contrast','laplacian_variance','dark_fraction','bright_fraction']:
                        row[f'eye{channel}_{name}'] = metrics.get(name)
                    patches.append(cv2.resize(gray[box[1]:box[3],box[0]:box[2]],(32,16),interpolation=cv2.INTER_AREA) if box else np.zeros((16,32),np.uint8))
                nose = None
                if unique and distance>1:
                    nose = (points[2]-(points[0]+points[1])/2)/distance
                row.update(head_x_ratio=float(nose[0]) if nose is not None else None,head_y_ratio=float(nose[1]) if nose is not None else None,
                    eye_line_roll_degrees=float(np.degrees(np.arctan2(*(points[1]-points[0])[::-1]))) if nose is not None else None,
                    head_speed_ratio_per_second=float(np.linalg.norm(nose-previous_nose)/(t-previous_time)) if nose is not None and previous_nose is not None and not gap and t>previous_time else None)
                shift,response,previous_bg = background_shift(gray,face_box,None if gap else previous_bg)
                row.update(background_shift_64x48_px=shift,background_phase_response=response,camera_motion_status='review_proxy_shift' if shift is not None and shift>2 else 'unverified')
                previous_time,previous_nose = t,nose
                valid_pair.append(all(box is not None for box in boxes))
                crops.append(patches)
                rowset.append(row)
                if index in [0,clip['technical']['decoded_frames']//2,clip['technical']['decoded_frames']-1]:
                    name = f'{ident}_{index}.jpg'
                    make_tile(gray,boxes,row,out/'gallery'/name)
                    tiles.append(dict(file='gallery/'+name,source_id=ident,session_id=ident,frame_index=index,seconds=t,dataset='synthetic',row_index=len(all_rows)+len(rowset)-1))
        raw = np.asarray(crops,dtype=np.uint8)
        predictions = predict_pairs(raw,valid_pair,models,0)
        np.savez_compressed(out/f'arrays/{ident}.npz',eyes=raw,valid=np.array(valid_pair),frame_indices=np.arange(len(raw)))
        for index,row in enumerate(rowset):
            for arm in ['A','B']:
                values = [float(predictions[arm,seed][index]) for seed in SEEDS]
                for seed,value in zip(SEEDS,values):
                    row[f'image_{arm}_seed{seed}'] = value if math.isfinite(value) else None
                average = float(np.mean(values))
                row[f'image_{arm}_mean'] = average if math.isfinite(average) else None
                row[f'image_{arm}_raw_closed'] = int(average>=.5) if math.isfinite(average) else None
                row[f'image_{arm}_quality_state'] = 'unknown'
        assert len(rowset)==clip['technical']['decoded_frames']
        all_rows.extend(rowset)
        inventory.append(dict(source_id=ident,dataset='synthetic',subject_id='',path=str(source),sha256=clip['sha256'],
            source_frames=len(rowset),decoded_frames_this_pass=len(rowset),feature_rows=len(rowset),duration_seconds=clip['technical']['duration_s'],
            scope='full_clip',crop_version='YuNet5_area_v1',status='measured_diagnostic_crop_pending',human_crop_contract_verified=False,training_ready=False))
        synthetic_summary.append(dict(clip_id=ident,origin=clip['origin'],frames=len(rowset),two_crop_frames=sum(valid_pair),
            crop_failure_frames=len(rowset)-sum(valid_pair),human_content_decision=review.get('decision'),
            observed_action=review.get('observed_action'),eye_eligibility=review.get('task_eligibility',{}).get('eyes'),
            crop_contract_verified=False,behavior_metric_eligible=False,training_ready=False))
    fields = list(dict.fromkeys(key for row in all_rows for key in row))
    csvsave(out/'features_with_quality.csv',all_rows,fields)
    csvsave(out/'source_inventory.csv',inventory)
    csvsave(out/'synthetic_crop_checks.csv',synthetic_summary)
    csvsave(out/'machine_event_candidates.csv',candidates)
    csvsave(out/'event_comparison.csv',event_comparison)
    save(out/'source_time_checks.json',time_audit)
    save(out/'gallery_index.json',tiles)
    # Measurements on independently reviewed old frames are distinct from accepted event interiors.
    comparisons = []
    labelled = [row for row in all_rows if row['dataset']=='DROZY' and row['old_pair_label'] is not None]
    for subject in sorted({row['subject_id'] for row in labelled}):
        subset = [row for row in labelled if row['subject_id']==subject]
        for stratum,part in [('all',subset),('human_blur',[row for row in subset if row['human_blur']]),
                             ('human_no_blur',[row for row in subset if row['human_blur'] is False])]:
            for method,column in [('geometry','geometry_pair_closed'),('image_A','image_A_raw_closed'),('image_B','image_B_raw_closed')]:
                comparisons.append(dict(subject_id=subject,stratum=stratum,method=method,unit='old_human_frame_pair',
                    **binary_metrics([row['old_pair_label'] for row in part],[row[column] for row in part])))
    for method,column in [('geometry','geometry_pair_closed'),('image_A','image_A_raw_closed'),('image_B','image_B_raw_closed')]:
        comparisons.append(dict(subject_id='all_development',stratum='all',method=method,unit='old_human_frame_pair',
            **binary_metrics([row['old_pair_label'] for row in labelled],[row[column] for row in labelled])))
    csvsave(out/'expression_comparison.csv',comparisons)
    save(out/'synthetic_training_comparison.json',dict(status='pending_crop_and_temporal_label_review',
         real_only='frozen historical A/B image models compared with geometry; no new fitting',
         real_plus_synthetic=None,reason='synthetic action/eligible intervals do not supply independently verified per-frame eye states; crop recipes differ',
         no_claim_about_forecast_or_KSS_improvement=True))
    parent = {}
    def find(value):
        parent.setdefault(value,value)
        if parent[value]!=value:
            parent[value]=find(parent[value])
        return parent[value]
    for clip in synthetic['clip']:
        groups = list(clip.get('source_groups',[]))+['clip:'+clip['id']]
        if clip.get('parent_clip_id'):
            groups.append('clip:'+clip['parent_clip_id'])
        if clip.get('requested_persona_id'):
            groups.append('persona:'+clip['requested_persona_id'])
        for group in groups:
            parent[find(group)]=find(groups[0])
    components = defaultdict(list)
    for key in list(parent):
        components[find(key)].append(key)
    save(out/'split_groups.json',dict(components=[sorted(values) for values in components.values()],
         policy='same connected component stays together before fitting or window extraction',
         historical_checkpoints_are_exploratory=True,synthetic_diagnostics_not_person_disjoint=True))
    save(out/'source_provenance.json',dict(database_snapshots=snapshots,protected_files=protected,
         source_hashes_unchanged={name:sha(name)==value for name,value in protected.items()},
         snapshot_only_reads_of_live_databases=True,source_label_writes=0,external_requests=0,
         runtime=dict(python=sys.version,torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__)))
    assert all(sha(name)==value for name,value in protected.items() if not name.endswith('TASK_STATUS.csv'))
    summary = dict(version=VERSION,rows=len(all_rows),real_rows=sum(row['dataset']=='DROZY' for row in all_rows),
        synthetic_rows=sum(row['dataset']=='synthetic' for row in all_rows),full_real_sessions=len(full_by_key),
        old_development_labelled_pairs=len(labelled),real_people=sorted({row['subject_id'] for row in all_rows if row['dataset']=='DROZY'}),
        accepted_eye_events=len(eye_events),accepted_yawn_events=len(yawn_events),rejected_head_nod_events=sum(row['type']=='head_nod' for row in rejected),
        synthetic_clips_measured=len(synthetic_summary),synthetic_input_failures=sum(row['crop_failure_frames'] for row in synthetic_summary),
        comparison=[row for row in comparisons if row['subject_id']=='all_development'],
        training_ready=False,new_models_trained=0,status='measurement_complete_with_validation_limits')
    save(out/'summary.json',summary)
    shutil.copy2(__file__,out/'detector_v1/measure_features_05.py')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
