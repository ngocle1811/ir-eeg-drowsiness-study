"""Prepare before scoring; reuse local assets, never call paid providers.

python -m ir_eeg_poc.tools.compare_streams_20261112 prepare|run|apply
"""
import argparse
import csv
import importlib.util
import json
import sqlite3
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .synthetic_video_workbench.storage import read, write, sha, digest, now, require
from .synthetic_video_workbench.core import Workbench, csv_out
from .synthetic_video_workbench.comparison import Comparison, source_components

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/two_stream_20261112_run01'
OLD = ROOT / 'outputs/feature_quality_05_20261111_run01'
RECEIPT = ROOT / 'outputs/feature_quality_05_20261112_run01'
LATEST = ROOT / 'tools/synthetic_video_workbench/latest_run.txt'


def csvread(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def prepare():
    require(not OUT.exists(), 'Lượt đã có; không ghi đè quy tắc trước khi chấm.')
    OUT.mkdir(parents=True)
    live = Path(LATEST.read_text('utf-8-sig').strip())
    snapshot = OUT / 'workbench_snapshot'
    snapshot.mkdir()
    with sqlite3.connect((live/'workbench.sqlite3').as_uri()+'?mode=ro', uri=True) as source, sqlite3.connect(snapshot/'workbench.sqlite3') as dest:
        source.backup(dest)
    shutil.copy2(live/'config.json', snapshot/'config.json')
    cfg = read(snapshot/'config.json')
    cfg['allowed_roots'] += [str(live), str(OLD), str(OUT), str(ROOT/'outputs/eye_detail_ab_20261109_run01')]
    cfg['external_execution_enabled'] = False
    cfg['bridge_session_dir'] = str(snapshot/'isolated_bridge')
    write(snapshot/'config.json', cfg)
    w = Workbench(snapshot)
    data = {k:w.store.all(k) for k in ('clip','review','source','reference','task','attempt')}
    write(OUT/'inventory.json', dict(at=now(), live_run=str(live), snapshot_sha256=sha(snapshot/'workbench.sqlite3'),
        counts={k:len(v) for k,v in data.items()}, origins=dict(Counter(c['origin'] for c in data['clip'])),
        human_decisions=dict(Counter(r['decision'] for r in data['review'] if r['reviewer_type']=='human')),
        active_attempts=[{k:a.get(k) for k in ('id','task_id','state')} for a in data['attempt'] if a['state'] in {'submitting','submitted_or_unknown','running'}],
        previous_measurement_inventory=str(OLD/'source_inventory.csv'), previous_crop_registry=str(RECEIPT/'crop_review_registry.json')))
    groups = source_components(data)
    csv_out(OUT/'clip_inventory.csv', [dict(c, source_component=groups[c['id']], proposed_split='development', final_test_eligible=False) for c in data['clip']])
    features = csvread(OLD/'features_with_quality.csv')
    samples = [{k:r.get(k) for k in ('source_id','dataset','subject_id','frame_index','source_seconds','source_video','source_sha256','old_sample_id','old_pair_label','human_pose','human_glasses','crop_version','image_fold')} for r in features if r['old_sample_id']]
    registry = read(RECEIPT/'crop_review_registry.json')['records']
    for item in registry:
        c = w.store.get('clip', item['source_clip_id'])
        require(c['sha256'] == item['source_sha256'] and sha(c['path']) == c['sha256'], 'Clip hai ca duyệt đã đổi.')
        for i in item['sampled_frame_indices']:
            samples.append(dict(source_id=c['id'], dataset='synthetic', frame_index=i, old_pair_label=None, source_video=c['path'],source_sha256=c['sha256'],crop_version=item['crop_version'],source_component=groups[c['id']]))
    csv_out(OUT/'sample_manifest_frozen.csv', samples)
    protocol = dict(version='two_stream_20261112_v1', frozen_at=now(), sample_manifest_sha256=sha(OUT/'sample_manifest_frozen.csv'),
        selection='All previously independently reviewed old eye pairs including missing/unknown labels, plus exactly six input frames in the two human-reviewed crop cases; no score selection.',
        primary_unit='labelled pair of eyes; failure retained in full labelled denominator; not two independent eye labels',
        branches=dict(image='available historical E4A_68_linear_v1 real inputs and YuNet5_area_v1 synthetic inputs, declared separately',coordinates='Phong detector + exact PFLD pending; DROZY supplied landmarks are not PFLD'),
        split='current DROZY and source-connected synthetic descendants: exploratory development; all connected variants stay together; independent final real people/camera not available in this handoff',
        fixed_threshold=.5, quality_unknown_band=[.4,.6], seeds=[11,29,47],
        tuning='No new tuning in technical replay. Future tuning only on development groups: minimize closed misses, then open false alarms, same candidate budget per branch. Record all trials.',
        shared_schedule='use identical frame IDs and source capture times in frozen manifest; temporal future experiments 60s history, 30s horizon, 5s updates; real runtime schedule separately',
        event_matching=dict(iou_threshold=.3, assignment='descending overlap, one-to-one, deterministic frame order tie-break',bounds='report onset/end absolute error; censored ends excluded from those endpoint errors',false_alarms_per_hour='only on exhaustively reviewed negative time, currently unavailable'),
        synthetic_effect='real vs real+synthetic within each branch on identical held-out real people, same development selection opportunities; not performed without matching temporal labels and group allocation',
        O2_target='one isolated O2 interval of 5 seconds counts', label_separation=['pair eye expression','observer O','self-reported session KSS'],
        historical_limit='previous 54 scored pairs contain only 5 closed pairs; reused labels/crops and accepted machine-proposed events are development evidence, not an independent final test',
        current_run=dict(training=False, paid_provider_requests=0, board_measurements=False))
    write(OUT/'experiment_contract.json', protocol)
    protected = [OLD/'features_with_quality.csv', OLD/'feature_contract.json', OLD/'detector_v1/manifest.json', RECEIPT/'crop_review_registry.json', ROOT/'plans/20261110_canh_bao_som/TASK_STATUS.csv']
    write(OUT/'protected_sources.json', {str(p):sha(p) for p in protected})
    for p in protected:
        shutil.copy2(p, OUT/('before_'+p.name))
    print(json.dumps(dict(prepared=str(OUT), samples=len(samples), inventory=read(OUT/'inventory.json')['counts'])))


def run():
    import numpy as np
    import torch
    import cv2
    import math
    from PIL import Image
    from .synthetic_video_workbench import media
    torch.set_num_threads(2)
    require(not (OUT/'technical_results.json').exists(), 'Lượt đã chấm; tạo phiên bản mới nếu đổi thiết kế.')
    protocol = read(OUT/'experiment_contract.json')
    require(sha(OUT/'sample_manifest_frozen.csv') == protocol['sample_manifest_sha256'], 'Danh mục đã đổi sau khóa.')
    w = Workbench(OUT/'workbench_snapshot')
    comparison = Comparison(w)
    module_path = OLD/'detector_v1/historical_eye_model.py'
    sys.path.insert(0, str(ROOT/'experiments/20261030_E4A_eye_from_scratch'))
    spec = importlib.util.spec_from_file_location('reused_eye', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = read(OLD/'detector_v1/manifest.json')['models']
    models = {}
    for m in manifest:
        path = Path(m['source'])
        require(sha(path) == m['sha256'], 'Mô hình lịch sử đổi.')
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        require(checkpoint['info']['normalizer'] == m['normalizer'], 'Chuẩn hóa không khớp.')
        model = module.EyePair(); model.load_state_dict(checkpoint['state_dict']); model.eval()
        models[m['fold'],m['arm'],m['seed']] = (model,m)
    write(OUT/'model_manifest.json', dict(models=manifest, model_code_path=str(module_path), model_code_sha256=sha(module_path), new_training=False))
    samples = csvread(OUT/'sample_manifest_frozen.csv')
    cached = {}
    predictions = []
    checked_sources = {}
    for sample in samples:
        sid, index = sample['source_id'], int(sample['frame_index'])
        if sid not in checked_sources:
            require(sha(sample['source_video']) == sample['source_sha256'], 'Nguồn video đã đổi.')
            checked_sources[sid] = sample['source_sha256']
        path = OLD/f'arrays/{sid}.npz'
        if sid not in cached:
            a = np.load(path); cached[sid] = {key:a[key] for key in a.files}
        a = cached[sid]
        match = np.flatnonzero(a['frame_indices'] == index)
        require(len(match) == 1, 'Khung trong mảng không khớp danh mục.')
        j = int(match[0]); raw = a['eyes'][j]
        fold = int(sample['image_fold']) if sample['dataset'] == 'DROZY' else 0
        scores = {}
        for arm in ('A','B'):
            values=[]
            for seed in (11,29,47):
                model,m = models[fold,arm,seed]
                if sample['dataset'] == 'DROZY':
                    require(int(sample['subject_id']) not in m['training_subjects'], 'Người chấm trùng người học mô hình.')
                    require(int(sample['subject_id']) in m['evaluation_subjects'], 'Người không thuộc phần đánh giá mô hình lịch sử.')
                if a['valid'][j]:
                    normalized = (raw.astype(np.float32)[None]/255 - m['normalizer']['mean'])/m['normalizer']['std']
                    with torch.inference_mode():
                        score = float(torch.softmax(model(torch.from_numpy(normalized)),dim=1)[0,1])
                    scores[f'{arm}_seed{seed}']=score; values.append(score)
            scores[f'{arm}_mean'] = float(np.mean(values)) if values else None
        predictions.append(dict(sample, status='ok' if a['valid'][j] else 'crop_error', scores=scores, label=sample.get('old_pair_label') or None,
            coordinates_status='missing_output',coordinates_reason='chưa có đầu ra PFLD của Phong', person_disjoint=sample['dataset']=='DROZY', final_test=False))
    # Reproduce the actual source crops for six reviewed synthetic inputs with YuNet.
    detector_path=ROOT/'outputs/research_execution_20261105/dmd/eye_pilot_03/face_detection_yunet_2026may.onnx'
    require(sha(detector_path)=='ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0','YuNet đổi.')
    detector=cv2.FaceDetectorYN.create(str(detector_path),'',(640,360),.90,.30,5000)
    primary=next(m for m in manifest if m['fold']==0 and m['arm']=='A' and m['seed']==11)
    pipeline=comparison.pipeline(dict(spec=dict(branch='image',pipeline_version='EyePair_A_fold0_seed11_replay_v1',crop_version='YuNet5_area_v1',model_sha256=primary['sha256'],
        detector_sha256=sha(detector_path),eye_order=['left_eye_as_api','right_eye_as_api'],anatomical_laterality='unknown',
        preprocessing=dict(detector_size=[640,360],detector_resize='INTER_AREA',eye_box='floor/ceil .90*d width .45*d height; no rotation; source xyxy',color='BGR2GRAY',output_size=[32,16],interpolation='INTER_AREA',normalizer=primary['normalizer'])),model_path=primary['source'],provenance='historical technical demo, synthetic people not disjoint'))
    for registry in read(RECEIPT/'crop_review_registry.json')['records']:
        cid=registry['source_clip_id']; c=w.store.get('clip',cid); frames=[]
        for index in registry['sampled_frame_indices']:
            image,entry=media.frame_at(c['path'],index)
            bgr=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            _,faces=detector.detect(cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA))
            row=dict(frame_index=index,capture_seconds=entry['presentation_seconds'],pts_ticks=entry['pts_ticks'],time_base=entry['time_base'],status='missing_face',input_images=[],reason=None)
            if faces is not None and len(faces)==1:
                face=faces[0].astype(float); face[:14:2]*=image.width/640; face[1:14:2]*=image.height/360
                points=face[4:14].reshape(5,2); d=float(np.linalg.norm(points[1]-points[0])); patches=[]; boxes=[]
                for center in (points[1],points[0]):
                    box=[math.floor(center[0]-.45*d),math.floor(center[1]-.225*d),math.ceil(center[0]+.45*d),math.ceil(center[1]+.225*d)]
                    if d>=16 and 0<=box[0]<box[2]<=image.width and 0<=box[1]<box[3]<=image.height:
                        patches.append(cv2.resize(gray[box[1]:box[3],box[0]:box[2]],(32,16),interpolation=cv2.INTER_AREA)); boxes.append(box)
                row.update(status='ok' if len(patches)==2 else 'crop_error',points=points.tolist(),coordinate_system='source_pixels',face_box=face[:4].tolist(),source_eye_boxes_xyxy=boxes,
                    source_to_input='subtract box origin then resize; no rotation')
                if len(patches)==2:
                    require(np.array_equal(np.asarray(patches),cached[cid]['eyes'][index]), 'Cắt tái hiện khác ảnh đã duyệt; không chuyển xác nhận.')
                    for eye,patch in enumerate(patches):
                        target=w.root/f'comparison_inputs/{cid}_{index}_{eye}.png'; target.parent.mkdir(exist_ok=True)
                        Image.fromarray(patch).save(target)
                        row['input_images'].append(dict(path=str(target),sha256=sha(target),eye_position=eye))
                    row['pair_closed_score']=next(p['scores']['A_seed11'] for p in predictions if p['source_id']==cid and int(p['frame_index'])==index)
            frames.append(row)
        comparison.extraction(dict(clip_id=cid,clip_sha256=c['sha256'],pipeline_id=pipeline['id'],frames=frames,source_mode='video_runner',provenance='source frames redecoded, YuNet recropped and exactly compared with reviewed historical array'))
        for item in registry['reviewed_source_images']:
            require(sha(item['path'])==item['sha256'],'Ảnh nguồn người đã duyệt đổi.')
        comparison.input_review(dict(clip_id=cid,pipeline_id=pipeline['id'],scope=dict(frame_indices=registry['sampled_frame_indices']),decision='usable',reviewer_type='human',
            reviewer_id='historical_receipt:'+registry['case_id'],confirmed=True,note=registry['original_note'],evidence=registry['reviewed_source_images'],
            provenance=dict(path=str(RECEIPT/'crop_review_registry.json'),sha256=sha(RECEIPT/'crop_review_registry.json'),reviewed_at=registry['reviewed_at'],transferred_existing_decision=True,new_human_decision=False)))
    write(OUT/'sample_predictions.json',predictions)
    csv_out(OUT/'sample_predictions.csv', predictions)
    write(OUT/'frame_common_manifest.json',[dict(source_id=p['source_id'],frame_index=int(p['frame_index']),label=p['label'],image_status=p['status'],coordinates_status=p['coordinates_status'],coordinates_reason=p['coordinates_reason']) for p in predictions])
    metrics=[]
    real=[r for r in predictions if r['dataset']=='DROZY' and r['label'] in {'0','1'}]
    for dimension in ('all','subject_id','human_pose','human_glasses'):
        categories=['all'] if dimension=='all' else sorted({r[dimension] for r in real})
        for category in categories:
            subset=real if dimension=='all' else [r for r in real if r[dimension]==category]
            for arm in ('A','B'):
                closed=[r for r in subset if r['label']=='1']; opened=[r for r in subset if r['label']=='0']
                def value(r):return r['scores'][arm+'_mean']
                metrics.append(dict(dimension=dimension,category=category,method='historical_image_'+arm,labelled=len(subset),closed_total=len(closed),open_total=len(opened),
                    closed_correct=sum(value(r) is not None and value(r)>=.5 for r in closed),open_false_alarm=sum(value(r) is not None and value(r)>=.5 for r in opened),
                    missing=sum(value(r) is None for r in subset),note='E4A real input development replay; not YuNet vs PFLD accuracy'))
    csv_out(OUT/'metrics.csv',metrics)
    csv_out(OUT/'error_cases.csv',[r for r in predictions if r['dataset']=='DROZY' and r['label'] in {'0','1'} and (r['scores']['A_mean'] is None or int(r['scores']['A_mean']>=.5)!=int(r['label']))])
    comparison.export()
    write(OUT/'comparison_manifest.json',comparison.manifest())
    write(OUT/'technical_results.json',dict(at=now(),protocol_sha256=sha(OUT/'experiment_contract.json'),samples=len(predictions),labelled_real_pairs=len(real),closed_pairs=sum(r['label']=='1' for r in real),
        metrics=[m for m in metrics if m['dimension']=='all'],source_hash_checks=checked_sources,synthetic_sample_frames=6,pixel_exact_crops=6,phong_outputs=0,new_labels=0,new_training=0,provider_calls=0,
        limitations=['historical E4A real crop differs from YuNet synthetic crop','DROZY landmarks supplied by dataset E4A reader, not PFLD','no independent final test','no event timing/forecast/board claim','synthetic model inference technical demo only']))
    print(json.dumps(read(OUT/'technical_results.json'),ensure_ascii=True))


def apply():
    """Only additive comparison kinds; atomically preserve queue and reviews."""
    require((OUT/'technical_results.json').exists(), 'Chưa kiểm kỹ thuật trên bản chụp.')
    require((OUT/'verification.json').exists() and read(OUT/'verification.json')['passed'], 'Chưa đạt kiểm phần mềm và giao diện.')
    live=Path(read(OUT/'inventory.json')['live_run'])
    require(live==Path(LATEST.read_text('utf-8-sig').strip()),'Lượt hiện tại đã đổi.')
    w=Workbench(live); source=Workbench(OUT/'workbench_snapshot')
    backup=w.store.backup(OUT/('live_before_apply_'+now().replace(':','-')+'.sqlite3'))
    kinds=('pipeline','input_review','extraction')
    protected=('clip','review','attempt','task','batch','reference','source','decision','authorization')
    with w.store.connect(True) as db:
        before={k:digest(w.store.all(k,db)) for k in protected}
        active=[a for a in w.store.all('attempt',db) if a['state'] in {'submitting','submitted_or_unknown','running'}]
        require(not active,'Có lần gửi mới; chưa áp dụng vào lượt đang chạy.')
        inserted=[]
        for kind in kinds:
            for record in source.store.all(kind):
                if kind!='pipeline':
                    c=w.store.get('clip',record['clip_id'],db)
                    require(c['sha256']==record['clip_sha256'],'Clip đổi sau bản chụp.')
                if kind=='extraction':
                    # Keep delivered assets under the live run's already allowed root.
                    for frame in record['frames']:
                        for image in frame.get('input_images', []):
                            require(sha(image['path'])==image['sha256'],'Ảnh đầu vào đổi.')
                            dest=live/'comparison_inputs'/(image['sha256']+'.png')
                            dest.parent.mkdir(exist_ok=True)
                            if not dest.exists():shutil.copy2(image['path'],dest)
                            require(sha(dest)==image['sha256'],'Bản sao ảnh đầu vào không khớp.')
                            image['path']=str(dest)
                existing=next((r for r in w.store.all(kind,db) if r['id']==record['id']),None)
                if existing:
                    require(digest({k:v for k,v in existing.items() if k not in {'version','updated_at'}})==digest({k:v for k,v in record.items() if k not in {'version','updated_at'}}),'Bản ghi đã khác; không ghi đè.')
                    continue
                if kind=='extraction':
                    for row in record['frames']:
                        for image in row['input_images']:
                            require(sha(image['path'])==image['sha256'],'Ảnh đầu vào đổi.')
                w.store.put(kind,record,0,db); inserted.append([kind,record['id']])
        require(before=={k:digest(w.store.all(k,db)) for k in protected},'Dữ liệu cũ thay đổi; khôi phục giao dịch.')
    write(OUT/'live_application.json',dict(at=now(),backup=backup,inserted=inserted,protected_records_unchanged=True,queue_unchanged=True))
    print(json.dumps(dict(applied=len(inserted),backup=backup)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','run','apply'])
    args=parser.parse_args(); globals()[args.phase]()
