"""Reproducible desktop survey. prepare -> technical -> run -> integrate -> apply.

All labels come from handed-over historical records. No provider or training calls.
"""
import argparse
import csv
import importlib.util
import json
import platform
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from .synthetic_video_workbench.storage import read, write, sha, digest, now, require
from .synthetic_video_workbench.core import Workbench, csv_out
from .synthetic_video_workbench.comparison import Comparison, source_components
from .synthetic_video_workbench import media
from .synthetic_video_workbench.pfld_reference import CONTRACT, prepare_face, source_points, eye_ratios, yunet_eye_pair

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/pfld_eye_20261113_run01'
OLD=ROOT/'outputs/feature_quality_05_20261111_run01'
PREVIOUS=ROOT/'outputs/two_stream_20261112_run01'
RECEIPT=ROOT/'outputs/feature_quality_05_20261112_run01'
LATEST=ROOT/'tools/synthetic_video_workbench/latest_run.txt'
DETECTOR=ROOT/'outputs/research_execution_20261105/dmd/eye_pilot_03/face_detection_yunet_2026may.onnx'


def csvread(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def stage(name,status,evidence,pending=''):
    path=OUT/'stage_status.json'
    body=read(path) if path.exists() else dict(phases={})
    body['updated_at']=now()
    body['phases'][name]=dict(status=status,evidence=evidence,pending=pending)
    write(path,body)


def session():
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    return ort.InferenceSession(str(OUT/'models/pfld.onnx'),sess_options=options,providers=['CPUExecutionProvider'])


def detector():
    require(sha(DETECTOR)=='ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0','YuNet đã đổi.')
    return cv2.FaceDetectorYN.create(str(DETECTOR),'',(640,360),.90,.30,5000)


def detect(model,bgr):
    _,faces=model.detect(cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA))
    if faces is None:
        return None,0
    if len(faces)!=1:
        return None,len(faces)
    face=faces[0].astype(float)
    face[:14:2]*=bgr.shape[1]/640
    face[1:14:2]*=bgr.shape[0]/360
    return face,len(faces)


def prepare():
    require(not (OUT/'experiment_contract.json').exists(),'Thiết kế đã khóa. Tiếp tục giai đoạn sau.')
    live=Path(LATEST.read_text('utf-8-sig').strip())
    snapshot=OUT/'workbench_snapshot'
    snapshot.mkdir()
    with sqlite3.connect((live/'workbench.sqlite3').as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(snapshot/'workbench.sqlite3') as dst:
        src.backup(dst)
    shutil.copy2(live/'config.json',snapshot/'config.json')
    cfg=read(snapshot/'config.json')
    cfg['allowed_roots']+=list(map(str,[live,OLD,OUT,ROOT/'outputs/eye_detail_ab_20261109_run01']))
    cfg['external_execution_enabled']=False
    cfg['bridge_session_dir']=str(snapshot/'isolated_bridge')
    write(snapshot/'config.json',cfg)
    w=Workbench(snapshot)
    data={k:w.store.all(k) for k in ('clip','review','source','reference','task','attempt','pipeline','input_review','extraction')}
    groups=source_components(data)
    reviews={r['clip_id']:r for r in data['review']}
    write(OUT/'inventory.json',dict(at=now(),live_run=str(live),snapshot_sha256=sha(snapshot/'workbench.sqlite3'),
        counts={k:len(v) for k,v in data.items()},origins=dict(Counter(c['origin'] for c in data['clip'])),
        missing_reviews=[c['id'] for c in data['clip'] if c['id'] not in reviews],
        active_attempts=[a['id'] for a in data['attempt'] if a['state'] in {'running','submitting','submitted_or_unknown'}],
        held_out_subject_ids=cfg.get('held_out_subject_ids',[]),
        chat_access='No connected chat-history reader; scope document 13/11 used.',
        label_types=['pair eye content','scoped crop quality','observer O','self-reported KSS'],
        crop_registry=dict(path=str(RECEIPT/'crop_review_registry.json'),sha256=sha(RECEIPT/'crop_review_registry.json'))))
    csv_out(OUT/'clip_inventory.csv',[dict(c,source_component=groups[c['id']],content_review=reviews.get(c['id'])) for c in data['clip']])
    (OUT/'models').mkdir()
    shutil.copy2(Path('D:/pfld.onnx'),OUT/'models/pfld.onnx')
    require(sha(OUT/'models/pfld.onnx')==sha('D:/pfld.onnx')=='1dced238bd58395ab37b0a500338a33938ff0ec4e424752d4d86987e3b87b339','Sai tệp PFLD.')
    s=session()
    zeros=s.run(None,{s.get_inputs()[0].name:np.zeros((1,3,112,112),np.float32)})[0]
    historical=read(OLD/'detector_v1/manifest.json')['models']
    for m in historical:
        require(sha(m['source'])==m['sha256'],'Mô hình mắt đã đổi.')
    ref=OUT/'reference'
    write(OUT/'reference_manifest.json',dict(retrieved_at=now(),repository='https://github.com/github-luffy/PFLD_68points_Pytorch',
        commit=read(ref/'commit.json')['sha'],files={p.name:sha(p) for p in ref.iterdir() if p.is_file()},
        onnx_repository_identity='unverified',preprocessing_source='camera.py',
        mapping_source=['get68psFrom98psWFLW.py','Mirror68.txt','README.md'],request_failure='Initial Mirror68 URL returned 404, corrected using repository tree.'))
    write(OUT/'model_manifest.json',dict(at=now(),pfld=dict(source='D:/pfld.onnx',managed_path=str(OUT/'models/pfld.onnx'),sha256=sha('D:/pfld.onnx'),bytes=Path('D:/pfld.onnx').stat().st_size,
        inputs=[dict(name=x.name,shape=x.shape,type=x.type) for x in s.get_inputs()],outputs=[dict(name=x.name,shape=x.shape,type=x.type) for x in s.get_outputs()],
        zero_probe=dict(shape=list(zeros.shape),finite=bool(np.isfinite(zeros).all())),confidence_output=None,equivalence_status='unverified_esp'),
        yunet=dict(path=str(DETECTOR),sha256=sha(DETECTOR)),historical_eye_models=historical,
        runtime=dict(python=sys.version,ort=ort.__version__,opencv=cv2.__version__,av=av.__version__,platform=platform.platform(),processor=platform.processor(),ort_threads=2,opencv_threads=2),
        new_training=False,provider_calls=0))
    write(OUT/'preprocessing_contract.json',dict(CONTRACT,sha256=digest(CONTRACT),reference_manifest_sha256=sha(OUT/'reference_manifest.json')))
    old_samples=csvread(PREVIOUS/'sample_manifest_frozen.csv')
    held=set(map(str,cfg.get('held_out_subject_ids',[])))
    labelled=[r for r in old_samples if r['dataset']=='DROZY' and r['subject_id'] not in held]
    csv_out(OUT/'historical_labels.csv',labelled)
    excluded=[r for r in old_samples if r['dataset']=='DROZY' and r['subject_id'] in held]
    write(OUT/'excluded_sources.json',dict(reason='Current workbench held-out policy retained.',historical_frames=excluded))
    clips={c['id']:c for c in data['clip']}
    technical=[]
    for sid in ('2-1','4-2','11-1','6-1'):
        technical.extend(dict(source_id=sid,frame_index=int(r['frame_index']),purpose='mapping_only') for r in labelled if r['source_id']==sid)
    for cid in ('clip_bc6d4e3a8bde','clip_b87436e82d6a'):
        technical.extend(dict(source_id=cid,frame_index=i,purpose='mapping_only') for i in (0,96,191))
    require(12<=len(technical)<=24,'Sai số khung kỹ thuật.')
    segments=[dict(id='R11',source_id='11-1',start=283.,end=287.,reason='historical closed pair at 285.088s; surrounding frames unknown'),
              dict(id='R02',source_id='2-1',start=568.,end=572.,reason='historical closed pair at 569.873s; surrounding frames unknown'),
              dict(id='R04',source_id='4-2',start=288.,end=292.,reason='existing confirmed pair closure 289.161-290.559s, machine bounds accepted by user')]
    for ident,cid,reason in [
        ('S01','clip_bc6d4e3a8bde','existing crop-reviewed open/control clip, six-frame scope retained'),
        ('S02','clip_1d279c4884eb','existing crop-reviewed eyelid-motion clip; temporal eye labels missing'),
        ('S03','clip_b87436e82d6a','turn candidate from scope 13/11; source content needs review'),
        ('S04','clip_cda35594b342','paired turn candidate; direction and eye visibility need review'),
        ('S05','clip_2f66fa5e07d7','downward-look uncertainty explicitly recorded in scope 13/11'),
        ('S06','clip_8081cc6bd692','existing frame-drop transform with human content review; PTS-gap recovery check')]:
        segments.append(dict(id=ident,source_id=cid,start=0.,end=clips[cid]['technical']['duration_s'],reason=reason))
    write(OUT/'segment_candidates.json',segments)
    csv_out(OUT/'technical_sample_manifest.csv',technical)
    sources={}
    for r in labelled:
        sources.setdefault(r['source_id'],dict(id=r['source_id'],path=r['source_video'],sha256=r['source_sha256'],dataset='DROZY',subject_id=r['subject_id'],source_component='person:'+r['subject_id']))
    for item in technical+segments:
        sid=item['source_id']
        if sid in clips:
            c=clips[sid]
            sources[sid]=dict(id=sid,path=c['path'],sha256=c['sha256'],dataset='synthetic',subject_id=None,source_component=groups[sid],technical=c['technical'])
    # Merge real people with all connected generated descendants before reporting groups.
    people_groups={str(p):groups[c['id']] for c in data['clip'] for p in c.get('subject_ids',[])}
    for source in sources.values():
        source['source_component']=people_groups.get(source['subject_id'],source['source_component'])
    write(OUT/'sources.json',sources)
    required=defaultdict(set)
    for r in technical+labelled:
        required[r['source_id']].add(int(r['frame_index']))
    selected=[]
    tech_keys={(r['source_id'],int(r['frame_index'])) for r in technical}
    tech_dir=OUT/'technical/source'
    tech_dir.mkdir(parents=True)
    for sid,source in sources.items():
        require(sha(source['path'])==source['sha256'],'Video đã đổi.')
        source_segments=[x for x in segments if x['source_id']==sid]
        max_index=max(required[sid],default=-1)
        max_seconds=max([x['end'] for x in source_segments],default=-1)
        count=0
        with av.open(source['path']) as video:
            for index,frame in enumerate(video.decode(video=0)):
                t=float(frame.pts*frame.time_base)
                memberships=[x['id'] for x in source_segments if x['start']<=t<x['end']]
                if index in required[sid] or memberships:
                    entry=media.time_entry(frame,index,None)
                    selected.append(dict(source_id=sid,frame_index=index,capture_seconds=t,pts_ticks=frame.pts,time_base=str(frame.time_base),
                        source_seconds=t,dataset=source['dataset'],subject_id=source['subject_id'],source_component=source['source_component'],
                        segment_ids=memberships,technical=(sid,index) in tech_keys,split='exploratory_development',label_scope='pair_only_when_explicit',
                        selection_reason='frozen historical frame or predeclared source interval',source_path=source['path'],source_sha256=source['sha256']))
                    if (sid,index) in tech_keys:
                        frame.to_image().save(tech_dir/f'{sid}_{index}.png')
                count=index+1
                if index>max_index and t>=max_seconds:
                    break
        print(json.dumps(dict(prepared_source=sid,decoded=count)),flush=True)
    csv_out(OUT/'sample_manifest.csv',selected)
    write(OUT/'experiment_contract.json',dict(version='pfld_eye_20261113_v1',frozen_at=now(),sample_manifest_sha256=sha(OUT/'sample_manifest.csv'),
        technical_manifest_sha256=sha(OUT/'technical_sample_manifest.csv'),segment_candidates_sha256=sha(OUT/'segment_candidates.json'),historical_labels_sha256=sha(OUT/'historical_labels.csv'),
        selection='All handed-over historical pairs except current held-out people, plus nine predeclared short intervals. No new output used for selection.',
        branches=dict(image='YuNet5_area_v1 -> historical A ensemble of seeds 11,29,47 with matching real-person fold; synthetic fold0',coordinates='same cached YuNet -> camera.py square RGB/256 -> received PFLD'),
        image_threshold=.5,image_score_unit='ordered pair',pfld_threshold=None,pfld_tuning_budget=0,
        point_order='68 reference-order assumption, groups 36-41 and 42-47 pending technical visual support',
        EAR='(||p1-p5||+||p2-p4||)/(2*||p0-p3||); separate index groups; max may be displayed, no classification threshold',
        labels='Exact historical frame pair label and confirmed eye_closed event only. Crop acceptance and prompt do not create states.',
        visibility='unknown unless explicitly labelled; raw points or a successful crop do not prove visibility; candidate scores kept separate from usable state',
        gaps='break at missing observation or delta PTS > 1.5*median source interval, never hold previous points',
        scoring='full labelled denominators, missing by class, separate source/person/pose; historical development, YuNet crop differs from original E4A training',
        events='No PFLD binary rule fitted; retain labelled positive event and raw sequences, timing scores unavailable. No false-alarms/hour without reviewed negative coverage.',
        shared_schedule='full decode of every frame in selected intervals, same frame ID and exact PTS for both branches',
        runtime='CPU, 5 warmups per model, two threads; selected decode next() measured, shared face detection added once to each hypothetical system; assets and database excluded',
        current_run=dict(paid_calls=0,new_training=False,firmware=False,esp_equivalence='unverified'),
        groups='Connected source components, never random frame split. Current held-out subject 1 excluded from new processing.',
        anatomical_laterality='unverified; index-group naming only'))
    protected=[PREVIOUS/'experiment_contract.json',PREVIOUS/'sample_manifest_frozen.csv',RECEIPT/'crop_review_registry.json',OLD/'review_labels.json',OLD/'detector_v1/manifest.json']
    write(OUT/'protected_sources.json',{str(p):sha(p) for p in protected})
    plans=ROOT/'plans/20261110_canh_bao_som'
    backup=OUT/'before_plans'
    backup.mkdir()
    for p in list(plans.glob('*.md'))+[plans/'TASK_STATUS.csv',plans/'XEM_KE_HOACH.html',ROOT/'tools/build_early_warning_plans_20261110.py']:
        shutil.copy2(p,backup/p.name)
    stage('A','completed','inventory.json; model_manifest.json; reference_manifest.json; workbench_snapshot')
    stage('B','frozen_before_new_inference','experiment_contract.json; sample_manifest.csv; technical_sample_manifest.csv')
    print(json.dumps(dict(frozen_frames=len(selected),technical_frames=len(technical),labelled_pairs=len(labelled),segments=len(segments))))


def overlay(image,points,face_box=None):
    result=image.copy()
    draw=ImageDraw.Draw(result)
    if face_box:
        x,y,w,h=face_box
        draw.rectangle((x,y,x+w,y+h),outline='lime',width=2)
    for i,(x,y) in enumerate(points):
        color='yellow' if 36<=i<48 else 'red'
        draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
        draw.text((x+3,y),str(i),fill=color)
    return result


def technical():
    require(not (OUT/'technical_results.json').exists(),'Đã chạy kỹ thuật, giữ kết quả cũ.')
    cv2.setNumThreads(2)
    s=session()
    d=detector()
    results=[]
    target=OUT/'technical'
    for row in csvread(OUT/'technical_sample_manifest.csv'):
        sid,index=row['source_id'],int(row['frame_index'])
        image=Image.open(target/'source'/f'{sid}_{index}.png').convert('RGB')
        bgr=cv2.cvtColor(np.array(image),cv2.COLOR_RGB2BGR)
        face,n=detect(d,bgr)
        result=dict(source_id=sid,frame_index=index,detected_faces=n,status='missing_face',confidence_output=None)
        if face is not None:
            tensor,rgb,metadata=prepare_face(bgr,face[:4])
            raw=s.run(None,{'input':tensor})[0].reshape(68,2)
            points=source_points(raw,metadata)
            Image.fromarray(rgb).save(target/f'{sid}_{index}_input.png')
            overlay(image,points,face[:4].tolist()).save(target/f'{sid}_{index}_points.jpg',quality=95)
            # Enlarged face view makes index groups inspectable without replacing the source.
            square=metadata['clipped_xyxy']
            overlay(image,points).crop(square).resize((560,560)).save(target/f'{sid}_{index}_face.jpg',quality=95)
            result.update(status='ok',face_box_xywh=face[:4].tolist(),raw_points=raw.tolist(),points=points.tolist(),preprocessing=metadata,
                          eye_ratios=eye_ratios(points),finite=bool(np.isfinite(points).all()),
                          within_image=bool(((points[:,0]>=0)&(points[:,0]<image.width)&(points[:,1]>=0)&(points[:,1]<image.height)).all()))
        results.append(result)
    write(OUT/'technical_results.json',results)
    stage('C','inference_completed_visual_check_pending','technical_results.json; technical/*_face.jpg','Quan sát điểm thật trước khi mở phép tính mắt trên chuỗi.')
    print(json.dumps(dict(technical=len(results),statuses=dict(Counter(r['status'] for r in results)))))


def correct_time_contract():
    """Preserve v1 and re-freeze source-time selection before any quality scoring."""
    require(not (OUT/'frozen_v1_superseded').exists(),'Đã sửa thời gian.')
    archive=OUT/'frozen_v1_superseded'
    archive.mkdir()
    for name in ('sample_manifest.csv','experiment_contract.json','sources.json'):
        shutil.copy2(OUT/name,archive/name)
    sources=read(OUT/'sources.json')
    labelled=csvread(OUT/'historical_labels.csv')
    technical=csvread(OUT/'technical_sample_manifest.csv')
    segments=read(OUT/'segment_candidates.json')
    required=defaultdict(set)
    for r in labelled+technical:
        required[r['source_id']].add(int(r['frame_index']))
    tech_keys={(r['source_id'],int(r['frame_index'])) for r in technical}
    result=[]
    time_evidence=[]
    for sid,source in sources.items():
        times=None
        mapping=None
        if source['dataset']=='DROZY':
            path=ROOT/f'data/DROZY/timestamps/{sid}.txt'
            times=np.loadtxt(path)[:,-1]/1000
            require(np.all(np.diff(times)>0),'Thời gian nguồn không tăng.')
            source['time_file']=str(path)
            source['time_file_sha256']=sha(path)
            for item in Workbench(OUT/'workbench_snapshot').store.all('source'):
                if item['sha256']==source['sha256'] and item.get('time_map_path'):
                    mapping=read(item['time_map_path'])
                    require(sha(item['time_map_path'])==item['time_map_sha256'],'Bản đồ thời gian đã đổi.')
                    require(np.array_equal(times,np.array([r['source_seconds'] for r in mapping['frames']])),'Thời gian và bản đồ khác nhau.')
                    source['time_map_path']=item['time_map_path']
                    source['time_map_sha256']=item['time_map_sha256']
        spans=[x for x in segments if x['source_id']==sid]
        max_index=max(required[sid],default=-1)
        end=max([x['end'] for x in spans],default=-1)
        checked=0
        with av.open(source['path']) as video:
            for index,frame in enumerate(video.decode(video=0)):
                capture=float(frame.pts*frame.time_base)
                source_t=float(times[index]) if times is not None else capture
                memberships=[x['id'] for x in spans if x['start']<=source_t<x['end']]
                if index in required[sid] or memberships:
                    entry=media.time_entry(frame,index,mapping)
                    result.append(dict(source_id=sid,frame_index=index,capture_seconds=capture,pts_ticks=frame.pts,time_base=str(frame.time_base),
                        source_seconds=source_t,dataset=source['dataset'],subject_id=source['subject_id'],source_component=source['source_component'],
                        segment_ids=memberships,technical=(sid,index) in tech_keys,split='exploratory_development',label_scope='pair_only_when_explicit',
                        selection_reason='historical frame or locked source-time interval',source_path=source['path'],source_sha256=source['sha256']))
                    checked+=1
                if index>max_index and source_t>=end:
                    break
        time_evidence.append(dict(source_id=sid,selected_frames=checked,source_timing='timestamp last column /1000' if times is not None else 'decoded PTS*time_base',
                                  existing_map_checked=mapping is not None,time_file_sha256=source.get('time_file_sha256')))
    csv_out(OUT/'sample_manifest.csv',result)
    write(OUT/'sources.json',sources)
    contract=read(OUT/'experiment_contract.json')
    contract.update(version='pfld_eye_20261113_v2_source_time',frozen_at=now(),sample_manifest_sha256=sha(OUT/'sample_manifest.csv'),
        source_time='DROZY timestamp elapsed milliseconds/1000 by decoded ID, checked against existing PTS map where handed over; player time is separate decoded PTS*time_base',
        timing_correction='v1 mistakenly used player PTS as source seconds; archived before quality scoring; technical frame indices unchanged; no threshold trials')
    write(OUT/'experiment_contract.json',contract)
    lookup={(r['source_id'],r['frame_index']):r for r in result}
    require(all(abs(lookup[r['source_id'],int(r['frame_index'])]['source_seconds']-float(r['source_seconds']))<1e-6 for r in labelled),'Nhãn và thời gian nguồn không khớp.')
    write(OUT/'time_mapping_verification.json',dict(at=now(),passed=True,sources=time_evidence,historical_labels_matched=len(labelled),
        example=dict(source_id='4-2',frame_index=4146,source_seconds=lookup['4-2',4146]['source_seconds'],player_seconds=lookup['4-2',4146]['capture_seconds'])))
    stage('B','corrected_and_frozen_before_quality_scoring','experiment_contract.json v2; sample_manifest.csv; time_mapping_verification.json; frozen_v1_superseded')
    print(json.dumps(dict(frozen_frames=len(result),version=contract['version'])))


def technical_variants():
    original=next(r for r in read(OUT/'technical_results.json') if r['source_id']=='clip_bc6d4e3a8bde' and r['frame_index']==0)
    image=Image.open(OUT/'technical/source/clip_bc6d4e3a8bde_0.png').convert('RGB')
    x,y,w,h=original['face_box_xywh']
    l,t,r,b=map(int,[x,y,x+w,y+h])
    variants=[('mirrored',image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),[image.width-x-w,y,w,h]),
              ('half_resolution',image.resize((image.width//2,image.height//2)),[v/2 for v in (x,y,w,h)]),
              ('face_at_border',image.crop((l,t,r,b)),[x-l,y-t,w,h])]
    s=session()
    records=[]
    for name,im,box in variants:
        tensor,rgb,meta=prepare_face(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR),box)
        raw=s.run(None,{'input':tensor})[0].reshape(68,2)
        points=source_points(raw,meta)
        im.save(OUT/f'technical/variant_{name}_source.png')
        overlay(im,points).save(OUT/f'technical/variant_{name}_points.png')
        Image.fromarray(rgb).save(OUT/f'technical/variant_{name}_input.png')
        records.append(dict(name=name,face_box=box,box_source='geometric transform of existing YuNet box, no fresh detector',preprocessing=meta,raw_points=raw.tolist(),points=points.tolist(),confidence_output=None))
    write(OUT/'technical_variants.json',records)


def load_eye_models():
    import torch
    torch.set_num_threads(2)
    path=OLD/'detector_v1/historical_eye_model.py'
    sys.path.insert(0,str(ROOT/'experiments/20261030_E4A_eye_from_scratch'))
    spec=importlib.util.spec_from_file_location('pfld_historical_eye',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result={}
    for m in read(OUT/'model_manifest.json')['historical_eye_models']:
        if m['arm']!='A':
            continue
        checkpoint=torch.load(m['source'],map_location='cpu',weights_only=False)
        model=module.EyePair()
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        with torch.inference_mode():
            for _ in range(5):
                model(torch.zeros((1,2,16,32)))
        result[m['fold'],m['seed']]=(model,m)
    return result


def run():
    import torch
    require(not (OUT/'frame_results.json').exists(),'Đã có kết quả chuỗi, không ghi đè.')
    contract=read(OUT/'experiment_contract.json')
    require(sha(OUT/'sample_manifest.csv')==contract['sample_manifest_sha256'],'Danh mục đã đổi sau khóa.')
    require(read(OUT/'technical_check.json')['eye_geometry_enabled'],'Chưa kiểm sơ đồ điểm.')
    write(OUT/'selected_segments.json',dict(selected_after_technical_at=now(),selection_basis='all nine predeclared candidates, no score selection',segments=read(OUT/'segment_candidates.json')))
    cv2.setNumThreads(2)
    models=load_eye_models()
    s=session()
    d=detector()
    for _ in range(5):
        s.run(None,{'input':np.zeros((1,3,112,112),np.float32)})
        detect(d,np.zeros((360,640,3),np.uint8))
    samples=csvread(OUT/'sample_manifest.csv')
    sources=read(OUT/'sources.json')
    labelled={(r['source_id'],int(r['frame_index'])):r for r in csvread(OUT/'historical_labels.csv')}
    old_labels=read(OLD/'source_snapshot/old_eye_labels.json')['records']
    event=next(r for r in read(OLD/'review_labels.json')['eye_events'] if r['id']=='S04:eye_closed:4206:4227')
    write(OUT/'reused_label_provenance.json',dict(historical_pair_labels=dict(path=str(OLD/'source_snapshot/old_eye_labels.json'),sha256=sha(OLD/'source_snapshot/old_eye_labels.json')),confirmed_positive_event=event,
        event_limit='pair-level human acceptance of machine-proposed endpoints, no negative interval or independent timing labels',crop_registry_unchanged=read(RECEIPT/'crop_review_registry.json')))
    by_source=defaultdict(dict)
    for row in samples:
        by_source[row['source_id']][int(row['frame_index'])]=row
    output=[]
    assets=OUT/'assets'
    assets.mkdir()
    for sid,selected in by_source.items():
        source=sources[sid]
        require(sha(source['path'])==source['sha256'],'Nguồn đã đổi.')
        source_times=np.loadtxt(source['time_file'])[:,-1]/1000 if source.get('time_file') else None
        median=float(np.median(np.diff(source_times))) if source_times is not None else source['technical']['median_frame_interval_s']
        previous_source_t=None
        with av.open(source['path']) as video:
            iterator=iter(video.decode(video=0))
            index=-1
            while True:
                decode_start=time.perf_counter()
                frame=next(iterator,None)
                decode_ms=(time.perf_counter()-decode_start)*1000
                if frame is None:
                    break
                index+=1
                if index not in selected:
                    if index>max(selected):
                        break
                    continue
                frozen=selected[index]
                capture=float(frame.pts*frame.time_base)
                require(abs(capture-float(frozen['capture_seconds']))<1e-8 and frame.pts==int(frozen['pts_ticks']),'Khung/thời gian đã đổi.')
                source_t=float(frozen['source_seconds'])
                conversion_start=time.perf_counter()
                bgr=frame.to_ndarray(format='bgr24')
                decode_ms+=(time.perf_counter()-conversion_start)*1000
                prefix=f'{sid}_{index}'
                original=assets/f'{prefix}_source.jpg'
                cv2.imwrite(str(original),bgr,[cv2.IMWRITE_JPEG_QUALITY,94])
                row=dict(source_id=sid,frame_index=index,capture_seconds=capture,source_seconds=source_t,pts_ticks=frame.pts,time_base=str(frame.time_base),
                    source_sha256=source['sha256'],dataset=source['dataset'],subject_id=source['subject_id'],source_component=source['source_component'],
                    segment_ids=json.loads(frozen['segment_ids']),technical=frozen['technical']=='True',
                    gap_before=bool(source_times is not None and index>0 and source_t-float(source_times[index-1])>median*1.5) if source_times is not None else bool(previous_source_t is not None and source_t-previous_source_t>median*1.5),source_interval_median=median,
                    sample_sequence_break_before=bool(output and output[-1]['source_id']==sid and index!=output[-1]['frame_index']+1),
                    source_image=str(original.relative_to(OUT)).replace('\\','/'),source_display='JPEG94 display of exact decoded frame; model input taken before display encoding',
                    label=None,label_origin=None,label_scope=None,historical_pair=False,visibility='unknown',
                    pair_state='unknown',pfld_pair_state='unknown',landmark_confidence=None,anatomical_laterality='unverified',
                    image_status='missing_face',coordinates_status='missing_face',points=None,raw_points=None,eye_ratios=None,input_images=[],face_input=None,
                    inference_capture_seconds=capture,result_age_seconds=0.,inference_finished_at=None,
                    pair_closed_score=None,image_candidate_state='unknown',reason=None,timings_ms=dict(decode_convert=decode_ms))
                previous_source_t=source_t
                label=labelled.get((sid,index))
                if label:
                    row.update(label='closed' if label['old_pair_label']=='1' else 'open',label_origin=label['old_sample_id'],label_scope='exact_historical_pair_frame',historical_pair=True,
                               human_pose=label['human_pose'],human_glasses=label['human_glasses'])
                    old=old_labels[label['old_sample_id']]
                    if not any(old.get(f'{eye}_{flag}',False) for eye in ('left','right') for flag in ('occluded','wrong_crop','missing_image')):
                        row['visibility']='visible'
                elif sid=='4-2' and event['start']<=source_t<=event['end']:
                    row.update(label='closed',label_origin=event['id'],label_scope='confirmed_positive_pair_event_machine_bounds')
                start=time.perf_counter()
                face,nfaces=detect(d,bgr)
                row['timings_ms']['shared_face_detection']=(time.perf_counter()-start)*1000
                row['detected_faces']=nfaces
                row['shared_detection_id']='yunet_'+digest([source['sha256'],index,face.tolist() if face is not None else None])[:24]
                row['shared_yunet']=face.tolist() if face is not None else None
                row['face_box_xywh']=face[:4].tolist() if face is not None else None
                if face is None:
                    row['reason']='no_face' if nfaces==0 else 'multiple_faces_rejected'
                else:
                    start=time.perf_counter()
                    tensor,rgb,meta=prepare_face(bgr,face[:4])
                    row['timings_ms']['pfld_preprocessing']=(time.perf_counter()-start)*1000
                    start=time.perf_counter()
                    raw=s.run(None,{'input':tensor})[0].reshape(68,2)
                    row['timings_ms']['pfld_model']=(time.perf_counter()-start)*1000
                    points=source_points(raw,meta)
                    row.update(raw_points=raw.tolist(),points=points.tolist(),preprocessing=meta,eye_ratios=eye_ratios(points),coordinate_system='source_pixels',
                               coordinates_status='ok' if bool(((points[:,0]>=0)&(points[:,0]<bgr.shape[1])&(points[:,1]>=0)&(points[:,1]<bgr.shape[0])).all()) else 'invalid_points')
                    face_input=assets/f'{prefix}_face.png'
                    Image.fromarray(rgb).save(face_input)
                    row['face_input']=str(face_input.relative_to(OUT)).replace('\\','/')
                    start=time.perf_counter()
                    patches,boxes=yunet_eye_pair(bgr,face)
                    row['timings_ms']['image_preprocessing']=(time.perf_counter()-start)*1000
                    row['eye_boxes_xyxy']=boxes
                    row['image_status']='ok' if len(patches)==2 else 'crop_error'
                    if len(patches)==2:
                        fold=int(label['image_fold']) if label else next((m['fold'] for _,m in models.values() if source['subject_id'] is not None and int(source['subject_id']) in m['evaluation_subjects']),0)
                        scores=[]
                        start=time.perf_counter()
                        for seed in (11,29,47):
                            model,m=models[fold,seed]
                            if source['dataset']=='DROZY':
                                require(int(source['subject_id']) not in m['training_subjects'],'Người trùng phần học mô hình ảnh.')
                            norm=m['normalizer']
                            x=(patches.astype(np.float32)[None]/255-norm['mean'])/norm['std']
                            with torch.inference_mode():
                                scores.append(float(torch.softmax(model(torch.from_numpy(x)),dim=1)[0,1]))
                        row['timings_ms']['image_models_3seeds']=(time.perf_counter()-start)*1000
                        row.update(pair_closed_score=float(np.mean(scores)),image_seed_scores=scores,image_model_fold=fold,image_model_subject_disjoint=source['dataset']=='DROZY')
                        row['image_candidate_state']='closed' if row['pair_closed_score']>=contract['image_threshold'] else 'open'
                        row['pair_state']=row['image_candidate_state'] if row['visibility']=='visible' else 'unknown'
                        for eye,patch in enumerate(patches):
                            path=assets/f'{prefix}_eye{eye}.png'
                            Image.fromarray(patch).save(path)
                            row['input_images'].append(dict(path=str(path),sha256=sha(path),eye_position=eye))
                row['timings_ms']['image_system_total']=sum(row['timings_ms'].get(k,0) for k in ('decode_convert','shared_face_detection','image_preprocessing','image_models_3seeds'))
                row['timings_ms']['pfld_system_total']=sum(row['timings_ms'].get(k,0) for k in ('decode_convert','shared_face_detection','pfld_preprocessing','pfld_model'))
                row['inference_finished_at']=now()
                output.append(row)
        print(json.dumps(dict(processed_source=sid,frames=len(selected))),flush=True)
    write(OUT/'frame_results.json',output)
    csv_out(OUT/'frame_results.csv',output)
    write(OUT/'shared_face_detections.json',[{k:r[k] for k in ('source_id','frame_index','capture_seconds','source_seconds','pts_ticks','time_base','shared_detection_id','shared_yunet','detected_faces')} for r in output])
    stage('E','extraction_completed','frame_results.json; shared_face_detections.json','Thống kê và hàng chờ duyệt được dựng từ kết quả này.')
    print(json.dumps(dict(frames=len(output),image=dict(Counter(r['image_status'] for r in output)),pfld=dict(Counter(r['coordinates_status'] for r in output)))))


def correct_gap_metadata():
    require(not (OUT/'frame_results_before_gap_metadata_fix.json').exists(),'Đã phân biệt khoảng lấy mẫu và khoảng thiếu nguồn.')
    shutil.copy2(OUT/'frame_results.json',OUT/'frame_results_before_gap_metadata_fix.json')
    rows=read(OUT/'frame_results.json')
    sources=read(OUT/'sources.json')
    timestamps={sid:np.loadtxt(source['time_file'])[:,-1]/1000 for sid,source in sources.items() if source.get('time_file')}
    previous={}
    changed=[]
    for r in rows:
        sid,i=r['source_id'],r['frame_index']
        r['sample_sequence_break_before']=sid in previous and i!=previous[sid]+1
        if sid in timestamps:
            value=bool(i>0 and timestamps[sid][i]-timestamps[sid][i-1]>r['source_interval_median']*1.5)
            if value!=r['gap_before']:
                changed.append(dict(source_id=sid,frame_index=i,before=r['gap_before'],after=value))
            r['gap_before']=value
        previous[sid]=i
    write(OUT/'frame_results.json',rows)
    csv_out(OUT/'frame_results.csv',rows)
    write(OUT/'gap_metadata_correction.json',dict(at=now(),changes=changed,reason='Sparse sample selection is separate from actual consecutive source timestamp gaps.',model_outputs_changed=False,labels_changed=False,synthetic_extractions_changed=False))


def integrate():
    require(not (OUT/'integration.json').exists(),'Đã tích hợp bản chụp.')
    w=Workbench(OUT/'workbench_snapshot')
    comp=Comparison(w)
    protected={k:digest(w.store.all(k)) for k in ('clip','review','task','attempt','input_review','source','reference')}
    model=read(OUT/'model_manifest.json')
    pp=read(OUT/'preprocessing_contract.json')
    coordinate_spec=dict(branch='coordinates',pipeline_version='PFLD_desktop_reference_20261113_v1',crop_version=CONTRACT['version'],
        model_sha256=model['pfld']['sha256'],preprocessing=pp,preprocessing_sha256=digest(pp),eye_order=['group_36_41','group_42_47'],
        configuration_status='desktop_checked',equivalence_status='unverified_esp',usage_scope=['raw_points','desktop_eye_geometry'],
        point_count=68,point_order='reference_68_assumption_visually_supported',index_base=0,mirrored=False,laterality='index_groups_anatomical_unverified',
        landmark_schema_evidence=dict(path=str(OUT/'technical_check.json'),sha256=sha(OUT/'technical_check.json')),
        confidence_output=None,technical_check_sha256=sha(OUT/'technical_check.json'),reference_commit=read(OUT/'reference_manifest.json')['commit'])
    cp=comp.pipeline(dict(spec=coordinate_spec,model_path=str(OUT/'models/pfld.onnx'),provenance='received file, reference preprocessing, machine visual technical check; ESP equivalence unverified'))
    members=[m for m in model['historical_eye_models'] if m['arm']=='A' and m['fold']==0]
    eye_pp=dict(crop_version='YuNet5_area_v1',eye_order=['left_eye_as_api','right_eye_as_api'],gray='BGR2GRAY',size=[32,16],resize='INTER_AREA',
                boxes='floor/ceil .90*eye_distance by .45*eye_distance, reject out-of-image or intereye<16',normalizers=[m['normalizer'] for m in members])
    ip=comp.pipeline(dict(spec=dict(branch='image',pipeline_version='EyePair_A_fold0_ensemble11_29_47_20261113_v1',crop_version='YuNet5_area_v1',
        model_sha256=members[0]['sha256'],model_members=members,model_set_sha256=digest([m['sha256'] for m in members]),preprocessing=eye_pp,preprocessing_sha256=digest(eye_pp),
        detector_sha256=model['yunet']['sha256'],eye_order=['left_eye_as_api','right_eye_as_api'],configuration_status='desktop_checked',equivalence_status='unverified_esp',
        usage_scope=['desktop_inspection'],image_threshold=.5),model_path=members[0]['source'],provenance='historical A ensemble on unchanged YuNet5_area_v1; new pipeline identity, legacy crop decisions stay scoped'))
    rows=read(OUT/'frame_results.json')
    extractions=[]
    pixel_checks=[]
    for cid in sorted({r['source_id'] for r in rows if r['dataset']=='synthetic'}):
        c=w.store.get('clip',cid)
        selected=[r for r in rows if r['source_id']==cid]
        for p in (ip,cp):
            frames=[]
            for r in selected:
                coordinate=p['spec']['branch']=='coordinates'
                item={k:r[k] for k in ('frame_index','capture_seconds','source_seconds','pts_ticks','time_base','inference_capture_seconds','result_age_seconds','shared_detection_id','visibility','gap_before')}
                item.update(status=r['coordinates_status'] if coordinate else r['image_status'],reason=r['reason'],face_box=r['face_box_xywh'],
                            processing_ms=r['timings_ms']['pfld_system_total' if coordinate else 'image_system_total'],inference_finished_at=r['inference_finished_at'],input_images=[])
                if coordinate and r['points'] is not None:
                    path=OUT/r['face_input']
                    item.update(points=r['points'],raw_points=r['raw_points'],raw_coordinate_system='normalized',coordinate_system='source_pixels',
                                to_source_affine=r['preprocessing']['to_source_affine'],preprocessing=r['preprocessing'],eye_ratios=r['eye_ratios'],landmark_confidence=None,
                                pair_state='unknown',input_images=[dict(path=str(path),sha256=sha(path),role='RGB112_face')])
                if not coordinate:
                    item['input_images']=r['input_images']
                    item['source_eye_boxes_xyxy']=r.get('eye_boxes_xyxy',[])
                    item['pair_state']=r['pair_state']
                    if r['pair_closed_score'] is not None:
                        item['pair_closed_score']=r['pair_closed_score']
                frames.append(item)
            e=comp.extraction(dict(clip_id=cid,clip_sha256=c['sha256'],pipeline_id=p['id'],run_version='pfld_eye_20261113_v1',frames=frames,source_mode='video_runner',provenance='full selected source decode; both branches share stored YuNet and PTS; no reused stale output'))
            extractions.append(e['id'])
        registry=next((r for r in read(RECEIPT/'crop_review_registry.json')['records'] if r['source_clip_id']==cid),None)
        if registry:
            a=np.load(OLD/f'arrays/{cid}.npz')
            for index in registry['sampled_frame_indices']:
                row=next(r for r in selected if r['frame_index']==index)
                match=np.flatnonzero(a['frame_indices']==index)
                require(len(match)==1 and len(row['input_images'])==2,'Thiếu ảnh đối chiếu sáu khung cũ.')
                patches=np.array([np.array(Image.open(img['path'])) for img in row['input_images']])
                require(np.array_equal(patches,a['eyes'][int(match[0])]),'Vùng cắt mới khác phạm vi lịch sử.')
                pixel_checks.append(dict(clip_id=cid,frame_index=index,pixel_exact=True,legacy_approval_transferred=False,reason='new ensemble pipeline, old exact pipeline approval retained'))
    require(protected=={k:digest(w.store.all(k)) for k in protected},'Dữ liệu cũ thay đổi.')
    write(OUT/'integration.json',dict(at=now(),pipeline_ids=[ip['id'],cp['id']],extraction_ids=extractions,protected_unchanged=True,pixel_exact_checks=pixel_checks,
        human_decisions_added=0,training_ready_rows=sum(r['readiness']['eye_training'] for r in comp.manifest())))
    comp.export()
    write(OUT/'comparison_manifest.json',comp.manifest())
    stage('D','implemented_and_integrated_in_snapshot','integration.json; comparison_manifest.json; comparison.py; comparison.js','Kiểm giao diện và sao lưu trước áp dụng vào lượt đang dùng.')
    print(json.dumps(dict(pipelines=2,extractions=len(extractions),old_pixel_checks=len(pixel_checks))))


def crop_diagnostic():
    """One declared post-hoc crop-sensitivity check, no tuning or training."""
    import torch
    require(not (OUT/'crop_sensitivity.json').exists(),'Đã chạy đối chứng vùng cắt.')
    rows=[r for r in read(OUT/'frame_results.json') if r['historical_pair']]
    write(OUT/'crop_diagnostic_contract.json',dict(at=now(),role='posthoc_development_diagnostic_after_primary_results',
        trigger='primary YuNet-crop image result 1/5 closed vs historical E4A replay',
        samples=[dict(source_id=r['source_id'],frame_index=r['frame_index']) for r in rows],
        model='same historical A ensemble and fold as primary',threshold=.5,
        variants=['cached original E4A_68_linear_v1','PFLD index groups with same E4A eye_box/crop rule'],budget='one additional PFLD crop configuration, zero threshold/model trials',
        grouping='development only, no independent accuracy or deployment selection claim'))
    models=load_eye_models()
    # Reuse the exact established 512x424 E4A rule for these real frames.
    from data import eye_box, crop
    output=[]
    target=OUT/'crop_diagnostic'
    target.mkdir()
    by_source=defaultdict(dict)
    for row in rows:
        by_source[row['source_id']][row['frame_index']]=row
    sources=read(OUT/'sources.json')
    for sid,wanted in by_source.items():
        cached=np.load(OLD/f'arrays/{sid}.npz')
        with av.open(sources[sid]['path']) as video:
            for index,frame in enumerate(video.decode(video=0)):
                if index not in wanted:
                    if index>max(wanted):break
                    continue
                r=wanted[index]
                gray=cv2.cvtColor(frame.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY)
                require(gray.shape==(424,512),'Đối chứng này chỉ dùng hình dạng ảnh E4A đã có.')
                j=int(np.flatnonzero(cached['frame_indices']==index)[0])
                variants={'cached_E4A':cached['eyes'][j] if cached['valid'][j] else None,'PFLD_E4A_rule':None}
                boxes=[]
                if r['coordinates_status']=='ok':
                    points=np.array(r['points'])
                    pair=[]
                    for a,b in ((42,45),(36,39)):
                        box,reason=eye_box(points,a,b)
                        if box is not None:
                            pair.append(crop(gray,box));boxes.append(box)
                    if len(pair)==2:variants['PFLD_E4A_rule']=np.array(pair)
                rec=dict(source_id=sid,frame_index=index,label=r['label'],primary_score=r['pair_closed_score'],primary_state=r['image_candidate_state'],
                    historical_fold=r.get('image_model_fold'),crop_boxes_xyxy=boxes,report_link=f'XEM_KET_QUA.html?source={sid}&frame={index}')
                for variant,patches in variants.items():
                    score=None
                    images=[]
                    if patches is not None:
                        fold=r.get('image_model_fold')
                        if fold is None:
                            fold=next(m['fold'] for _,m in models.values() if int(r['subject_id']) in m['evaluation_subjects'])
                        scores=[]
                        for seed in (11,29,47):
                            model,m=models[fold,seed]
                            norm=m['normalizer']
                            x=(patches.astype(np.float32)[None]/255-norm['mean'])/norm['std']
                            with torch.inference_mode():scores.append(float(torch.softmax(model(torch.from_numpy(x)),dim=1)[0,1]))
                        score=float(np.mean(scores))
                        for eye,patch in enumerate(patches):
                            path=target/f'{sid}_{index}_{variant}_{eye}.png'
                            Image.fromarray(patch).save(path)
                            images.append(str(path.relative_to(OUT)).replace('\\','/'))
                    rec[variant+'_score']=score
                    rec[variant+'_state']='unknown' if score is None else 'closed' if score>=.5 else 'open'
                    rec[variant+'_images']=images
                output.append(rec)
    metrics=[]
    for variant in ('primary','cached_E4A','PFLD_E4A_rule'):
        opened=[r for r in output if r['label']=='open']
        closed=[r for r in output if r['label']=='closed']
        metrics.append(dict(variant=variant,labelled=len(output),closed_total=len(closed),open_total=len(opened),
            closed_correct=sum(r[variant+'_state']=='closed' for r in closed),open_false_alarm=sum(r[variant+'_state']=='closed' for r in opened),
            closed_missing=sum(r[variant+'_state']=='unknown' for r in closed),open_missing=sum(r[variant+'_state']=='unknown' for r in opened)))
    write(OUT/'crop_sensitivity.json',dict(at=now(),contract_sha256=sha(OUT/'crop_diagnostic_contract.json'),metrics=metrics,frames=output,
        conclusion='Same model sensitivity to upstream crop/point source. New PFLD crops have no task-matched training or human crop approval. Additional branch is post-hoc development evidence.'))
    csv_out(OUT/'crop_sensitivity.csv',output)
    print(json.dumps(metrics))


def previews():
    """H264 viewing copies for MPEG4 source windows, with exact frame mappings."""
    require(not (OUT/'preview_manifest.json').exists(),'Đã có bản xem tương thích trình duyệt.')
    rows=read(OUT/'frame_results.json')
    sources=read(OUT/'sources.json')
    target=OUT/'previews'
    target.mkdir()
    result={}
    for sid,source in sources.items():
        selected=[r for r in rows if r['source_id']==sid]
        if source['dataset']=='synthetic':
            result[sid]=[dict(path=source['path'],relative_path=None,start_capture_seconds=0.,end_capture_seconds=source['technical']['duration_s'],
                              source_sha256=source['sha256'],transcoded=False)]
            continue
        spans=[]
        for r in selected:
            a,b=max(0,r['capture_seconds']-.5),r['capture_seconds']+.5
            if spans and a<=spans[-1][1]:spans[-1][1]=max(spans[-1][1],b)
            else:spans.append([a,b])
        windows=[]
        with av.open(source['path']) as video:
            current=0
            container=None
            stream=None
            record=None
            for index,frame in enumerate(video.decode(video=0)):
                capture=float(frame.pts*frame.time_base)
                while current<len(spans) and capture>spans[current][1]:
                    if container is not None:
                        for packet in stream.encode():container.mux(packet)
                        container.close()
                        windows.append(record)
                        container=None
                    current+=1
                if current>=len(spans):break
                if capture<spans[current][0]:continue
                if container is None:
                    path=target/f'{sid}_{current}.mp4'
                    container=av.open(str(path),'w')
                    stream=container.add_stream('libx264',rate=video.streams.video[0].average_rate)
                    stream.width=frame.width
                    stream.height=frame.height
                    stream.pix_fmt='yuv420p'
                    stream.options={'preset':'fast','crf':'18'}
                    stream.time_base=Fraction(1,90000)
                    record=dict(path=str(path),relative_path=str(path.relative_to(OUT)).replace('\\','/'),source_path=source['path'],source_sha256=source['sha256'],
                        start_capture_seconds=capture,end_capture_seconds=capture,first_source_frame_index=index,transcoded=True,encoder='libx264 crf18, native resolution, no generated/interpolated frames',frames=[])
                out=av.VideoFrame.from_ndarray(frame.to_ndarray(format='bgr24'),format='bgr24')
                out.pts=round((capture-record['start_capture_seconds'])*90000)
                out.time_base=Fraction(1,90000)
                for packet in stream.encode(out):container.mux(packet)
                record['end_capture_seconds']=capture
                record['frames'].append(dict(source_frame_index=index,source_pts_ticks=frame.pts,source_time_base=str(frame.time_base),capture_seconds=capture,preview_pts_ticks=out.pts,preview_time_base='1/90000'))
            if container is not None:
                for packet in stream.encode():container.mux(packet)
                container.close()
                windows.append(record)
        require(all(any(w['start_capture_seconds']<=r['capture_seconds']<=w['end_capture_seconds'] for w in windows) for r in selected),'Bản xem chưa phủ đủ khung đã chọn.')
        for w in windows:
            w['sha256']=sha(w['path'])
            with av.open(w['path']) as video:
                decoded=list(video.decode(video=0))
            require(len(decoded)==len(w['frames']),'Bản xem đổi số khung.')
            errors=[abs(float(f.pts*f.time_base)-(m['capture_seconds']-w['start_capture_seconds'])) for f,m in zip(decoded,w['frames'])]
            require(max(errors,default=0)<=1/90000+1e-7,'Bản xem đổi mốc khung.')
            w['max_timestamp_error_seconds']=max(errors,default=0)
        result[sid]=windows
        print(json.dumps(dict(preview_source=sid,windows=len(windows))),flush=True)
    write(OUT/'preview_manifest.json',dict(at=now(),reason='DROZY MPEG4 Part 2 video does not decode in current Chrome, H264 viewing copies made from original frames',
        annotation_or_enhancement=False,source_files_changed=False,source_time_preserved_in_manifest=True,windows=result))


def apply():
    verification=read(OUT/'verification.json')
    require(verification['passed'],'Chưa đạt kiểm phần mềm/giao diện.')
    live=Path(read(OUT/'inventory.json')['live_run'])
    require(live==Path(LATEST.read_text('utf-8-sig').strip()),'Lượt đang dùng đã đổi.')
    w=Workbench(live)
    snapshot=Workbench(OUT/'workbench_snapshot')
    integration=read(OUT/'integration.json')
    require(not (OUT/'live_application.json').exists(),'Đã áp dụng, không tạo bản ghi trùng.')
    backup=w.store.backup(OUT/'live_before_apply.sqlite3')
    protected=('clip','review','task','attempt','batch','reference','source','decision','authorization','input_review','content_annotation')
    inserted=[]
    with w.store.connect(True) as db:
        before={k:digest(w.store.all(k,db)) for k in protected}
        history_before=db.execute('SELECT max(seq) FROM history').fetchone()[0]
        for kind,ids in (('pipeline',integration['pipeline_ids']),('extraction',integration['extraction_ids'])):
            for rid in ids:
                record=snapshot.store.get(kind,rid)
                if kind=='pipeline':
                    if record['spec']['branch']=='coordinates':
                        # Store managed model/evidence under the already allowed live root.
                        for field in ('model_path',):
                            src=Path(record[field]);dest=live/'comparison_models'/(sha(src)+src.suffix)
                            dest.parent.mkdir(exist_ok=True)
                            if not dest.exists():shutil.copy2(src,dest)
                            require(sha(src)==sha(dest),'Bản sao mô hình không khớp.')
                            record[field]=str(dest)
                        evidence=record['spec']['landmark_schema_evidence']
                        dest=live/'comparison_models'/('technical_check_'+evidence['sha256']+'.json')
                        if not dest.exists():shutil.copy2(evidence['path'],dest)
                        evidence['path']=str(dest)
                        require(sha(dest)==evidence['sha256'],'Bản sao căn cứ sơ đồ đã đổi.')
                else:
                    clip=w.store.get('clip',record['clip_id'],db)
                    require(clip['sha256']==record['clip_sha256'] and sha(clip['path'])==clip['sha256'],'Clip đổi sau bản chụp.')
                    for row in record['frames']:
                        for image in row.get('input_images',[]):
                            require(sha(image['path'])==image['sha256'],'Ảnh đầu vào đã đổi.')
                            dest=live/'comparison_inputs'/(image['sha256']+'.png')
                            dest.parent.mkdir(exist_ok=True)
                            if not dest.exists():shutil.copy2(image['path'],dest)
                            require(sha(dest)==image['sha256'],'Bản sao ảnh không khớp.')
                            image['path']=str(dest)
                existing=next((r for r in w.store.all(kind,db) if r['id']==rid),None)
                require(existing is None,'Bản ghi đã tồn tại hoặc thay đổi, không ghi đè.')
                w.store.put(kind,record,0,db)
                inserted.append([kind,rid])
        require(before=={k:digest(w.store.all(k,db)) for k in protected},'Dữ liệu người dùng/hàng đợi đổi trong giao dịch.')
    write(OUT/'live_application.json',dict(at=now(),backup=backup,inserted=inserted,protected_records_unchanged=True,queue_unchanged=True,protected_digests=before,previous_history_last_seq=history_before,
        application='only two new pipelines and twelve extractions; no labels, approvals, queue or existing records changed'))
    stage('D','verified_and_applied_additively','live_application.json; live_before_apply.sqlite3; verification.json','ESP equivalence remains unverified.')
    print(json.dumps(dict(applied=len(inserted),backup=backup)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','technical','technical_variants','correct_time_contract','correct_gap_metadata','run','integrate','crop_diagnostic','previews','apply'])
    args=parser.parse_args()
    globals()[args.phase]()
