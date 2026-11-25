"""Audit plan-02 decisions and prepare a small source-mapped plan-03 review batch."""
import argparse
import bisect
import csv
import hashlib
import json
import random
import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone, timedelta
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/temporal_annotation'))
from core import atomic_json, digest, file_hash
from note_normalization import normalize
from prepare import prepare_session
sys.path.insert(0, str(ROOT/'experiments/20261030_E4A_eye_from_scratch'))
from data import eye_box as established_eye_box, crop as established_eye_crop

CURRENT = ROOT/'outputs/assisted_review_02_20261111_run01'
INVENTORY = ROOT/'outputs/early_warning_01_20261111_run01'
DMD = ROOT/'outputs/dmd_continuation_20261106_run01'
SELECTED = [('7-3','N07'), ('9-3','N09'), ('11-3','N11')]
RESERVED_DROZY = [3,8,10,14]


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def table(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write_table(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                             for key,value in row.items()})


def snapshot(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)) as src:
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)
    with closing(sqlite3.connect(target)) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'


def write_development_coverage(out, inventory, summaries, old, events, observer, source_mapping):
    """Keep joint evidence dimensions and counting units explicit, within development."""
    allowed = {row['subject_id'] for row in inventory
               if row['group'] in ('development', 'train', 'validation')}
    summaries = [dict(row) for row in summaries if row['subject_id'] in allowed]
    for row in summaries:
        sessions = [item for item in inventory if item['subject_id'] == row['subject_id']]
        checked = [item for item in sessions if item['source_exists'] is not None]
        row['available_source_sessions'] = sum(item['source_exists'] is True for item in checked) if checked else None
        row['missing_source_sessions'] = sum(item['source_exists'] is False for item in checked) if checked else None
    write_table(out/'coverage_by_person.csv', summaries)
    grouped = {}
    def add(subject, unit, expression, pose, glasses, lighting, quality, source_id, status):
        if subject not in allowed:
            return
        key = (subject, unit, expression, pose or 'unknown', glasses or 'unknown', lighting, quality, status)
        grouped.setdefault(key, []).append(source_id)
    for row in old.values():
        quality = {key: row.get(key) for key in (
            'left_blur', 'right_blur', 'left_occluded', 'right_occluded',
            'left_wrong_crop', 'right_wrong_crop', 'left_missing_image', 'right_missing_image')}
        add(f"DROZY:{row['subject']:02}", 'frame_pair',
            f"left={row['left_state']},right={row['right_state']}", row['pose'], row['glasses'],
            'NIR_source_condition_not_human_lighting_label', json.dumps(quality, sort_keys=True),
            row['sample_id'], 'historical_human_frame_review')
    session_to_subject = {item['session_id']: f"DROZY:{int(key.split('-')[0]):02}"
                          for key, item in source_mapping.items()}
    for row in events:
        add(session_to_subject[row['session_id']], 'temporal_event', row['type'], '', '',
            'NIR_source_condition_not_human_lighting_label', 'unknown', row['id'],
            row.get('boundary_source', 'confirmed_human_review'))
    for row in observer:
        if row['status'] == 'completed':
            add(session_to_subject[row['session_id']], 'observer_5s_bin', row['value'], '', '',
                'NIR_source_condition_not_human_lighting_label', 'unknown', row['id'],
                'explicit_human_observer_label')
    for row in inventory:
        if row['dataset'] == 'DMD':
            add(row['subject_id'], 'source_person_pending_review', 'unknown', '', '',
                'RGB_source_condition_not_human_lighting_label', 'independent_review_pending',
                row['source_key'], 'metadata_only_no_new_human_label')
    matrix = [dict(subject_id=key[0], unit=key[1], expression=key[2], head_pose=key[3],
                   glasses=key[4], lighting=key[5], quality_flags=key[6], review_status=key[7],
                   count=len(ids), source_ids=ids) for key, ids in sorted(grouped.items())]
    write_table(out/'coverage_matrix.csv', matrix)


def masks_to_runs(mask, times, cuts, minimum):
    result=[]
    for left,right in zip(cuts,cuts[1:]):
        edges=np.flatnonzero(np.diff(np.r_[False, mask[left:right], False]))
        for a,b in zip(edges[::2],edges[1::2]):
            a,b=int(a+left),int(b+left)
            if b<right and times[b]-times[a]>=minimum:
                result.append((a,b))
    return result


def scan(key, sid, mapping):
    shapes=np.loadtxt(ROOT/f'data/DROZY/annotations-auto/{key}-s2.txt').reshape(-1,68,2)
    times=np.array([frame['source_seconds'] for frame in mapping['frames']])
    assert len(shapes)==len(times)
    valid=np.isfinite(shapes).all(axis=(1,2)) & (shapes>=0).all(axis=(1,2)) & (shapes<[512,424]).all(axis=(1,2))
    def ratio(pairs, horizontal):
        numerator=sum(np.linalg.norm(shapes[:,a]-shapes[:,b],axis=1) for a,b in pairs)
        denominator=len(pairs)*np.linalg.norm(shapes[:,horizontal[0]]-shapes[:,horizontal[1]],axis=1)
        return np.divide(numerator,denominator,out=np.full(len(times),np.nan),where=valid & (denominator>1e-8))
    left=ratio([(43,47),(44,46)],(42,45))
    right=ratio([(37,41),(38,40)],(36,39))
    mouth=ratio([(61,67),(62,66),(63,65)],(60,64))
    thresholds=[float(np.nanquantile(values,.75)*.62) for values in [left,right]]
    mouth_threshold=max(.34,float(np.nanmedian(mouth)+.18))
    cuts=[0,*[gap['after_frame'] for gap in mapping['missing_ranges']],len(times)]
    candidates=[]
    for kind,mask,minimum in [('eye_closed',(left<thresholds[0]) & (right<thresholds[1]),.8),
                              ('yawn',mouth>=mouth_threshold,.8)]:
        for a,b in masks_to_runs(mask,times,cuts,minimum):
            candidates.append(dict(id=f'{sid}:{kind}:{a}:{b}',session_id=sid,type=kind,
                start=float(times[a]),end=float(times[b]),onset_frame=a,offset_frame=b,
                origin='machine_geometry_proposal',priority=1,
                evidence='Hai độ mở mắt cùng thấp theo mốc riêng của phiên' if kind=='eye_closed'
                else 'Độ mở miệng cao, cần xem diễn biến để xác nhận ngáp',
                reviewer=None,label_status='machine_proposal'))
    eye_center=(shapes[:,36]+shapes[:,45])/2
    eye_distance=np.linalg.norm(shapes[:,36]-shapes[:,45],axis=1)
    head_proxy=np.divide(shapes[:,30,0]-eye_center[:,0],eye_distance,
                         out=np.full(len(times),np.nan),where=valid & (eye_distance>1))
    previous=np.searchsorted(times,times-2,side='right')-1
    change=np.full(len(times),np.nan)
    eligible=previous>=0
    change[eligible]=np.abs(head_proxy[eligible]-head_proxy[previous[eligible]])
    return shapes,times,candidates,dict(valid=valid,left=left,right=right,mouth=mouth,
        head_change=change,eye_thresholds=thresholds,mouth_threshold=mouth_threshold)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    snap=out/'source_snapshot'
    snap.mkdir()
    now=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=7)))
    sources=[]
    def copy(source, relative):
        target=snap/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        before=file_hash(source)
        shutil.copy2(source,target)
        assert file_hash(target)==before==file_hash(source)
        sources.append(dict(source=str(source.resolve()),snapshot=str(target.relative_to(out)),sha256=before))
        return target

    for source,relative in [(CURRENT/'review_data.json','plan02/review_data.json'),
        (ROOT/'outputs/eye_detail_ab_20261109_run01/old_labels.json','old_eye_labels.json'),
        (INVENTORY/'effective_records.json','observer_O_records.json'),
        (INVENTORY/'source_snapshot/coordinator_mapping.json','source_mapping.json'),
        (DMD/'sample_manifest.json','dmd/sample_manifest.json'),
        (DMD/'readiness_state.json','dmd/readiness_state.json'),
        (DMD/'subject_split_locked.json','dmd/subject_split_locked.json'),
        (DMD/'READINESS.md','dmd/READINESS.md'),
        (DMD/'official_sources/README.md','dmd/official_README.md'),
        (DMD/'official_sources/manifest.json','dmd/official_sources_manifest.json'),
        (ROOT/'data/DROZY/README.md','DROZY_README.md'),
        (ROOT/'data/DROZY/KSS.txt','KSS.txt'),
        (ROOT/'plans/20261110_canh_bao_som/TASK_STATUS.csv','TASK_STATUS_before.csv'),
        (Path(__file__),'prepare_real_data_03.py')]:
        copy(source,relative)

    live=CURRENT/'work/assisted_decisions.sqlite3'
    snapshot(live,snap/'plan02/assisted_decisions.sqlite3')
    with closing(sqlite3.connect(snap/'plan02/assisted_decisions.sqlite3')) as db:
        history_rows=db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()
    history=[dict(sequence=row[0],record=json.loads(row[3])) for row in history_rows]
    latest={row['record']['id']:row['record'] for row in history}
    data=read(snap/'plan02/review_data.json')
    scopes={row['id']:row for row in data['regions']+data['candidates']}
    normalized=[]
    for record in latest.values():
        if record['kind']=='hint' and record['status']=='saved':
            scope=scopes[record.get('scope_id',record['id'].removeprefix('hint:'))]
            normalized.append(normalize(record['note'],scope,scope.get('type'),record['id']))
    new_history=[row for row in history if row['sequence']>155]
    events=[record for record in latest.values() if record['kind']=='event' and record['status']=='confirmed']
    receipt=dict(local_time=now.isoformat(),source_project=str(CURRENT),source_history_sha256=digest(history_rows),
        total_history_rows=len(history),new_history_rows=len(new_history),saved_notes=len(normalized),
        new_followup_notes=sum(row['source_record_id'].startswith('hint:after_plan01:') for row in normalized),
        confirmed_eye_events=sum(row['type']=='eye_closed' for row in events),
        confirmed_yawn_events=sum(row['type']=='yawn' for row in events),
        new_confirmed_events=[row['record'] for row in new_history if row['record']['kind']=='event' and row['record']['status']=='confirmed'],
        O_label_revision_count_in_this_review=0,original_review_app_source_version='1.0',
        normalization_version='vietnamese_observation_rules_1.1')
    atomic_json(out/'review_receipt.json',receipt)
    atomic_json(out/'review_export.json',dict(receipt=receipt,records=list(latest.values()),history=history))
    atomic_json(out/'normalized_notes.json',dict(records=normalized,source_note_count=len(normalized),version='vietnamese_observation_rules_1.1'))
    atomic_json(out/'review_issues.json',dict(issues=[dict(source_record_id=row['source_record_id'],
        original_note=row['original_note'],scope_start=row['scope_start'],scope_end=row['scope_end'],
        user_time_mentions=row['user_time_mentions'],reason='explicit_time_outside_selected_scope')
        for row in normalized if row['source_record_id'].startswith('hint:after_plan01:')
        and any(mention.get('outside_selected_scope') for mention in row['user_time_mentions'])]))

    old=read(snap/'old_eye_labels.json')['records']
    observer=read(snap/'observer_O_records.json')
    source_mapping={row['source_key']:row for row in read(snap/'source_mapping.json')['private_selection']}
    kss=np.loadtxt(ROOT/'data/DROZY/KSS.txt',dtype=int)
    inventory=[]
    coverage=[]
    for item in table(ROOT/'outputs/sessions.csv'):
        subject=int(item['subject'])
        key=item['key']
        O=[row for row in observer if row['session_id']==source_mapping.get(key,{}).get('session_id')]
        labels=[row for row in old.values() if row['key']==key]
        inventory.append(dict(dataset='DROZY',subject_id=f'DROZY:{subject:02}',source_key=key,
            source_video=str((ROOT/item['video']).resolve()),source_exists=(ROOT/item['video']).is_file(),
            source_modality='near_infrared_intensity_8bit',group='historical_holdout_excluded' if subject in RESERVED_DROZY
            else 'practice' if subject==5 else 'development',
            self_reported_KSS=int(item['kss']),KSS_scope='session',KSS_time_seconds=None,
            observer_O_completed=sum(row['status']=='completed' for row in O),
            observer_O2=sum(row['status']=='completed' and row['value']=='O2' for row in O),
            human_eye_frame_pairs=len(labels),confirmed_eye_events=sum(row['type']=='eye_closed'
                and source_mapping.get(key,{}).get('session_id')==row['session_id'] for row in events),
            confirmed_yawn_events=sum(row['type']=='yawn' and source_mapping.get(key,{}).get('session_id')==row['session_id'] for row in events),
            technical_status_from_previous_audit=item['status'],raw_frames_from_previous_audit=int(item['decoded_frames']),
            selected_for_new_scan=key in {key for key,sid in SELECTED},training_ready=False,
            rights_evidence='source_snapshot/DROZY_README.md and local license agreement',quality_human_review='partial_historical'))
    for subject in range(1,15):
        labels=[row for row in old.values() if row['subject']==subject]
        sessions=[row for row in inventory if row['subject_id']==f'DROZY:{subject:02}']
        coverage.append(dict(dataset='DROZY',subject_id=f'DROZY:{subject:02}',unit='subject',source_sessions=len(sessions),
            human_both_open_frames=sum(row['left_state']==row['right_state']=='open' for row in labels),
            human_both_closed_frames=sum(row['left_state']==row['right_state']=='closed' for row in labels),
            closed_event_count=sum(row['confirmed_eye_events'] for row in sessions),
            yawn_event_count=sum(row['confirmed_yawn_events'] for row in sessions),
            observer_O2_segments=sum(row['observer_O2'] for row in sessions),
            glasses_values=sorted({row['glasses'] for row in labels}),pose_values=sorted({row['pose'] for row in labels}),
            eye_blur_flagged_pairs=sum(row['left_blur'] or row['right_blur'] for row in labels),
            lighting_description='fixed_source_NIR_camera',continuous_quality_coverage='unknown',
            new_machine_proposals=0,new_human_approved_events=0))

    dmd=read(snap/'dmd/sample_manifest.json')
    for person in sorted({row['canonical_person'] for row in dmd}):
        rows=[row for row in dmd if row['canonical_person']==person]
        first=rows[0]
        inventory.append(dict(dataset='DMD',subject_id=person,source_key=first['person'],
            source_video=first['video'],source_exists=None,source_modality='RGB_face',group=first['role'],
            self_reported_KSS=None,KSS_scope=None,KSS_time_seconds=None,observer_O_completed=0,observer_O2=0,
            human_eye_frame_pairs=0,confirmed_eye_events=0,confirmed_yawn_events=0,
            technical_status_from_previous_audit='independent_human_crop_and_label_review_pending',
            raw_frames_from_previous_audit=None,selected_for_new_scan=False,training_ready=False,
            rights_evidence='source_snapshot/dmd/official_README.md',quality_human_review='required_by_existing_DMD_protocol'))
        coverage.append(dict(dataset='DMD',subject_id=person,unit='subject',source_sessions=1,
            human_both_open_frames=0,human_both_closed_frames=0,closed_event_count=0,yawn_event_count=0,
            observer_O2_segments=0,glasses_values=['unknown'],pose_values=['unknown'],eye_blur_flagged_pairs=None,
            lighting_description='RGB_real_car_source',continuous_quality_coverage='independent_review_pending',
            new_machine_proposals=0,new_human_approved_events=0))
    write_table(out/'real_data_inventory.csv',inventory)

    bundle=out/'review_bundle'
    for folder in ['dataset','media']:
        (bundle/folder).mkdir(parents=True)
    protocol=ROOT/'tools/temporal_annotation/protocol_v0.md'
    shutil.copy2(protocol,bundle/'dataset/protocol_v0.md')
    session_rows=[]
    audits=[]
    candidates=[]
    regions=[]
    selections=[]
    crop_rows=[]
    gallery=out/'crop_review'
    gallery.mkdir()
    policy=dict(eye_quantile=.75,eye_fraction=.62,minimum_candidate_duration_seconds=.8,
        mouth_floor=.34,mouth_above_median=.18,source_clock='PVT elapsedtime / 1000',
        review_window_seconds=5,random_seed=20261111,selected_subjects=[7,9,11],
        selection_groups_frozen_before_scanning=True,all_candidates_status='machine_proposal',
        reviewer=None,head_metric='relative_2D_nose_position_change_over_2_seconds',
        source_of_O=None,source_of_KSS='original_KSS.txt_session_only')
    atomic_json(out/'selection_policy.json',policy)

    for key,sid in SELECTED:
        subject=int(key.split('-')[0])
        assert subject not in RESERVED_DROZY and subject not in [1,2,4,5,6]
        print('Preparing source-time video',key,flush=True)
        session,audit=prepare_session(key,sid,ROOT/'data/DROZY',bundle,'pilot')
        session_rows.append(session)
        audits.append(audit)
        mapping=read(bundle/f'dataset/{sid}.json')
        shapes,times,found,metrics=scan(key,sid,mapping)
        candidates.extend(found)
        used=set()
        local=[]
        def choose(center,kind,proposal=None):
            start=int(max(5,min(590,(center//5)*5)))
            if start in used:
                return False
            used.add(start)
            local.append(dict(id=f'{sid}:region:{start}:{start+5}',session_id=sid,role='pilot',
                start=start,end=start+5,priority=3 if kind=='random_control' else 1,
                evidence={'eye_closed':'Ứng viên mắt khép cần người duyệt',
                          'yawn':'Ứng viên miệng mở cần phân biệt ngáp với cử động khác',
                          'head_motion':'Biến động hướng đầu tương đối, cần xem nguyên nhân',
                          'random_control':'Mẫu ngẫu nhiên ngoài các vùng máy đề xuất'}[kind],
                selection_type=kind,source_key=key,subject_id=subject,
                source_candidate_id=proposal['id'] if proposal else None,
                observer_O=None,label_status='unrated',sampling='random' if kind=='random_control' else 'targeted'))
            return True
        for kind,count in [('eye_closed',2),('yawn',1)]:
            options=sorted((row for row in found if row['type']==kind),key=lambda row:row['end']-row['start'],reverse=True)
            selected=0
            for option in options:
                if choose((option['start']+option['end'])/2,kind,option):
                    selected+=1
                if selected==count:
                    break
        movement_order=np.argsort(np.nan_to_num(metrics['head_change'],nan=-1))[::-1]
        for frame_index in movement_order:
            if 5<times[frame_index]<590 and choose(times[frame_index],'head_motion'):
                break
        rng=random.Random(20261111+subject)
        controls=[start for start in range(10,590,5) if start not in used and not any(row['start']-5<start+5 and start<row['end']+5 for row in found)]
        if controls:
            choose(rng.choice(controls),'random_control')
        regions.extend(local)
        for row in coverage:
            if row['subject_id']==f'DROZY:{subject:02}':
                row['new_machine_proposals']=len(found)
        needed={}
        for region in local:
            a,b=region['start'],region['end']
            ids=[min(bisect.bisect_left(times,t),len(times)-1) for t in [a+.5,a+2.5,a+4.5]]
            for index in ids:
                needed.setdefault(index,[]).append(region['id'])
        decoded={}
        with av.open(str(ROOT/f'data/DROZY/videos_i8/{key}.mp4')) as video:
            for index,frame in enumerate(video.decode(video=0)):
                if index in needed:
                    decoded[index]=frame.to_ndarray(format='gray')
                if index>=max(needed):
                    break
        for region in local:
            selected_frames=[index for index,items in needed.items() if region['id'] in items]
            canvas=Image.new('RGB',(1120,3*250),'#f5f7f6')
            draw=ImageDraw.Draw(canvas)
            for row_number,index in enumerate(selected_frames):
                gray=decoded[index]
                points=shapes[index]
                source=Image.fromarray(gray).convert('RGB')
                overlay=ImageDraw.Draw(source)
                boxes=[]
                for eye_start in [42,36]:
                    box,_=established_eye_box(points,eye_start,eye_start+3)
                    boxes.append(box)
                    if box:
                        overlay.rectangle(box,outline='#2ecf8d',width=1)
                source.thumbnail((300,230))
                y=row_number*250
                canvas.paste(source,(0,y+25))
                draw.text((5,y+4),f'{key} f={index} t={times[index]:.3f}s {region["selection_type"]}',fill='#15251c')
                for eye_number,box in enumerate(boxes):
                    if box is None:
                        continue
                    x0,y0,x1,y1=box
                    crop=Image.fromarray(gray[y0:y1,x0:x1])
                    native=crop.resize((240,110),Image.Resampling.NEAREST)
                    input_image=Image.fromarray(established_eye_crop(gray,box))
                    path=gallery/f'{sid}_{region["start"]}_{index}_eye{eye_number}_input.png'
                    input_image.save(path)
                    canvas.paste(native,(310,y+25+eye_number*110))
                    canvas.paste(input_image.resize((256,128),Image.Resampling.NEAREST),(580+eye_number*230,y+55))
                    crop_rows.append(dict(dataset='DROZY',subject_id=subject,source_key=key,region_id=region['id'],
                        decoded_id=index,source_seconds=float(times[index]),eye_geometry_index=eye_number,
                        eye_side_human_verified=False,box_xyxy=box,native_width=x1-x0,native_height=y1-y0,
                        model_input_width=32,model_input_height=16,laplacian_variance=float(cv2.Laplacian(np.asarray(crop),cv2.CV_64F).var()),
                        input_file=str(path.relative_to(out)),input_sha256=file_hash(path),
                        human_quality_status='pending',crop_rule='existing_E4A_eye_box_and_cv2_INTER_LINEAR_32x16'))
            sheet=gallery/f'{sid}_{region["start"]}_source_crops_input.jpg'
            canvas.save(sheet,quality=92)
            selections.append(dict(region,source_video=str((ROOT/f'data/DROZY/videos_i8/{key}.mp4').resolve()),
                source_sha256=session['source_hashes']['video'],player_file=session['player_file'],
                map_file=f'dataset/{sid}.json',sheet_file=str(sheet.relative_to(out)),
                frame_ids=selected_frames,self_reported_KSS=int(kss[subject-1][int(key.split('-')[1])-1])))
        print(key,'candidates',dict(Counter(row['type'] for row in found)),'selected',len(local),flush=True)

    manifest=dict(schema_version=1,dataset_id='drozy_plan03_development_20261111',manifest_version=1,
        protocol_version='protocol_v0',protocol_sha256=file_hash(protocol),time_map_version='source_elapsed_v1',
        sessions=session_rows,observer_tasks=[],task_assignments={'A':'development_review'},
        viewing_copy_changes='Source frame order preserved; viewing PTS = elapsed source seconds minus first source second')
    manifest['dataset_hash']=digest(manifest)
    atomic_json(bundle/'dataset/manifest.json',manifest)
    atomic_json(out/'source_time_checks.json',audits)
    atomic_json(out/'selections.json',selections)
    write_table(out/'new_subject_review_queue.csv',selections)
    write_table(out/'crop_review_data.csv',crop_rows)
    write_development_coverage(out,inventory,coverage,old,events,observer,source_mapping)

    app_data=dict(schema_version=1,dataset_hash=manifest['dataset_hash'],snapshot_sha256=file_hash(snap/'plan02/assisted_decisions.sqlite3'),
        snapshot_time=datetime.now(timezone.utc).isoformat(),policy=policy,stats={},sessions=session_rows,
        regions=regions,ratings=[],candidates=candidates,assistant_notes={},app_version='assisted_review_plan02_1.0',
        supplemental_O_history=[],review_title='Duyệt mẫu ở ba người bổ sung',default_mode='regions')
    atomic_json(out/'review_data.json',app_data)
    atomic_json(out/'launch_config.json',dict(bundle=str(bundle)))
    source_app=ROOT/'tools/temporal_annotation'
    (out/'app').mkdir()
    for name in ['core.py','server.py','assisted_review.py','review_v2.py','note_normalization.py']:
        shutil.copy2(source_app/name,out/'app'/name)
    shutil.copytree(source_app/'assisted_web_v2',out/'app/assisted_web_v2')
    launcher=' '.join(['"'+str(Path(sys.executable).with_name('pythonw.exe'))+'"',
        '"'+str(out/'app/review_v2.py')+'"','--project','"'+str(out)+'"'])
    (out/'MO_DUYET_NGUOI_MOI.vbs').write_text('Set shell = CreateObject("WScript.Shell")\r\nshell.Run "'+launcher.replace('"','""')+'", 0, False\r\n','ascii')
    quality=dict(status='technical_preparation_complete_human_review_pending',
        selected_subjects=[7,9,11],selected_source_sessions=[key for key,sid in SELECTED],
        proposed_regions=len(regions),target_seconds=sum(row['end']-row['start'] for row in regions),
        crop_rows=len(crop_rows),crop_size_range_width=[min(row['native_width'] for row in crop_rows),max(row['native_width'] for row in crop_rows)],
        independent_new_human_review_completed=False,new_O2_subjects_confirmed=0,
        DMD_existing_readiness=read(snap/'dmd/readiness_state.json'),
        camera_target_data_provided=False,training_ready=False)
    atomic_json(out/'quality_review.json',quality)
    atomic_json(out/'subject_reserve.json',dict(selected_development_subjects=[7,9,11],
        historical_DROZY_holdout_excluded=RESERVED_DROZY,untouched_future_camera_subjects=[],
        DMD_locked_groups=read(snap/'dmd/subject_split_locked.json')['groups'],
        same_subject_all_sessions_and_derivatives_one_group=True,
        reserve_is_not_new_independent_final_test=True))
    atomic_json(out/'source_rights.json',dict(scope='local_research_materials_and_previously_recorded_source_conditions',
        DROZY=dict(evidence='source_snapshot/DROZY_README.md',license_file=str(ROOT/'data/DROZY/DROZY-LicenseAgreement-20180718.pdf'),
            license_sha256=file_hash(ROOT/'data/DROZY/DROZY-LicenseAgreement-20180718.pdf'),new_rights_clearance_performed=False),
        DMD=dict(evidence='source_snapshot/dmd/official_README.md',source_snapshot_date='2026-11-05',
            modalities='RGB_face_in_existing_extractions',new_rights_clearance_performed=False,
            independent_crop_and_collective_eye_label_review_required=True),
        newly_downloaded_materials=[],external_uploads=[]))
    with closing(sqlite3.connect(live.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        after=db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()
    assert after==history_rows, 'Source review changed during preparation'
    assert all(file_hash(Path(row['source']))==row['sha256'] for row in sources)
    atomic_json(out/'source_provenance.json',dict(created_at=now.isoformat(),sources=sources,
        review_store_snapshot='source_snapshot/plan02/assisted_decisions.sqlite3',review_history_sha256=digest(history_rows),
        source_history_unchanged=True,source_videos_modified=False,reviewers_B_data_read=False))
    print(json.dumps(dict(output=str(out),review_receipt=receipt,quality=quality),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',line_buffering=True)
    main()
