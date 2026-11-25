"""Independent checks of plan-05 pixels, clocks, splits, labels and save behavior."""
import argparse
import csv
import json
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from measure_features_05 import read, save, sha, binary_metrics, runs, load_models
from feature_review_05 import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    root = Path(__file__).resolve().parents[1]
    sys.stdout.reconfigure(encoding='utf-8')
    checks = []
    def check(name,condition):
        assert condition,name
        checks.append(dict(check=name,status='pass'))
    with (out/'features_with_quality.csv').open(encoding='utf-8-sig',newline='') as file:
        rows = list(csv.DictReader(file))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['source_id']].append(row)
    with (out/'source_inventory.csv').open(encoding='utf-8-sig',newline='') as file:
        inventory = list(csv.DictReader(file))
    summary = read(out/'summary.json')
    check('all_feature_rows_counted',len(rows)==summary['rows']==122698)
    check('every_row_has_unique_source_and_frame',len({(row['source_id'],row['frame_index']) for row in rows})==len(rows))
    check('full_real_sessions_include_every_source_frame',all(int(item['source_frames'])==len(grouped[item['source_id']]) for item in inventory if item['scope']=='full_session'))
    check('all_synthetic_frames_include_failed_crops',sum(len(v) for k,v in grouped.items() if k.startswith('clip_'))==summary['synthetic_rows'])
    check('reserved_and_practice_people_excluded',not ({int(row['subject_id']) for row in rows if row['dataset']=='DROZY'} & {3,5,8,10,14}))
    check('synthetic_has_no_O_or_KSS_or_aperture_labels',all(row['observer_O']==row['self_reported_KSS']==row['ear_left']==row['ear_right']==row['mouth_ratio']=='' for row in rows if row['dataset']=='synthetic'))
    check('no_head_or_mouth_behavior_inferred',all(row['head_behavior']==row['mouth_behavior']=='unknown' for row in rows))
    check('physical_pitch_and_yaw_remain_unknown',all(row['physical_pitch_degrees']==row['physical_yaw_degrees']=='' for row in rows))
    check('side_is_not_promoted_to_anatomical_truth',all(row['anatomical_side_verified']=='False' for row in rows))
    check('missing_pairs_have_no_image_prediction',all(row['image_A_mean']==row['image_B_mean']=='' for row in rows if row['eye0_box']=='' or row['eye1_box']==''))
    check('synthetic_final_quality_state_is_unknown',all(row['image_A_quality_state']==row['image_B_quality_state']=='unknown' for row in rows if row['dataset']=='synthetic'))
    check('visibility_unknown_is_not_promoted_to_qualified_eye_state',all(
        row['image_A_quality_state']==row['image_B_quality_state']=='unknown'
        for row in rows if row['eye_pair_visibility']=='unknown'))
    old = [row for row in rows if row['old_pair_label']!='']
    check('54_pairs_and_five_closed_49_open',len(old)==54 and Counter(row['old_pair_label'] for row in old)=={'0':49,'1':5})
    with (root/'outputs/eye_detail_ab_20261109_run01/predictions.csv').open(encoding='utf-8-sig',newline='') as file:
        historical = {(row['id'],row['arm'],row['seed']):row for row in csv.DictReader(file)}
    prediction_errors = [abs(float(row[f'image_{arm}_seed{seed}'])-float(historical[row['old_sample_id'],arm,str(seed)]['probability']))
        for row in old for arm in ['A','B'] for seed in [11,29,47]]
    check('all_324_frozen_predictions_reproduce_historical_values',len(prediction_errors)==324 and max(prediction_errors)<1e-6)
    thresholds = read(out/'geometry_thresholds.json')
    check('target_person_excluded_from_geometry_calibration',all(int(subject) not in row['calibration_subjects'] for subject,row in thresholds.items()))
    check('threshold_calibration_uses_development_only',all(not set(row['calibration_subjects']) & {3,5,8,10,14} for row in thresholds.values()))
    for expected in summary['comparison']:
        column = {'geometry':'geometry_pair_closed','image_A':'image_A_raw_closed','image_B':'image_B_raw_closed'}[expected['method']]
        actual = binary_metrics([int(row['old_pair_label']) for row in old],[int(row[column]) if row[column] else None for row in old])
        check(expected['method']+'_confusion_counts_recomputed',all(actual[k]==expected[k] for k in actual))
    labels = read(out/'review_labels.json')
    check('accepted_and_rejected_event_counts_preserved',len(labels['eye_events'])==44 and len(labels['yawn_events'])==2 and sum(row['type']=='head_nod' for row in labels['rejected_events'])==18)
    check('event_side_unknown_is_preserved',all(row['side']=='unknown' for row in labels['eye_events']))
    audit = read(out/'source_time_checks.json')
    check('nine_full_session_time_maps_audited',sum(row['all_source_frames_measured'] for row in audit)==9)
    for source in audit:
        if source['all_source_frames_measured']:
            measured = grouped[source['source_id']]
            original = np.loadtxt(root/f'data/DROZY/timestamps/{source["source_id"]}.txt')[:,-1]/1000
            check(source['source_id']+'_all_source_times_exact',np.array_equal(original,np.array([float(row['source_seconds']) for row in measured])))
            before = {int(gap['after_frame']) for gap in source['missing_ranges']}
            check(source['source_id']+'_gaps_not_hidden',{int(row['frame_index']) for row in measured if row['gap_before']=='True'}==before)
    provenance = read(out/'source_provenance.json')
    check('snapshotted_input_databases_match_saved_hashes',all(sha(out/row['snapshot'])==row['sha256'] for row in provenance['database_snapshots'].values()))
    protected = {path:value for path,value in provenance['protected_files'].items() if not path.endswith('TASK_STATUS.csv')}
    check('raw_sources_historical_labels_and_model_unchanged',all(sha(path)==value for path,value in protected.items()))
    manifest = read(out/'detector_v1/manifest.json')['models']
    check('all_18_frozen_model_hashes_match',len(manifest)==18 and all(sha(out/'detector_v1'/row['file'])==row['sha256'] for row in manifest))
    check('image_model_excludes_the_measured_real_person',all(int(row['subject_id']) not in next(m['training_subjects'] for m in manifest if m['fold']==int(row['image_fold']) and m['arm']=='A' and m['seed']==11) for row in rows if row['dataset']=='DROZY'))
    # Check pixel content directly from source decode, including several synthetic failures.
    verified = []
    for item in inventory:
        ident = item['source_id']
        if ident not in grouped:
            continue
        sample_rows = grouped[ident]
        selected = [sample_rows[0],sample_rows[len(sample_rows)//2],sample_rows[-1]]
        requested = {int(row['frame_index']):row for row in selected}
        archive = np.load(out/f'arrays/{ident}.npz')
        positions = {int(index):i for i,index in enumerate(archive['frame_indices'])}
        with av.open(item['path']) as video:
            for index,frame in enumerate(video.decode(video=0)):
                if index not in requested:
                    if index>max(requested):
                        break
                    continue
                row = requested[index]
                gray = cv2.cvtColor(frame.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY)
                assert frame.pts==int(row['pts_ticks']) and str(frame.time_base)==row['time_base']
                if item['dataset']=='synthetic':
                    assert float(frame.pts*frame.time_base)==float(row['source_seconds'])
                for channel in [0,1]:
                    if row[f'eye{channel}_box']:
                        x0,y0,x1,y1=json.loads(row[f'eye{channel}_box'])
                        expected=cv2.resize(gray[y0:y1,x0:x1],(32,16),interpolation=cv2.INTER_LINEAR if item['dataset']=='DROZY' else cv2.INTER_AREA)
                        assert np.array_equal(expected,archive['eyes'][positions[index],channel])
                    else:
                        assert not archive['valid'][positions[index]]
                verified.append(dict(source_id=ident,frame_index=index,pixels_match=True,PTS_matches=True))
        check(ident+'_source_pixels_and_PTS_match',True)
    save(out/'pixel_verification_samples.json',verified)
    # Gaps cannot produce a candidate across missing time, even if both sides look closed.
    check('event_detector_resets_at_gap',runs([True,True,True,True],np.array([0.,.1,2.,2.1]),[False,False,True,False],.2)==[])
    check('event_detector_retains_short_observed_event',runs([True,True,True],np.array([0.,.1,.2]),[False,False,False],.2)==[(0,2)])
    with tempfile.TemporaryDirectory(prefix='quality05_') as temporary:
        temp = Path(temporary)
        shutil.copy2(out/'review_case_queue.json',temp/'review_case_queue.json')
        shutil.copy2(out/'XEM_KE_HOACH_05.html',temp/'XEM_KE_HOACH_05.html')
        app = create_app(temp)
        client = app.test_client()
        data = client.get('/api/data').get_json()
        headers = {'X-Review-Token':data['token']}
        case = data['data']['cases'][0]['id']
        body = dict(case_id=case,value='usable',note='giữ nguyên câu  ',revision=0)
        check('local_review_rejects_missing_token',client.post('/api/save',json=body).status_code==403)
        check('local_review_rejects_blank_result',client.post('/api/save',json=dict(body,value=''),headers=headers).status_code==400)
        response = client.post('/api/save',json=body,headers=headers)
        check('crop_review_saves_verbatim_note',response.status_code==200 and response.get_json()['record']['note']==body['note'])
        check('stale_revision_does_not_overwrite',client.post('/api/save',json=body,headers=headers).status_code==409)
        check('uncertainty_needs_reason',client.post('/api/save',json=dict(body,value='uncertain',note='',revision=1),headers=headers).status_code==400)
        check('history_retains_both_decisions',client.post('/api/save',json=dict(body,value='uncertain',note='ảnh nhỏ',revision=1),headers=headers).status_code==200 and len(client.get('/api/export').get_json()['history'])==2)
        record = client.get('/api/export').get_json()['records'][0]
        check('crop_review_does_not_create_eye_O_KSS_labels',record['frame_eye_labels_created'] is False and record['observer_O'] is None and record['self_reported_KSS'] is None)
        check('external_host_is_rejected',client.get('/api/data',headers={'Host':'example.org'}).status_code==403)
    recovery = read(out/'extraction_recovery_summary.json')
    check('recovery_keeps_primary_failure_denominator',recovery['tested']==497 and recovery['recovered_pairs']+recovery['remaining_missing']==497 and recovery['primary_features_replaced'] is False)
    queue = read(out/'review_case_queue.json')
    check('only_two_focused_crop_cases_requested',queue['case_count']==2 and queue['target_video_seconds']==16)
    check('gallery_files_and_review_videos_exist',all(Path(case['video_path']).is_file() and all((out/image).is_file() for image in case['images']) for case in queue['cases']))
    report = dict(status='pass',check_count=len(checks),checks=checks,pixel_samples_verified=len(verified),
        human_decisions_written_to_live_stores=0,training_ready=False)
    save(out/'verification.json',report)
    print(json.dumps(dict(status='pass',checks=len(checks),pixel_samples=len(verified)),ensure_ascii=False))


if __name__=='__main__':
    main()
