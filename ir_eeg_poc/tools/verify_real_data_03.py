"""Verify plan-03 source identity, time maps, crops, and review provenance."""
import argparse
import csv
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image

import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/temporal_annotation'))
from core import atomic_json,digest,file_hash
from review_v2 import Review


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def table(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    out=parser.parse_args().output.resolve()
    results=[]
    def check(name,condition):
        assert condition,name
        results.append(dict(check=name,status='pass'))
    receipt=read(out/'review_receipt.json')
    check('all_five_followup_notes_received',receipt['new_followup_notes']==5 and receipt['saved_notes']==93)
    check('two_added_approved_eye_events_retained',receipt['confirmed_eye_events']==40 and len(receipt['new_confirmed_events'])==2)
    check('review_notes_did_not_create_observer_O_labels',receipt['O_label_revision_count_in_this_review']==0)
    check('new_eye_event_sides_remain_unknown',all(row['side']=='unknown' for row in receipt['new_confirmed_events']))
    for event in receipt['new_confirmed_events']:
        mapping=read(Path('D:/ChamnhanA/review_A')/f'dataset/{event["session_id"]}.json')
        assert mapping['frames'][event['onset_frame']]['source_seconds']==event['start']
        assert mapping['frames'][event['offset_frame']]['source_seconds']==event['end']
        assert not any(gap['start']<event['end'] and event['start']<gap['end'] for gap in mapping['missing_ranges'])
    check('two_new_event_bounds_match_existing_source_maps',True)
    issues=read(out/'review_issues.json')['issues']
    check('569_second_note_discrepancy_preserved_and_flagged',len(issues)==1 and issues[0]['scope_start']==590 and issues[0]['user_time_mentions'][0]['seconds']==569)
    normalized=read(out/'normalized_notes.json')['records']
    q4=next(row for row in normalized if row['source_record_id']=='hint:after_plan01:Q004')
    check('new_side_specific_eye_wording_recognized_without_side_ground_truth',{'eye_closed','eye_open'}<={a['event_type'] for a in q4['assertions']} and q4['confirmed_eye_side'] is None)

    manifest=read(out/'review_bundle/dataset/manifest.json')
    check('manifest_hash_valid',manifest['dataset_hash']==digest({k:v for k,v in manifest.items() if k!='dataset_hash'}))
    selections=read(out/'selections.json')
    check('three_new_development_subjects_selected',{row['subject_id'] for row in selections}=={7,9,11})
    check('reserved_subjects_excluded_from_new_pixels',{row['subject_id'] for row in selections}.isdisjoint(read(out/'subject_reserve.json')['historical_DROZY_holdout_excluded']))
    check('10_distinct_five_second_scopes',len(selections)==10 and len({row['id'] for row in selections})==10 and all(row['end']-row['start']==5 for row in selections))
    check('one_random_control_per_subject',sorted(row['subject_id'] for row in selections if row['sampling']=='random')==[7,9,11])
    check('no_machine_proposal_credited_as_human_label',all(row['observer_O'] is None and row['label_status']=='unrated' for row in selections))
    inventory=table(out/'real_data_inventory.csv')
    drozy=[row for row in inventory if row['dataset']=='DROZY']
    check('42_DROZY_session_slots_include_36_available_and_six_missing',
          len(drozy)==42 and sum(row['source_exists']=='True' for row in drozy)==36)
    check('four_existing_DMD_people_accounted',sum(row['dataset']=='DMD' for row in inventory)==4)
    coverage=table(out/'coverage_matrix.csv')
    excluded={f'DROZY:{subject:02}' for subject in [3,5,8,10,14]}
    check('coverage_matrix_uses_development_people_only',not ({row['subject_id'] for row in coverage} & excluded))
    check('coverage_matrix_keeps_joint_dimensions_and_count_units',all(
        row['unit'] and row['head_pose'] and row['glasses'] and row['lighting'] and row['quality_flags']
        and int(row['count'])==len(json.loads(row['source_ids'])) for row in coverage))
    check('development_temporal_event_counts_reconcile',sum(int(row['count']) for row in coverage
        if row['unit']=='temporal_event' and row['expression']=='eye_closed')==40)
    check('development_O2_bin_counts_reconcile',sum(int(row['count']) for row in coverage
        if row['unit']=='observer_5s_bin' and row['expression']=='O2')==88)
    rows=table(out/'crop_review_data.csv')
    check('all_60_eye_input_crops_present',len(rows)==60 and all((out/row['input_file']).is_file() for row in rows))
    for session in manifest['sessions']:
        sid=session['id']
        key=next(row['source_key'] for row in selections if row['session_id']==sid)
        source=ROOT/f'data/DROZY/videos_i8/{key}.mp4'
        check(sid+'_source_video_hash_matches',file_hash(source)==session['source_hashes']['video'])
        check(sid+'_viewing_copy_hash_matches',file_hash(out/'review_bundle'/session['player_file'])==session['player_sha256'])
        mapping=read(out/f'review_bundle/dataset/{sid}.json')
        times=np.loadtxt(ROOT/f'data/DROZY/timestamps/{key}.txt',dtype=int)[:,-1]/1000
        check(sid+'_every_frame_has_the_correct_source_time',np.array_equal(times,np.array([row['source_seconds'] for row in mapping['frames']])))
        needed={int(row['decoded_id']) for row in rows if row['source_key']==key}
        decoded={}
        with av.open(str(source)) as video:
            for index,frame in enumerate(video.decode(video=0)):
                if index in needed:
                    decoded[index]=frame.to_ndarray(format='gray')
                if index>=max(needed):break
        for row in [row for row in rows if row['source_key']==key]:
            index=int(row['decoded_id'])
            assert float(row['source_seconds'])==times[index]
            x0,y0,x1,y1=json.loads(row['box_xyxy'])
            expected=cv2.resize(decoded[index][y0:y1,x0:x1],(32,16),interpolation=cv2.INTER_LINEAR)
            actual=np.asarray(Image.open(out/row['input_file']))
            assert np.array_equal(expected,actual)
            assert file_hash(out/row['input_file'])==row['input_sha256']
        check(sid+'_source_crops_and_actual_32x16_inputs_match_pixel_for_pixel',True)
    quality=read(out/'quality_review.json')
    check('DMD_existing_human_review_requirement_retained',quality['DMD_existing_readiness']['M3']['ready'] is False)
    check('new_human_review_and_training_not_claimed',not quality['independent_new_human_review_completed'] and not quality['training_ready'])
    provenance=read(out/'source_provenance.json')
    check('all_copied_source_hashes_match',all(file_hash(out/row['snapshot'])==row['sha256'] for row in provenance['sources']))
    with closing(sqlite3.connect((Path(receipt['source_project'])/'work/assisted_decisions.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        source_history=db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()
    check('review_source_history_unchanged',digest(source_history)==receipt['source_history_sha256'])
    with tempfile.TemporaryDirectory(prefix='plan03_observer_test_') as temporary:
        test_root=Path(temporary)
        app=Review(out/'review_bundle',out/'review_data.json',test_root/'work',test_root)
        scope_id=app.data['regions'][0]['id']
        for value,reason in [('', ''),('unknown','')]:
            try:
                app.save_observer_O(dict(scope_id=scope_id,value=value,unknown_reason=reason,revision=0))
                rejected=False
            except ValueError:
                rejected=True
            check('explicit_O_validation_'+('blank' if not value else 'unknown_without_reason'),rejected)
        record=app.save_observer_O(dict(scope_id=scope_id,value='O2',unknown_reason='',revision=0))
        check('single_5s_explicit_O2_saved_in_test_store',record['value']=='O2' and record['end']-record['start']==5)
        check('O_label_record_is_separate_from_eye_events',all(row['kind']=='observer_O' for row in app.read()[0]))
        updated=app.save_observer_O(dict(scope_id=scope_id,value='O1',unknown_reason='',revision=1))
        check('O_label_revision_history_preserved',updated['revision']==2 and len(app.read()[1])==2)
        export,_=app.export()
        check('explicit_O_labels_included_in_export',len(export['observer_O_records'])==1 and export['observer_O_records'][0]['value']=='O1')
    report=dict(status='pass',checks=results,check_count=len(results),new_human_labels_created=0,training_ready=False)
    atomic_json(out/'verification.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
