"""Receive append-only crop decisions with source identity and sample scope."""
import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from measure_features_05 import read, save, sha, csvsave, snapshot_database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snap = out/'source_snapshot'
    snap.mkdir()
    source = project/'review_work/quality_decisions.sqlite3'
    snapshot_database(source, snap/'quality_decisions.sqlite3')
    protected = {}
    for name in ['review_case_queue.json','readiness_by_task.json','WORKFLOW_STATUS.json',
                 'feature_contract.json','verification.json','summary.json']:
        shutil.copy2(project/name, snap/name)
        protected[str(project/name)] = sha(project/name)
    queue = read(snap/'review_case_queue.json')
    checks = []
    def check(name, condition):
        if not condition:
            raise ValueError(name)
        checks.append(dict(check=name, status='pass'))
    with closing(sqlite3.connect(snap/'quality_decisions.sqlite3')) as db:
        history = db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()
    records = {ident:json.loads(body) for seq,ident,revision,body in history}
    check('all_received_decisions_belong_to_the_queue',set(records)<={case['id'] for case in queue['cases']})
    registry, sample_rows = [], []
    gallery = read(project/'gallery_index.json')
    for case in queue['cases']:
        record = records.get(case['id'])
        if record is None:
            continue
        prefix = case['id']+'_'
        check(prefix+'source_hash_matches_decision',record['source_sha256']==case['source_sha256']==sha(case['video_path']))
        check(prefix+'crop_version_matches_decision',record['crop_version']==case['crop_version'])
        check(prefix+'review_scope_preserved',record['scope']==case['review_scope'])
        check(prefix+'explicit_human_quality_decision',record['reviewed_by']=='human_user' and record['value'] in ('usable','not_usable','uncertain'))
        check(prefix+'quality_did_not_create_eye_O_KSS_labels',record['frame_eye_labels_created'] is False and record['observer_O'] is None and record['self_reported_KSS'] is None)
        samples = [row for row in gallery if row['source_id']==case['source_id'] and row['file'] in case['images']]
        check(prefix+'three_sampled_frames_identified',len(samples)==3 and len({row['frame_index'] for row in samples})==3)
        images = [dict(path=str(project/name),sha256=sha(project/name)) for name in case['images']]
        registry.append(dict(case_id=case['id'], source_clip_id=case['source_id'], source_sha256=case['source_sha256'],
            crop_version=case['crop_version'], value=record['value'], original_note=record['note'],
            revision=record['revision'], reviewed_at=record['updated_at'], review_scope=record['scope'],
            reviewed_source_images=images, sampled_frame_indices=[row['frame_index'] for row in samples],
            source_groups=case['source_groups'], frame_eye_states=None, observer_O=None, self_reported_KSS=None,
            applies_to_other_clips=False, all_frame_crop_validation_complete=False))
        for sample in samples:
            sample_rows.append(dict(source_clip_id=case['source_id'], source_sha256=case['source_sha256'],
                frame_index=sample['frame_index'], source_seconds=sample['seconds'],
                crop_version=case['crop_version'], human_crop_quality=record['value'],
                quality_scope='displayed_eye_pair_input_sample', eye_state='', anatomical_side='unknown',
                source_decision_id=case['id'], source_revision=record['revision'], original_note=record['note']))
    counts = Counter(row['value'] for row in registry)
    missing = [case['id'] for case in queue['cases'] if case['id'] not in records]
    receipt = dict(received_at=datetime.now(timezone.utc).isoformat(),source_project=str(project),
        source_history_rows=len(history), history_sha256=hashlib.sha256(json.dumps(history,ensure_ascii=False).encode()).hexdigest(),
        queue_cases=len(queue['cases']),received_cases=len(registry),decisions=dict(counts),missing_cases=missing,
        original_records=list(records.values()), all_targeted_cases_saved=not missing,
        sampled_eye_input_pairs=len(sample_rows),additional_eye_state_labels=0,additional_O_labels=0,
        global_training_ready=False)
    save(out/'review_receipt.json',receipt)
    save(out/'crop_review_registry.json',dict(version='crop_review_registry_v1',records=registry,
        identity_fields=['source_sha256','crop_version','review_scope','reviewed_source_images'],
        review_transfer='only recorded clip hashes and sampled input frames'))
    csvsave(out/'reviewed_eye_input_samples.csv',sample_rows,
        ['source_clip_id','source_sha256','frame_index','source_seconds','crop_version','human_crop_quality',
         'quality_scope','eye_state','anatomical_side','source_decision_id','source_revision','original_note'])
    readiness = read(snap/'readiness_by_task.json')
    readiness['status'] = 'targeted_crop_review_received_validation_limits_remain'
    eye = readiness['synthetic_eye_supervision']
    eye.update(focused_crop_cases_pending=len(missing),focused_crop_cases_received=len(registry),
        focused_crop_cases_usable=counts['usable'],sampled_crop_input_pairs_received=len(sample_rows),
        crop_review_registry=str(out/'crop_review_registry.json'),
        scope='two existing clips, sampled input observability and source video review')
    readiness['true_plus_synthetic_comparison']['pending'] = [
        'eye-state/time supervision suited to training target',
        'crop review coverage for the specific samples selected for fitting',
        'source-connected subject split before fitting']
    save(out/'readiness_by_task.json',readiness)
    workflow = read(snap/'WORKFLOW_STATUS.json')
    workflow['plan05']['state']='targeted_crop_review_received_validation_limits_remain'
    workflow['current_review'].update(received=len(registry),usable=counts['usable'],pending=len(missing))
    workflow['next_action']='select the real labelled subset and finish target-specific synthetic eye-state labels before real-plus-synthetic fitting'
    save(out/'WORKFLOW_STATUS.json',workflow)
    save(out/'next_stage_handoff.json',dict(next_plan='06',started=False,
        real_measurement_directory=str(project),eye_quality_registry=str(out/'crop_review_registry.json'),
        usable_real_frame_pairs=54,real_accepted_eye_events=44,
        limitations=['5 independently reviewed closed real pairs in development comparison',
                     'event bounds originally machine-proposed and user-accepted',
                     'mouth/head behavior validation has limited labels'],
        synthetic_supervised_eye_fit_ready=False,
        source_split_evidence=str(project/'split_groups.json'),
        available_exploratory_input='real geometry with missingness and explicit observer O labels',
        O2_target='single five-second O2 counts',history_seconds=60,horizon_seconds=30,update_seconds=5))
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as db:
        latest_history = db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()
    check('source_history_prefix_preserved',latest_history[:len(history)]==history)
    check('protected_measurement_metadata_unchanged',all(sha(path)==value for path,value in protected.items()))
    check('two_quality_decisions_did_not_unlock_all_synthetic_training',not readiness['synthetic_eye_supervision']['available_for_training'])
    save(out/'verification.json',dict(status='pass',check_count=len(checks),checks=checks,source_label_writes=0))
    save(out/'source_links.json',dict(measurement_directory=str(project),features=str(project/'features_with_quality.csv'),
        features_sha256=sha(project/'features_with_quality.csv'),snapshot_database_sha256=sha(snap/'quality_decisions.sqlite3'),
        protected_files=protected))
    print(json.dumps(dict(output=str(out),received=len(registry),usable=counts['usable'],samples=len(sample_rows),checks=len(checks))))


if __name__=='__main__':
    main()
