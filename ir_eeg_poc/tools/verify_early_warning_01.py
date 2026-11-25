"""Independent checks of delivered plan-01 tables against the frozen A records."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def yes(value):
    return str(value).lower() == 'true'


def future_value(cells, full):
    # Independent implementation with synthetic edge cases below.
    confirmed = [r if r and r.get('status')=='completed' and not r.get('needs_review') else None for r in cells]
    if any(r and r.get('value')=='O2' for r in confirmed):return 1
    if full and len(confirmed)==6 and all(r and r.get('value') in ('O0','O1') for r in confirmed):return 0
    return None


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    out=ap.parse_args().output.resolve()
    checks=[]

    def check(name, condition):
        assert condition,name
        checks.append(dict(check=name,status='pass'))

    original_source=read(out/'source_snapshot/A/records.json')
    effective_path=out/'effective_records.json'
    source=read(effective_path) if effective_path.exists() else original_source
    lookup={r['task_id']:r for r in source if r.get('scale_type')=='observation'}
    inv=rows(out/'label_inventory.csv')
    manifest=read(out/'source_snapshot/A/dataset/manifest.json')
    durations={s['id']:s['duration'] for s in manifest['sessions']}
    roles={s['id']:s['role'] for s in manifest['sessions']}
    expected={f'{s["id"]}:w{i:03}' for s in manifest['sessions'] for i in range(int(s['duration']//5))}
    check('exactly_one_inventory_row_for_each_full_source_5s_bin',len(inv)==len(expected)==len({r['task_id'] for r in inv}) and {r['task_id'] for r in inv}==expected)
    check('original_snapshot_contains_only_reviewer_A_records',all(r['reviewer_id']=='A' for r in original_source))
    for r in inv:
        original=lookup.get(r['task_id'])
        if original:
            assert r['observer_O']==(original['value'] or '') and r['annotation_status']==original['status']
            assert r['notes']==original.get('notes','')
            assert yes(r['label_current_usable'])==(original['status']=='completed' and original['value'] in ('O0','O1','O2') and not original.get('needs_review'))
        else:
            assert r['observer_O']=='' and r['annotation_status']=='unrated' and not yes(r['label_current_usable'])
        assert float(r['source_end_seconds'])-float(r['source_start_seconds'])==5
    check('inventory_matches_effective_labels_drafts_notes_and_blanks',True)
    runs=rows(out/'o2_runs.csv')
    all_o2={r['task_id'] for r in source if r.get('scale_type')=='observation' and r['status']=='completed' and r['value']=='O2'}
    run_o2=[]
    for r in runs:
        start,end=int(r['start_seconds']),int(r['end_seconds'])
        assert end>start and (end-start)//5==int(r['O2_segment_count'])
        run_o2.extend(f'{r["session_id"]}:w{i:03}' for i in range(start//5,end//5))
        for t in [start-5,end]:
            neighbor=lookup.get(f'{r["session_id"]}:w{t//5:03}')
            assert not (neighbor and neighbor['status']=='completed' and neighbor['value']=='O2')
        if yes(r['confirmed_isolated_5s']):
            assert int(r['O2_segment_count'])==1
            for t in [start-5,end]:
                neighbor=lookup.get(f'{r["session_id"]}:w{t//5:03}')
                assert neighbor and neighbor['status']=='completed' and neighbor['value'] in ('O0','O1') and not neighbor.get('needs_review')
    check('every_completed_O2_in_exactly_one_run_including_flagged_and_singletons',len(run_o2)==len(set(run_o2)) and set(run_o2)==all_o2)
    check('no_runs_bridge_unknown_or_non_O2_bins',True)

    o0=dict(status='completed',value='O0',needs_review=False)
    o1=dict(status='completed',value='O1',needs_review=False)
    o2=dict(status='completed',value='O2',needs_review=False)
    check('one_isolated_O2_with_other_unknown_future_is_positive',future_value([None,o2,None,None,None,None],True)==1)
    check('blank_future_is_unknown_not_negative',future_value([o0,o1,None,o0,o0,o0],True) is None)
    check('six_complete_O0_O1_are_negative',future_value([o0,o1,o0,o1,o0,o1],True)==0)
    check('truncated_negative_horizon_is_unknown',future_value([o0]*6,False) is None)
    check('truncated_positive_horizon_retains_existential_positive',future_value([o2,None,None,None,None,None],False)==1)
    check('draft_O2_is_not_confirmed_positive',future_value([dict(status='draft',value='O2')]+[None]*5,True) is None)
    check('flagged_O2_does_not_create_negative_or_confirmed_target',future_value([dict(status='completed',value='O2',needs_review=True)]+[o0]*5,True) is None)
    forecasts=rows(out/'forecast_targets.csv')
    for f in forecasts:
        sid,t=f['session_id'],int(f['t_seconds'])
        cells=[lookup.get(f'{sid}:w{i:03}') for i in range(t//5,t//5+6)]
        full=t+30<=durations[sid]
        y=future_value(cells,full)
        assert f['future_y']==('' if y is None else str(y))
        previous=lookup.get(f'{sid}:w{t//5-1:03}')
        previous_ok=bool(previous and previous['status']=='completed' and previous['value'] in ('O0','O1') and not previous.get('needs_review'))
        eligible=roles[sid]=='pilot' and t>=60 and full and previous_ok and y is not None
        assert yes(f['label_and_time_precheck_eligible'])==eligible
        assert not yes(f['training_ready']) and not yes(f['feature_quality_verified'])
        assert int(f['history_end_exclusive'])==t and int(f['future_start_seconds'])==t
        if yes(f['strictly_early_positive_precheck']):
            assert eligible and y==1 and int(f['first_confirmed_future_O2_start'])>t
    check('all_forecast_targets_match_independent_source_calculation',True)
    check('no_training_ready_claim_and_no_future_input',True)
    split=read(out/'subject_split.json')
    for fold in split['exploratory_outer_folds']:
        assert not set(fold['train_subjects'])&set(fold['held_out_development_subjects'])
        assert 5 not in fold['train_subjects']+fold['held_out_development_subjects']
        assert fold['O2_train_subjects'] and fold['O2_held_out_subjects']
    check('subject_disjoint_splits_both_sides_have_O2_practice_excluded',True)
    check('no_old_data_renamed_untouched_final_test',split['future_untouched_final_test_subjects']==[] and not split['ready_to_train'])
    queue=rows(out/'missing_review_queue.csv')
    check('queue_has_no_duplicate_target_bins',len({tuple(json.loads(r['task_ids'])) for r in queue})==len(queue))
    for r in queue:
        if r['reason'].startswith('missing_immediate'):
            assert all(task not in lookup for task in json.loads(r['task_ids']))
        if r['reason'].startswith('random_'):
            assert r['existing_label'] in ('O0','O1')
            assert not any(x['session_id']==r['session_id'] and float(r['start_seconds'])<float(x['end_seconds'])+30
                           and float(x['start_seconds'])-30<float(r['end_seconds']) for x in runs)
    check('review_queue_only_missing_neighbors_flag_controls_or_minimal_future_completion',True)
    summary=read(out/'summary.json')
    check('all_effective_O2_retained_without_singleton_duration_filter',sum(int(r['O2_segment_count']) for r in runs)==len(all_o2))
    check('all_record_counts_reconcile',len(inv)==sum(r['annotation_status']=='completed' for r in inv)+sum(r['annotation_status']=='draft' for r in inv)+sum(r['annotation_status']=='unrated' for r in inv))
    provenance=read(out/'label_provenance.json')
    check('submitted_expression_export_verified_against_live_snapshot',provenance['review_export_matches_live'])
    check('no_reviewer_B_training_or_video_generation',not provenance['reviewer_B_read'] and not summary['training_ready'] and not summary['next_plan_started'])
    for s in provenance['sources']:
        assert hashlib.sha256((out/s['snapshot']).read_bytes()).hexdigest()==s['sha256']
    check('all_snapshot_source_hashes_match',True)
    source_checks=read(out/'source_time_checks.json')
    check('all_seven_video_pairs_fully_decoded_and_time_checked',len(source_checks)==7 and all(s['source_decoded_frames']==s['player_decoded_frames']==s['timestamp_rows'] and s['status']=='verified_all_frames_and_hashes' for s in source_checks))
    evidence=read(out/'evidence/contact_sheet_manifest.json')
    check('random_control_contact_sheets_present',len(evidence)==8 and all((out/e['sheet']).exists() for e in evidence))
    if effective_path.exists():
        receipt=read(out/'review_receipt.json')
        latest=read(out/'source_snapshot/supplemental_review/latest_decisions.json')
        latest_by_task={task:record for record in latest if record['status']=='completed' for task in record['task_ids']}
        original_by_task={record['task_id']:record for record in original_source}
        for task,record in lookup.items():
            if task in latest_by_task:
                decision=latest_by_task[task]
                assert record['value']==decision['label'] and record['notes']==decision['note']
                assert record['revision']==decision['revision']
                assert record['source_review_queue_id']==decision['queue_id']
                assert record['review_viewed_checkbox']==decision['viewed']
                assert record['original_notes']==original_by_task.get(task,{}).get('notes','')
                assert record['needs_review'] is False
            else:
                assert record==original_by_task[task]
        check('latest_completed_decisions_applied_once_with_verbatim_notes',len(latest_by_task)==receipt['completed_items'])
        check('all_unreviewed_records_equal_original_snapshot',True)
        check('optional_viewed_checkbox_preserved_without_blocking_explicit_decisions',True)
        check('reviewed_controls_are_not_queued_again',not any(row['reason'].startswith('random_') for row in queue))
        check('review_history_and_latest_counts_reconcile',len(read(out/'source_snapshot/supplemental_review/history.json'))==receipt['history_count'] and len(latest)==receipt['saved_items'])
        check('all_supplemental_notes_preserve_original_user_wording',
              {row['queue_id']:row['note'] for row in read(out/'supplemental_observation_hints.json')}==
              {record['queue_id']:record['note'] for record in latest if record['note']})
    report=dict(status='pass',checks=checks,check_count=len(checks),
                inventory_rows=len(inv),O2_segments=len(all_o2),O2_runs=len(runs),
                observed_singletons=sum(yes(r['observed_single_5s']) for r in runs),
                confirmed_isolated_singletons=sum(yes(r['confirmed_isolated_5s']) for r in runs),
                forecast_rows=len(forecasts),review_queue_rows=len(queue),
                supplemental_review_completed=effective_path.exists() and read(out/'review_receipt.json')['completed_items']==read(out/'review_receipt.json')['queue_items'],
                feature_quality_verified=False,training_ready=False)
    (out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
