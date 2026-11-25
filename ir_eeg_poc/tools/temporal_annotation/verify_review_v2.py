"""Exercise plan 02 through its HTTP endpoints using an isolated copy of the store."""
import argparse
import json
import sqlite3
import tempfile
import threading
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from core import atomic_json, digest
from note_normalization import normalize
from review_v2 import Review, review_handler


def database_rows(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        return db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    config = json.loads((project/'launch_config.json').read_text('utf-8'))
    original_rows = database_rows(project/'work/assisted_decisions.sqlite3')
    results = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        results.append(dict(check=name, status='pass'))

    with tempfile.TemporaryDirectory(prefix='plan02_verification_') as temporary:
        test_root = Path(temporary)
        work = test_root/'work'
        work.mkdir()
        with closing(sqlite3.connect((project/'work/assisted_decisions.sqlite3').as_uri()+'?mode=ro', uri=True)) as src:
            with closing(sqlite3.connect(work/'assisted_decisions.sqlite3')) as dst:
                src.backup(dst)
        app = Review(Path(config['bundle']), project/'review_data.json', work, test_root)
        http = ThreadingHTTPServer(('127.0.0.1', 0), review_handler(app))
        http.daemon_threads = True
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{http.server_port}'

        def request(path, payload=None, extra_headers=None):
            headers = {'X-App-Token':app.token, 'Content-Type':'application/json', **(extra_headers or {})}
            data = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload is not None else None
            req = Request(base+path, data=data, headers=headers)
            try:
                with urlopen(req, timeout=20) as response:
                    return response.status, response.read(), dict(response.headers)
            except HTTPError as error:
                return error.code, error.read(), dict(error.headers)

        def post(path, payload):
            status, raw, _ = request(path, payload)
            return status, json.loads(raw)

        try:
            records, initial_history = app.read()
            check('copied_store_preserves_all_155_history_rows', len(initial_history)==155 and database_rows(work/'assisted_decisions.sqlite3')==original_rows)
            check('88_existing_notes_and_40_confirmed_events_loaded', sum(r['kind']=='hint' for r in records)==88 and sum(r['status']=='confirmed' for r in records)==40)
            reference = json.loads((project/'evidence/semantic_reference.json').read_text('utf-8'))
            semantic_results = []
            for case in reference:
                scope = app.items.get(case['source_id'].removeprefix('hint:'), dict(session_id='fixture',start=0,end=5))
                interpreted = normalize(case['original_note'], scope, scope.get('type'), case['source_id'])
                pairs = {(row['event_type'],row['polarity']) for row in interpreted['assertions']}
                semantic_results.append(dict(source_id=case['source_id'], original_note=case['original_note'],
                                             expected=case['expected'], actual=sorted(pairs),
                                             passed=all(tuple(pair) in pairs for pair in case['expected'])))
            check('all_26_reviewed_language_cases_match_required_assertions', len(semantic_results)==26 and all(r['passed'] for r in semantic_results))
            atomic_json(project/'evidence/semantic_checks.json', dict(status='pass',
                        reference_author='assistant_review_of_user_text_and_plan_example', cases=semantic_results,
                        scope='required_assertions_on_25_real_note_cases_and_one_instruction_example'))

            initial_backup = app.backup()
            scope_id = 'after_plan01:Q001'
            note = '  Không gật, có nhắm mắt. Chưa chắc thời gian.  '
            status, saved = post('/api/hint', dict(scope_id=scope_id,note=note,revision=0))
            check('note_only_save_accepts_no_manual_boundaries_and_verbatim_spaces', status==200 and saved['note']==note and saved['kind']=='hint')
            pairs = {(a['event_type'],a['polarity']) for a in saved['normalized_interpretation']['assertions']}
            check('negation_and_multiple_behaviors_remain_independent', ('head_nod','denied') in pairs and ('eye_closed','affirmed') in pairs)
            check('saved_note_does_not_confirm_events_or_infer_O_KSS', sum(r['status']=='confirmed' for r in app.read()[0])==40 and not saved['normalized_interpretation']['observer_O_inferred'])
            status, _ = post('/api/hint', dict(scope_id=scope_id,note='stale',revision=0))
            check('stale_hint_revision_returns_409', status==409 and next(r for r in app.read()[0] if r['id']==saved['id'])['note']==note)
            decorated, _ = app.decorated_state()
            check('reload_retains_note_and_recomputes_interpretation', next(r for r in decorated if r['id']==saved['id'])['note']==note)
            selected_scope = app.items[scope_id]
            check('all_machine_candidates_are_bounded_to_scope_plus_3s', all(selected_scope['start']-3<=p['start']<p['end']<=selected_scope['end']+3 for p in saved['machine_proposals']))
            check('no_automatic_event_boundaries_in_text_interpretation', all(a['event_start_seconds'] is None and a['event_end_seconds'] is None for a in saved['normalized_interpretation']['assertions']))
            explicit_time = normalize('khoảng tầm 496s có chớp mắt, khoảng giây 507 có nhắm mắt', selected_scope)
            check('explicit_user_times_are_preserved_as_mentions', {row['seconds'] for row in explicit_time['user_time_mentions']}=={496,507})
            no_time = normalize('có 3 lần nhắm mắt, khoảng 2 lần chớp mắt', selected_scope)
            check('event_counts_are_not_converted_to_timestamps', no_time['user_time_mentions']==[])

            rejected = [r for r in records if r['kind']=='event' and r.get('type')=='head_nod' and r['status']=='rejected']
            for record in rejected:
                scope = app.items[record['id']]
                interpretation = normalize('có gật đầu', scope)
                assert not any(p['type']=='head_nod' for p in app.suggestions(scope, interpretation))
            check('all_18_rejected_head_nods_stay_suppressed_even_with_positive_text', len(rejected)==18)

            candidate = next(c for c in app.data['candidates'] if c['type']=='eye_closed' and not app.has_gap(c['session_id'],c['start'],c['end']))
            hint_id = 'hint:'+candidate['id']
            hint = next((r for r in app.read()[0] if r['id']==hint_id), None)
            status, hint = post('/api/hint', dict(scope_id=candidate['id'],note='Có nhắm mắt',revision=hint['revision'] if hint else 0))
            check('positive_note_finds_an_existing_source_image_proposal', status==200 and bool(hint['machine_proposals']))
            proposal = hint['machine_proposals'][0]
            existing = next((r for r in app.read()[0] if r['id']==proposal['id']), None)
            body = dict(scope_id=candidate['id'],hint_revision=hint['revision'],proposal_id=proposal['id'],revision=existing['revision'] if existing else 0,status='uncertain')
            status, uncertain = post('/api/proposal-decision', body)
            check('one_click_uncertain_uses_verified_source_frames', status==200 and uncertain['status']=='uncertain' and uncertain['side']=='unknown' and uncertain['start']==proposal['start'])
            body.update(revision=uncertain['revision'],status='confirmed')
            status, confirmed = post('/api/proposal-decision', body)
            check('one_click_confirmation_preserves_machine_boundary_provenance', status==200 and confirmed['boundary_source']=='machine_proposal_accepted_by_user' and confirmed['side']=='unknown')
            stale_proposal = dict(confirmed)
            app.save_hint(dict(scope_id=candidate['id'],note='Có nhắm mắt nhưng cần xem lại',revision=hint['revision']))
            try:
                app.write_proposal_record(stale_proposal, confirmed['revision'])
                stale_rejected = False
            except Exception as error:
                stale_rejected = type(error).__name__=='Conflict'
            check('event_write_atomically_rechecks_the_source_hint_revision', stale_rejected)
            hint = next(r for r in app.read()[0] if r['id']==hint_id)
            body['hint_revision'] = hint['revision']
            body.update(revision=confirmed['revision'],status='rejected')
            status, rejected_new = post('/api/proposal-decision', body)
            check('one_click_rejection_is_saved_and_hidden_from_future_proposals', status==200 and rejected_new['status']=='rejected' and not app.suggestions(app.items[candidate['id']],normalize('có nhắm mắt',candidate)))

            status, raw, _ = request('/api/export')
            export = json.loads(raw)
            check('export_contains_full_history_all_38_O_reviews_and_normalized_notes', status==200 and len(export['history'])>155 and len(export['supplemental_O_history'])==38 and export['normalized_notes']['source_note_count']==89)
            checksum = export.pop('checksum')
            check('export_checksum_is_verifiable', digest(export)==checksum)
            status, raw, headers = request('/media/S04.mp4',extra_headers={'Range':'bytes=0-31'})
            check('video_seek_HTTP_range_supported', status==206 and len(raw)==32 and headers.get('Content-Range','').startswith('bytes 0-31/'))
            status, _, _ = request('/api/hint',dict(scope_id=scope_id,note='bad token',revision=1),{'X-App-Token':'invalid'})
            check('cross_session_write_token_rejected', status==403)
            status, _, _ = request('/api/hint',dict(scope_id=scope_id,note='bad origin',revision=1),{'Origin':'https://example.invalid'})
            check('foreign_origin_write_rejected', status==403)

            preview = app.restore_preview(initial_backup)
            previous_history = app.read()[1]
            restore_result = app.restore(initial_backup,preview['current_history_hash'])
            after_records, after_history = app.read()
            check('restore_appends_history_and_preserves_every_prior_revision', after_history[:len(previous_history)]==previous_history and restore_result['restored_items']>0)
            check('restore_marks_new_note_cancelled_without_deleting_history', next(r for r in after_records if r['id']=='hint:'+scope_id)['status']=='cancelled')
            check('restore_returns_existing_approved_event_to_original_value', next(r for r in after_records if r['id']==candidate['id'])['status']==next(r for r in records if r['id']==candidate['id'])['status'])
            preview = app.restore_preview(initial_backup)
            app.save_hint(dict(scope_id=scope_id,note='Sửa sau khi xem trước',revision=next(r for r in after_records if r['id']=='hint:'+scope_id)['revision']))
            try:
                app.restore(initial_backup,preview['current_history_hash'])
                conflict = False
            except Exception as error:
                conflict = type(error).__name__=='Conflict'
            check('restore_detects_concurrent_change_after_preview', conflict)
            reopened = Review(Path(config['bundle']),project/'review_data.json',work,test_root)
            check('restart_preserves_current_records_and_complete_history', reopened.read()==app.read())
            check('main_user_review_store_untouched_by_tests', database_rows(project/'work/assisted_decisions.sqlite3')==original_rows)
        finally:
            http.shutdown()
            http.server_close()
            thread.join()

    report = dict(status='pass',checks=results,check_count=len(results),
                  test_store='temporary_copy', user_decisions_written=0)
    atomic_json(project/'evidence/functional_checks.json',report)
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
