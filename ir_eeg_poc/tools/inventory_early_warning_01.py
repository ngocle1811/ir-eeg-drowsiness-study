"""Kế hoạch 01: kiểm kê chỉ đọc, không học mô hình hay sửa nhãn nguồn."""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import random
import shutil
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path('D:/ChamnhanA/review_A')
DATA = ROOT / 'data/DROZY'
REVIEW = ROOT / 'outputs/assisted_review_20261108'
PREPARED = ROOT / 'outputs/temporal_annotation_20261104'
PLAN = ROOT / 'plans/20261110_canh_bao_som'


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', 'utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def csv_write(path, rows, fields=None):
    fields = fields or list(rows[0])
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})


def snapshot_db(source, dest):
    # backup() includes committed WAL transactions and produces one consistent view.
    with sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True) as src:
        with sqlite3.connect(dest) as dst:
            src.backup(dst)
    with sqlite3.connect(dest) as db:
        assert db.execute('pragma integrity_check').fetchone()[0] == 'ok'


def good(r):
    return bool(r and r.get('status') == 'completed' and r.get('value') in ('O0', 'O1', 'O2'))


def stable(r):
    return good(r) and not r.get('needs_review', False)


def overlap(a, b, c, d):
    return a < d and c < b


def apply_supplemental_review(project, out, original_records, copy_source, sources):
    """Resolve the explicit latest user decisions into a derived label table."""
    project = project.resolve()
    queue_path = copy_source(project / 'queue.csv', 'supplemental_review/queue.csv')
    manifest_path = copy_source(project / 'review_manifest.json', 'supplemental_review/review_manifest.json')
    review_manifest = read(manifest_path)
    queue_hash = sha(queue_path)
    assert queue_hash == review_manifest['queue_sha256']
    with queue_path.open(encoding='utf-8-sig', newline='') as file:
        queue = list(csv.DictReader(file))
    queue_by_id = {item['queue_id']: item for item in queue}
    assert len(queue_by_id) == len(queue)

    live_db = project / 'work/review_decisions.sqlite3'
    frozen_db = out / 'source_snapshot/supplemental_review/review_decisions.sqlite3'
    snapshot_db(live_db, frozen_db)
    with sqlite3.connect(frozen_db) as db:
        assert db.execute('SELECT queue_hash FROM identity').fetchone()[0] == queue_hash
        history_rows = db.execute('SELECT seq,queue_id,revision,body FROM history ORDER BY seq').fetchall()
    history = []
    latest = {}
    for sequence, queue_id, revision, body in history_rows:
        record = json.loads(body)
        assert record['queue_id'] == queue_id and record['revision'] == revision
        assert queue_id in queue_by_id and record['queue_sha256'] == queue_hash
        history.append(dict(sequence=sequence, record=record))
        latest[queue_id] = record
    sources.append(dict(source=str(live_db), snapshot=str(frozen_db.relative_to(out)),
                        sha256=sha(frozen_db), mode='sqlite_consistent_backup',
                        logical_history_sha256=digest(history_rows)))

    original_by_task = {record['task_id']: record for record in original_records}
    effective = {task: dict(record) for task, record in original_by_task.items()}
    changes = []
    notes = []
    for queue_id, decision in sorted(latest.items()):
        item = queue_by_id[queue_id]
        task_ids = json.loads(item['task_ids'])
        assert len(task_ids) == 1 and decision['task_ids'] == task_ids
        task_id = task_ids[0]
        assert decision['session_id'] == item['session_id']
        assert decision['source_key'] == item['source_key']
        assert decision['subject_id'] == int(item['subject_id'])
        assert (decision['start_seconds'], decision['end_seconds']) == (
            float(item['start_seconds']), float(item['end_seconds']))
        original = original_by_task.get(task_id)
        assert review_manifest['original_records'][queue_id] == original, f'Source A changed for {queue_id}'
        assert decision['original_observer_O'] == (original['value'] if original else None)
        if decision['note']:
            notes.append(dict(id=f'supplemental:{queue_hash}:{queue_id}:note',
                              queue_id=queue_id, task_id=task_id, session_id=item['session_id'],
                              start=decision['start_seconds'], end=decision['end_seconds'],
                              note=decision['note'], kind='hint', status='saved',
                              origin='user_supplemental_observation_hint',
                              updated_at=decision['updated_at'], revision=decision['revision']))
        if decision['status'] != 'completed':
            continue
        assert decision['label'] in ('O0', 'O1', 'O2', 'unknown')
        if decision['label'] == 'unknown':
            assert decision['unknown_reason'].strip() or decision['note'].strip()

        record = dict(original or {})
        record.update(
            id=f'supplemental:{queue_hash}:{queue_id}',
            task_id=task_id, session_id=item['session_id'], scale_type='observation',
            reviewer_id=decision['reviewer'], target_start=decision['start_seconds'],
            target_end=decision['end_seconds'], value=decision['label'], status='completed',
            notes=decision['note'], unknown_reason=decision['unknown_reason'],
            needs_review=False, revision=decision['revision'], updated_at=decision['updated_at'],
            forecast_training_eligible=False, future_exposure=None,
            annotation_source='supplemental_user_review', source_review_queue_id=queue_id,
            original_record_id=original['id'] if original else None,
            original_observer_O=original['value'] if original else None,
            original_notes=original.get('notes', '') if original else '',
            original_needs_review=original.get('needs_review', False) if original else False,
            physical_source_quality_verified=False,
            protocol_version=original.get('protocol_version', 'protocol_v0') if original else 'protocol_v0',
            sync_status='verified_video_timestamp_mapping',
            review_viewed_checkbox=decision['viewed'],
            future_exposure_status='not_logged_by_supplemental_interface')
        effective[task_id] = record
        change_kind = 'added' if original is None else 'changed' if original['value'] != decision['label'] else 'reaffirmed'
        changes.append(dict(queue_id=queue_id, task_id=task_id, session_id=item['session_id'],
                            source_key=item['source_key'], subject_id=int(item['subject_id']),
                            start_seconds=decision['start_seconds'], end_seconds=decision['end_seconds'],
                            previous_label=original['value'] if original else None,
                            reviewed_label=decision['label'], change_kind=change_kind,
                            previous_needs_review=original.get('needs_review', False) if original else False,
                            note=decision['note'], reviewed_revision=decision['revision'],
                            queue_reason=item['reason']))

    write(out / 'effective_records.json', list(effective.values()))
    write(out / 'source_snapshot/supplemental_review/history.json', history)
    write(out / 'source_snapshot/supplemental_review/latest_decisions.json', list(latest.values()))
    write(out / 'supplemental_observation_hints.json', notes)
    csv_write(out / 'review_changes.csv', changes)
    receipt = dict(
        project=str(project), source_database=str(live_db), queue_sha256=queue_hash,
        history_rows_sha256=digest(history_rows), history_count=len(history),
        queue_items=len(queue), saved_items=len(latest), completed_items=len(changes),
        note_only_items=sum(record['status'] != 'completed' for record in latest.values()),
        unknown_items=sum(change['reviewed_label'] == 'unknown' for change in changes),
        change_counts=dict(Counter(change['change_kind'] for change in changes)),
        decision_label_counts=dict(Counter(change['reviewed_label'] for change in changes)),
        original_record_count=len(original_records), effective_record_count=len(effective),
        original_records_sha256=digest(original_records), effective_records_sha256=digest(list(effective.values())),
        missing_queue_ids=sorted(set(queue_by_id) - set(latest)),
        original_store_write_operations=0,
        optional_viewed_checkbox_true_count=sum(record['viewed'] for record in latest.values()),
        completion_basis='explicit_completed_label_decision',
        label_priority='latest_completed_user_review_for_queued_task',
        physical_source_quality_verified=False)
    write(out / 'review_receipt.json', receipt)
    return effective, dict(receipt=receipt, queue=queue, latest=latest, changes=changes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--supplemental-review', type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snap = out / 'source_snapshot'
    snap.mkdir()
    now = datetime.now(timezone.utc)
    sources = []

    def copy(source, relative):
        source = Path(source).resolve()
        target = snap / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha(source)
        shutil.copy2(source, target)
        assert before == sha(target) == sha(source), f'Changed while copying: {source}'
        sources.append(dict(source=str(source), snapshot=str(target.relative_to(out)),
                            sha256=before, bytes=source.stat().st_size, mode='immutable_file_copy'))
        return target

    for source, name in [
        (BUNDLE/'dataset/manifest.json', 'A/dataset/manifest.json'),
        (BUNDLE/'reviewer.json', 'A/reviewer.json'),
        (BUNDLE/'dataset/protocol_v0.md', 'A/dataset/protocol_v0.md'),
        (PREPARED/'pilot_manifest_coordinator.json', 'coordinator_mapping.json'),
        (DATA/'KSS.txt', 'KSS.txt'),
        (REVIEW/'user_review_20261109/review_export.json', 'review_20261109/review_export.json'),
        (REVIEW/'user_review_20261109/receipt.json', 'review_20261109/receipt.json'),
        (REVIEW/'review_data.json', 'review_data.json'),
        (PLAN/'TASK_STATUS.csv', 'TASK_STATUS_before.csv'),
        (Path(__file__), 'inventory_script.py'),
    ]:
        copy(source, name)
    for name in ['AGENTS.md']:
        copy(ROOT.parent/name, name)
    for name in ['00_DOC_TRUOC.md', '01_NHAN_VA_MUC_TIEU.md', '11_HOP_DONG_NHAN_VA_DANH_GIA.md']:
        copy(PLAN/name, 'plan/'+name)

    dbpath = BUNDLE/'work/annotations.sqlite3'
    snapshot_db(dbpath, snap/'A/annotations.sqlite3')
    with sqlite3.connect(snap/'A/annotations.sqlite3') as db:
        records = [json.loads(b) for b, in db.execute('select body from records order by id')]
        meta = {k: json.loads(b) for k, b in db.execute('select key,body from meta')}
        history = [dict(zip(['seq','id','kind','previous','current','action','at'], row))
                   for row in db.execute('select seq,id,kind,previous,current,action,at from history order by seq')]
        submissions = [json.loads(b) for b, in db.execute('select body from submissions')]
    assert meta['identity']['reviewer_id'] == 'A'
    original_logical_hash = digest(records)
    sources.append(dict(source=str(dbpath), snapshot='source_snapshot/A/annotations.sqlite3',
                        sha256=sha(snap/'A/annotations.sqlite3'), mode='sqlite_consistent_backup',
                        logical_records_sha256=original_logical_hash))
    write(snap/'A/records.json', records)
    write(snap/'A/history.json', history)
    write(snap/'A/meta.json', meta)
    write(snap/'A/submissions.json', submissions)
    snapshot_db(REVIEW/'work/assisted_decisions.sqlite3', snap/'assisted_decisions.sqlite3')
    with sqlite3.connect(snap/'assisted_decisions.sqlite3') as db:
        latest = {json.loads(b)['id']: json.loads(b) for b, in db.execute('select body from history order by seq')}
    sources.append(dict(source=str(REVIEW/'work/assisted_decisions.sqlite3'),
                        snapshot='source_snapshot/assisted_decisions.sqlite3',
                        sha256=sha(snap/'assisted_decisions.sqlite3'), mode='sqlite_consistent_backup'))
    manifest = read(snap/'A/dataset/manifest.json')
    assert manifest['dataset_hash'] == meta['identity']['dataset_hash']
    assert digest({k:v for k,v in manifest.items() if k != 'dataset_hash'}) == manifest['dataset_hash']
    coord = read(snap/'coordinator_mapping.json')
    assert coord['public_manifest'] == manifest
    mapping = {r['session_id']: r for r in coord['private_selection']}
    ratings = [r for r in records if r.get('scale_type') == 'observation']
    assert len({r['task_id'] for r in ratings}) == len(ratings)
    by = {r['task_id']: r for r in ratings}
    supplemental = None
    if args.supplemental_review:
        by, supplemental = apply_supplemental_review(args.supplemental_review, out, ratings, copy, sources)
    review = read(snap/'review_20261109/review_export.json')
    assert digest({k:v for k,v in review.items() if k != 'checksum'}) == review['checksum']
    review_matches_live = all(latest.get(r['id']) == r for r in review['records'])
    assert review_matches_live and set(latest) == {r['id'] for r in review['records']}, 'Review export stale'
    kss = [[int(v) for v in line.split()] for line in (snap/'KSS.txt').read_text().splitlines() if line.strip()]
    maps, sessions = {}, {}
    for s in manifest['sessions']:
        sid = s['id']
        sessions[sid] = s
        copy(BUNDLE/f'dataset/{sid}.json', f'A/dataset/{sid}.json')
        maps[sid] = read(snap/f'A/dataset/{sid}.json')
        key = mapping[sid]['source_key']
        for folder in ['timestamps', 'interpIndices']:
            copy(DATA/f'{folder}/{key}.txt', f'DROZY/{folder}/{key}.txt')
        subject, visit = map(int, key.split('-'))
        assert subject == mapping[sid]['subject']
        assert kss[subject-1][visit-1] == mapping[sid]['kss_self_report']
    print('Snapshot A and reviewed expressions saved; verifying seven source/player pairs.', flush=True)

    def check_session(s):
        sid, key = s['id'], mapping[s['id']]['source_key']
        tm = maps[sid]
        frames = tm['frames']
        ts = [int(line.split()[-1])/1000 for line in (snap/f'DROZY/timestamps/{key}.txt').read_text().splitlines() if line.strip()]
        assert len(ts) == len(frames) and all(b>a for a,b in zip(ts,ts[1:]))
        assert [f['source_seconds'] for f in frames] == ts
        assert [f['decoded_id'] for f in frames] == list(range(len(frames)))
        assert [f['interp_index'] for f in frames] == list(range(1,len(frames)+1))
        assert s['duration'] == tm['duration'] == ts[-1]
        actual_hashes = {}
        for name, file in [('video', DATA/f'videos_i8/{key}.mp4'),
                           ('timestamps', DATA/f'timestamps/{key}.txt'),
                           ('interp_indices', DATA/f'interpIndices/{key}.txt')]:
            actual_hashes[name] = sha(file)
            assert actual_hashes[name] == s['source_hashes'][name], f'Hash mismatch: {file}'
        assert sha(snap/f'A/dataset/{sid}.json') == s['map_sha256']
        assert sha(BUNDLE/s['source_file']) == actual_hashes['video']
        assert sha(BUNDLE/s['player_file']) == s['player_sha256']
        ix = np.loadtxt(snap/f'DROZY/interpIndices/{key}.txt')
        refs = list(ix[:,0].astype(int)) + list(ix[ix[:,2] != 1,1].astype(int))
        assert min(refs) == 1 and max(refs) == len(ts)
        assert all(1<=v<=len(ts) for v in refs)
        source_n = player_n = 0
        source_err = player_err = 0.0
        with av.open(str(DATA/f'videos_i8/{key}.mp4')) as video:
            for i, f in enumerate(video.decode(video=0)):
                assert i < len(frames)
                source_err = max(source_err, abs(float(f.pts*f.time_base)-frames[i]['original_pts']))
                source_n += 1
        with av.open(str(BUNDLE/s['player_file'])) as video:
            for i, f in enumerate(video.decode(video=0)):
                assert i < len(frames)
                player_err = max(player_err, abs(float(f.pts*f.time_base)-frames[i]['player_pts']))
                player_n += 1
        assert source_n == player_n == len(ts) and source_err < 1e-6 and player_err <= .001001
        assert max(abs(f['player_pts']-round(t-ts[0],3)) for f,t in zip(frames,ts)) < 1e-6
        recalculated_gaps = [(a,b) for a,b in zip(ts,ts[1:]) if b-a > tm['median_source_interval']*1.5]
        assert recalculated_gaps == [(g['start'],g['end']) for g in tm['missing_ranges']]
        result = dict(session_id=sid, source_key=key, subject_id=mapping[sid]['subject'],
                      source_file=str((DATA/f'videos_i8/{key}.mp4').resolve()),
                      player_file=str(BUNDLE/s['player_file']),
                      source_sha256=actual_hashes['video'], player_sha256=s['player_sha256'],
                      timestamps_sha256=actual_hashes['timestamps'], indices_sha256=actual_hashes['interp_indices'],
                      map_sha256=s['map_sha256'], source_decoded_frames=source_n, player_decoded_frames=player_n,
                      timestamp_rows=len(ts), max_source_pts_error_seconds=source_err,
                      max_player_pts_error_seconds=player_err, duration_source_seconds=ts[-1],
                      duration_encoded_last_pts_seconds=frames[-1]['original_pts'],
                      leading_unobserved_seconds=ts[0], gap_count=len(recalculated_gaps),
                      max_gap_seconds=max((b-a for a,b in recalculated_gaps),default=0),
                      gap_interval_total_seconds=sum(b-a for a,b in recalculated_gaps),
                      status='verified_all_frames_and_hashes', eeg_sync_reverified=False)
        print(f'{sid} {key}: {source_n} source + {player_n} player frames verified.', flush=True)
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        checks = list(executor.map(check_session, manifest['sessions']))
    csv_write(out/'source_time_checks.csv', checks)
    write(out/'source_time_checks.json', checks)

    # Metadata-only list for sources outside the seven handed-over sessions.
    source_catalog = []
    selected_keys = {m['source_key']: sid for sid,m in mapping.items()}
    for video in sorted((DATA/'videos_i8').glob('*.mp4'), key=lambda p: tuple(map(int,p.stem.split('-')))):
        subject, visit = map(int,video.stem.split('-'))
        source_catalog.append(dict(subject_id=subject, source_key=video.stem,
                                   session_id=selected_keys.get(video.stem,''),
                                   handed_over_O_scope=video.stem in selected_keys,
                                   self_reported_KSS=kss[subject-1][visit-1] or None,
                                   KSS_measurement_time='session_level_exact_time_not_supplied',
                                   video_file=str(video.resolve()), video_bytes=video.stat().st_size,
                                   observation_labels_elsewhere='not_read_or_assumed',
                                   scope='development_previously_used_not_new_final_test'))
    csv_write(out/'source_catalog.csv', source_catalog)

    inventory, tails, expression_links, hints, kss_links = [], [], [], [], []
    for s in manifest['sessions']:
        sid, tm, m = s['id'], maps[s['id']], mapping[s['id']]
        times = [f['source_seconds'] for f in tm['frames']]
        for i in range(math.floor(s['duration']/5)):
            a,b = i*5,(i+1)*5
            task = f'{sid}:w{i:03}'
            r = by.get(task)
            if r:
                assert r['session_id']==sid
                assert r['reviewer_id'] in ('A', 'user_of_plan01_review_interface')
                assert (r['target_start'],r['target_end']) == (a,b)
                assert r['value'] in ('O0','O1','O2', 'unknown', None)
                assert r['status'] in ('draft','completed')
            events = [e for e in review['records'] if e['kind']=='event'
                      and e['session_id']==sid and overlap(a,b,e.get('start', e.get('proposed_start')),
                                                          e.get('end', e.get('proposed_end')))]
            rhints = [h for h in review['observation_hints'] if h['session_id']==sid
                      and overlap(a,b,h['start'],h['end'])]
            gaps = [g for g in tm['missing_ranges'] if overlap(a,b,g['start'],g['end'])]
            first, stop = bisect.bisect_left(times,a), bisect.bisect_left(times,b)
            inventory.append(dict(task_id=task,subject_id=m['subject'],session_id=sid,source_key=m['source_key'],
                role=s['role'],source_start_seconds=a,source_end_seconds=b,
                observer_O=r['value'] if r else None,annotation_status=r['status'] if r else 'unrated',
                reviewer_id=r['reviewer_id'] if r else None,record_id=r['id'] if r else None,
                revision=r['revision'] if r else None,needs_review=r.get('needs_review',False) if r else False,
                notes=r.get('notes','') if r else '',future_exposure=r.get('future_exposure') if r else None,
                annotation_source=r.get('annotation_source', 'original_A') if r else 'unrated',
                source_review_queue_id=r.get('source_review_queue_id') if r else None,
                original_observer_O=r.get('original_observer_O', r.get('value')) if r else None,
                original_notes=r.get('original_notes', r.get('notes', '')) if r else '',
                original_needs_review=r.get('original_needs_review', r.get('needs_review', False)) if r else False,
                original_forecast_training_eligible=r.get('forecast_training_eligible') if r else None,
                label_current_usable=stable(r),
                source_clock='PVT_elapsedtime_ms/1000',time_map_version=tm['time_map_version'],
                time_map_file=f'source_snapshot/A/dataset/{sid}.json',
                first_decoded_frame=first,last_decoded_frame=stop-1 if stop>first else None,
                source_frames_in_interval=stop-first,source_gap_count=len(gaps),
                max_source_gap_seconds=max((g['duration'] for g in gaps),default=0),
                leading_unobserved_overlap_seconds=max(0,min(b,times[0])-a),
                expression_record_ids=[e['id'] for e in events],observation_hint_ids=[h['id'] for h in rhints],
                KSS_link_id=f'KSS:{m["source_key"]}',
                source_video=str((DATA/f'videos_i8/{m["source_key"]}.mp4').resolve()),
                player_video=str(BUNDLE/s['player_file']),
                player_start_seconds=max(0,a-times[0]),player_end_seconds=b-times[0]))
        tails.append(dict(session_id=sid,source_key=m['source_key'],subject_id=m['subject'],
                          start_seconds=math.floor(s['duration']/5)*5,end_seconds=s['duration'],
                          label=None,status='partial_tail_not_standard_5s_target'))
        kss_links.append(dict(id=f'KSS:{m["source_key"]}',subject_id=m['subject'],session_id=sid,
                              source_key=m['source_key'],self_reported_KSS=m['kss_self_report'],
                              source_file='source_snapshot/KSS.txt',row_1_based=m['subject'],
                              column_1_based=int(m['source_key'].split('-')[1]),
                              measurement_scope='session',measurement_time_seconds=None,
                              per_5s_label=False,inferred_from_video=False))
    assert set(by) <= {r['task_id'] for r in inventory}
    csv_write(out/'label_inventory.csv',inventory)
    csv_write(out/'edge_intervals.csv',tails)
    write(out/'self_reported_KSS.json',kss_links)
    write(out/'expression_labels.json',[r for r in review['records'] if r['kind']=='event'])
    write(out/'observation_hints.json',review['observation_hints'])
    write(out/'expression_coverage.json',review['coverage'])

    forecasts, runs, queue = [], [], []
    for s in manifest['sessions']:
        sid, m, tm = s['id'], mapping[s['id']], maps[s['id']]
        local = {r['source_start_seconds']//5:r for r in inventory if r['session_id']==sid}
        rr = {i:by.get(f'{sid}:w{i:03}') for i in range(len(local))}
        n = len(local)
        o2 = [i for i,r in rr.items() if good(r) and r['value']=='O2']
        groups = []
        for i in o2:
            if groups and groups[-1][-1]+1==i:
                groups[-1].append(i)
            else:
                groups.append([i])
        for i in range(n+1):
            t=i*5
            prev=rr.get(i-1)
            future=[rr.get(j) for j in range(i,i+6)]
            positive=[(i+j)*5 for j,r in enumerate(future) if stable(r) and r['value']=='O2']
            horizon_full=t+30<=s['duration']
            y=1 if positive else 0 if horizon_full and all(stable(r) and r['value'] in ('O0','O1') for r in future) else None
            prev_non_o2=stable(prev) and prev['value'] in ('O0','O1')
            eligible=bool(t>=60 and horizon_full and prev_non_o2 and y is not None and s['role']=='pilot')
            first_o2=min(positive) if positive else None
            reasons=[]
            if t<60:reasons.append('insufficient_60s_history')
            if not horizon_full:reasons.append('incomplete_30s_future_at_video_end')
            if not prev_non_o2:reasons.append('preceding_5s_not_confirmed_O0_O1')
            if y is None:reasons.append('future_unknown_or_flagged_no_confirmed_positive')
            if s['role']!='pilot':reasons.append('practice_excluded')
            if first_o2==t:reasons.append('O2_at_t_zero_lead_not_early_warning')
            missing_future=[f'{sid}:w{j:03}' for j in range(i,i+6) if j<n and not stable(rr.get(j))]
            forecasts.append(dict(subject_id=m['subject'],session_id=sid,source_key=m['source_key'],role=s['role'],
                t_seconds=t,history_start_seconds=t-60,history_end_exclusive=t,
                future_start_seconds=t,future_end_exclusive=t+30,
                preceding_observer_O=prev['value'] if good(prev) else None,
                future_y=y,first_confirmed_future_O2_start=first_o2,
                first_O2_nominal_lead_seconds=first_o2-t if positive else None,
                full_horizon_available=horizon_full,history_duration_available=t>=60,
                future_all_six_labels_complete=all(stable(r) for r in future),
                future_unknown_or_flagged_tasks=missing_future,
                label_and_time_precheck_eligible=eligible,
                strictly_early_positive_precheck=eligible and y==1 and first_o2>t,
                history_source_gap_count=sum(overlap(t-60,t,g['start'],g['end']) for g in tm['missing_ranges']),
                history_max_source_gap_seconds=max((g['duration'] for g in tm['missing_ranges'] if overlap(t-60,t,g['start'],g['end'])),default=0),
                feature_quality_verified=False,training_ready=False,reasons=reasons))
        for number, indices in enumerate(groups,1):
            a,b=indices[0]*5,(indices[-1]+1)*5
            before,after=rr.get(indices[0]-1),rr.get(indices[-1]+1)
            left_known=stable(before) and before['value'] in ('O0','O1')
            right_known=stable(after) and after['value'] in ('O0','O1')
            opportunities=[f for f in forecasts if f['session_id']==sid and f['strictly_early_positive_precheck']
                           and f['first_confirmed_future_O2_start']==a]
            opportunities_definite=[f for f in opportunities if left_known]
            run_id=f'{sid}:run{number:02}'
            runs.append(dict(run_id=run_id,subject_id=m['subject'],session_id=sid,source_key=m['source_key'],
                start_seconds=a,end_seconds=b,O2_segment_count=len(indices),duration_seconds=b-a,
                observed_single_5s=len(indices)==1,
                confirmed_isolated_5s=len(indices)==1 and left_known and right_known,
                previous_O=before['value'] if good(before) else None,next_O=after['value'] if good(after) else None,
                onset_observed=left_known,end_observed=right_known,
                left_censored_or_unknown=not left_known,right_censored_or_unknown=not right_known,
                flagged_tasks=[f'{sid}:w{i:03}' for i in indices if rr[i].get('needs_review')],
                positive_history_time_candidates=[f['t_seconds'] for f in opportunities],
                confirmed_onset_early_opportunities=[f['t_seconds'] for f in opportunities_definite],
                has_confirmed_onset_early_opportunity=bool(opportunities_definite),
                incomplete_horizon_near_end=a+5>s['duration']-30,
                source_gaps_in_run=sum(overlap(a,b,g['start'],g['end']) for g in tm['missing_ranges']),
                eligibility_scope='labels_and_time_only_feature_quality_pending'))
        # Only missing immediate neighbors are necessary to resolve fragmented runs/boundaries.
        wanted={}
        for run in [r for r in runs if r['session_id']==sid]:
            for t in [run['start_seconds']-5,run['end_seconds']]:
                if 0<=t<n*5 and not stable(rr.get(t//5)):
                    wanted.setdefault(t,[]).append(run['run_id'])
        for t,related in sorted(wanted.items()):
            queue.append(dict(priority=1,session_id=sid,source_key=m['source_key'],subject_id=m['subject'],
                start_seconds=t,end_seconds=t+5,task_ids=[f'{sid}:w{t//5:03}'],related_run_ids=related,
                reason='missing_immediate_O2_neighbor_resolve_onset_or_singleton',
                requested_decision='Chỉ chấm O cho đoạn trống 5 giây; có thể chọn chưa xác định và ghi lý do.',
                existing_label=rr.get(t//5,{}).get('value') if rr.get(t//5) else None,
                queue_status='pending_user_review',source_time_clock='PVT_elapsed_seconds',
                context_start_seconds=max(0,t-10),context_end_seconds=min(s['duration'],t+15),
                player_file=str(BUNDLE/s['player_file']),player_start_seconds=max(0,t-tm['frames'][0]['source_seconds'])))
        for i,r in rr.items():
            if r and r.get('needs_review'):
                queue.append(dict(priority=1,session_id=sid,source_key=m['source_key'],subject_id=m['subject'],
                    start_seconds=i*5,end_seconds=(i+1)*5,task_ids=[r['task_id']],related_run_ids=[],
                    reason='existing_user_flag_source_quality',
                    requested_decision='Xem lại đoạn đã gắn cờ giật; giữ O2 hoặc chưa xác định. Không nội suy phần thiếu ảnh.',
                    existing_label=r['value'],queue_status='pending_user_review',source_time_clock='PVT_elapsed_seconds',
                    context_start_seconds=max(0,i*5-10),context_end_seconds=min(s['duration'],i*5+15),
                    player_file=str(BUNDLE/s['player_file']),player_start_seconds=max(0,i*5-tm['frames'][0]['source_seconds'])))
    csv_write(out/'forecast_targets.csv',forecasts)
    csv_write(out/'o2_runs.csv',runs)
    csv_write(out/'current_O_targets.csv',[dict(task_id=r['task_id'],subject_id=r['subject_id'],
        session_id=r['session_id'],source_start_seconds=r['source_start_seconds'],source_end_seconds=r['source_end_seconds'],
        observer_O=r['observer_O'],annotation_status=r['annotation_status'],needs_review=r['needs_review'],
        label_precheck_usable=r['label_current_usable'],training_ready=False) for r in inventory])

    # Freeze subject groups before any random sample selection.
    exploratory_folds=[
        dict(id='hold_person_1',train_subjects=[2,4,6],held_out_development_subjects=[1],
             O2_train_subjects=[4],O2_held_out_subjects=[1]),
        dict(id='hold_person_4',train_subjects=[1,2,6],held_out_development_subjects=[4],
             O2_train_subjects=[1],O2_held_out_subjects=[4])]
    for fold in exploratory_folds:
        assert not set(fold['train_subjects']) & set(fold['held_out_development_subjects'])
    # Complete only one minimal negative-future candidate for an otherwise uncovered person.
    # Outcomes remain unknown until the user grades these cells; O2 remains possible.
    for sid,s in sessions.items():
        if s['role']!='pilot':continue
        if any(f['session_id']==sid and f['label_and_time_precheck_eligible'] for f in forecasts):continue
        options=[]
        for i in range(12, math.floor((s['duration']-30)/5)+1):
            previous=by.get(f'{sid}:w{i-1:03}')
            if not stable(previous) or previous['value'] not in ('O0','O1'):continue
            future=[by.get(f'{sid}:w{j:03}') for j in range(i,i+6)]
            if any(stable(r) and r['value']=='O2' for r in future):continue
            missing=[j*5 for j,r in zip(range(i,i+6),future) if not stable(r)]
            if missing:options.append((len(missing),max(missing)-min(missing),i*5,missing))
        if options:
            _,_,candidate_t,missing=min(options)
            for t in missing:
                queue.append(dict(priority=3,session_id=sid,source_key=mapping[sid]['source_key'],subject_id=mapping[sid]['subject'],
                    start_seconds=t,end_seconds=t+5,task_ids=[f'{sid}:w{t//5:03}'],related_run_ids=[],
                    reason=f'minimal_future_completion_uncovered_person_candidate_t{candidate_t}',
                    requested_decision='Chấm riêng ô trống để có một khoảng tương lai 30 giây đủ nhãn; chưa biết sẽ là O0/O1 hay O2.',
                    existing_label=by.get(f'{sid}:w{t//5:03}',{}).get('value'),queue_status='pending_user_review',
                    source_time_clock='PVT_elapsed_seconds',context_start_seconds=max(0,t-10),context_end_seconds=min(s['duration'],t+15),
                    player_file=str(BUNDLE/s['player_file']),player_start_seconds=max(0,t-maps[sid]['frames'][0]['source_seconds'])))

    # Seeded random spot check, by person and O class, outside O2 ±30s regions.
    rng=random.Random(20261110)
    controls=[]
    if supplemental:
        control_tasks = {
            json.loads(item['task_ids'])[0]
            for item in supplemental['queue'] if item['reason'].startswith('random_')
        }
        controls = [row for row in inventory if row['task_id'] in control_tasks]
    control_subjects = [] if supplemental else sorted({m['subject'] for m in mapping.values() if m['role']=='pilot'})
    for subject in control_subjects:
        for label in ['O0','O1']:
            eligible=sorted([r for r in inventory if r['subject_id']==subject and r['role']=='pilot'
                and r['observer_O']==label and r['label_current_usable']
                and not any(run['session_id']==r['session_id'] and overlap(r['source_start_seconds'],r['source_end_seconds'],
                    run['start_seconds']-30,run['end_seconds']+30) for run in runs)],key=lambda r:r['task_id'])
            if not eligible:continue
            r=rng.choice(eligible)
            controls.append(r)
            queue.append(dict(priority=2,session_id=r['session_id'],source_key=r['source_key'],subject_id=subject,
                start_seconds=r['source_start_seconds'],end_seconds=r['source_end_seconds'],task_ids=[r['task_id']],related_run_ids=[],
                reason=f'random_{label}_control_outside_O2_30s_seed_20261110',
                requested_decision='Duyệt giữ nhãn cũ hay nghi bỏ sót O2; chỉ cần nhận xét đoạn, không đặt mốc từng khung.',
                existing_label=label,queue_status='pending_user_review',source_time_clock='PVT_elapsed_seconds',
                context_start_seconds=max(0,r['source_start_seconds']-10),context_end_seconds=r['source_end_seconds']+10,
                player_file=r['player_video'],player_start_seconds=r['player_start_seconds']))
    queue.sort(key=lambda r:(r['priority'],r['subject_id'],r['session_id'],r['start_seconds']))
    for i,r in enumerate(queue,1):r['queue_id']=f'Q{i:03}'
    csv_write(out/'missing_review_queue.csv',queue)
    # Contact sheets sample the exact decoded source frames, not nominal FPS.
    evidence=out/'evidence';evidence.mkdir()
    contact_manifest=[]
    for page in range(math.ceil(len(controls)/4)):
        rows=controls[page*4:(page+1)*4]
        sheet=Image.new('RGB',(5*260,len(rows)*220),'#151923')
        draw=ImageDraw.Draw(sheet)
        for row_index,r in enumerate(rows):
            sid=r['session_id'];times=[f['source_seconds'] for f in maps[sid]['frames']]
            requested=[r['source_start_seconds']+x for x in [.5,1.5,2.5,3.5,4.5]]
            ids=[min(bisect.bisect_left(times,t),len(times)-1) for t in requested]
            found={}
            with av.open(r['source_video']) as video:
                for j,frame in enumerate(video.decode(video=0)):
                    if j in ids:found[j]=frame.to_image()
                    if j>=max(ids):break
            for col,j in enumerate(ids):
                im=found[j];im.thumbnail((256,184))
                sheet.paste(im,(col*260,row_index*220+30))
                draw.text((col*260+4,row_index*220+10),f'{r["task_id"]} {r["observer_O"]} t={times[j]:.3f}s',fill='white')
            contact_manifest.append(dict(task_id=r['task_id'],decoded_ids=ids,source_seconds=[times[j] for j in ids],
                                         sheet=f'evidence/O0_O1_controls_{page+1}.jpg',
                                         review_scope='five_still_frames_only_no_automatic_relabel',
                                         user_review_pending=not bool(supplemental)))
        sheet.save(evidence/f'O0_O1_controls_{page+1}.jpg',quality=92)
    write(evidence/'contact_sheet_manifest.json',contact_manifest)

    summaries=[]
    for sid,s in sessions.items():
        inv=[r for r in inventory if r['session_id']==sid]
        counts=Counter(r['observer_O'] for r in inv if r['annotation_status']=='completed')
        fr=[r for r in forecasts if r['session_id']==sid]
        run=[r for r in runs if r['session_id']==sid]
        summaries.append(dict(subject_id=mapping[sid]['subject'],session_id=sid,source_key=mapping[sid]['source_key'],
            role=s['role'],total_5s_segments=len(inv),completed=sum(r['annotation_status']=='completed' for r in inv),
            draft=sum(r['annotation_status']=='draft' for r in inv),unrated=sum(r['annotation_status']=='unrated' for r in inv),
            O0=counts['O0'],O1=counts['O1'],O2=counts['O2'],
            observed_O2_runs=len(run),observed_single_5s_runs=sum(r['observed_single_5s'] for r in run),
            confirmed_isolated_5s_runs=sum(r['confirmed_isolated_5s'] for r in run),
            confirmed_onsets=sum(r['onset_observed'] for r in run),
            O2_runs_with_early_opportunity=sum(r['has_confirmed_onset_early_opportunity'] for r in run),
            forecast_y1_precheck=sum(r['label_and_time_precheck_eligible'] and r['future_y']==1 for r in fr),
            forecast_y0_precheck=sum(r['label_and_time_precheck_eligible'] and r['future_y']==0 for r in fr),
            strictly_early_positive_precheck=sum(r['strictly_early_positive_precheck'] for r in fr)))
    csv_write(out/'counts_by_session.csv',summaries)
    subjects=[]
    numeric=[k for k in summaries[0] if k not in ['subject_id','session_id','source_key','role']]
    for subject in sorted({s['subject_id'] for s in summaries}):
        ss=[s for s in summaries if s['subject_id']==subject]
        subjects.append(dict(subject_id=subject,roles=sorted({s['role'] for s in ss}),
                             sessions=[s['session_id'] for s in ss],**{k:sum(s[k] for s in ss) for k in numeric}))
    csv_write(out/'counts_by_subject.csv',subjects)
    pilot=[s for s in summaries if s['role']=='pilot']
    totals={k:sum(s[k] for s in pilot) for k in numeric}
    summary=dict(created_at_utc=now.isoformat(),created_at_local=now.astimezone(timezone(timedelta(hours=7))).isoformat(),
        source_video_subjects=len({r['subject_id'] for r in source_catalog}),source_video_sessions=len(source_catalog),
        handed_over_subjects=len(subjects),handed_over_sessions=len(summaries),
        pilot_subjects=len({s['subject_id'] for s in pilot}),pilot_sessions=len(pilot),
        practice_subjects=[5],pilot_totals=totals,all_completed_ratings=sum(s['completed'] for s in summaries),
        all_unrated=sum(s['unrated'] for s in summaries),all_draft=sum(s['draft'] for s in summaries),
        O2_subjects=sorted({r['subject_id'] for r in runs}),O2_sessions=sorted({r['session_id'] for r in runs}),
        review_queue_items=len(queue),review_queue_target_seconds=sum(r['end_seconds']-r['start_seconds'] for r in queue),
        missing_O2_neighbor_items=sum('missing_immediate' in r['reason'] for r in queue),
        flagged_review_items=sum(r['reason']=='existing_user_flag_source_quality' for r in queue),
        random_control_items=sum(r['reason'].startswith('random_') for r in queue),
        reviewed_random_control_items=len(controls) if supplemental else 0,
        minimal_future_completion_items=sum(r['priority']==3 for r in queue),training_ready=False,
        inventory_status='complete_with_documented_data_gaps',next_plan_started=False)
    if supplemental:
        summary['supplemental_review'] = supplemental['receipt']
    write(out/'summary.json',summary)
    split=dict(split_unit='real_subject_and_all_derivatives',purpose='exploratory_development_only',
        split_created_before_sampling=True,practice_excluded_subjects=[5],
        subject_groups={str(subj):[m['source_key'] for m in mapping.values() if m['subject']==subj] for subj in [1,2,4,5,6]},
        exploratory_outer_folds=exploratory_folds,
        separate_validation_subjects_with_O2=[],future_untouched_final_test_subjects=[],
        additional_O2_subjects_minimum_for_three_nonoverlapping_positive_groups=1,
        minimum_is_structural_not_statistical_sample_size=True,
        missing_people='Cần người có O2 thứ ba; chưa biết ai sẽ có O2. Người 2 và 6 chưa có O2 được xác nhận; không gán trước.',
        final_test='DROZY đã dùng phát triển; cần người/bộ thu mới chưa dùng chọn mô hình, ngưỡng hoặc gợi ý.',
        all_raw_sessions_and_derived_eye_frames_of_same_person_follow_group=True,
        ready_to_train=False,reason='Chỉ hai người O2; cần duyệt biên/chất lượng, kiểm đặc trưng và quy trình chọn ngưỡng độc lập.')
    if supplemental:
        split['reason'] = 'Có hai người mang O2. Cần kiểm chất lượng đặc trưng camera và xác lập cách chọn ngưỡng theo người cho phép thử thăm dò.'
    # Assert subject-group boundaries before using seeded controls (no model or dataset is cut here).
    for fold in split['exploratory_outer_folds']:
        assert not set(fold['train_subjects']) & set(fold['held_out_development_subjects'])
        assert fold['O2_train_subjects'] and fold['O2_held_out_subjects']
    write(out/'subject_split.json',split)
    contract=dict(version='early_warning_01_v1',status='exploratory_design_not_measured_performance',
        current_O_target=dict(unit='one_completed_5s_segment',classes=['O0','O1','O2'],
                              blank='unknown_not_O0',draft='excluded',flagged='retained_inventory_excluded_precheck'),
        forecast_target=dict(history_seconds=60,horizon_seconds=30,update_seconds=5,
            input_interval='[t-60,t)',future_label_segment_starts='[t,t+30)',
            input_must_not_use_future_frames_EEG_or_labels=True,
            positive='Any confirmed completed unflagged O2 in future; one 5s O2 suffices, no consecutive requirement.',
            negative='Full 30s horizon and all six completed unflagged labels O0/O1.',
            unknown='Otherwise null; never turn a blank or draft into O0 or negative.',
            previous_segment='[t-5,t) must be completed unflagged O0/O1 for transition scoring.',
            O2_at_t='y=1 but lead=0; detection at onset, not an early warning.',
            already_O2='Exclude transition forecast; report current detection separately.',
            source_or_horizon_edges='Retain full inventory; mark incomplete history/future and uncertain onset separately.',
            positive_with_partial_horizon='Known existential positive retained, excluded full-horizon main precheck.',
            label_and_time_precheck='Not training permission; visual quality/features and protocol review remain.',
            missing_O_labels_in_history='O labels across all 60s are not required as input; source camera history and valid preceding state are required.',
            uncertain_5s_onset='A bin boundary is a nominal time, not a frame-exact biological onset; within-bin onset uncertainty up to 5s.',
            lead_uncertainty='For nominal run start s, true within-bin onset lies in [s,s+5); lead lies in [s-t,s+5-t), assuming previous bin confirms non-O2.'),
        event_counting=dict(adjacent_completed_O2_only=True,bridge_unknown=False,
            minimum_O2_segments=1,single_5s_target_always_retained=True,
            singleton_report='Report observed length-1 runs and separately those bounded by completed O0/O1 on both sides.',
            partial_tail='Not standard 5s label; never fill O0; retain edge_intervals.csv.'),
        separate_layers=['expression_labels','observer_O','observation_hints','self_reported_KSS','quality','EEG'],
        KSS=dict(source='DROZY/KSS.txt',scope='session',precise_measurement_timestamp='not_supplied',
                 zero_means_missing=True,do_not_broadcast_as_frame_ground_truth=True,not_forecast_input_in_this_inventory=True),
        reviewer_provenance='A only; no unsubmitted reviewer B data read; assisted user approvals are not independent frame annotations.',
        evaluation=dict(one_alarm_matches_at_most_one_next_run=True,one_run_counted_once=True,
            alarms_at_or_after_onset_are_not_early=True,unknown_future='unscorable_not_false_alarm',
            false_alarm_rate='new unmatched alarms / fully labelled eligible hours; report temporal coverage and repeated alerts.',
            required=['all_O2','single_O2','runs','forecast_opportunities','misses','unobservable','unlabelled',
                      'false_alarms_per_hour','lead_distribution','runtime_latency','per_person_and_view'],
            always_alarm_baseline_required=True,recall_95_percent='development_tradeoff_probe_not_achieved_result',
            deployed_false_alarm_threshold=None),
        trained_or_generated_video=False,guaranteed_30_second_warning=False,training_ready=False)
    if supplemental:
        contract['version'] = 'early_warning_01_v1_reviewed_20261111'
        contract['reviewer_provenance'] = 'Original A records plus latest completed supplemental user decisions from review_receipt.json.'
        contract['supplemental_completion_basis'] = 'Explicit completed label decisions. Optional viewed checkbox is recorded independently.'
        contract['supplemental_future_exposure'] = 'Viewing exposure was not logged by the supplemental interface. This is development data.'
    write(out/'target_contract.json',contract)

    with sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True) as db:
        after=[json.loads(b) for b, in db.execute('select body from records order by id')]
    assert digest(after)==original_logical_hash,'Source labels changed during inventory'
    preservation=dict(A_records_logical_sha256_before=original_logical_hash,
        A_records_logical_sha256_after=digest(after),A_unchanged=True,
        copied_immutable_sources_unchanged=all(sha(r['source'])==r['sha256'] for r in sources
            if r['mode']=='immutable_file_copy'),review_matches_live=review_matches_live,
        reviewer_B_opened=False,source_videos_modified=False,training_run=False,new_video_generated=False)
    assert preservation['copied_immutable_sources_unchanged']
    if supplemental:
        with sqlite3.connect(Path(supplemental['receipt']['source_database']).as_uri() + '?mode=ro', uri=True) as db:
            live_history = db.execute('SELECT seq,queue_id,revision,body FROM history ORDER BY seq').fetchall()
        preservation['supplemental_review_unchanged'] = digest(live_history) == supplemental['receipt']['history_rows_sha256']
        assert preservation['supplemental_review_unchanged']
    write(out/'preservation_check.json',preservation)
    provenance=dict(created_at_utc=now.isoformat(),source_database=str(dbpath),dataset_hash=manifest['dataset_hash'],
        identity=meta['identity'],sources=sources,source_time_checks_file='source_time_checks.json',
        snapshot_scope='Consistent A database + full history/submissions; assisted review DB/export; maps/timestamps/indices/KSS/plans. Large videos stay at original paths with verified hashes.',
        video_byte_copies_created=False,reviewer_B_read=False,
        latest_progress_submission_is_not_current_source=True,current_A_record_count=len(records),
        review_export_matches_live=review_matches_live,review_record_count=len(review['records']),
        expression_counts=dict(Counter(r['type']+':'+r['status'] for r in review['records'] if r['kind']=='event')),
        raw_notes_preserved=True,source_forecast_training_flags_preserved=True,
        O2_flag_policy='Completed O2 rows are retained. Effective needs_review flags control label evidence for forecast targets.',
        source_clock='PVT elapsedtime milliseconds / 1000; not original compressed MP4 presentation time.',
        preservation=preservation)
    if supplemental:
        provenance['supplemental_review'] = supplemental['receipt']
        provenance['effective_records_file'] = 'effective_records.json'
        provenance['original_A_records_file'] = 'source_snapshot/A/records.json'
        provenance['supplemental_observation_hints_file'] = 'supplemental_observation_hints.json'
    write(out/'label_provenance.json',provenance)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
