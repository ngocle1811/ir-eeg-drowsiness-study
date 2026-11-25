"""Apply the user's explicit batch decision, retaining notes and machine boundary provenance."""
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from assisted_review import Review
from core import atomic_json, canonical, digest, now, require

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / 'outputs/assisted_review_20261108'
BUNDLE = Path('D:/ChamnhanA/review_A')
BATCH = 'user_review_20261109'


def main():
    output = ROOT / BATCH
    require(not output.exists(), 'Lượt này đã tồn tại. Kiểm biên nhận trước khi chạy lại.')
    output.mkdir()
    live = ROOT / 'work/assisted_decisions.sqlite3'
    backup = output / 'before.sqlite3'
    with closing(sqlite3.connect(live)) as source, closing(sqlite3.connect(backup)) as destination:
        source.backup(destination)
    with closing(sqlite3.connect(backup)) as db:
        before_rows = db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()
    before = {json.loads(row[3])['id']: json.loads(row[3]) for row in before_rows}
    accepted, unassigned = [], []
    data = json.loads((ROOT/'review_data.json').read_text('utf-8'))
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        with closing(sqlite3.connect(backup)) as source, closing(sqlite3.connect(work/'assisted_decisions.sqlite3')) as dest:
            source.backup(dest)
        stage = Review(BUNDLE, ROOT/'review_data.json', work)
        for item in data['candidates']:
            kind = item['type']
            hint = before.get('hint:' + item['id'])
            note = hint['note'] if hint else ''
            if kind == 'eye_closed':
                status = 'confirmed'
                reason = 'Người dùng đồng ý duyệt các gợi ý nhắm mắt và thời gian qua tin nhắn ngày 09/11/2026.'
            elif kind == 'head_nod':
                status = 'rejected'
                reason = 'Người dùng xác nhận đây là quay đầu, hạ cằm, ngẩng lên hoặc ảnh hưởng góc quay.'
            elif kind == 'yawn' and note == 'đúng như gợi ý':
                status, reason = 'confirmed', 'Duyệt theo nhận xét người dùng tại đúng mục.'
            elif kind == 'yawn' and note == 'không có lần ngáp nào':
                status, reason = 'rejected', 'Người dùng bác bỏ sự kiện ngáp tại đúng mục.'
            else:
                unassigned.append(item['id'])
                continue
            old = before.get(item['id'])
            saved = stage.save(dict(id=item['id'], revision=old['revision'] if old else 0,
                                   session_id=item['session_id'], kind='event', type=kind, status=status,
                                   onset_frame=item['onset_frame'], offset_frame=item['offset_frame'], side='unknown',
                                   note=' '.join(part for part in (note, reason) if part)))
            saved.update(batch_id=BATCH, recorded_by='assistant_on_user_instruction',
                         decision_source='user_chat_20261109' if kind in {'eye_closed', 'head_nod'} else 'user_saved_hint',
                         source_hint_id=hint['id'] if hint else None,
                         proposed_start=item['start'], proposed_end=item['end'],
                         boundary_source='machine_proposal_accepted_by_user' if status == 'confirmed' else 'machine_proposal_rejected_by_user',
                         drowsiness_label_inferred=False)
            if kind == 'head_nod':
                saved['rejection_reason_code'] = 'ordinary_head_motion_or_camera_view'
            if item['id'] == 'S04:eye_closed:5160:5177':
                saved['boundary_review_note'] = note
            accepted.append(saved)
    with closing(sqlite3.connect(live)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        require(db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall() == before_rows,
                'Người dùng vừa sửa nhãn. Chưa áp dụng lượt này, cần đọc lại kho.')
        for record in accepted:
            db.execute('INSERT INTO history(id,revision,body) VALUES(?,?,?)',
                       (record['id'], record['revision'], canonical(record)))
    with closing(sqlite3.connect(live)) as db:
        rows = db.execute('SELECT seq,id,revision,body FROM history ORDER BY seq').fetchall()
    require(rows[:len(before_rows)] == before_rows, 'Lịch sử cũ đã thay đổi.')
    latest = {r['id']: r for row in rows for r in [json.loads(row[3])]}
    require(all(latest[k] == v for k, v in before.items() if v['kind'] in {'hint', 'coverage'}), 'Nhận xét hoặc phạm vi bị thay đổi.')
    require(not any(r.get('type') == 'head_nod' and r['status'] == 'confirmed' for r in latest.values()),
            'Còn gật/rũ đầu được xác nhận.')
    export = dict(exported_at=now(), scope='selective_assisted_review', review_data_hash=digest(data), input=data,
                  records=list(latest.values()), history=[json.loads(row[3]) for row in rows],
                  confirmed_events=[r for r in latest.values() if r['kind'] == 'event' and r['status'] == 'confirmed'],
                  observation_hints=[r for r in latest.values() if r['kind'] == 'hint'],
                  coverage=[r for r in latest.values() if r['kind'] == 'coverage' and r['status'] != 'pending'])
    export['checksum'] = digest(export)
    atomic_json(output/'review_export.json', export)
    negatives = [dict(item_id=r['id'], session_id=r['session_id'], start=r['proposed_start'], end=r['proposed_end'],
                      event_type='head_nod', event_present=False, drowsiness_label=None,
                      source_hint_id=r['source_hint_id'], reason=r['note'], usage='development_only_already_reviewed')
                 for r in accepted if r.get('rejection_reason_code') == 'ordinary_head_motion_or_camera_view']
    atomic_json(output/'head_motion_negative_examples.json', negatives)
    receipt = dict(batch_id=BATCH, at=now(), counts=dict(Counter(r['type'] + ':' + r['status'] for r in accepted)),
                   unapplied_candidates=unassigned, original_history_preserved=True,
                   hints_and_coverage_preserved=True, all_proposals_validated_in_staging=True,
                   decisions=accepted)
    atomic_json(output/'receipt.json', receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='decisions'}, ensure_ascii=True))


if __name__ == '__main__':
    main()
