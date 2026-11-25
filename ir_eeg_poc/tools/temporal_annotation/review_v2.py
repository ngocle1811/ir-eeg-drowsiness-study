"""Plan 02 review app, built on the existing selective-review store and media server."""
import argparse
import json
import re
import sqlite3
import webbrowser
from contextlib import closing
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import assisted_review as legacy
from core import Conflict, Invalid, atomic_json, canonical, digest, now, require
from note_normalization import VERSION, normalize


APP_VERSION = 'assisted_review_plan02_1.0'
legacy.WEB = Path(__file__).with_name('assisted_web_v2')
legacy.EVENT_TYPES = set(legacy.EVENT_TYPES) | {'blink_cluster'}
EVENT_TYPES_WITH_PROPOSALS = {'eye_closed', 'blink_cluster', 'yawn', 'head_nod'}


class Review(legacy.Review):
    def __init__(self, bundle, data_path, work, artifact_dir=None):
        super().__init__(bundle, data_path, work)
        self.work = work.resolve()
        self.artifact_dir = (artifact_dir or work).resolve()

    def normalized_notes(self):
        records, _ = self.read()
        result = []
        for record in records:
            if record['kind'] != 'hint' or record.get('status') == 'cancelled':
                continue
            scope_id = record.get('scope_id') or record['id'].removeprefix('hint:')
            scope = self.items.get(scope_id)
            if scope is None:
                continue
            result.append(normalize(record['note'], dict(scope, duration=self.maps[scope['session_id']]['duration']),
                                    scope.get('type'), record['id']))
        return dict(version=VERSION, generated_at=now(), records=result,
                    source_review_data_hash=self.data_hash,
                    source_note_count=len(result), status='machine_interpretations_for_review')

    def decorated_state(self):
        records, history = self.read()
        for record in records:
            if record['kind'] != 'hint' or record.get('status') == 'cancelled':
                continue
            scope = self.items.get(record.get('scope_id') or record['id'].removeprefix('hint:'))
            if scope is None:
                continue
            interpretation = normalize(record['note'], dict(scope, duration=self.maps[scope['session_id']]['duration']),
                                       scope.get('type'), record['id'])
            record['normalized_interpretation'] = interpretation
            record['machine_proposals'] = self.suggestions(scope, interpretation)
        return records, history

    def rejected_overlap(self, proposal, records):
        for record in records:
            if record['kind'] != 'event' or record['status'] != 'rejected':
                continue
            if record['session_id'] != proposal['session_id'] or record.get('type') != proposal['type']:
                continue
            start = record.get('proposed_start', record.get('start'))
            end = record.get('proposed_end', record.get('end'))
            if start is not None and end is not None and start < proposal['end'] and proposal['start'] < end:
                return True
        return False

    def suggestions(self, scope, interpretation):
        wanted = {row['event_type'] for row in interpretation['assertions']
                  if row['polarity'] in {'affirmed', 'uncertain'} and row['event_type'] in EVENT_TYPES_WITH_PROPOSALS}
        denied = {row['event_type'] for row in interpretation['assertions'] if row['polarity'] == 'denied'}
        wanted -= denied
        records, _ = self.read()
        search_start = max(0, scope['start'] - 3)
        search_end = min(self.maps[scope['session_id']]['duration'], scope['end'] + 3)
        candidates = list(self.data['candidates'])
        if self.hint_signals:
            candidates += self.hint_signals['matches'].get(scope['session_id'], [])
        matches = []
        for candidate in candidates:
            if candidate['session_id'] != scope['session_id'] or candidate['type'] not in wanted:
                continue
            if not (search_start <= candidate['start'] < candidate['end'] <= search_end):
                continue
            if candidate['end'] <= scope['start'] or candidate['start'] >= scope['end']:
                continue
            if self.rejected_overlap(candidate, records) or self.has_gap(scope['session_id'], candidate['start'], candidate['end']):
                continue
            if any(existing['type'] == candidate['type'] and existing['start'] < candidate['end']
                   and candidate['start'] < existing['end'] for existing in matches):
                continue
            proposal = dict(candidate)
            proposal['id'] = candidate.get('id') or f'proposal:{scope["session_id"]}:{candidate["type"]}:{candidate["onset_frame"]}:{candidate["offset_frame"]}'
            proposal['origin'] = 'cached_source_image_signals_bounded_search'
            proposal['search_start_seconds'] = search_start
            proposal['search_end_seconds'] = search_end
            proposal['review_status'] = 'machine_proposal'
            matches.append(proposal)
        return sorted(matches, key=lambda proposal: proposal['start'])

    def save_hint(self, body, capture_source='typed_in_app'):
        scope = self.items[body['scope_id']]
        note = body['note']
        require(isinstance(note, str) and 0 < len(note.strip()) and len(note) <= 2000,
                'Nhập nhận xét từ 1 đến 2.000 ký tự.')
        ident = 'hint:' + scope['id']
        interpretation = normalize(note, dict(scope, duration=self.maps[scope['session_id']]['duration']),
                                   scope.get('type'), ident)
        record = dict(id=ident, scope_id=scope['id'], session_id=scope['session_id'],
                      kind='hint', status='saved', note=note, start=scope['start'], end=scope['end'],
                      origin='human_observation_hint', capture_source=capture_source,
                      updated_at=now(), normalized_interpretation=interpretation,
                      machine_proposals=self.suggestions(scope, interpretation),
                      detector_version='bounded_cached_image_signals_v2')
        return self.write(record, body['revision'], allow_create=True)

    def save_observer_O(self, body):
        require(self.data.get('allow_observer_O') is True, 'Danh sách này chưa giao chấm mức O.')
        scope = self.items[body['scope_id']]
        require('type' not in scope and scope['end']-scope['start']==5 and scope['start']%5==0,
                'Mức O áp dụng cho đoạn mục tiêu đầy đủ 5 giây.')
        value = body['value']
        require(value in {'O0', 'O1', 'O2', 'unknown'}, 'Chọn một mức O hoặc chưa xác định.')
        reason = body.get('unknown_reason', '')
        require(isinstance(reason, str) and len(reason)<=2000, 'Lý do tối đa 2.000 ký tự.')
        require(value!='unknown' or reason.strip(), 'Ghi lý do chưa xác định.')
        record = dict(id='observer_O:'+scope['id'], kind='observer_O', session_id=scope['session_id'],
                      scope_id=scope['id'], task_id=f'{scope["session_id"]}:w{int(scope["start"]//5):03}',
                      start=scope['start'], end=scope['end'], value=value, unknown_reason=reason,
                      status='completed', reviewer_id='user_plan03_observer',
                      origin='explicit_user_O_selection', updated_at=now(),
                      forecast_training_eligible=False, inferred_from_note=False)
        return self.write(record, body['revision'], allow_create=True)

    def write(self, record, expected_revision, allow_create):
        warning = None
        try:
            self.backup()
        except (OSError, sqlite3.Error) as error:
            warning = str(error)
        if record.get('source_hint_revision') is not None:
            saved = self.write_proposal_record(record, expected_revision)
        else:
            saved = super().write(record, expected_revision, allow_create)
        if warning:
            saved['backup_warning'] = warning
        return saved

    def write_proposal_record(self, record, expected_revision):
        """Check both the hint and event revision in the event's write transaction."""
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            hint = db.execute('SELECT revision FROM history WHERE id=? ORDER BY revision DESC LIMIT 1',
                              (record['source_hint_id'],)).fetchone()
            if hint is None or hint[0] != record['source_hint_revision']:
                raise Conflict('Nhận xét vừa được sửa. Tải lại để xem mốc theo nhận xét mới.')
            previous = db.execute('SELECT revision,body FROM history WHERE id=? ORDER BY revision DESC LIMIT 1',
                                  (record['id'],)).fetchone()
            revision = previous[0] if previous else 0
            if revision != expected_revision:
                raise Conflict('Quyết định vừa được sửa ở cửa sổ khác. Tải lại để xem bản mới.')
            if previous:
                old = json.loads(previous[1])
                require(old['session_id']==record['session_id'] and old['kind']==record['kind'], 'Sai bản ghi cần sửa.')
            record['revision'] = revision + 1
            db.execute('INSERT INTO history(id,revision,body) VALUES(?,?,?)',
                       (record['id'], revision+1, canonical(record)))
        return record

    def proposal_decision(self, body):
        require(body['status'] in {'confirmed', 'uncertain', 'rejected'}, 'Quyết định không hợp lệ.')
        records, _ = self.read()
        hint = next((record for record in records if record['id'] == 'hint:' + body['scope_id']), None)
        require(hint is not None, 'Lưu nhận xét trước khi duyệt mốc máy tìm.')
        if hint['revision'] != body['hint_revision']:
            raise Conflict('Nhận xét đã được sửa ở cửa sổ khác. Tải lại trước khi duyệt mốc.')
        scope = self.items[body['scope_id']]
        interpretation = normalize(hint['note'], scope, scope.get('type'), hint['id'])
        proposals = self.suggestions(scope, interpretation)
        proposal = next((row for row in proposals if row['id'] == body['proposal_id']), None)
        require(proposal is not None, 'Mốc này không thuộc nhận xét đã lưu.')
        require(not self.rejected_overlap(proposal, records), 'Gợi ý này đã có quyết định bác bỏ được lưu.')
        record = dict(id=proposal['id'], session_id=proposal['session_id'], kind='event',
                      type=proposal['type'], status=body['status'], note=hint['note'],
                      updated_at=now(), origin='human_assisted_review', source_hint_id=hint['id'],
                      source_hint_revision=hint['revision'],
                      proposed_start=proposal['start'], proposed_end=proposal['end'],
                      boundary_source='machine_proposal_accepted_by_user' if body['status']=='confirmed'
                      else 'machine_proposal_reviewed_by_user', side='unknown',
                      drowsiness_label_inferred=False)
        if body['status'] in {'confirmed', 'uncertain'}:
            # Inspect exact source frames while preserving the supplied source-time mapping.
            self.frame(proposal['session_id'], proposal['onset_frame'])
            self.frame(proposal['session_id'], proposal['offset_frame'])
            record.update(start=proposal['start'], end=proposal['end'],
                          onset_frame=proposal['onset_frame'], offset_frame=proposal['offset_frame'])
        return self.write(record, body['revision'], allow_create=True)

    def backup(self):
        directory = self.work / 'backups'
        directory.mkdir(exist_ok=True)
        name = 'backup-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f') + '.sqlite3'
        with closing(sqlite3.connect(self.db_path)) as source, closing(sqlite3.connect(directory/name)) as destination:
            source.backup(destination)
        return name

    def backup_names(self):
        directory = self.work / 'backups'
        return sorted((path.name for path in directory.glob('backup-*.sqlite3')), reverse=True)

    def restore_preview(self, name):
        require(re.fullmatch(r'backup-[0-9-]+\.sqlite3', name) is not None, 'Tên bản sao không hợp lệ.')
        path = self.work / 'backups' / name
        require(path.is_file(), 'Không có bản sao này.')
        with closing(sqlite3.connect(path)) as db:
            require(db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', 'Bản sao bị lỗi.')
            require(db.execute('SELECT data_hash FROM identity WHERE id=1').fetchone()[0] == self.data_hash,
                    'Bản sao thuộc danh sách khác.')
            restored = {json.loads(body)['id']: json.loads(body) for body, in db.execute('SELECT body FROM history ORDER BY seq')}
        records, history = self.read()
        latest = {record['id']: {key:value for key,value in record.items() if key!='seq'} for record in records}
        changed = sorted(ident for ident in set(restored) | set(latest) if restored.get(ident) != latest.get(ident))
        return dict(backup_name=name, current_history_hash=digest(history), changed_ids=changed,
                    restored_records=restored, current_records=latest)

    def restore(self, name, expected_hash):
        preview = self.restore_preview(name)
        if preview['current_history_hash'] != expected_hash:
            raise Conflict('Có lần lưu mới sau khi xem trước phục hồi. Hãy xem trước lại.')
        self.backup()
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            history = [dict(json.loads(body), seq=seq) for seq,body in db.execute('SELECT seq,body FROM history ORDER BY seq')]
            if digest(history) != expected_hash:
                raise Conflict('Kho vừa được sửa. Chưa phục hồi.')
            for ident in preview['changed_ids']:
                current = preview['current_records'].get(ident)
                target = preview['restored_records'].get(ident)
                restored = dict(target or current)
                if target is None:
                    restored['status'] = 'cancelled'
                revision = (current or {}).get('revision', 0) + 1
                restored.update(revision=revision, updated_at=now(), restored_from_backup=name)
                db.execute('INSERT INTO history(id,revision,body) VALUES(?,?,?)', (ident,revision,canonical(restored)))
        return dict(restored_items=len(preview['changed_ids']))

    def export(self):
        records, history = self.decorated_state()
        normalized = self.normalized_notes()
        export = dict(app_version=APP_VERSION, exported_at=now(), review_data_hash=self.data_hash,
                      input=self.data, records=records, history=history, normalized_notes=normalized,
                      observation_hints=[record for record in records if record['kind']=='hint'],
                      observer_O_records=[record for record in records if record['kind']=='observer_O' and record['status']=='completed'],
                      confirmed_events=[record for record in records if record['kind']=='event' and record['status']=='confirmed'],
                      coverage=[record for record in records if record['kind']=='coverage'
                                and record['status'] in {'reviewed', 'limited', 'unobservable'}],
                      supplemental_O_history=self.data.get('supplemental_O_history', []))
        export['checksum'] = digest(export)
        atomic_json(self.artifact_dir/'normalized_notes.json', normalized)
        directory = self.work/'exports'
        directory.mkdir(exist_ok=True)
        path = directory/('review-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')+'.json')
        atomic_json(path, export)
        return export, path.name


def review_handler(app):
    class Handler(legacy.review_handler(app)):
        def do_GET(self):
            if not self.valid_host():
                return self.reply(403, {'error':'Chỉ mở trên máy này.'})
            path = urlsplit(self.path).path
            if path == '/api/health':
                return self.reply(200, dict(app_version=APP_VERSION, data_hash=app.data_hash, work=str(app.work)))
            if path == '/api/data':
                return self.reply(200, dict(data=app.data, token=app.token, note_hints=True,
                                           app_version=APP_VERSION, normalized_notes=True, test_mode=app.data.get('test_mode',False)))
            if path == '/api/backups':
                return self.reply(200, app.backup_names())
            if path == '/api/decisions':
                records,history = app.decorated_state()
                return self.reply(200, dict(records=records, history=history))
            if path == '/api/export':
                export,name = app.export()
                return self.reply(200, json.dumps(export, ensure_ascii=False, indent=2).encode('utf-8'),
                                  extra={'Content-Disposition':f'attachment; filename="{name}"'})
            return super().do_GET()

        def do_POST(self):
            path = urlsplit(self.path).path
            custom = {'/api/proposal-decision', '/api/observer-O', '/api/backup', '/api/restore-preview', '/api/restore'}
            if path not in custom:
                return super().do_POST()
            try:
                origin = self.headers.get('Origin')
                require(self.valid_host() and self.headers.get('X-App-Token')==app.token
                        and origin in (None, f'http://{self.headers.get("Host")}'), 'Tải lại trang để kết nối.')
                size = int(self.headers.get('Content-Length', 0))
                require(0 < size <= 16000, 'Yêu cầu không hợp lệ.')
                body = json.loads(self.rfile.read(size))
                if path == '/api/proposal-decision':
                    result = app.proposal_decision(body)
                elif path == '/api/observer-O':
                    result = app.save_observer_O(body)
                elif path == '/api/backup':
                    result = dict(name=app.backup())
                elif path == '/api/restore-preview':
                    result = app.restore_preview(body['name'])
                    result.pop('restored_records')
                    result.pop('current_records')
                else:
                    result = app.restore(body['name'], body['expected_hash'])
                return self.reply(200, result)
            except Conflict as error:
                return self.reply(409, {'error':str(error)})
            except (ValueError, Invalid, KeyError, TypeError) as error:
                return self.reply(400, {'error':str(error)})
            except Exception:
                return self.reply(500, {'error':'Thao tác chưa hoàn tất. Phần đang nhập vẫn cần được giữ lại.'})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    project = args.project.resolve()
    config = json.loads((project/'launch_config.json').read_text('utf-8'))
    work = project/'work'
    running = work/'running.json'
    if running.is_file():
        try:
            previous = json.loads(running.read_text('utf-8'))
            with urlopen(previous['url']+'/api/health', timeout=1) as response:
                health = json.load(response)
            if health.get('app_version')==APP_VERSION and health.get('work')==str(work):
                if not args.no_browser:
                    webbrowser.open(previous['url'])
                return
        except Exception:
            pass
    app = Review(Path(config['bundle']), project/'review_data.json', work, artifact_dir=project)
    http = ThreadingHTTPServer(('127.0.0.1',0), review_handler(app))
    http.daemon_threads = True
    url = f'http://127.0.0.1:{http.server_port}'
    atomic_json(running, dict(url=url, app_version=APP_VERSION))
    if not args.no_browser:
        webbrowser.open(url)
    try:
        http.serve_forever()
    finally:
        http.server_close()


if __name__=='__main__':
    try:
        main()
    except Exception:
        import sys
        import traceback
        if '--project' in sys.argv:
            project_path = Path(sys.argv[sys.argv.index('--project') + 1])
            (project_path/'LOI_KHOI_DONG.txt').write_text(traceback.format_exc(), 'utf-8')
        raise
