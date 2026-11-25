"""Serve selective review and keep its decisions in a separate SQLite file."""
import argparse
import functools
import json
import mimetypes
import secrets
import sqlite3
import traceback
import unicodedata
import uuid
import webbrowser
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from core import Conflict, EVENT_TYPES, Invalid, canonical, digest, file_hash, now, require
from server import decode_source_frame, handler

WEB = Path(__file__).with_name('assisted_web')
HINT_KEYWORDS = {
    'eye_closed': ('nham mat', 'khep mat', 'mat khep', 'mat nham', 'dong mat', 'sup mi', 'mi nang', 'riu mat', 'mat lim'),
    'blink_cluster': ('chop', 'nhay mat', 'mat nhay'),
    'yawn': ('ngap', 'mo mieng', 'mieng mo', 'ha mieng'),
    'head_nod': ('gat dau', 'ru dau', 'cui dau', 'dau rui', 'ngua dau', 'dau gat'),
}


class Review:
    def __init__(self, bundle, data_path, work):
        self.bundle = bundle.resolve()
        self.evidence = data_path.resolve().parent / 'evidence'
        self.data = json.loads(data_path.read_text('utf-8'))
        self.data_hash = digest(self.data)
        signals_path = data_path.with_name('hint_signals.json')
        self.hint_signals = json.loads(signals_path.read_text('utf-8')) if signals_path.is_file() else None
        if self.hint_signals:
            require(self.hint_signals['review_data_hash'] == self.data_hash, 'Dữ liệu gợi ý mốc không khớp bộ video.')
        self.token = secrets.token_hex(24)
        manifest = json.loads((self.bundle / 'dataset/manifest.json').read_text('utf-8'))
        require(manifest['dataset_hash'] == self.data['dataset_hash'], 'Sai bộ video.')
        self.sessions = {s['id']: s for s in self.data['sessions']}
        self.items = {r['id']: r for r in self.data['regions'] + self.data['candidates']}
        self.maps = {}
        for sid, session in self.sessions.items():
            map_path = self.path(f'dataset/{sid}.json')
            for path, expected in ((map_path, session['map_sha256']),
                                   (self.path(session['source_file']), session['source_hashes']['video']),
                                   (self.path(session['player_file']), session['player_sha256'])):
                require(file_hash(path) == expected, f'Tệp video hoặc mốc thời gian đã đổi ở {sid}.')
            self.maps[sid] = json.loads(map_path.read_text('utf-8'))
        work.mkdir(parents=True, exist_ok=True)
        self.db_path = work / 'assisted_decisions.sqlite3'
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), data_hash TEXT)')
            db.execute('INSERT OR IGNORE INTO identity VALUES (1,?)', (self.data_hash,))
            require(db.execute('SELECT data_hash FROM identity').fetchone()[0] == self.data_hash,
                    'Danh sách đã đổi. Mở lượt mới bằng thư mục lưu riêng.')
            db.execute('''CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY, id TEXT NOT NULL,
                       revision INTEGER NOT NULL, body TEXT NOT NULL, UNIQUE(id, revision))''')

    def path(self, rel):
        path = (self.bundle / rel).resolve()
        require(path.is_relative_to(self.bundle), 'Đường dẫn nằm ngoài gói.')
        return path

    @functools.lru_cache(maxsize=48)
    def frame(self, sid, index):
        frames = self.maps[sid]['frames']
        require(0 <= index < len(frames), 'Khung nằm ngoài phiên.')
        return decode_source_frame(self.path(self.sessions[sid]['source_file']), frames[index])

    def read(self):
        with closing(sqlite3.connect(self.db_path)) as db:
            history = [dict(json.loads(body), seq=seq) for seq, body in db.execute('SELECT seq,body FROM history ORDER BY seq')]
        latest = {entry['id']: entry for entry in history}
        return list(latest.values()), history

    def has_gap(self, sid, start, end):
        return any(g['start'] < end and g['end'] > start for g in self.maps[sid]['missing_ranges'])

    def save(self, x):
        sid, kind, status = x['session_id'], x['kind'], x['status']
        mapping = self.maps[sid]
        ident = x['id'] or f'manual:{uuid.uuid4()}'
        item = self.items.get(ident)
        note = x.get('note', '').strip()
        require(len(note) <= 2000, 'Ghi chú dài quá 2.000 ký tự.')
        if item:
            require(sid == item['session_id'] and ('type' in item) == (kind == 'event'), 'Sai phiên hoặc loại bản ghi.')
        elif kind == 'coverage':
            raise Invalid('Chọn một khoảng trong danh sách rà.')
        record = dict(id=ident, session_id=sid, kind=kind, status=status, note=note,
                      origin='human_assisted_review', updated_at=now())
        if kind == 'coverage':
            require(status in {'reviewed', 'limited', 'unobservable', 'pending'}, 'Trạng thái rà không hợp lệ.')
            record.update(start=item['start'], end=item['end'])
            require(status != 'reviewed' or not self.has_gap(sid, item['start'], item['end']),
                    'Có đoạn thiếu ảnh. Chọn “Đã rà, có giới hạn”.')
        else:
            require(kind == 'event' and status in {'confirmed', 'uncertain', 'rejected', 'pending'}, 'Quyết định không hợp lệ.')
            require(x['type'] in EVENT_TYPES and (item or status != 'rejected'), 'Loại biểu hiện không hợp lệ.')
            require(status not in {'rejected', 'uncertain'} or note, 'Ghi lý do để dễ kiểm lại.')
            record['type'] = x['type']
            if status in {'confirmed', 'uncertain'}:
                a, b = x.get('onset_frame'), x.get('offset_frame')
                frames = mapping['frames']
                require(type(a) is int and type(b) is int and 0 <= a < b < len(frames),
                        'Chọn hai ảnh nguồn theo đúng thứ tự.')
                start, end = frames[a]['source_seconds'], frames[b]['source_seconds']
                if status == 'confirmed' and x['type'] in {'eye_closed', 'yawn', 'head_nod'}:
                    require(not self.has_gap(sid, start, end), 'Hai mốc đi qua khoảng thiếu ảnh. Giữ “Chưa chắc” hoặc đặt lại mốc.')
                self.frame(sid, a)
                self.frame(sid, b)
                side = x.get('side', 'unknown')
                require(side in {'left', 'right', 'both', 'unknown'}, 'Bên mắt không hợp lệ.')
                record.update(start=start, end=end, onset_frame=a, offset_frame=b,
                              side=side if x['type'] == 'eye_closed' else 'not_applicable')
        return self.write(record, x['revision'], allow_create=bool(item) or (not x['id'] and kind == 'event'))

    def save_hint(self, x, capture_source='typed_in_app'):
        scope = self.items[x['scope_id']]
        sid = scope['session_id']
        note = x['note'].strip()
        require(0 < len(note) <= 2000, 'Nhập nhận xét dài từ 1 đến 2.000 ký tự.')
        normalized = ''.join(c for c in unicodedata.normalize('NFD', note.lower().replace('đ', 'd'))
                             if not unicodedata.combining(c))
        search_types = [kind for kind, words in HINT_KEYWORDS.items() if any(word in normalized for word in words)]
        proposals = [dict(c, origin='geometry_rule_v1') for c in self.data['candidates'] if c['session_id'] == sid]
        if self.hint_signals:
            proposals.extend(self.hint_signals['matches'][sid])
        matches = []
        for p in proposals:
            if search_types and p['type'] not in search_types:
                continue
            if not scope['start'] <= p['start'] < p['end'] <= scope['end'] or self.has_gap(sid, p['start'], p['end']):
                continue
            if any(m['type'] == p['type'] and m['start'] < p['end'] and m['end'] > p['start'] for m in matches):
                continue
            matches.append(p)
        record = dict(id='hint:' + scope['id'], scope_id=scope['id'], session_id=sid, kind='hint', status='saved',
                      note=note, origin='human_observation_hint', capture_source=capture_source,
                      start=scope['start'], end=scope['end'],
                      search_types=search_types, detector_version=self.hint_signals['version'] if self.hint_signals else None,
                      machine_proposals=sorted(matches, key=lambda p: p['start']), updated_at=now())
        return self.write(record, x['revision'], allow_create=True)

    def write(self, record, expected_revision, allow_create):
        ident = record['id']
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            previous = db.execute('SELECT revision,body FROM history WHERE id=? ORDER BY revision DESC LIMIT 1', (ident,)).fetchone()
            if previous:
                old = json.loads(previous[1])
                require(old['session_id'] == record['session_id'] and old['kind'] == record['kind'], 'Sai bản ghi cần sửa.')
            else:
                require(allow_create, 'Không có bản ghi này.')
            revision = previous[0] if previous else 0
            if expected_revision != revision:
                raise Conflict('Bản ghi vừa được sửa ở cửa sổ khác. Tải lại để xem phiên bản mới.')
            record['revision'] = revision + 1
            db.execute('INSERT INTO history(id,revision,body) VALUES(?,?,?)', (ident, revision + 1, canonical(record)))
        return record


def review_handler(app):
    class Handler(handler(app)):
        def handle(self):
            try:
                super().handle()
            except ConnectionError:
                # The browser closes in-flight range requests when switching video.
                pass

        def do_GET(self):
            try:
                if not self.valid_host():
                    return self.reply(403, {'error': 'Chỉ mở trên máy này.'})
                url = urlsplit(self.path)
                q = parse_qs(url.query)
                if url.path in {'/', '/app.js', '/style.css'}:
                    path = WEB / ('index.html' if url.path == '/' else url.path[1:])
                    return self.reply(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] + '; charset=utf-8')
                if url.path == '/api/data':
                    return self.reply(200, dict(data=app.data, token=app.token, note_hints=True))
                if url.path == '/api/decisions':
                    records, history = app.read()
                    return self.reply(200, dict(records=records, history=history))
                if url.path == '/api/export':
                    records, history = app.read()
                    export = dict(schema_version=1, scope='selective_assisted_review', exported_at=now(),
                                  review_data_hash=app.data_hash, input=app.data, records=records, history=history,
                                  observation_hints=[r for r in records if r['kind'] == 'hint'],
                                  confirmed_events=[r for r in records if r['kind'] == 'event' and r['status'] == 'confirmed'],
                                  coverage=[r for r in records if r['kind'] == 'coverage' and r['status'] != 'pending'])
                    export['checksum'] = digest(export)
                    return self.reply(200, json.dumps(export, ensure_ascii=False, indent=2).encode('utf-8'),
                                      extra={'Content-Disposition': 'attachment; filename="ket_qua_ra_bieu_hien.json"'})
                if url.path == '/api/map':
                    return self.reply(200, app.maps[q['session'][0]])
                if url.path == '/api/frame':
                    return self.reply(200, app.frame(q['session'][0], int(q['index'][0])), 'image/jpeg')
                if url.path == '/api/evidence':
                    filename = app.data['assistant_notes'][q['id'][0]]['image']
                    require(Path(filename).name == filename and filename.endswith('.jpg'), 'Tên ảnh không hợp lệ.')
                    return self.reply(200, (app.evidence / filename).read_bytes(), 'image/jpeg')
                if url.path.startswith('/media/'):
                    allowed = {'/' + s['player_file']: s['player_file'] for s in app.sessions.values()}
                    return self.media(app.path(allowed[url.path]))
                return self.reply(404, {'error': 'Không có trang này.'})
            except ConnectionError:
                pass
            except (Invalid, ValueError, KeyError, IndexError) as error:
                self.reply(400, {'error': str(error)})
            except Exception:
                traceback.print_exc()
                self.reply(500, {'error': 'Không đọc được dữ liệu.'})

        def do_POST(self):
            try:
                origin = self.headers.get('Origin')
                if (not self.valid_host() or self.headers.get('X-App-Token') != app.token
                        or (origin and origin != f'http://{self.headers.get("Host")}')):
                    self.close_connection = True
                    return self.reply(403, {'error': 'Tải lại trang để kết nối.'})
                size = int(self.headers.get('Content-Length', 0))
                require(self.path in {'/api/save', '/api/hint'} and 0 < size <= 16000, 'Yêu cầu lưu không hợp lệ.')
                body = json.loads(self.rfile.read(size))
                return self.reply(200, app.save_hint(body) if self.path == '/api/hint' else app.save(body))
            except Conflict as error:
                self.reply(409, {'error': str(error)})
            except (Invalid, ValueError, KeyError, TypeError, AttributeError) as error:
                self.reply(400, {'error': str(error)})
            except ConnectionError:
                pass
            except Exception:
                traceback.print_exc()
                self.reply(500, {'error': 'Lưu thất bại. Tải lại để kiểm bản đã lưu.'})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    app = Review(args.bundle, args.data, args.work or args.data.parent/'work')
    with ThreadingHTTPServer(('127.0.0.1', 0), review_handler(app)) as http:
        url = f'http://127.0.0.1:{http.server_port}'
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        http.serve_forever()


if __name__ == '__main__':
    main()
