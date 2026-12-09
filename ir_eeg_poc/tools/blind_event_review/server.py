"""Local, separate-rater event review. Serves no predictions or old labels."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import re
import secrets
import sqlite3
import sys
import webbrowser
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
WEB = Path(__file__).with_name('web')
DEFAULT_PACKAGE = ROOT/'ir_eeg_poc/plans/20261207_webcam_eeg_next_stage/sol_event/cham_mu'
APP_ID = 'blind_event_review_v1'


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def now():
    return datetime.now(timezone.utc).isoformat()


class Conflict(ValueError):
    pass


class Review:
    def __init__(self, package, work, round_name='A'):
        if round_name not in ('A', 'B'):
            raise ValueError('Lượt chấm phải là A hoặc B.')
        self.package, self.work = Path(package).resolve(), Path(work).resolve()
        self.round = round_name
        self.template = read(self.package/f'phieu_{self.round}.json')
        self.catalog = read(self.package/'danh_sach.json')['doan']
        self.order = [x['ma_doan'] for x in self.template['doan']]
        if len(set(self.order)) != len(self.order) or set(self.order) != set(self.catalog):
            raise ValueError('Phiếu mẫu và danh sách đoạn không khớp.')
        if any(x['trang_thai'] != 'pending' or x['su_kien'] or x['khoang_loai'] for x in self.template['doan']):
            raise ValueError('Chỉ khởi tạo từ phiếu mẫu trống.')
        self.media = {k: Path(v['video']) for k, v in self.catalog.items()}
        missing = [k for k, v in self.media.items() if not v.is_file()]
        if missing:
            raise ValueError('Thiếu video: '+', '.join(missing))
        self.hashes = {name: hashlib.sha256((self.package/name).read_bytes()).hexdigest()
                       for name in ('danh_sach.json', 'schema_nhan.json', f'phieu_{self.round}.json')}
        self.identity = canonical({'round': self.round, 'files': self.hashes})
        self.token = secrets.token_hex(24)
        self.work.mkdir(parents=True, exist_ok=True)
        self.db = self.work/'history.sqlite3'
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT, reviewer TEXT)')
            db.execute('INSERT OR IGNORE INTO identity VALUES (1, ?, ?)', (self.identity, ''))
            if db.execute('SELECT body FROM identity').fetchone()[0] != self.identity:
                raise ValueError('Gói hoặc lượt chấm đã đổi. Dùng thư mục làm việc khác.')
            db.execute('CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY, clip TEXT, revision INTEGER, body TEXT, UNIQUE(clip,revision))')

    def snapshot(self, db=None):
        if db is None:
            with closing(sqlite3.connect(self.db)) as connection:
                return self.snapshot(connection)
        reviewer = db.execute('SELECT reviewer FROM identity').fetchone()[0]
        records = [json.loads(x[0]) for x in db.execute('SELECT body FROM history ORDER BY seq')]
        latest = {x['item']['ma_doan']: x for x in records}
        sheet = copy.deepcopy(self.template)
        sheet['nguoi_cham'] = reviewer
        sheet['doan'] = [latest[x]['item'] if x in latest else y for x, y in zip(self.order, sheet['doan'])]
        return sheet, latest, records

    def bootstrap(self):
        sheet, latest, _ = self.snapshot()
        return dict(app_id=APP_ID, token=self.token, sheet=sheet,
                    revisions={k: v['revision'] for k, v in latest.items()},
                    items=[dict(ma_doan=k, dau_xem_s=self.catalog[k]['dau_xem_s'],
                                het_xem_s=self.catalog[k]['het_xem_s'], video=f'/media/{k}.mp4') for k in self.order])

    def save(self, payload):
        from event_label_audit.audit import validate_sheet
        item = payload.get('item')
        if not isinstance(item, dict) or item.get('ma_doan') not in self.catalog:
            raise ValueError('Mã đoạn không thuộc lượt này.')
        reviewer = payload.get('reviewer', '')
        if not isinstance(reviewer, str) or not re.fullmatch(r'[A-Za-z0-9_-]{2,40}', reviewer):
            raise ValueError('Mã người chấm gồm 2–40 chữ không dấu, số, dấu gạch hoặc gạch dưới.')
        if item.get('trang_thai') == 'done' and payload.get('watched') is not True:
            raise ValueError('Xem hết đoạn và tích xác nhận trước khi đánh dấu đã chấm.')
        if item.get('trang_thai') in ('unknown', 'exclude'):
            if not isinstance(item.get('ghi_chu'), str) or not item['ghi_chu'].strip():
                raise ValueError('Ghi lý do khi cả đoạn không rõ hoặc cần loại.')
            if item.get('su_kien'):
                raise ValueError('Nếu loại cả đoạn, xóa các hành vi trong bản nháp trước. Nếu chỉ một phần không rõ, giữ đoạn và thêm khoảng không dùng được.')
        expected = payload.get('expected_revision')
        if type(expected) is not int or expected < 0:
            raise ValueError('Thiếu phiên bản của bản đang sửa.')
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            sheet, latest, _ = self.snapshot(db)
            previous = latest.get(item['ma_doan'])
            revision = previous['revision'] if previous else 0
            if expected != revision:
                raise Conflict('Đoạn vừa được sửa ở cửa sổ khác. Giữ bản nhập, tải lại trước khi sửa tiếp.')
            if sheet['nguoi_cham'] and sheet['nguoi_cham'] != reviewer:
                raise ValueError('Lượt này đã gắn với người chấm khác. Mỗi người dùng một lượt riêng.')
            sheet['nguoi_cham'] = reviewer
            sheet['doan'] = [item if x['ma_doan'] == item['ma_doan'] else x for x in sheet['doan']]
            errors = validate_sheet(sheet, self.package)
            if errors:
                raise ValueError('; '.join(str(x).replace('schema', 'mẫu phiếu') for x in errors[:6]))
            canonical(sheet)  # Reject nonfinite JSON even if a schema ever permits it.
            record = dict(item=copy.deepcopy(item), reviewer=reviewer, revision=revision+1,
                          watched=payload.get('watched') is True, saved_at=now())
            db.execute('UPDATE identity SET reviewer=? WHERE id=1', (reviewer,))
            db.execute('INSERT INTO history(clip, revision, body) VALUES (?, ?, ?)',
                       (item['ma_doan'], revision+1, canonical(record)))
        return record

    def export(self):
        sheet, _, history = self.snapshot()
        if not history:
            raise ValueError('Chưa lưu đoạn nào. Phiếu mẫu vẫn còn trống.')
        content = (json.dumps(sheet, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8')
        folder = self.work/'exports'
        folder.mkdir(exist_ok=True)
        name = 'phieu_'+self.round+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        with (folder/(name+'.json')).open('xb') as f:
            f.write(content)
        audit = dict(exported_at=now(), round=self.round, package_files=self.hashes,
                     sheet_sha256=hashlib.sha256(content).hexdigest(), revisions=history,
                     human_entries=True, independent_consensus=False)
        with (folder/(name+'.audit.json')).open('x', encoding='utf-8') as f:
            json.dump(audit, f, ensure_ascii=False, indent=2, allow_nan=False)
        return content, name+'.json'


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def reply(self, code, obj, mime='application/json; charset=utf-8', headers=None):
            body = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(code)
            fields = {'Content-Type': mime, 'Content-Length': str(len(body)), 'Cache-Control': 'no-store',
                      'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer',
                      'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'"}
            fields.update(headers or {})
            for key, value in fields.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

        def do_GET(self):
            try:
                if not self.valid_host():
                    return self.reply(403, {'error': 'Chỉ mở trên máy này.'})
                path = urlsplit(self.path).path
                if path == '/api/health':
                    return self.reply(200, {'app_id': APP_ID, 'round': app.round})
                if path == '/api/state':
                    return self.reply(200, app.bootstrap())
                if path.startswith('/media/'):
                    match = re.fullmatch(r'/media/(EV[0-9]{3})\.mp4', path)
                    if not match or match[1] not in app.media:
                        return self.reply(404, {'error': 'Không có video.'})
                    return self.media(app.media[match[1]])
                files = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'application/javascript'),
                         '/style.css': ('style.css', 'text/css')}
                if path in files:
                    filename, mime = files[path]
                    return self.reply(200, (WEB/filename).read_bytes(), mime+'; charset=utf-8')
                return self.reply(404, {'error': 'Không tìm thấy.'})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self.reply(500, {'error': 'Không đọc được dữ liệu. Xem cửa sổ khởi động.'})

        def do_POST(self):
            try:
                if not self.valid_host() or self.headers.get('X-App-Token') != app.token:
                    return self.reply(403, {'error': 'Tải lại trang để nối lại phiên.'})
                if self.headers.get('Origin') not in (None, 'http://'+self.headers.get('Host', '')):
                    return self.reply(403, {'error': 'Nguồn yêu cầu không hợp lệ.'})
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 262144:
                    raise ValueError('Nội dung rỗng hoặc quá dài.')
                value = json.loads(self.rfile.read(size))
                path = urlsplit(self.path).path
                if path == '/api/save':
                    return self.reply(200, {'record': app.save(value), 'saved': True})
                if path == '/api/export':
                    content, filename = app.export()
                    return self.reply(200, content, headers={'Content-Disposition': f'attachment; filename="{filename}"'})
                return self.reply(404, {'error': 'Không có thao tác này.'})
            except Conflict as error:
                self.reply(409, {'error': str(error), 'saved': False})
            except (ValueError, TypeError, KeyError) as error:
                self.reply(400, {'error': str(error), 'saved': False})
            except Exception:
                self.reply(500, {'error': 'Chưa lưu được. Giữ nguyên bản nhập và thử lại.', 'saved': False})

        def media(self, path):
            size = path.stat().st_size
            start, end, status = 0, size-1, 200
            request = self.headers.get('Range')
            if request:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', request)
                if not match or not any(match.groups()):
                    return self.reply(416, b'', headers={'Content-Range': f'bytes */{size}'})
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), end) if last else end
                else:
                    start = max(0, size-int(last))
                if start >= size or start > end:
                    return self.reply(416, b'', headers={'Content-Range': f'bytes */{size}'})
                status = 206
            self.send_response(status)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(max(0, end-start+1)))
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with path.open('rb') as f:
                    f.seek(start)
                    left = end-start+1
                    while left > 0:
                        block = f.read(min(left, 262144))
                        if not block:
                            break
                        self.wfile.write(block)
                        left -= len(block)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument('--round', choices=['A', 'B'], default='A')
    parser.add_argument('--work', type=Path)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    work = args.work or ROOT/'ir_eeg_poc/outputs/blind_event_review_20261207'/('round_'+args.round)
    app = Review(args.package, work, args.round)
    http = ThreadingHTTPServer(('127.0.0.1', args.port), handler(app))
    http.daemon_threads = True
    url = f'http://127.0.0.1:{http.server_port}/'
    print('Chấm video, lượt '+args.round+': '+url, flush=True)
    print('Lưu tại: '+str(work)+'\nGiữ cửa sổ này mở; Ctrl+C để dừng sau khi lưu.', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        http.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()


if __name__ == '__main__':
    main()
