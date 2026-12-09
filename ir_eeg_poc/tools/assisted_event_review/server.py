"""Local assisted review. Machine proposals and human decisions stay separate."""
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
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
from blind_event_review.server import handler as base_handler, Conflict

APP_ID = 'assisted_event_review_v1'
WEB = Path(__file__).with_name('web')
PLAN = ROOT/'ir_eeg_poc/plans/20261207_webcam_eeg_next_stage'
DEFAULT_PACKAGE = PLAN/'sol_event/cham_mu'
DEFAULT_PROPOSALS = PLAN/'assisted_review/proposals.json'
DEFAULT_MEDIA = PLAN/'assisted_review/browser_media.json'


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def blank(clip):
    return dict(clip_id=clip, decisions={}, added_events=[], coverage='pending',
                coverage_note='', viewed_proposals=[])


class Review:
    def __init__(self, package=DEFAULT_PACKAGE, proposals=DEFAULT_PROPOSALS, work=None, round_name='A'):
        if round_name not in ('A', 'B'):
            raise ValueError('Lượt phải là A hoặc B.')
        self.round = round_name
        self.package = Path(package).resolve()
        self.proposals_path = Path(proposals).resolve()
        self.proposals = read(self.proposals_path)
        self.catalog = read(self.package/'danh_sach.json')['doan']
        if self.proposals.get('format') != 'camera_event_proposals_v1':
            raise ValueError('Không đúng gói gợi ý máy.')
        if set(self.catalog) != set(self.proposals['clips']):
            raise ValueError('Danh sách video và gói gợi ý không khớp.')
        self.media = {k: Path(v['video']) for k, v in self.catalog.items()}
        self.media_manifest = None
        if self.package == DEFAULT_PACKAGE.resolve() and DEFAULT_MEDIA.is_file():
            manifest = read(DEFAULT_MEDIA)
            if manifest.get('format') != 'assisted_browser_media_v1' or set(manifest['entries']) != set(self.catalog):
                raise ValueError('Danh sách bản phát video không khớp.')
            for clip, entry in manifest['entries'].items():
                if Path(entry['source']).resolve() != self.media[clip].resolve():
                    raise ValueError('Bản phát không khớp video gốc.')
                if entry['converted'] and entry['decoded_frames_and_timestamps_equal'] is not True:
                    raise ValueError('Bản phát chưa được kiểm khung/thời gian.')
                self.media[clip] = Path(entry['served'])
            self.media_manifest = manifest
        self.version = digest(self.proposals_path)
        self.public_hashes = {p: digest(self.package/p) for p in ('danh_sach.json', 'schema_nhan.json')}
        self.media_stats = {}
        self.candidates = {}
        for clip, row in self.catalog.items():
            media = self.media[clip]
            if not media.is_file():
                raise ValueError('Không tìm thấy video '+clip)
            s = media.stat()
            self.media_stats[clip] = dict(size=s.st_size, mtime_ns=s.st_mtime_ns)
            data = self.proposals['clips'][clip]
            self.candidates[clip] = {}
            for proposal in data['proposals']:
                pid = proposal['id']
                if not isinstance(pid, str) or pid in self.candidates[clip]:
                    raise ValueError('Mã gợi ý thiếu hoặc bị lặp.')
                self.interval(clip, proposal['start_s'], proposal['end_s'])
                self.interval(clip, proposal['context_start_s'], proposal['context_end_s'])
                if not proposal['context_start_s'] <= proposal['start_s'] < proposal['end_s'] <= proposal['context_end_s']:
                    raise ValueError('Đoạn xem thiếu bối cảnh của gợi ý.')
                self.candidates[clip][pid] = proposal
            frames = data.get('frame_times_s', [])
            if any(not finite(t) for t in frames) or any(b <= a for a, b in zip(frames, frames[1:])):
                raise ValueError('Bảng mốc khung không hợp lệ.')
            if any(t < row['dau_xem_s']-1e-5 or t > row['het_xem_s']+1e-5 for t in frames):
                raise ValueError('Mốc khung nằm ngoài video được giao.')
            for a, b in data.get('gap_intervals_s', []) + data.get('source_gap_intervals_s', []):
                self.interval(clip, a, b)
        canonical(self.proposals)
        self.identity = canonical(dict(app=APP_ID, round=self.round, package=self.public_hashes,
                                       proposal_version=self.version, media=self.media_stats,
                                       browser_media_sha256=digest(DEFAULT_MEDIA) if self.media_manifest else None))
        self.work = Path(work or ROOT/'ir_eeg_poc/outputs/assisted_event_review_20261207'/('round_'+self.round)).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.db = self.work/'history.sqlite3'
        self.token = secrets.token_hex(24)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT, reviewer TEXT)')
            db.execute('INSERT OR IGNORE INTO identity VALUES (1, ?, ?)', (self.identity, ''))
            if db.execute('SELECT body FROM identity').fetchone()[0] != self.identity:
                raise ValueError('Gói hoặc video đã đổi. Dữ liệu cũ được giữ nguyên; cần thư mục lượt mới.')
            db.execute('CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY, clip TEXT, revision INTEGER, body TEXT, UNIQUE(clip,revision))')

    def interval(self, clip, a, b):
        row = self.catalog[clip]
        if not finite(a) or not finite(b) or not row['dau_xem_s']-1e-6 <= a < b <= row['het_xem_s']+1e-6:
            raise ValueError('Mốc bắt đầu/kết thúc phải nằm trong đoạn xem, bắt đầu trước kết thúc.')

    def snapshot(self, db=None):
        if db is None:
            with closing(sqlite3.connect(self.db)) as connection:
                return self.snapshot(connection)
        reviewer = db.execute('SELECT reviewer FROM identity').fetchone()[0]
        history = [json.loads(x[0]) for x in db.execute('SELECT body FROM history ORDER BY seq')]
        latest = {r['item']['clip_id']: r for r in history}
        return reviewer, latest, history

    def bootstrap(self):
        reviewer, latest, _ = self.snapshot()
        clips = []
        for clip, row in self.catalog.items():
            data = self.proposals['clips'][clip]
            clips.append(dict(id=clip, video=f'/media/{clip}.mp4', start_s=row['dau_xem_s'],
                              end_s=row['het_xem_s'], **{k: data.get(k, []) for k in
                              ('proposals', 'frame_times_s', 'gap_intervals_s', 'source_gap_intervals_s', 'warnings')}))
        return dict(app_id=APP_ID, token=self.token, reviewer=reviewer, round=self.round,
                    proposal_version=self.version, clips=clips,
                    records={k: v['item'] for k, v in latest.items()},
                    revisions={k: v['revision'] for k, v in latest.items()})

    def validate(self, item, watched):
        if not isinstance(item, dict) or item.get('clip_id') not in self.catalog:
            raise ValueError('Mã đoạn không thuộc gói.')
        clip = item['clip_id']
        if set(item) != {'clip_id', 'decisions', 'added_events', 'coverage', 'coverage_note', 'viewed_proposals'}:
            raise ValueError('Bản nhập thiếu trường hoặc không đúng phiên bản giao diện.')
        if item['coverage'] not in ('pending', 'full', 'unclear'):
            raise ValueError('Trạng thái xem không hợp lệ.')
        if not isinstance(item['coverage_note'], str) or len(item['coverage_note']) > 4000:
            raise ValueError('Ghi chú quá dài hoặc không hợp lệ.')
        if item['coverage'] == 'unclear' and not item['coverage_note'].strip():
            raise ValueError('Ghi lý do phần video không rõ.')
        viewed = item['viewed_proposals']
        candidates = self.candidates[clip]
        if not isinstance(viewed, list) or any(not isinstance(p, str) or p not in candidates for p in viewed) or len(set(viewed)) != len(viewed):
            raise ValueError('Danh sách gợi ý đã mở không hợp lệ.')
        decisions = item['decisions']
        if not isinstance(decisions, dict) or any(p not in candidates for p in decisions):
            raise ValueError('Quyết định chứa mã gợi ý không có trong gói.')
        for pid, event in decisions.items():
            if not isinstance(event, dict) or set(event) != {'choice', 'start_s', 'end_s', 'boundary', 'note', 'viewed'}:
                raise ValueError('Quyết định không đúng mẫu.')
            if pid not in viewed or event['viewed'] is not True:
                raise ValueError('Mở đoạn gợi ý trước khi quyết định.')
            self.validate_event(clip, event, ('yes', 'no', 'uncertain'))
        added = item['added_events']
        if not isinstance(added, list) or len(added) > 500:
            raise ValueError('Danh sách sự kiện bổ sung không hợp lệ.')
        ids = set()
        for event in added:
            if not isinstance(event, dict) or set(event) != {'id', 'choice', 'start_s', 'end_s', 'boundary', 'note'}:
                raise ValueError('Sự kiện bổ sung không đúng mẫu.')
            if not isinstance(event['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', event['id']) or event['id'] in ids:
                raise ValueError('Mã sự kiện bổ sung bị lặp hoặc không hợp lệ.')
            ids.add(event['id'])
            self.validate_event(clip, event, ('yes', 'uncertain'))
        if item['coverage'] == 'full':
            if watched is not True:
                raise ValueError('Chỉ hoàn tất khi đã xem toàn đoạn và tích xác nhận.')
            if set(decisions) != set(candidates):
                raise ValueError('Còn gợi ý chưa duyệt; có thể chọn Không rõ thay vì đoán.')
        canonical(item)

    def validate_event(self, clip, event, choices):
        if event['choice'] not in choices or event['boundary'] not in ('approximate', 'confirmed', 'unknown'):
            raise ValueError('Lựa chọn hoặc độ chắc của mốc không hợp lệ.')
        if not isinstance(event['note'], str) or len(event['note']) > 2000:
            raise ValueError('Ghi chú sự kiện không hợp lệ.')
        self.interval(clip, event['start_s'], event['end_s'])
        if event['boundary'] == 'confirmed':
            if event['choice'] != 'yes':
                raise ValueError('Chỉ xác nhận mốc khi đã thấy rõ sự kiện.')
            row = self.catalog[clip]
            a, b = event['start_s'], event['end_s']
            if a <= row['dau_xem_s']+1e-6 or b >= row['het_xem_s']-1e-6:
                raise ValueError('Sự kiện chạm mép video: giữ mốc ước lượng hoặc không rõ.')
            if any(max(a, x) < min(b, y)+1e-6 for x, y in self.proposals['clips'][clip].get('source_gap_intervals_s', [])):
                raise ValueError('Mốc đi qua khoảng thiếu hình: giữ Không rõ, không xác nhận liên tục.')

    def save(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('Nội dung gửi lên không đúng mẫu.')
        item = payload.get('item')
        self.validate(item, payload.get('watched_full'))
        reviewer = payload.get('reviewer', '')
        if not isinstance(reviewer, str) or not re.fullmatch(r'[A-Za-z0-9_-]{2,40}', reviewer):
            raise ValueError('Nhập mã người duyệt, ví dụ NGOC_A (chữ không dấu, số, gạch dưới).')
        expected = payload.get('expected_revision')
        if type(expected) is not int or expected < 0:
            raise ValueError('Thiếu phiên bản bản đang sửa.')
        clip = item['clip_id']
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            old_reviewer, latest, _ = self.snapshot(db)
            prev = latest.get(clip)
            revision = prev['revision'] if prev else 0
            if revision != expected:
                raise Conflict('Có bản mới từ cửa sổ khác. Bản nháp của bạn được giữ; tải bản đã lưu trước khi tiếp tục.')
            if old_reviewer and old_reviewer != reviewer:
                raise ValueError('Lượt này đã gắn với người khác; dùng lượt riêng cho người thứ hai.')
            # Exposure is an audit fact and cannot be erased by undoing a decision.
            item = copy.deepcopy(item)
            item['viewed_proposals'] = sorted(set(item['viewed_proposals']) | set(prev['item']['viewed_proposals'] if prev else []))
            record = dict(item=item, reviewer=reviewer, revision=revision+1, saved_at=now(),
                          watched_full=payload.get('watched_full') is True, review_mode='machine_assisted',
                          proposal_version=self.version, independent_blind=False)
            db.execute('UPDATE identity SET reviewer=? WHERE id=1', (reviewer,))
            db.execute('INSERT INTO history(clip,revision,body) VALUES (?,?,?)', (clip, revision+1, canonical(record)))
        return record

    def export(self):
        reviewer, latest, history = self.snapshot()
        if not history:
            raise ValueError('Chưa có quyết định được lưu để xuất.')
        obj = dict(format=APP_ID, exported_at=now(), reviewer=reviewer, round=self.round,
                   review_mode='machine_assisted', independent_blind=False,
                   proposal_version=self.version, package_hashes=self.public_hashes,
                   media_fingerprints=self.media_stats,
                   browser_media_manifest=self.media_manifest,
                   machine_proposals=self.proposals,
                   human_decisions={clip: latest[clip]['item'] if clip in latest else blank(clip) for clip in self.catalog},
                   revisions=history,
                   interpretation=dict(
                       unreviewed_is_negative=False, candidate_only_review_measures_miss_rate=False,
                       approximate_boundaries_are_exact_ground_truth=False,
                       eye_closure_is_sleep_onset=False, source_time_mapping_required=True,
                       source_gaps_always_excluded=True, independent_annotation_required_for_blind_claim=True),
                   instructions='Đây là gói duyệt có máy hỗ trợ, không phải phiếu chấm mù. Chỉ dùng mốc confirmed sau kiểm tra ánh xạ thời gian/gap; approximate là vùng gợi ý. pending/unclear chưa tạo giờ âm. Cần đối chiếu sự kiện trùng và vùng không rõ trước khi tính kết quả.')
        content = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8')
        folder = self.work/'exports'
        folder.mkdir(exist_ok=True)
        name = 'duyet_co_goi_y_'+self.round+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+'.json'
        with (folder/name).open('xb') as f:
            f.write(content)
        return content, name


def handler(app):
    class Handler(base_handler(app)):
        def handle(self):
            try:
                return super().handle()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                # Chrome cancels byte ranges when a user seeks or changes clip.
                self.close_connection = True

        def media(self, path):
            try:
                return super().media(path)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                self.close_connection = True

        def do_GET(self):
            if not self.valid_host():
                return self.reply(403, {'error': 'Chỉ mở trên máy này.'})
            path = urlsplit(self.path).path
            if path == '/api/health':
                return self.reply(200, dict(app_id=APP_ID, round=app.round, proposal_version=app.version))
            files = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'application/javascript'),
                     '/style.css': ('style.css', 'text/css')}
            if path in files:
                name, mime = files[path]
                return self.reply(200, (WEB/name).read_bytes(), mime+'; charset=utf-8')
            return super().do_GET()
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument('--proposals', type=Path, default=DEFAULT_PROPOSALS)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--round', choices=['A', 'B'], default='A')
    parser.add_argument('--port', type=int, default=8769)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    app = Review(args.package, args.proposals, args.work, args.round)
    http = ThreadingHTTPServer(('127.0.0.1', args.port), handler(app))
    http.daemon_threads = True
    print(f'Duyệt nhanh: http://127.0.0.1:{http.server_port}/', flush=True)
    print('Dữ liệu tự lưu tại: '+str(app.work), flush=True)
    if not args.no_browser:
        webbrowser.open(f'http://127.0.0.1:{http.server_port}/')
    try:
        http.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()


if __name__ == '__main__':
    main()
