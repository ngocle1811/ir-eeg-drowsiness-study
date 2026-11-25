"""Local annotation storage. Standard library only; all ranges are [start,end)."""
import copy
from contextlib import contextmanager, closing
import hashlib
import json
import math
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

APP_VERSION = '0.1.0'
SCHEMA_VERSION = 1
EVENT_TYPES = {'eye_closed', 'yawn', 'head_nod', 'blur', 'eye_occluded', 'face_turned', 'face_missing'}
SIDES = {'left', 'right', 'both', 'unknown', 'not_applicable'}

def now():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')

def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(x):
    return hashlib.sha256(canonical(x).encode('utf-8')).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('w', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

class Invalid(ValueError):
    pass

class Conflict(Invalid):
    pass

def require(ok, message):
    if not ok:
        raise Invalid(message)

def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def windows(session):
    end = session['duration']
    out = []
    for i in range(math.ceil(end / 5)):
        a, b = i * 5, min(end, (i + 1) * 5)
        out.append(dict(id=f"{session['id']}:w{i:03}", session_id=session['id'], target_start=a,
                        target_end=b, context_start=max(0, a - 25), context_end=a,
                        partial_tail=b - a < 5 - 1e-7))
    return out

def union_length(ranges):
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged)

class Store:
    def __init__(self, bundle, work=None):
        self.root = Path(bundle).resolve()
        self.manifest = json.loads((self.root / 'dataset/manifest.json').read_text('utf-8'))
        expected = self.manifest['dataset_hash']
        require(digest({k:v for k,v in self.manifest.items() if k != 'dataset_hash'}) == expected,
                'Manifest đã thay đổi; cần tạo bộ mới, không ghi vào kho hiện tại.')
        self.config = json.loads((self.root / 'reviewer.json').read_text('utf-8'))
        self.reviewer = self.config['reviewer_id']
        self.work = Path(work).resolve() if work else self.root / 'work'
        self.work.mkdir(parents=True, exist_ok=True)
        self.db_path = self.work / 'annotations.sqlite3'
        self.lock = threading.RLock()
        self.sessions = {s['id']:s for s in self.manifest['sessions']}
        self.tasks = {w['id']:w for s in self.sessions.values() for w in windows(s)}
        self.maps = {}
        self.backup_warning = None
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, kind TEXT, revision INTEGER, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS history(seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT, kind TEXT,
                    previous TEXT, current TEXT NOT NULL, action TEXT, at TEXT);
                CREATE TABLE IF NOT EXISTS submissions(id TEXT PRIMARY KEY, checksum TEXT, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS exposure(seq INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS forms(session_id TEXT PRIMARY KEY, revision INTEGER, body TEXT NOT NULL);
            ''')
            identity = canonical({'dataset_hash':expected, 'reviewer_id':self.reviewer,
                                  'workspace_id':self.config['workspace_id'], 'schema_version':SCHEMA_VERSION})
            row = db.execute("SELECT body FROM meta WHERE key='identity'").fetchone()
            require(not row or row[0] == identity, 'Kho này thuộc người/bộ/phiên bản khác. Không đổi reviewer.json trên kho cũ.')
            db.execute("INSERT OR IGNORE INTO meta VALUES('identity',?)", (identity,))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=15)
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA synchronous=FULL')
        try:
            with db:
                yield db
        finally:
            db.close()

    def get_map(self, sid):
        require(sid in self.sessions, 'Không có phiên này.')
        if sid not in self.maps:
            self.maps[sid] = json.loads((self.root / 'dataset' / (sid + '.json')).read_text('utf-8'))
        return self.maps[sid]

    def records(self, kind=None, db=None):
        if db is None:
            with self.connect() as c:
                return self.records(kind, c)
        rows = db.execute('SELECT body FROM records' + (' WHERE kind=?' if kind else ''), (kind,) if kind else ())
        return [json.loads(r[0]) for r in rows]

    def meta(self, key, default=None):
        with self.connect() as db:
            row = db.execute('SELECT body FROM meta WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key, value):
        with self.lock, self.connect() as db:
            db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)', (key, canonical(value)))

    def validate(self, kind, x, imported=False):
        require(isinstance(x, dict), 'Bản ghi phải là đối tượng.')
        require(x.get('reviewer_id', self.reviewer) == self.reviewer or self.reviewer == 'COORD', 'Sai người chấm.')
        require(kind in {'rating', 'event', 'coverage', 'adjudication'}, 'Loại bản ghi không hợp lệ.')
        if kind == 'adjudication':
            require(self.reviewer == 'COORD', 'Chỉ người điều phối lưu kết luận.')
            require(x.get('status') in {'agreed', 'unresolved', 'unknown'}, 'Chọn trạng thái kết luận.')
            require(bool(x.get('reason', '').strip()) and bool(x.get('author', '').strip()), 'Ghi người kết luận và lý do.')
            subs = {s['id']:s for s in self.submissions()}
            refs = x.get('submission_ids', [])
            require(len(refs) == 2 and all(i in subs for i in refs), 'Phải tham chiếu hai bản nộp đã nhập.')
            require({subs[i]['reviewer_id'] for i in refs} == {'A', 'B'}, 'Cần bản A và B.')
            record_ids={r['id'] for i in refs for r in subs[i]['records']}
            require(bool(x.get('source_record_ids')) and all(i in record_ids for i in x['source_record_ids']), 'Kết luận cần tham chiếu nhãn nguồn có trong hai bản nộp.')
            require(x.get('session_id') in self.sessions, 'Sai phiên kết luận.')
            return x
        sid = x.get('session_id')
        require(sid in self.sessions, 'Sai phiên.')
        s = self.sessions[sid]
        if kind == 'rating':
            w = self.tasks.get(x.get('task_id'))
            require(w is not None and w['session_id'] == sid and not w['partial_tail'], 'Đoạn không thuộc mẫu 5 giây đầy đủ.')
            scale = x.get('scale_type', 'observation')
            require(scale in {'observation', 'kss_observer_estimate'}, 'Sai thang quan sát.')
            if scale != 'observation':
                require(x['task_id'] in self.manifest.get('observer_tasks', []), 'Lượt 1–9 chưa được giao.')
            allowed = {'O0', 'O1', 'O2', 'unknown', None} if scale == 'observation' else set(range(1, 10)) | {'unknown', None}
            require(x.get('value') in allowed and not isinstance(x.get('value'), bool), 'Giá trị nhãn không hợp lệ.')
            require(x.get('status') in {'draft', 'completed'}, 'Sai trạng thái nhãn.')
            require(x['status'] != 'completed' or x.get('value') is not None, 'Chưa chọn mức; không thể hoàn thành.')
            require(x.get('value') != 'unknown' or bool(x.get('unknown_reason', '').strip()), 'Chọn lý do không xác định.')
            x.update({k:w[k] for k in ['target_start', 'target_end', 'context_start', 'context_end']})
            x['scale_type'] = scale
            x['sync_status'] = s['sync_status']
            # This tool never authorizes a forecasting/training data set.
            x['forecast_training_eligible'] = False
        else:
            a, b = x.get('start'), x.get('end')
            require(finite(a) and finite(b) and 0 <= a < b <= s['duration'] + 1e-8, 'Cần 0 ≤ bắt đầu < kết thúc ≤ cuối phiên (giây nguồn).')
            if kind == 'coverage':
                require(x.get('status') in {'reviewed', 'unobservable', 'unreviewed', 'cancelled'}, 'Chọn tình trạng khoảng rà.')
                require(x.get('quality') in {'adequate', 'limited', 'unobservable'}, 'Chọn chất lượng hình ảnh.')
                require(x['status'] != 'reviewed' or x['quality'] != 'unobservable', 'Không nhìn được không phải đã rà đủ quan sát.')
            else:
                require(x.get('type') in EVENT_TYPES and x.get('side') in SIDES, 'Chọn loại sự kiện và bên.')
                require(x.get('status') in {'candidate', 'confirmed', 'cancelled'}, 'Chọn ứng viên / xác nhận / hủy.')
                require(x.get('confidence') in {'uncertain', 'clear'}, 'Chọn độ chắc.')
                for edge, field in [('onset', 'start'), ('offset', 'end')]:
                    idx = x.get(edge + '_frame')
                    frames = self.get_map(sid)['frames']
                    require(isinstance(idx, int) and 0 <= idx < len(frames), 'Biên cần khung đã xác nhận; dùng nút lấy khung gốc.')
                    f = frames[idx]
                    require(abs(x[field] - f['source_seconds']) < 1e-6, 'Biên không khớp khung nguồn.')
                    x[edge + '_mp4'] = f['player_pts']
                    x[edge + '_original_mp4'] = f['original_pts']
                require(not x.get('left_censored') or x['onset_frame'] == 0, 'Cờ cắt đầu chỉ dùng ở khung nguồn đầu tiên.')
                require(not x.get('right_censored') or x['offset_frame'] == len(self.get_map(sid)['frames']) - 1, 'Cờ cắt cuối chỉ dùng ở khung nguồn cuối cùng.')
                x['duration_seconds'] = b - a
                x['sync_status'] = s['sync_status']
        return x

    def save(self, kind, incoming, expected_revision=0, action='save'):
        with self.lock, self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            x = copy.deepcopy(incoming)
            rid = x.get('id') or str(uuid.uuid4())
            old = db.execute('SELECT body,revision,kind FROM records WHERE id=?', (rid,)).fetchone()
            if (old[1] if old else 0) != expected_revision:
                raise Conflict('Nhãn đã đổi ở tab khác. Bản nhập đang được giữ; tải lại trước khi sửa tiếp.')
            require(not old or old[2] == kind, 'Mã bản ghi thuộc loại khác.')
            if kind in {'event', 'coverage'}:
                require(self.meta('observation_locked', False), 'Khóa bản nộp mức trước khi rà sự kiện.')
            if kind == 'rating':
                scale=x.get('scale_type', 'observation')
                require(scale!='observation' or not self.meta('observation_locked', False), 'Nhãn mức đang khóa. Mở lại để tạo lần sửa mới.')
                require(scale!='kss_observer_estimate' or self.meta('observation_locked', False), 'Khóa lượt mức trước khi mở lượt 1–9 riêng.')
                prior = db.execute("SELECT id,body FROM records WHERE kind='rating'").fetchall()
                require(not any(i != rid and json.loads(b).get('task_id') == x.get('task_id') and json.loads(b).get('scale_type') == scale for i,b in prior), 'Đoạn đã có nhãn của thang này; tải lại nhãn hiện tại.')
            x['id'] = rid
            x['reviewer_id'] = self.reviewer
            x = self.validate(kind, x)
            stamp = now()
            x.update(revision=(old[1] if old else 0) + 1, created_at=json.loads(old[0])['created_at'] if old else stamp,
                     updated_at=stamp, protocol_version=self.manifest['protocol_version'])
            if kind == 'rating':
                x['future_exposure'] = bool(self.meta('future_exposure', False))
            body = canonical(x)
            db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?,?)', (rid,kind,x['revision'],body))
            db.execute('INSERT INTO history(id,kind,previous,current,action,at) VALUES(?,?,?,?,?,?)', (rid,kind,old[0] if old else None,body,action,stamp))
        self.backup_after_commit()
        return x

    def undo(self, rid, expected):
        with self.lock, self.connect() as db:
            row = db.execute('SELECT previous,current,kind FROM history WHERE id=? ORDER BY seq DESC LIMIT 1', (rid,)).fetchone()
        require(row is not None, 'Chưa có thay đổi để hoàn tác.')
        x = json.loads(row[0] or row[1])
        if row[0] is None:
            if row[2] == 'rating':x.update(value=None,status='draft',unknown_reason='',notes='',needs_review=False)
            else:x['status'] = 'cancelled'
        return self.save(row[2], x, expected, 'undo')

    def backup_after_commit(self):
        try:
            self.backup()
            self.backup_warning=None
        except (OSError, sqlite3.Error) as e:
            self.backup_warning='Nhãn đã ghi vào kho chính, nhưng chưa tạo được bản sao: '+str(e)

    def backup(self):
        # Rotate consistent online SQLite snapshots; never copy a live DB file.
        folder = self.work / 'backups'
        folder.mkdir(exist_ok=True)
        target = folder / ('backup-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M') + '.sqlite3')
        with self.lock, self.connect() as source, closing(sqlite3.connect(str(target) + '.tmp')) as dest:
            source.backup(dest)
        os.replace(str(target) + '.tmp', target)
        for p in sorted(folder.glob('backup-*.sqlite3'))[:-12]:
            p.unlink()
        return target

    def log_exposure(self, data):
        require(data.get('session_id') in self.sessions, 'Sai phiên xem.')
        require(data.get('pass') in {'observation', 'events', 'kss_observer_estimate', 'coordinator'}, 'Sai lượt xem.')
        data = {k:data.get(k) for k in ['session_id','pass','task_id','source_seconds','action']}
        data['at'] = now()
        with self.connect() as db:
            db.execute('INSERT INTO exposure(body) VALUES(?)', (canonical(data),))
        if data['pass'] == 'events':
            self.set_meta('future_exposure', True)

    def forms(self):
        with self.connect() as db:
            return {sid:json.loads(body) for sid,body in db.execute('SELECT session_id,body FROM forms')}

    def save_form(self, sid, data, expected=0):
        require(sid in self.sessions and isinstance(data, dict), 'Sai bản nháp biểu mẫu sự kiện.')
        require(len(canonical(data)) < 100000, 'Bản nháp quá lớn.')
        with self.lock, self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT revision FROM forms WHERE session_id=?',(sid,)).fetchone()
            if (row[0] if row else 0) != expected:
                raise Conflict('Bản nháp sự kiện đã đổi ở tab khác; không ghi đè. Giữ bản nhập rồi tải lại.')
            form=dict(session_id=sid,revision=expected+1,data=data,updated_at=now())
            db.execute('INSERT OR REPLACE INTO forms VALUES(?,?,?)',(sid,form['revision'],canonical(form)))
        self.backup_after_commit()
        return form

    def progress(self, records=None):
        records = records if records is not None else self.records()
        ids = {w['id'] for w in self.tasks.values() if not w['partial_tail'] and self.sessions[w['session_id']]['role'] == 'pilot'}
        ratings = [r for r in records if r.get('task_id') in ids and r.get('scale_type') == 'observation']
        completed = sum(r['status'] == 'completed' for r in ratings)
        coverage = [r for r in records if 'quality' in r and r.get('status') in {'reviewed','unobservable'}]
        reviewed = sum(union_length([(r['start'], r['end']) for r in coverage if r['session_id'] == s['id']]) for s in self.sessions.values() if s['role'] == 'pilot')
        duration = sum(s['duration'] for s in self.sessions.values() if s['role'] == 'pilot')
        observer_ids=set(self.manifest.get('observer_tasks',[]))
        observer_completed=sum(r.get('task_id') in observer_ids and r.get('scale_type')=='kss_observer_estimate' and r.get('status')=='completed' for r in records)
        return dict(total=len(ids), completed=completed, draft=sum(r['status']=='draft' for r in ratings), missing=len(ids)-completed,
                    unknown=sum(r.get('value')=='unknown' for r in ratings), reviewed_seconds=reviewed, total_seconds=duration,
                    observer_total=len(observer_ids),observer_completed=observer_completed)

    def submissions(self):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute('SELECT body FROM submissions ORDER BY rowid')]

    def export(self, phase='progress'):
        require(self.reviewer in {'A','B'}, 'Chỉ người chấm xuất bản nộp độc lập.')
        require(phase in {'progress','observation','final'}, 'Sai loại bản nộp.')
        with self.lock:
            records = self.records()
            p = self.progress(records)
            if phase in {'observation','final'}:
                require(p['missing'] == 0, f"Còn {p['missing']} đoạn chưa hoàn thành.")
            if phase == 'final':
                require(self.meta('observation_locked', False), 'Khóa mức trước khi nộp cuối.')
                require(p['reviewed_seconds'] >= p['total_seconds'] - 1e-6, 'Còn khoảng chưa rà; không thể gọi là bản hoàn tất.')
                require(p['observer_completed']==p['observer_total'], 'Còn đoạn 1–9 đã giao chưa hoàn thành.')
            with self.connect() as db:
                hist = [dict(zip(['id','kind','previous','current','action','at'], r)) for r in db.execute('SELECT id,kind,previous,current,action,at FROM history ORDER BY seq')]
                exposure = [json.loads(r[0]) for r in db.execute('SELECT body FROM exposure ORDER BY seq')]
            sub = dict(id=str(uuid.uuid4()), schema_version=SCHEMA_VERSION, app_version=APP_VERSION,
                       dataset_id=self.manifest['dataset_id'], dataset_hash=self.manifest['dataset_hash'],
                       protocol_version=self.manifest['protocol_version'], reviewer_id=self.reviewer,
                       workspace_id=self.config['workspace_id'], exported_at=now(), phase=phase,
                       records=records, history=hist, exposure=exposure, forms=self.forms(), progress=p,
                       observation_locked=bool(self.meta('observation_locked', False) or phase=='observation'))
            sub['checksum'] = digest(sub)
            path = self.work / 'exports' / f"{sub['dataset_id']}_{self.reviewer}_{sub['id']}.json"
            atomic_json(path, sub)
            with self.connect() as db:
                db.execute('INSERT INTO submissions VALUES(?,?,?)', (sub['id'],sub['checksum'],canonical(sub)))
            if phase == 'observation':
                self.set_meta('observation_locked', True)
            self.backup_after_commit()
        return sub, path

    def preview_import(self, sub):
        require(isinstance(sub, dict), 'Tệp không phải bản nộp JSON.')
        require(sub.get('schema_version') == SCHEMA_VERSION, 'Không tương thích phiên bản dữ liệu.')
        require(sub.get('dataset_id') == self.manifest['dataset_id'] and sub.get('dataset_hash') == self.manifest['dataset_hash'], 'Sai bộ hoặc dấu nhận biết dữ liệu.')
        require(sub.get('protocol_version') == self.manifest['protocol_version'], 'Khác phiên bản hướng dẫn.')
        reviewer = sub.get('reviewer_id')
        require(reviewer in {'A','B'} and (self.reviewer == 'COORD' or reviewer == self.reviewer), 'Sai người chấm; không nhập nhãn B vào kho A.')
        require(sub.get('checksum') == digest({k:v for k,v in sub.items() if k != 'checksum'}), 'Nội dung tệp đã thay đổi hoặc checksum sai.')
        require(sub.get('phase') in {'progress','observation','final'}, 'Sai loại bản nộp.')
        uuid.UUID(sub['id'])
        with self.connect() as db:
            old = db.execute('SELECT checksum FROM submissions WHERE id=?', (sub['id'],)).fetchone()
        if old:
            if old[0] != sub['checksum']:
                raise Conflict('Cùng mã bản nộp nhưng nội dung khác. Giữ nguyên kho; kiểm lại tệp.')
            return dict(duplicate=True, records=len(sub['records']), reviewer_id=reviewer, phase=sub['phase'])
        seen, rating_keys = set(), set()
        for sid,form in sub.get('forms',{}).items():
            require(sid in self.sessions and form.get('session_id')==sid and isinstance(form.get('data'),dict) and isinstance(form.get('revision'),int), 'Bản nháp biểu mẫu không hợp lệ.')
            current=self.forms().get(sid)
            if self.reviewer!='COORD' and current and canonical(current)!=canonical(form):
                raise Conflict('Bản nháp biểu mẫu khác kho hiện tại; nhập vào kho trống để khôi phục.')
        for r in sub['records']:
            require(r.get('reviewer_id') == reviewer and r.get('protocol_version') == self.manifest['protocol_version'], 'Bản ghi có người/phiên bản không khớp.')
            uuid.UUID(r['id'])
            require(r['id'] not in seen and isinstance(r.get('revision'), int) and r['revision'] > 0, 'Trùng ID hoặc revision không hợp lệ.')
            seen.add(r['id'])
            kind = record_kind(r)
            require(kind != 'adjudication', 'Bản nộp độc lập không chứa kết luận thảo luận.')
            self.validate(kind, copy.deepcopy(r), True)
            if kind == 'rating':
                key = (r['task_id'], r['scale_type'])
                require(key not in rating_keys, 'Trùng đoạn/thang trong bản nộp.')
                rating_keys.add(key)
            if self.reviewer != 'COORD':
                current = next((v for v in self.records() if v['id']==r['id']), None)
                if current and canonical(current) != canonical(r):
                    raise Conflict('Kho đã có nội dung khác cho nhãn này. Nhập vào kho trống hoặc đối chiếu lịch sử; không tự ghi đè.')
                if kind == 'rating':
                    require(not any(v.get('task_id')==r['task_id'] and v.get('scale_type')==r['scale_type'] and v['id']!=r['id'] for v in self.records('rating')), 'Kho có nhãn khác ID cho cùng đoạn; không ghi đè.')
        p = self.progress(sub['records'])
        if sub['phase'] in {'observation','final'}:
            require(p['missing']==0, 'Bản nộp tự khai hoàn tất nhưng thiếu nhãn mức.')
        if sub['phase']=='final':
            require(sub.get('observation_locked') and p['reviewed_seconds']>=p['total_seconds']-1e-6, 'Bản cuối chưa khóa mức hoặc thiếu khoảng rà.')
            require(p['observer_completed']==p['observer_total'], 'Bản cuối thiếu lượt 1–9 đã giao.')
        return dict(duplicate=False, records=len(seen), reviewer_id=reviewer, phase=sub['phase'], progress=p,
                    schema_version=SCHEMA_VERSION, protocol_version=sub['protocol_version'])

    def import_submission(self, sub):
        with self.lock:
            preview = self.preview_import(sub)
            if preview['duplicate']:
                return preview
            with self.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                db.execute('INSERT INTO submissions VALUES(?,?,?)', (sub['id'],sub['checksum'],canonical(sub)))
                if self.reviewer != 'COORD':
                    for r in sub['records']:
                        db.execute('INSERT OR IGNORE INTO records VALUES(?,?,?,?)', (r['id'],record_kind(r),r['revision'],canonical(r)))
                    for h in sub.get('history', []):
                        db.execute('INSERT INTO history(id,kind,previous,current,action,at) VALUES(?,?,?,?,?,?)', tuple(h[k] for k in ['id','kind','previous','current','action','at']))
                    for e in sub.get('exposure', []):
                        db.execute('INSERT INTO exposure(body) VALUES(?)', (canonical(e),))
                    for sid,form in sub.get('forms',{}).items():
                        db.execute('INSERT OR IGNORE INTO forms VALUES(?,?,?)',(sid,form['revision'],canonical(form)))
                    db.execute("INSERT OR REPLACE INTO meta VALUES('observation_locked',?)", (canonical(bool(sub.get('observation_locked'))),))
                    db.execute("INSERT OR REPLACE INTO meta VALUES('future_exposure',?)", (canonical(any(e.get('pass')=='events' for e in sub.get('exposure', []))),))
            self.backup_after_commit()
        return preview

def record_kind(r):
    return 'rating' if 'task_id' in r else 'coverage' if 'quality' in r else 'event' if 'onset_frame' in r else 'adjudication'

def compare(store, aid, bid, threshold=0.1, tolerance=0.0):
    require(store.reviewer == 'COORD', 'Chỉ gói điều phối có đối chiếu.')
    require(finite(threshold) and 0 <= threshold <= 1 and finite(tolerance) and 0 <= tolerance <= 10, 'Ngưỡng IoU 0–1, dung sai 0–10 giây.')
    subs = {s['id']:s for s in store.submissions()}
    require(aid in subs and bid in subs, 'Chọn đủ hai bản nộp.')
    a,b = subs[aid],subs[bid]
    require(a['reviewer_id']=='A' and b['reviewer_id']=='B' and a['phase']==b['phase']=='final', 'Đối chiếu độc lập chỉ mở khi có bản hoàn tất A và B.')
    result = dict(submission_ids=[aid,bid], algorithm='greedy descending IoU, one-to-one; candidates separate', threshold=threshold, tolerance_seconds=tolerance,
                  limitations='Đồng thuận không phải độ chính xác KSS tự báo. Mẫu nhỏ/lệch lớp làm kappa không ổn định. Nhóm luyện tập không tính.')
    for scale, values in [('observation',['O0','O1','O2']),('kss_observer_estimate',list(range(1,10)))]:
        tasks = [w for w in store.tasks.values() if not w['partial_tail'] and store.sessions[w['session_id']]['role']=='pilot' and (scale=='observation' or w['id'] in store.manifest.get('observer_tasks',[]))]
        ra = {r['task_id']:r for r in a['records'] if r.get('scale_type')==scale}
        rb = {r['task_id']:r for r in b['records'] if r.get('scale_type')==scale}
        matrix = [[0 for _ in values] for _ in values]
        rows, diffs = [], []
        unknown = {'A':0,'B':0}; missing = {'A':0,'B':0}
        for w in tasks:
            x,y = ra.get(w['id']),rb.get(w['id'])
            for who,r in [('A',x),('B',y)]:
                missing[who] += not r or r.get('status')!='completed'
                unknown[who] += bool(r and r.get('value')=='unknown')
            vx = x.get('value') if x and x['status']=='completed' else None
            vy = y.get('value') if y and y['status']=='completed' else None
            rows.append(dict(task=w,A=x,B=y,disagreement=vx!=vy))
            if vx in values and vy in values:
                i,j=values.index(vx),values.index(vy);matrix[i][j]+=1;diffs.append(abs(i-j))
        n=len(diffs);k=len(values)
        observed=sum(matrix[i][j]*((i-j)/(k-1))**2 for i in range(k) for j in range(k))/n if n else 0
        expected=sum(sum(matrix[i])*sum(matrix[z][j] for z in range(k))*((i-j)/(k-1))**2 for i in range(k) for j in range(k))/(n*n) if n else 0
        result[scale]=dict(total=len(tasks),common_known=n,unknown=unknown,missing=missing,values=values,matrix=matrix,rows=rows,
                           exact=sum(d==0 for d in diffs),one=sum(d==1 for d in diffs),two_or_more=sum(d>=2 for d in diffs),
                           exact_rate=sum(d==0 for d in diffs)/n if n else None,
                           one_rate=sum(d==1 for d in diffs)/n if n else None,two_or_more_rate=sum(d>=2 for d in diffs)/n if n else None,
                           weighted_kappa=1-observed/expected if expected>1e-12 else None,
                           sample_warning=n<50 or expected<=1e-12)
    pilot = {s['id'] for s in store.sessions.values() if s['role']=='pilot'}
    ea=[r for r in a['records'] if r.get('onset_frame') is not None and r['session_id'] in pilot and r['status']=='confirmed']
    eb=[r for r in b['records'] if r.get('onset_frame') is not None and r['session_id'] in pilot and r['status']=='confirmed']
    pairs=[]
    for i,x in enumerate(ea):
        for j,y in enumerate(eb):
            if x['session_id']!=y['session_id'] or x['type']!=y['type'] or x['side']!=y['side']:
                continue
            inter=max(0,min(x['end'],y['end'])-max(x['start'],y['start']))
            union=max(x['end'],y['end'])-min(x['start'],y['start'])
            iou=inter/union
            if (inter>0 and iou>=threshold) or (tolerance>0 and max(abs(x['start']-y['start']),abs(x['end']-y['end']))<=tolerance):
                pairs.append((iou,i,j))
    useda,usedb,matched=set(),set(),[]
    for iou,i,j in sorted(pairs,reverse=True):
        if i in useda or j in usedb:continue
        useda.add(i);usedb.add(j)
        matched.append(dict(A=ea[i],B=eb[j],iou=iou,onset_delta=eb[j]['start']-ea[i]['start'],offset_delta=eb[j]['end']-ea[i]['end']))
    result['events']=dict(matched=matched,only_A=[r for i,r in enumerate(ea) if i not in useda],only_B=[r for j,r in enumerate(eb) if j not in usedb],
                          candidates_A=[r for r in a['records'] if r.get('onset_frame') is not None and r['session_id'] in pilot and r['status']=='candidate'],
                          candidates_B=[r for r in b['records'] if r.get('onset_frame') is not None and r['session_id'] in pilot and r['status']=='candidate'])
    result['adjudications']=store.records('adjudication')
    return result
