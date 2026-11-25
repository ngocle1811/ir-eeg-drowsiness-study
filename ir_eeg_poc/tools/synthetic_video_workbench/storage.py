import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path

TZ = timezone(timedelta(hours=7))


def now():
    return datetime.now(TZ).isoformat(timespec='milliseconds')


def ident(prefix):
    return prefix + '_' + uuid.uuid4().hex[:12]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def write(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')
    temp.replace(path)


class Invalid(ValueError):
    pass


class Conflict(Invalid):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'workbench.sqlite3'
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            require(version <= 1, 'Cơ sở dữ liệu mới hơn phần mềm; không hạ phiên bản.')
            if version < 1:
                db.executescript(Path(__file__).with_name('migrations').joinpath('001_initial.sql').read_text('utf-8'))
                db.execute('PRAGMA user_version=1')

    @contextmanager
    def connect(self, transaction=False):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            if transaction:
                db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def get(self, kind, id, db=None):
        if db is None:
            with self.connect() as conn:
                return self.get(kind, id, conn)
        row = db.execute('SELECT body FROM records WHERE kind=? AND id=?', (kind, id)).fetchone()
        require(row is not None, f'Không có {kind}: {id}')
        return json.loads(row[0])

    def all(self, kind, db=None):
        if db is None:
            with self.connect() as conn:
                return self.all(kind, conn)
        return [json.loads(r[0]) for r in db.execute('SELECT body FROM records WHERE kind=? ORDER BY rowid', (kind,))]

    def put(self, kind, value, expected=None, db=None):
        if db is None:
            with self.connect(True) as conn:
                return self.put(kind, value, expected, conn)
        value = dict(value)
        row = db.execute('SELECT version FROM records WHERE kind=? AND id=?', (kind, value['id'])).fetchone()
        version = row[0] if row else 0
        if expected is not None and version != expected:
            raise Conflict('Bản ghi đã đổi ở phiên khác. Tải lại trước khi sửa; bản cũ vẫn được giữ.')
        value.update(version=version + 1, updated_at=now())
        body = canonical(value)
        db.execute('INSERT INTO records VALUES(?,?,?,?) ON CONFLICT(kind,id) DO UPDATE SET version=excluded.version,body=excluded.body',
                   (kind, value['id'], value['version'], body))
        db.execute('INSERT INTO history(kind,id,version,at,body) VALUES(?,?,?,?,?)',
                   (kind, value['id'], value['version'], value['updated_at'], body))
        return value

    def history(self, kind=None):
        with self.connect() as db:
            rows = db.execute('SELECT kind,body FROM history WHERE (? IS NULL OR kind=?) ORDER BY seq', (kind, kind))
            result=[]
            for k,b in rows:
                value=json.loads(b)
                value.setdefault('kind',k)
                value['record_kind']=k
                result.append(value)
            return result

    def backup(self, destination):
        """SQLite backup includes committed WAL pages; never copy a live db file."""
        destination = Path(destination).resolve()
        require(destination != self.path.resolve() and not destination.exists(), 'Bản sao lưu phải là tệp mới, khác kho đang chạy.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as source, sqlite3.connect(destination) as target:
            source.backup(target)
        return dict(path=str(destination), sha256=sha(destination), at=now())

    def restore_record(self, kind, id, historical_version, expected):
        """Restore as a new version; retain all intervening decisions/history."""
        with self.connect(True) as db:
            row = db.execute('SELECT body FROM history WHERE kind=? AND id=? AND version=?', (kind, id, historical_version)).fetchone()
            require(row is not None, 'Không tìm thấy phiên bản lịch sử.')
            value = json.loads(row[0])
            value['restored_from_version'] = historical_version
            return self.put(kind, value, expected, db)
