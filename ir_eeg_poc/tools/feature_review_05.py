"""Local plan-05 quality review with append-only decisions and original evidence."""
import argparse
import json
import secrets
import sqlite3
import threading
import webbrowser
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from werkzeug.serving import make_server


def create_app(project):
    project = Path(project).resolve()
    data = json.loads((project/'review_case_queue.json').read_text('utf-8'))
    cases = {row['id']: row for row in data['cases']}
    token = secrets.token_urlsafe(24)
    work = project/'review_work'
    work.mkdir(exist_ok=True)
    database = work/'quality_decisions.sqlite3'
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS history(seq INTEGER PRIMARY KEY, id TEXT, revision INTEGER, body TEXT, UNIQUE(id, revision))')
    app = Flask(__name__)

    def state():
        with closing(sqlite3.connect(database)) as db:
            history = [dict(json.loads(body), seq=seq) for seq,body in db.execute('SELECT seq,body FROM history ORDER BY seq')]
        return dict(records=list({row['id']: row for row in history}.values()), history=history)

    @app.before_request
    def local_only():
        if request.host.split(':')[0] not in ('127.0.0.1','localhost'):
            abort(403)
        if request.method=='POST' and request.headers.get('X-Review-Token')!=token:
            abort(403)

    @app.get('/')
    def index():
        return send_file(project/'XEM_KE_HOACH_05.html')

    @app.get('/api/data')
    def information():
        return jsonify(dict(data=data, token=token, **state()))

    @app.get('/api/health')
    def health():
        return jsonify(version='quality_review_05_v1', project=str(project))

    @app.get('/asset/<path:name>')
    def asset(name):
        allowed = {image for row in cases.values() for image in row.get('images',[])} | set(data.get('diagnostic_images',[]))
        if name not in allowed:
            abort(404)
        path = (project/name).resolve()
        if not path.is_relative_to(project):
            abort(403)
        return send_file(path)

    @app.get('/video/<case_id>')
    def video(case_id):
        if case_id not in cases:
            abort(404)
        return send_file(cases[case_id]['video_path'], conditional=True)

    @app.post('/api/save')
    def save():
        body = request.get_json()
        if not isinstance(body,dict) or body.get('case_id') not in cases:
            return jsonify(error='Đoạn cần lưu không hợp lệ.'),400
        if body.get('value') not in ('usable','not_usable','uncertain'):
            return jsonify(error='Chọn kết quả kiểm vùng cắt.'),400
        note = body.get('note','')
        if not isinstance(note,str) or len(note)>8000 or type(body.get('revision')) is not int:
            return jsonify(error='Nội dung hoặc phiên bản lưu không hợp lệ.'),400
        if body['value'] in ('not_usable','uncertain') and not note.strip():
            return jsonify(error='Ghi ngắn lý do chưa dùng được hoặc chưa chắc.'),400
        with closing(sqlite3.connect(database, timeout=10)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            current = db.execute('SELECT revision FROM history WHERE id=? ORDER BY seq DESC LIMIT 1',(body['case_id'],)).fetchone()
            revision = current[0] if current else 0
            if body['revision']!=revision:
                return jsonify(error='Có bản lưu mới. Tải lại trang trước khi sửa.'),409
            record = dict(id=body['case_id'], revision=revision+1, value=body['value'], note=note,
                reviewed_by='human_user', layer='specific_eye_crop_observability',
                source_clip_id=cases[body['case_id']]['source_id'], source_sha256=cases[body['case_id']]['source_sha256'],
                crop_version=cases[body['case_id']]['crop_version'],
                scope=cases[body['case_id']]['review_scope'], applies_to_other_clips=False,
                frame_eye_labels_created=False, observer_O=None, self_reported_KSS=None,
                updated_at=datetime.now(timezone.utc).isoformat())
            db.execute('INSERT INTO history(id,revision,body) VALUES(?,?,?)',
                (record['id'],record['revision'],json.dumps(record,ensure_ascii=False)))
        return jsonify(record=record, message='Đã lưu kết quả kiểm vùng cắt.')

    @app.get('/api/export')
    def export():
        return jsonify(dict(version='quality_review_05_v1', **state()))

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--port',type=int,default=64308)
    parser.add_argument('--open',action='store_true')
    args = parser.parse_args()
    project = args.project.resolve()
    running = project/'review_work/running.json'
    if running.exists():
        from urllib.request import urlopen
        previous = json.loads(running.read_text('utf-8'))
        try:
            with urlopen(previous['url']+'/api/health',timeout=1) as response:
                if json.load(response).get('project')==str(project):
                    if args.open:
                        webbrowser.open(previous['url'])
                    return
        except (OSError,ValueError):
            pass
    server = make_server('127.0.0.1',args.port,create_app(project),threaded=True)
    url = f'http://127.0.0.1:{server.server_port}'
    running.write_text(json.dumps(dict(url=url,project=str(project)),indent=2),'utf-8')
    if args.open:
        threading.Timer(.3,lambda:webbrowser.open(url)).start()
    server.serve_forever()


if __name__=='__main__':
    main()
