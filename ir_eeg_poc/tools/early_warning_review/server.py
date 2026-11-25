"""Review only the frozen plan-01 queue. Never write to the handed-over A store."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import urllib.request
import webbrowser
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

WEB=Path(__file__).with_name('web')
APP_ID='early_warning_queue_review_v1'


def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))


class Conflict(ValueError):pass


class Review:
    def __init__(self, project, work=None):
        self.project=Path(project).resolve()
        self.work=Path(work).resolve() if work else self.project/'work'
        self.work.mkdir(parents=True,exist_ok=True)
        self.queue_hash=sha(self.project/'queue.csv')
        with (self.project/'queue.csv').open(encoding='utf-8-sig',newline='') as f:self.queue=list(csv.DictReader(f))
        self.meta=read(self.project/'review_manifest.json')
        self.items={x['queue_id']:x for x in self.queue}
        self.token=secrets.token_hex(24)
        self.db=self.work/'review_decisions.sqlite3'
        self.sessions=self.meta['sessions']
        self.media={sid:Path(s['player_file']) for sid,s in self.sessions.items()}
        for sid,s in self.sessions.items():
            if not self.media[sid].is_file() or sha(self.media[sid])!=s['player_sha256']:
                raise ValueError(f'Video bản xem thiếu hoặc đã thay đổi: {sid}')
        with closing(sqlite3.connect(self.db)) as db,db:
            db.execute('CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1),queue_hash TEXT)')
            db.execute('INSERT OR IGNORE INTO identity VALUES(1,?)',(self.queue_hash,))
            if db.execute('SELECT queue_hash FROM identity').fetchone()[0]!=self.queue_hash:
                raise ValueError('Danh sách đã thay đổi; cần thư mục lưu của lượt mới.')
            db.execute('CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY,queue_id TEXT,revision INTEGER,body TEXT,UNIQUE(queue_id,revision))')

    def state(self):
        with closing(sqlite3.connect(self.db)) as db:
            history=[dict(json.loads(body),seq=seq) for seq,body in db.execute('SELECT seq,body FROM history ORDER BY seq')]
        latest={r['queue_id']:r for r in history}
        return latest,history

    def save(self,x):
        qid=x.get('queue_id')
        if qid not in self.items:raise ValueError('Mục không thuộc hàng đợi này.')
        label=x.get('label') or None
        if label not in (None,'O0','O1','O2','unknown'):raise ValueError('Nhãn không hợp lệ.')
        note=x.get('note','')
        reason=x.get('unknown_reason','')
        if not isinstance(note,str) or len(note)>10000:raise ValueError('Nhận xét tối đa 10.000 ký tự.')
        if not isinstance(reason,str) or len(reason)>2000:raise ValueError('Lý do không hợp lệ.')
        complete=x.get('complete') is True
        if complete and label is None:raise ValueError('Chọn O0/O1/O2 hoặc Chưa xác định trước khi hoàn tất.')
        if complete and label=='unknown' and not (reason.strip() or note.strip()):
            raise ValueError('Ghi lý do chưa xác định, ví dụ thiếu ảnh hoặc chưa phân biệt được mức.')
        if not complete and not note.strip() and label is None and not x.get('viewed'):
            raise ValueError('Chưa có nhận xét hoặc quyết định để lưu.')
        expected=x.get('expected_revision',0)
        if type(expected) is not int or expected<0:raise ValueError('Phiên bản không hợp lệ.')
        item=self.items[qid]
        with closing(sqlite3.connect(self.db)) as db,db:
            db.execute('BEGIN IMMEDIATE')
            previous=db.execute('SELECT revision,body FROM history WHERE queue_id=? ORDER BY revision DESC LIMIT 1',(qid,)).fetchone()
            revision=previous[0] if previous else 0
            if expected!=revision:raise Conflict('Mục vừa được sửa ở cửa sổ khác. Bản nhập vẫn được giữ; tải lại để xem quyết định mới trước khi lưu tiếp.')
            old=json.loads(previous[1]) if previous else None
            if not complete and old and old['status']=='completed' and label==old['label']:
                complete=True
                if label=='unknown' and not (reason.strip() or note.strip()):
                    raise ValueError('Giữ lý do chưa xác định khi sửa quyết định đã lưu.')
            record=dict(queue_id=qid,task_ids=json.loads(item['task_ids']),session_id=item['session_id'],
                source_key=item['source_key'],subject_id=int(item['subject_id']),
                start_seconds=float(item['start_seconds']),end_seconds=float(item['end_seconds']),
                original_observer_O=item['existing_label'] or None,label=label,note=note,
                unknown_reason=reason,status='completed' if complete else 'note_saved',
                viewed=x.get('viewed') is True,revision=revision+1,updated_at=now(),
                reviewer='user_of_plan01_review_interface',provenance='supplemental_user_review_after_plan01',
                layer='observer_O',note_layer='observation_hint',queue_sha256=self.queue_hash,
                source_labels_overwritten=False,forecast_training_eligible=False)
            db.execute('INSERT INTO history(queue_id,revision,body) VALUES(?,?,?)',(qid,revision+1,canonical(record)))
        return record

    def bootstrap(self):
        latest,_=self.state()
        return dict(app_id=APP_ID,token=self.token,queue=self.queue,records=latest,meta=self.meta,
                    work_directory=str(self.work),test_mode=bool(self.meta.get('test_mode')))

    def export(self):
        latest,history=self.state()
        doc=dict(app_id=APP_ID,exported_at=now(),queue_sha256=self.queue_hash,queue=self.queue,
                 records=list(latest.values()),history=history,
                 completed_count=sum(r['status']=='completed' for r in latest.values()),
                 source_plan01_directory=self.meta['source_inventory'],
                 source_labels_overwritten=False,training_ready=False)
        doc['checksum_sha256']=hashlib.sha256(canonical(doc).encode()).hexdigest()
        exports=self.work/'exports';exports.mkdir(exist_ok=True)
        name='review_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+'.json'
        (exports/name).write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n','utf-8')
        return doc,name


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def reply(self,status,obj,mime='application/json; charset=utf-8',headers=None):
            body=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            for k,v in {'Content-Type':mime,'Content-Length':str(len(body)),'Cache-Control':'no-store',
                        'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer',
                        'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'",**(headers or {})}.items():self.send_header(k,v)
            self.end_headers();self.wfile.write(body)
        def valid_host(self):return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
        def do_GET(self):
            try:
                if not self.valid_host():return self.reply(403,{'error':'Chỉ mở trên máy này.'})
                path=urlsplit(self.path).path
                if path=='/api/health':return self.reply(200,dict(app_id=APP_ID,queue_hash=app.queue_hash,project=str(app.project)))
                if path=='/api/state':return self.reply(200,app.bootstrap())
                if path=='/api/history':
                    qid=parse_qs(urlsplit(self.path).query).get('queue_id',[''])[0]
                    if qid not in app.items:return self.reply(400,{'error':'Không có mục này.'})
                    _,history=app.state()
                    return self.reply(200,[r for r in history if r['queue_id']==qid])
                if path=='/api/export':
                    doc,name=app.export()
                    return self.reply(200,json.dumps(doc,ensure_ascii=False,indent=2).encode('utf-8'),headers={'Content-Disposition':f'attachment; filename="{name}"'})
                if path.startswith('/media/'):
                    sid=path[len('/media/'):].removesuffix('.mp4')
                    if sid not in app.media or path!=f'/media/{sid}.mp4':return self.reply(404,{'error':'Không có video.'})
                    return self.media(app.media[sid])
                files={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
                if path in files:
                    mime={'/':'text/html','/app.js':'application/javascript','/style.css':'text/css'}[path]
                    return self.reply(200,(WEB/files[path]).read_bytes(),mime+'; charset=utf-8')
                return self.reply(404,{'error':'Không tìm thấy.'})
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as e:self.reply(500,{'error':str(e)})
        def do_POST(self):
            try:
                if not self.valid_host() or self.headers.get('X-App-Token')!=app.token:return self.reply(403,{'error':'Phiên kết nối hết hiệu lực. Tải lại trang.'})
                if self.headers.get('Origin') not in (None,f'http://{self.headers.get("Host")}'):return self.reply(403,{'error':'Nguồn yêu cầu không hợp lệ.'})
                if urlsplit(self.path).path!='/api/save':return self.reply(404,{'error':'Không có thao tác này.'})
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=65536:raise ValueError('Nội dung lưu rỗng hoặc quá dài.')
                record=app.save(json.loads(self.rfile.read(size)))
                return self.reply(200,dict(record=record,saved=True))
            except Conflict as e:return self.reply(409,dict(error=str(e),saved=False))
            except (ValueError,TypeError,KeyError) as e:return self.reply(400,dict(error=str(e),saved=False))
            except Exception:return self.reply(500,dict(error='Chưa lưu được xuống ổ đĩa. Giữ nguyên bản nhập và thử lại.',saved=False))
        def media(self,path):
            size=path.stat().st_size;a,b,status=0,path.stat().st_size-1,200
            request=self.headers.get('Range')
            if request:
                m=re.fullmatch(r'bytes=(\d*)-(\d*)',request)
                if not m or not any(m.groups()):return self.reply(416,b'',headers={'Content-Range':f'bytes */{size}'})
                start,end=m.groups()
                if start:a=int(start);b=min(int(end),b) if end else b
                else:a=max(0,size-int(end))
                if a>=size or a>b:return self.reply(416,b'',headers={'Content-Range':f'bytes */{size}'})
                status=206
            self.send_response(status);self.send_header('Content-Type','video/mp4');self.send_header('Accept-Ranges','bytes')
            self.send_header('Content-Length',str(b-a+1))
            if status==206:self.send_header('Content-Range',f'bytes {a}-{b}/{size}')
            self.end_headers()
            try:
                with path.open('rb') as f:
                    f.seek(a);left=b-a+1
                    while left:
                        block=f.read(min(left,256*1024))
                        if not block:break
                        self.wfile.write(block);left-=len(block)
            except (BrokenPipeError,ConnectionResetError):pass
    return Handler


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--no-browser',action='store_true');args=ap.parse_args()
    project=args.project.resolve();work=project/'work';work.mkdir(exist_ok=True)
    running=work/'running.json'
    if running.exists():
        old=read(running)
        try:
            with urllib.request.urlopen(old['url']+'api/health',timeout=1) as response:health=json.load(response)
            if health.get('app_id')==APP_ID and health.get('project')==str(project) and health.get('queue_hash')==sha(project/'queue.csv'):
                if not args.no_browser:webbrowser.open(old['url'])
                return
        except Exception:pass
    app=Review(project)
    http=ThreadingHTTPServer(('127.0.0.1',0),handler(app));http.daemon_threads=True
    url=f'http://127.0.0.1:{http.server_port}/'
    running.write_text(json.dumps(dict(url=url,pid=os.getpid(),app_id=APP_ID,project=str(project)),indent=2),'utf-8')
    if not args.no_browser:webbrowser.open(url)
    try:http.serve_forever(poll_interval=.25)
    finally:http.server_close()


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        # pythonw has no visible console; leave a readable diagnostic beside the launcher.
        if '--project' in __import__('sys').argv:
            target=Path(__import__('sys').argv[__import__('sys').argv.index('--project')+1])/'LOI_KHOI_DONG.txt'
            target.write_text(traceback.format_exc(),'utf-8')
        raise
