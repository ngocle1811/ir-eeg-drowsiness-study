"""Loopback-only HTTP app; no generic filesystem-serving endpoint."""
import argparse
import functools
import json
import mimetypes
import os
import re
import secrets
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from core import Store, Invalid, Conflict, atomic_json, file_hash, compare, APP_VERSION

WEB = Path(__file__).resolve().parent / 'web'

def decode_source_frame(path, frame_info):
    import av
    ticks = frame_info['original_pts_ticks']
    with av.open(str(path)) as container:
        container.seek(ticks, stream=container.streams.video[0], backward=True, any_frame=False)
        for frame in container.decode(video=0):
            if frame.pts == ticks:
                codec = av.CodecContext.create('mjpeg', 'w')
                codec.width = frame.width
                codec.height = frame.height
                codec.pix_fmt = 'yuvj420p'
                packets = codec.encode(frame.reformat(format='yuvj420p')) + codec.encode(None)
                return b''.join(bytes(packet) for packet in packets)
            if frame.pts > ticks:
                break
    raise Invalid('Không xác nhận được khung gốc; không cho đặt biên.')


class App:
    def __init__(self, bundle, work=None):
        self.store=Store(bundle,work)
        self.token=secrets.token_hex(24)
        self.server=None
        self.exact_lock=threading.Lock()
        self.health=[]
        for s in self.store.sessions.values():
            errors=[]
            for rel,expected in [(s['source_file'],s['source_hashes']['video']),(s['player_file'],s['player_sha256']),
                                 ('dataset/'+s['id']+'.json',s['map_sha256'])]:
                p=self.safe_path(rel)
                if not p.is_file() or file_hash(p)!=expected:errors.append('Thiếu hoặc thay đổi '+rel)
            self.health.append(dict(session_id=s['id'],ok=not errors,errors=errors))
        p=self.store.root/'dataset/protocol_v0.md'
        self.protocol_ok=p.is_file() and file_hash(p)==self.store.manifest['protocol_sha256']

    def safe_path(self, relative):
        p=(self.store.root/relative).resolve()
        if not p.is_relative_to(self.store.root):raise Invalid('Đường dẫn nằm ngoài gói.')
        return p

    @functools.lru_cache(maxsize=48)
    def exact(self,sid,index):
        s=self.store.sessions[sid];m=self.store.get_map(sid);f=m['frames'][index]
        with self.exact_lock:
            return decode_source_frame(self.safe_path(s['source_file']), f)

    def bootstrap(self):
        s=self.store
        return dict(manifest=s.manifest,reviewer=s.config,app_version=APP_VERSION,token=self.token,
                    records=s.records(),forms=s.forms(),observation_locked=s.meta('observation_locked',False),
                    future_exposure=s.meta('future_exposure',False),progress=s.progress(),health=self.health,
                    protocol_ok=self.protocol_ok,write_ok=True,resume=s.meta('resume',None),
                    submissions=[{k:x[k] for k in ['id','reviewer_id','phase','exported_at','checksum']} for x in s.submissions()])

def handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def reply(self,status,body,mime='application/json; charset=utf-8',extra=None):
            data=body if isinstance(body,bytes) else json.dumps(body,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; media-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            if extra:
                for k,v in extra.items():self.send_header(k,v)
            self.end_headers();self.wfile.write(data)

        def valid_host(self):
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}

        def do_GET(self):
            try:
                if not self.valid_host():return self.reply(403,{'error':'Chỉ truy cập trên máy này.'})
                u=urlsplit(self.path);q=parse_qs(u.query);s=app.store
                if u.path=='/api/health':return self.reply(200,dict(workspace_id=s.config['workspace_id'],reviewer_id=s.reviewer,app_version=APP_VERSION))
                if u.path=='/api/bootstrap':return self.reply(200,app.bootstrap())
                if u.path=='/api/map':return self.reply(200,s.get_map(q.get('session',[''])[0]))
                if u.path=='/api/protocol':return self.reply(200,(s.root/'dataset/protocol_v0.md').read_bytes(),'text/plain; charset=utf-8')
                if u.path=='/api/history':
                    with s.connect() as db:rows=db.execute('SELECT id,kind,previous,current,action,at FROM history ORDER BY seq DESC LIMIT 500').fetchall()
                    return self.reply(200,[dict(zip(['id','kind','previous','current','action','at'],r)) for r in rows])
                if u.path=='/api/compare':
                    return self.reply(200,compare(s,q.get('A',[''])[0],q.get('B',[''])[0],float(q.get('threshold',['0.1'])[0]),float(q.get('tolerance',['0'])[0])))
                if u.path=='/api/frame':
                    sid=q.get('session',[''])[0];index=int(q.get('index',['-1'])[0]);m=s.get_map(sid)
                    if not 0<=index<len(m['frames']):raise Invalid('Khung ngoài phiên.')
                    return self.reply(200,app.exact(sid,index),'image/jpeg',{'X-Decoded-Frame':str(index),'X-Source-Seconds':str(m['frames'][index]['source_seconds'])})
                if u.path.startswith('/media/'):
                    name=u.path.split('/')[-1]
                    allowed={Path(x['player_file']).name:x['player_file'] for x in s.sessions.values()}
                    if name not in allowed or u.path!='/media/'+name:return self.reply(404,{'error':'Không có tài nguyên.'})
                    return self.media(app.safe_path(allowed[name]))
                if u.path.startswith('/exports/'):
                    id=u.path.split('/')[-1]
                    sub=next((x for x in s.submissions() if x['id']==id and x['reviewer_id']==s.reviewer),None)
                    if not sub:return self.reply(404,{'error':'Không có bản xuất.'})
                    return self.reply(200,json.dumps(sub,ensure_ascii=False,indent=2).encode('utf-8'),'application/json',{'Content-Disposition':f'attachment; filename="{sub["dataset_id"]}_{s.reviewer}_{id}.json"'})
                files={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
                if u.path in files:
                    p=WEB/files[u.path]
                    return self.reply(200,p.read_bytes(),mimetypes.guess_type(p.name)[0]+'; charset=utf-8')
                return self.reply(404,{'error':'Không có tài nguyên.'})
            except (Invalid,ValueError,KeyError,IndexError) as e:self.reply(400,{'error':str(e)})
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception:
                traceback.print_exc();self.reply(500,{'error':'Không đọc được dữ liệu. Kiểm tệp/log; nhãn đã lưu vẫn ở work.'})

        def media(self,path):
            size=path.stat().st_size;start=0;end=size-1;status=200
            r=self.headers.get('Range')
            if r:
                match=re.fullmatch(r'bytes=(\d*)-(\d*)',r)
                if not match or not any(match.groups()):return self.reply(416,b'',extra={'Content-Range':f'bytes */{size}'})
                a,b=match.groups()
                if a:start=int(a);end=min(int(b),size-1) if b else size-1
                else:start=max(0,size-int(b))
                if start>=size or start>end:return self.reply(416,b'',extra={'Content-Range':f'bytes */{size}'})
                status=206
            self.send_response(status);self.send_header('Content-Type','video/mp4');self.send_header('Accept-Ranges','bytes')
            self.send_header('Content-Length',str(end-start+1))
            if status==206:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with path.open('rb') as f:
                    f.seek(start);remaining=end-start+1
                    while remaining:
                        buf=f.read(min(256*1024,remaining))
                        if not buf:break
                        self.wfile.write(buf);remaining-=len(buf)
            except (BrokenPipeError,ConnectionResetError):pass

        def do_POST(self):
            try:
                if not self.valid_host() or self.headers.get('X-App-Token')!=app.token:return self.reply(403,{'error':'Phiên kết nối không hợp lệ. Mở lại trang.'})
                origin=self.headers.get('Origin')
                if origin and origin!=f'http://{self.headers.get("Host")}':return self.reply(403,{'error':'Nguồn yêu cầu khác máy chủ.'})
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=64*1024*1024:raise Invalid('Tệp quá lớn hoặc rỗng.')
                x=json.loads(self.rfile.read(size));s=app.store;path=urlsplit(self.path).path
                if path=='/api/save':
                    require_review=s.reviewer in {'A','B'} or x.get('kind')=='adjudication'
                    if not require_review:raise Invalid('Điều phối chỉ lưu kết luận riêng.')
                    record=s.save(x['kind'],x['record'],x.get('expected_revision',0))
                    return self.reply(200,{'record':record,'backup_warning':s.backup_warning})
                if path=='/api/undo':
                    record=s.undo(x['id'],x['expected_revision'])
                    return self.reply(200,{'record':record,'backup_warning':s.backup_warning})
                if path=='/api/export':
                    sub,p=s.export(x.get('phase','progress'))
                    return self.reply(200,dict(id=sub['id'],path=str(p),url='/exports/'+sub['id'],progress=sub['progress'],backup_warning=s.backup_warning))
                if path=='/api/import-preview':return self.reply(200,s.preview_import(x['submission']))
                if path=='/api/import':return self.reply(200,s.import_submission(x['submission']))
                if path=='/api/reopen':
                    s.set_meta('observation_locked',False);s.backup();return self.reply(200,{'ok':True,'future_exposure':s.meta('future_exposure',False)})
                if path=='/api/exposure':s.log_exposure(x);return self.reply(200,{'ok':True})
                if path=='/api/resume':s.set_meta('resume',x);return self.reply(200,{'ok':True})
                if path=='/api/form':
                    form=s.save_form(x['session_id'],x['data'],x.get('expected_revision',0))
                    return self.reply(200,{'form':form,'backup_warning':s.backup_warning})
                if path=='/api/backup':return self.reply(200,{'path':str(s.backup())})
                if path=='/api/shutdown':
                    s.backup();self.reply(200,{'ok':True});threading.Thread(target=self.server.shutdown,daemon=True).start();return
                return self.reply(404,{'error':'Không có thao tác này.'})
            except Conflict as e:self.reply(409,{'error':str(e),'saved':False})
            except (Invalid,ValueError,KeyError,TypeError) as e:self.reply(400,{'error':str(e),'saved':False})
            except Exception:
                traceback.print_exc();self.reply(500,{'error':'Lỗi ghi ổ đĩa hoặc sao lưu. Giữ nguyên bản nhập; kiểm dung lượng/quyền ghi rồi thử lại.','saved':False})
    return Handler

def serve(bundle,work=None,port=0,ready=None):
    app=App(bundle,work)
    http=ThreadingHTTPServer(('127.0.0.1',port),handler(app));http.daemon_threads=True;app.server=http
    if ready:ready(app,http)
    try:http.serve_forever(poll_interval=0.2)
    finally:http.server_close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--work',type=Path);ap.add_argument('--port',type=int,default=0);a=ap.parse_args()
    serve(a.bundle,a.work,a.port,lambda app,http: print(f'http://127.0.0.1:{http.server_port}',flush=True))
