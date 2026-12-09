"""Loopback-only research replay and opt-in webcam UI."""
from common_runtime import *
from live_runtime import LiveSession
from video_preview import ensure_preview
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
import argparse,secrets,threading,webbrowser

LIVE=LiveSession();TOKEN=secrets.token_urlsafe(24);CACHE={}


def replay(key):
    index=read(OUT/'replay/index.json')
    if key not in index['sessions']:raise ValueError('Unknown session')
    if key not in CACHE:CACHE[key]=read(OUT/'replay'/f'{key}.json')
    return CACHE[key]


def visible_state(key,t,arm='frozen'):
    if arm not in ('frozen','rolling'):raise ValueError('Unknown model')
    if not np.isfinite(t):raise ValueError('Invalid time')
    r=replay(key)
    past=[x for x in r['kss_rows'] if x['t']<=t]
    latest=past[-1] if past else None
    kss=None if latest is None else {k:v for k,v in latest.items() if k not in ('frozen','rolling')}
    if kss is not None and kss['available']:kss.update(latest[arm])
    forecasts=[]
    for row in r['pvt_rows']:
        if row['t']>t:continue
        clean={k:v for k,v in row.items() if k!='answer'}
        clean['answer_available']=t>=row['target_end']
        if clean['answer_available']:clean['answer']=row['answer']
        forecasts.append(clean)
    return dict(t=t,kss=kss,pvt=forecasts[-1] if forecasts else None,
        pvt_history=forecasts[-4:],reference='retained' if r['retained_reference'] else 'current_session',
        next_kss_s=120 if t<120 else (int(t//30)+1)*30)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def body(self,body,mime='application/json; charset=utf-8',status=200):
        if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False,allow_nan=False).encode('utf-8')
        self.send_response(status);self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
        self.end_headers()
        if self.command!='HEAD':self.wfile.write(body)

    def do_HEAD(self):self.do_GET()

    def do_GET(self):
        try:
            url=urlparse(self.path);q=parse_qs(url.query);path=url.path
            if path=='/':
                html=Path(__file__).with_name('ui.html').read_text(encoding='utf-8').replace('__TOKEN__',TOKEN)
                return self.body(html.encode('utf-8'),'text/html; charset=utf-8')
            if path=='/api/index':
                index=read(OUT/'replay/index.json');results=read(OUT/'results.json')
                index['comparison']={a:dict(first120=results[a]['per_time']['120'],any_high=results[a]['any_high']) for a in ('frozen','rolling')}
                return self.body(index)
            if path=='/api/health':return self.body(dict(app='kss_rolling_runtime_20261209_run01'))
            if path=='/api/clock':
                r=replay(q['key'][0]);return self.body(dict(key=r['key'],kss=r['kss'],clock=r['clock']))
            if path=='/api/state':return self.body(visible_state(q['key'][0],float(q['t'][0]),q.get('arm',['frozen'])[0]))
            if path=='/api/live':return self.body(LIVE.snapshot())
            if path=='/camera.jpg':
                with LIVE.lock:jpg=LIVE.jpeg
                return self.body(jpg,'image/jpeg') if jpg else self.body({},status=404)
            if path=='/video':
                key=q['key'][0];replay(key)
                file=ensure_preview(key);size=file.stat().st_size
                start,end=0,size-1;partial=False
                if self.headers.get('Range'):
                    value=self.headers['Range']
                    if not value.startswith('bytes=') or ',' in value:raise ValueError('Unsupported range')
                    a,b=value[6:].split('-',1)
                    if not a:start=max(0,size-int(b))
                    else:start=int(a);end=min(end,int(b)) if b else end
                    if start<0 or start>end or start>=size:return self.body({},status=416)
                    partial=True
                self.send_response(206 if partial else 200)
                self.send_header('Content-Type','video/mp4');self.send_header('Accept-Ranges','bytes')
                self.send_header('Content-Length',str(end-start+1))
                if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
                self.end_headers()
                if self.command!='HEAD':
                    with file.open('rb') as f:
                        f.seek(start);remaining=end-start+1
                        while remaining:
                            data=f.read(min(remaining,1024*1024))
                            if not data:break
                            self.wfile.write(data);remaining-=len(data)
                return
            return self.body(dict(error='Not found'),status=404)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
        except Exception as exc:self.body(dict(error=str(exc)),status=400)

    def do_POST(self):
        try:
            if self.headers.get('X-Local-Token')!=TOKEN:return self.body(dict(error='Local token required'),status=403)
            size=int(self.headers.get('Content-Length','0'))
            if size>4096:raise ValueError('Request too large')
            body=json.loads(self.rfile.read(size) or b'{}')
            if self.path=='/api/start':
                device=int(body.get('device',0))
                if not 0<=device<=9:raise ValueError('Camera index must be 0 to 9')
                LIVE.start(device,bool(body.get('retained',False)))
            elif self.path=='/api/stop':LIVE.stop()
            else:return self.body(dict(error='Not found'),status=404)
            self.body(LIVE.snapshot())
        except Exception as exc:self.body(dict(error=str(exc)),status=400)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8768)
    parser.add_argument('--no-browser',action='store_true');args=parser.parse_args()
    assert (OUT/'replay/index.json').exists(),'Build and verify replay data first'
    if not args.no_browser:
        import urllib.request
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/api/health',timeout=1) as response:
                existing=json.load(response)
            if existing.get('app')=='kss_rolling_runtime_20261209_run01':
                webbrowser.open(f'http://127.0.0.1:{args.port}')
                print('Opened existing research demo',flush=True)
                return
        except (OSError,ValueError):pass
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    if not args.no_browser:threading.Timer(.6,lambda:webbrowser.open(f'http://127.0.0.1:{args.port}')).start()
    print(f'READY http://127.0.0.1:{args.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:LIVE.stop();server.server_close()


if __name__=='__main__':main()
