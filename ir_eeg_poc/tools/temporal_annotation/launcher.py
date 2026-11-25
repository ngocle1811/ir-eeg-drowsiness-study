"""Portable launcher, no admin, no external service or system installation."""
import argparse
import json
import os
import sys
import traceback
import urllib.request
import webbrowser
from pathlib import Path
from core import atomic_json
from server import serve

def launch():
    for output in [sys.stdout,sys.stderr]:
        if output and hasattr(output,'reconfigure'):output.reconfigure(encoding='utf-8')
    ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--work',type=Path);ap.add_argument('--no-browser',action='store_true');ap.add_argument('--port',type=int,default=0)
    a=ap.parse_args();root=a.bundle.resolve();work=a.work.resolve() if a.work else root/'work'
    work.mkdir(parents=True,exist_ok=True)
    lockfile=open(work/'server.lock','a+b');lockfile.seek(0);lockfile.write(b'0');lockfile.flush();lockfile.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        info=json.loads((work/'running.json').read_text('utf-8'))
        with urllib.request.urlopen(info['url']+'/api/health',timeout=3) as f:h=json.load(f)
        config=json.loads((root/'reviewer.json').read_text('utf-8'))
        if h['workspace_id']!=config['workspace_id']:raise RuntimeError('Cổng thuộc gói khác; không mở nhầm kho.')
        if not a.no_browser:webbrowser.open(info['url'])
        print('Đã có ứng dụng chạy:',info['url'],flush=True)
        return
    def ready(app,http):
        url=f'http://127.0.0.1:{http.server_port}'
        atomic_json(work/'running.json',dict(url=url,pid=os.getpid(),workspace_id=app.store.config['workspace_id']))
        print(url,flush=True)
        if not a.no_browser:webbrowser.open(url)
    try:
        serve(root,work,a.port,ready)
    finally:
        (work/'running.json').unlink(missing_ok=True)
        lockfile.close()

if __name__=='__main__':
    try:launch()
    except Exception:
        folder=Path(__file__).resolve().parents[1]/'work';folder.mkdir(exist_ok=True)
        (folder/'startup_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if os.name=='nt' and '--no-browser' not in sys.argv:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0,'Không mở được. Xem work/startup_error.txt. Giải nén vào thư mục có quyền ghi; kiểm gói còn đủ tệp.','Chấm nhãn video',16)
        raise
