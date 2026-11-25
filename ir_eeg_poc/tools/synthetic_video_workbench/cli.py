"""Một CLI duy nhất cho phần mềm và skill trong repo."""
import argparse
import json
import sys
import time
import webbrowser
from pathlib import Path

if __package__ in {None,''}:
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    __package__='ir_eeg_poc.tools.synthetic_video_workbench'

from .core import Workbench, PROJECT
from .storage import Invalid,read,write,now
from .web import dispatch,create_app
from .providers import provider_status,run_one


def main():
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser(description='Xưởng video IR cục bộ; không tự gửi dịch vụ hay tiêu credit.')
    p.add_argument('--run',help='Thư mục lượt đã tạo. Bỏ trống: dùng lượt gần nhất được launcher ghi nhận.')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('init',help='Tạo lượt mới với 20 yêu cầu A/B; không ghi đè lượt cũ.')
    server=sub.add_parser('serve',help='Mở ứng dụng tại 127.0.0.1')
    server.add_argument('--port',type=int,default=8766);server.add_argument('--open',action='store_true')
    server.add_argument('--review-only',action='store_true',help='Chỉ duyệt hai luồng; không khởi động/khôi phục tiến trình sinh.')
    sub.add_parser('state');sub.add_parser('providers');sub.add_parser('export');sub.add_parser('recover')
    action=sub.add_parser('action',help='Gọi cùng thao tác như giao diện; JSON từ tệp hoặc stdin, không nhận secret.')
    action.add_argument('action');action.add_argument('--input',help='Tệp JSON; bỏ trống để đọc stdin')
    worker=sub.add_parser('worker',help='Theo dõi các job đã gửi; gửi mới chỉ nếu có hàng đợi đã chuẩn bị cùng báo giá.')
    worker.add_argument('--once',action='store_true');worker.add_argument('--interval',type=int,default=5)
    worker.add_argument('--queue',help='JSON danh sách {task_id,provider,quote}; không tự tạo báo giá')
    args=p.parse_args()
    latest=Path(__file__).with_name('latest_run.txt')
    try:
        if args.command=='init':
            w=Workbench.initialize(args.run)
            latest.write_text(str(w.root),'utf-8')
            result=dict(path=str(w.root),run_id=w.config['run_id'],tasks=20,at=now())
        else:
            run=args.run or (latest.read_text('utf-8').strip() if latest.exists() else None)
            if not run and args.command=='serve':
                w=Workbench.initialize();latest.write_text(str(w.root),'utf-8')
            else:
                if not run: raise Invalid('Chạy init trước hoặc truyền --run.')
                w=Workbench(run)
            if args.command=='serve':
                if not args.review_only: w.recover()
                print('Xưởng video IR: http://127.0.0.1:'+str(args.port),flush=True)
                print('Lưu dữ liệu: '+str(w.root),flush=True)
                if args.open: webbrowser.open('http://127.0.0.1:'+str(args.port))
                from werkzeug.serving import make_server
                server=make_server('127.0.0.1',args.port,create_app(w,review_only=args.review_only),threaded=True)
                try: server.serve_forever()
                except KeyboardInterrupt: pass
                finally: server.server_close()
                return
            if args.command=='state': result=w.state()
            elif args.command=='providers': result=provider_status(w)
            elif args.command=='export': result=w.export()
            elif args.command=='recover': result=w.recover()
            elif args.command=='action': result=dispatch(w,args.action,read(args.input) if args.input else json.load(sys.stdin))
            elif args.command=='worker':
                from .worker import poll
                w.recover()
                queue=read(args.queue) if args.queue else []
                while True:
                    # Worker and web server can run together. Do not cache mutable policy/config.
                    w.config=read(w.config_path)
                    for a in w.store.all('attempt'):
                        if a['state'] in {'running','submitted_or_unknown'} and a['provider_job_id']:
                            try: print(json.dumps(poll(w,a['id']),ensure_ascii=False),flush=True)
                            except Invalid as e: print(json.dumps(dict(attempt_id=a['id'],blocked=str(e)),ensure_ascii=False),flush=True)
                    batch=w.store.get('batch','pilot20')
                    if batch['state']=='running' and batch['authorized']:
                        for item in queue:
                            t=w.store.get('task',item['task_id'])
                            if t['status']=='ready':
                                try: print(json.dumps(run_one(w,**item),ensure_ascii=False),flush=True)
                                except Invalid as e: print(json.dumps(dict(task_id=t['id'],blocked=str(e)),ensure_ascii=False),flush=True)
                                break
                    if args.once: break
                    time.sleep(max(1,min(args.interval,30)))
                result=dict(worker='stopped_after_once' if args.once else 'stopped')
            else: raise Invalid('Không có lệnh này.')
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (Invalid,ValueError,KeyError,FileNotFoundError) as e:
        print(json.dumps(dict(error=str(e)),ensure_ascii=False),file=sys.stderr)
        raise SystemExit(2)


if __name__=='__main__': main()
