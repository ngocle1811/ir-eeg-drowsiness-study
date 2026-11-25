"""Small local review app. No training and no mutation of historical annotations."""
import argparse, copy, hashlib, json, math, mimetypes, secrets, threading, subprocess
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/improvement_routes_20261118_run01'
DEFAULT = BASE/'quick_review'

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, v):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)

def prepare(out):
    out.mkdir(parents=True,exist_ok=True); assets=out/'assets';assets.mkdir(exist_ok=True)
    if (out/'items.json').exists(): return
    candidates=read(BASE/'real_data/candidates.json');videos=read(BASE/'main/review_videos/manifest.json')
    items=[]
    for c in candidates:
        v=next(v for v in videos if v['candidate']==c['candidate_id'])
        items.append(dict(id=c['candidate_id'],kind='real',person=c['person'],session=c['session'],
            start=c['start_s'],end=c['end_s'],target_start=c['end_s']-5,
            media=str((BASE/v['path']).resolve()),sha256=sha(BASE/v['path']),source=v['source'],source_sha256=v['source_sha256'],
            proposal='unknown',note='Chưa đề xuất mức O. Xem ngữ cảnh và đánh giá 5 giây cuối.',
            provenance=c,viewing_copy=True))
    proposal=read(BASE/'synthetic/probe_clip513/machine_proposals.json')
    clip=next(c for c in read(BASE/'synthetic/candidates.json') if c['clip_id']==proposal['clip_id'])
    source=Path(clip['path']);assert sha(source)==proposal['clip_sha256']
    cap=cv2.VideoCapture(str(source)); selected={s['frame_index']:s for s in proposal['samples']}
    roi=proposal['view_roi_native_xyxy'];x0,y0,x1,y1=roi
    for i in range(max(selected)+1):
        assert cap.grab()
        if i not in selected:continue
        ok,frame=cap.retrieve();assert ok
        s=selected[i];full=assets/f'F{i:03}.png';context=assets/f'F{i:03}_eyes.png'
        assert cv2.imwrite(str(full),frame) and cv2.imwrite(str(context),frame[y0:y1,x0:x1])
        # Initial visual estimates only, explicitly editable and never human-approved here.
        corners=[[[141,56],[169,56]],[[86,56],[114,56]]]
        items.append(dict(id=f'F{i:03}',kind='synthetic',clip_id=clip['clip_id'],source=str(source),source_sha256=clip['sha256'],
            source_people=clip['source_subject_ids'],frame_index=i,seconds=s['seconds'],pts_ticks=s['pts_ticks'],time_base=s['time_base'],
            media=str(full),context=str(context),context_roi=roi,proposal=s['pair_state'],corners=corners,
            note='Nhãn cho cặp mắt trong đúng ảnh này. Mắt hẹp, hai bên khác nhau hoặc khó nhìn: chọn Chưa rõ.',
            source_width=frame.shape[1],source_height=frame.shape[0],observer_O=None,self_reported_KSS=None))
    cap.release()
    write(out/'items.json',items)
    write(out/'preparation.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),human_reviews_created=0,
        crop='machine-proposed eye corners; 2:1 boxes using same corner-distance rule as prepare_eye_learning.eye_box; bilinear 32x16',
        difference='No synthetic 68-point eyelid inclusion check. Human crop acceptance required; detector version equivalence not claimed.',
        proposal_sha256=sha(BASE/'synthetic/probe_clip513/machine_proposals.json')))

def crop_boxes(item,corners):
    if not isinstance(corners,list) or len(corners)!=2:raise ValueError('Cần hai vùng mắt')
    roi=item['context_roi'];w=roi[2]-roi[0];h=roi[3]-roi[1];boxes=[]
    for pair in corners:
        p=np.asarray(pair,dtype=float)
        if p.shape!=(2,2) or not np.isfinite(p).all() or np.any(p<0) or np.any(p[:,0]>=w) or np.any(p[:,1]>=h):raise ValueError('Khóe mắt nằm ngoài ảnh')
        width=float(np.linalg.norm(p[0]-p[1]));height=max(4,int(math.ceil(width)))
        if width<4 or width>80:raise ValueError('Hai khóe mắt cách nhau chưa phù hợp')
        c=p.mean(0)+np.array(roi[:2]);x=int(math.floor(c[0]-height));y=int(math.floor(c[1]-height/2))
        box=[x,y,x+2*height,y+height]
        if min(box[:2])<0 or box[2]>item['source_width'] or box[3]>item['source_height']:raise ValueError('Vùng mắt nằm ngoài ảnh gốc')
        if box[0]<roi[0] or box[1]<roi[1] or box[2]>roi[2] or box[3]>roi[3]:raise ValueError('Giữ vùng cắt nằm trọn trong ảnh mắt đang hiển thị')
        boxes.append(box)
    if np.mean(np.asarray(corners[0])[:,0])<=np.mean(np.asarray(corners[1])[:,0]):raise ValueError('Giữ hai vùng mắt riêng: xanh ở bên phải ảnh, vàng ở bên trái ảnh')
    return boxes

def browser_videos(out):
    import imageio_ffmpeg
    items=read(out/'items.json');reviews=read(out/'human_reviews.json') if (out/'human_reviews.json').exists() else {}
    for item in items:
        if item['kind']!='real' or item.get('browser_compatible'):continue
        if item['id'] in reviews:raise ValueError('Không thay bản xem đã duyệt: '+item['id'])
        original=Path(item['media']);target=out/'assets'/f"{item['id']}_browser.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-i',str(original),'-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        cap=cv2.VideoCapture(str(target));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==900;cap.release()
        item.update(viewing_original=str(original),media=str(target),sha256=sha(target),browser_compatible=True,viewing_codec='H.264 yuv420p')
    write(out/'items.json',items)

class Store:
    def __init__(self,out):
        self.out=out;self.items={i['id']:i for i in read(out/'items.json')};self.lock=threading.RLock()
        self.file=out/'human_reviews.json';self.state=read(self.file) if self.file.exists() else {}
        self.media={}
        for i in self.items.values():
            for k in ('media','context'):
                if k in i:self.media[i['id']+'_'+k]=Path(i[k])
    def save(self,payload):
        with self.lock:
            item=self.items.get(payload.get('id'))
            if item is None:raise ValueError('Mục không tồn tại')
            label=payload.get('label');allowed=('O0','O1','O2','unknown') if item['kind']=='real' else ('open','closed','unknown')
            if label not in allowed:raise ValueError('Nhãn không phù hợp')
            name=str(payload.get('reviewer','')).strip()
            if not name or len(name)>100:raise ValueError('Nhập tên người duyệt')
            if payload.get('viewed') is not True or payload.get('confirmed') is not True:raise ValueError('Cần xác nhận đã xem')
            corners=payload.get('corners',item.get('corners'))
            crop_confirmed=item['kind']=='synthetic' and payload.get('crop_confirmed') is True and label!='unknown'
            boxes=crop_boxes(item,corners) if crop_confirmed else None
            if item['kind']=='synthetic':
                points=np.asarray(corners,dtype=float)
                if points.shape!=(2,2,2) or not np.isfinite(points).all():raise ValueError('Dữ liệu khóe mắt chưa hợp lệ')
            eligible=label!='unknown' and (item['kind']=='real' or payload.get('crop_confirmed') is True)
            record=dict(id=item['id'],kind=item['kind'],label=label,reviewer=name,reviewer_type='human',viewed=True,confirmed=True,
                confirmed_at=datetime.now(timezone.utc).isoformat(),version=self.state.get(item['id'],{}).get('version',0)+1,
                note=str(payload.get('note',''))[:2000],machine_proposal=item['proposal'],eligible_for_export=eligible,
                source_sha256=item.get('source_sha256'),media_sha256=sha(Path(item['media'])),corners=corners if item['kind']=='synthetic' else None,crop_boxes_native=boxes,
                crop_confirmed=crop_confirmed,needs_crop_review=item['kind']=='synthetic' and label!='unknown' and not crop_confirmed)
            if item['kind']=='synthetic':record.update(observer_O=None,self_reported_KSS=None,label_unit='pair_state_at_source_frame',label_origin='synthetic_reviewed')
            with (self.out/'review_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
            self.state[item['id']]=record;write(self.file,self.state)
            return record
    def export(self):
        with self.lock:
            dst=self.out/'exports';dst.mkdir(exist_ok=True);rows=[];counts={};pending=[]
            for key,r in self.state.items():
                if not r['eligible_for_export']:
                    if r.get('needs_crop_review'):pending.append(dict(review=copy.deepcopy(r),source=copy.deepcopy(self.items[key])))
                    continue
                item=self.items[key]
                if sha(Path(item['media']))!=r['media_sha256']:raise ValueError('Ảnh/video đã đổi sau khi duyệt; cần xem lại mục '+key)
                row=dict(review=copy.deepcopy(r),source=copy.deepcopy(item))
                if item['kind']=='synthetic':
                    full=cv2.imread(item['media']);images=[]
                    for n,(x,y,x1,y1) in enumerate(r['crop_boxes_native']):
                        small=cv2.resize(cv2.cvtColor(full[y:y1,x:x1],cv2.COLOR_BGR2GRAY),(32,16),interpolation=cv2.INTER_LINEAR)
                        p=dst/f'{key}_eye{n}_32x16.png';assert cv2.imwrite(str(p),small)
                        images.append(dict(path=str(p),sha256=sha(p)))
                    row['eye_inputs']=images
                rows.append(row);counts[r['label']]=counts.get(r['label'],0)+1
            result=dict(exported_at=datetime.now(timezone.utc).isoformat(),training_started=False,
                counts=counts,records=rows,pending_crop_records=pending,training_ready_not_asserted=True,
                note='Chỉ gồm quyết định người dùng đã xác nhận; unknown không vào học. Không tự suy nhãn theo đoạn từ nhãn khung.')
            write(dst/'reviewed_manifest.json',result);return result

def handler(store):
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def reply(self,obj,status=200):
            data=json.dumps(obj,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            url=urlparse(self.path)
            if url.path=='/api/state':
                with store.lock:self.reply(dict(items=list(store.items.values()),reviews=store.state,token=token));return
            if url.path=='/':p=Path(__file__).with_name('quick_eye_review.html')
            elif url.path=='/media':p=store.media.get(parse_qs(url.query).get('key',[''])[0])
            elif url.path=='/api/export':
                # Read-only download; creating exports is an explicit POST.
                p=store.out/'exports/reviewed_manifest.json'
            else:self.send_error(404);return
            if p is None or not p.is_file():self.send_error(404);return
            size=p.stat().st_size;start=0;end=size-1;partial=False
            raw=self.headers.get('Range')
            if raw:
                try:
                    spec=raw.removeprefix('bytes=').split(',')[0];lo,hi=spec.split('-')
                    if not lo:start=max(0,size-int(hi))
                    else:start=int(lo);end=min(int(hi),end) if hi else end
                    if start<0 or start> end:raise ValueError()
                    partial=True
                except ValueError:self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers();return
            self.send_response(206 if partial else 200);self.send_header('Content-Type',mimetypes.guess_type(p)[0] or 'application/octet-stream');self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
            if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            if url.path=='/api/export':self.send_header('Content-Disposition','attachment; filename="nhan_da_duyet.json"')
            self.end_headers()
            try:
                with p.open('rb') as f:
                    f.seek(start);left=end-start+1
                    while left:
                        chunk=f.read(min(left,65536))
                        if not chunk:break
                        self.wfile.write(chunk);left-=len(chunk)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_POST(self):
            try:
                if self.headers.get('X-Review-Token')!=token:self.reply({'error':'Phiên không hợp lệ; tải lại trang'},403);return
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<16384:raise ValueError('Yêu cầu quá lớn')
                payload=json.loads(self.rfile.read(size))
                if self.path=='/api/review':self.reply(store.save(payload))
                elif self.path=='/api/export':
                    result=store.export();self.reply(dict(counts=result['counts'],records=len(result['records']),pending_crops=len(result['pending_crop_records']),download='/api/export',training_started=False))
                else:self.send_error(404)
            except (ValueError,KeyError,TypeError) as e:self.reply({'error':str(e)},400)
    return Handler

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8770);ap.add_argument('--out',type=Path,default=DEFAULT);args=ap.parse_args()
    prepare(args.out);browser_videos(args.out);store=Store(args.out)
    print(f'http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),handler(store)).serve_forever()
