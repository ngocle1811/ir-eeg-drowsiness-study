"""Nhận tệp do chính thao tác tải trong Flow vừa khởi động, không nhập tệp cũ.

Chỉ đọc thư mục tải đã cấu hình. Nhiều tệp mới hoặc tệp không đúng thông số thì
dừng để đối soát; không đoán tệp theo thứ tự tên hay thời gian gần nhất.
"""
import shutil
import time
import base64
import re
from pathlib import Path

from .storage import require,ident,sha,now,digest
from .media import technical_check


def begin(w,job_id,verification=False):
    existing=[r for r in w.store.all('flow_download') if r['job_id']==job_id]
    if existing:return existing[-1]
    directory=Path(w.config.get('flow',{}).get('download_dir','')).expanduser()
    require(directory.is_absolute() and directory.is_dir(),'Chưa có thư mục nhận tệp tải từ Chrome.')
    baseline=[digest(p.name) for p in directory.iterdir() if p.is_file()]
    return w.store.put('flow_download',dict(id=ident('flow_download'),job_id=job_id,
        directory=str(directory.resolve()),baseline=baseline,state='waiting',asset_id=None,
        started_at=now(),started_epoch=time.time(),verification_only=verification),0)


def receive(w,record):
    if record['state']=='completed':return dict(status='completed',paths=[record['path']],asset_id=record['asset_id'])
    require(time.time()-record['started_epoch']<300,'Tải quá 5 phút; giữ ánh xạ để đối soát, chưa tải lần nữa.')
    root=Path(record['directory']);old=set(record['baseline'])
    new=[p for p in root.iterdir() if p.is_file() and digest(p.name) not in old and p.suffix.lower() in {'.mp4','.webm','.mov'}]
    require(len(new)<=1,'Có nhiều video mới trong thư mục tải; chưa xác định chắc tệp nào của Flow. Cần đối soát.')
    if not new:return dict(status='running')
    source=new[0]
    if any(digest(p.name) not in old and p.suffix.lower() in {'.crdownload','.part','.tmp'} for p in root.iterdir()):return dict(status='running')
    require(source.stat().st_size<=100*1024*1024,'Video tải lớn hơn giới hạn 100 MiB; chưa nhập.')
    require(record.get('asset_id'),'Chưa có mã video xác nhận trên trang Flow.')
    info=technical_check(source)
    require(info['decoded_frames']>0,'Tệp tải chưa giải mã được.')
    if not record['verification_only']:
        require(info['dimensions'] in ([[1280,720]],[[720,1280]]),'Video tải không phải 720p như yêu cầu; cần đối soát.')
        require(7<=info['duration_s']<=9,'Video tải không khớp yêu cầu khoảng 8 giây; cần đối soát.')
    folder=w.root/('connection_checks' if record['verification_only'] else 'downloads');folder.mkdir(exist_ok=True)
    target=folder/(record['asset_id']+source.suffix.lower())
    shutil.copy2(source,target)
    record.update(state='completed',path=str(target),sha256=sha(target),source_name=source.name,
        received_at=now(),media=info,mapping_evidence='Một lệnh tải kích thước gốc trên đúng trang /edit/asset và duy nhất một tệp video mới trong thư mục đã cấu hình; dừng nếu có tải đồng thời.')
    w.store.put('flow_download',record,record['version'])
    return dict(status='completed',paths=[str(target)],asset_id=record['asset_id'],verification_only=record['verification_only'],media=info)


def download(w,bridge,job_id,selectors,verification=False):
    record=begin(w,job_id,verification)
    if record.get('asset_id'):return receive(w,record)
    response=bridge.request('poll',dict(job_id=job_id,selectors=selectors,verification_only=verification))
    if response.get('status')=='running':return response
    require(response.get('job_id',response.get('asset_id'))==job_id,'Video không khớp mã lần gửi; chưa nhập.')
    asset_id=response.get('asset_id','')
    require(re.fullmatch(r'[0-9a-f-]{36}',asset_id),'Chưa có mã tài sản Flow trên trang xem chi tiết.')
    record['asset_id']=asset_id
    if response.get('status')=='download_started':
        record=w.store.put('flow_download',record,record['version'])
        return receive(w,record)
    require(response.get('status')=='completed','Chưa hoàn tất tải video.')
    folder=w.root/('connection_checks' if verification else 'downloads');folder.mkdir(exist_ok=True)
    target=folder/(asset_id+'.mp4');target.write_bytes(base64.b64decode(response['data'],validate=True))
    info=technical_check(target)
    record.update(state='completed',path=str(target),sha256=sha(target),received_at=now(),media=info,
        mapping_evidence='Đọc nguồn video công khai từ đúng trang /edit/asset đã nối với lần gửi.')
    w.store.put('flow_download',record,record['version'])
    return dict(status='completed',paths=[str(target)],asset_id=asset_id,verification_only=verification,media=info)
