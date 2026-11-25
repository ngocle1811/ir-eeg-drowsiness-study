"""Cầu cục bộ cho đúng tab Flow được người dùng chọn trong Chrome hiện có.

Không có quyền cookies/history/passwords/debugger; không mở Chrome tự động để đăng nhập.
"""
import base64
import re
import secrets
import hashlib
import os
import threading
import time
from pathlib import Path

from .core import MODEL
from .storage import Invalid,require,now,ident,sha,digest,read,write


class ExtensionBridge:
    def __init__(self,w):
        self.w=w;self.lock=threading.RLock();self.condition=threading.Condition(self.lock)
        self.pin=None;self.pin_until=0;self.token=None;self.extension_id=None;self.last_seen=0
        self.info=None;self.commands={};self.attached=False
        self.token_hash=None
        self._restore()

    def _session_path(self):
        base=Path(self.w.config.get('bridge_session_dir') or Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'IRVideoWorkbench/bridge_sessions')
        return base/(digest(str(self.w.root))+'.json')

    def _persist(self):
        raw=getattr(self,'token',None)
        token_hash=hashlib.sha256(raw.encode()).hexdigest() if raw else getattr(self,'token_hash',None)
        if not token_hash:return
        path=self._session_path()
        if getattr(self,'_persisted_hash',None)==token_hash:return
        write(path,dict(token_hash=token_hash,extension_id=self.extension_id,expires_at=time.time()+8*3600))
        self.token_hash=token_hash;self._persisted_hash=token_hash

    def _restore(self):
        path=self._session_path()
        if not path.is_file():return
        try:
            value=read(path)
            if value['expires_at']>time.time() and re.fullmatch(r'[a-p]{32}',value['extension_id']):
                self.token_hash=value['token_hash'];self.extension_id=value['extension_id'];self.attached=True
                self._persisted_hash=self.token_hash
        except (KeyError,ValueError,OSError):pass

    def pairing(self):
        with self.lock:
            self.pin=str(secrets.randbelow(900000)+100000);self.pin_until=time.monotonic()+180
            return dict(code=self.pin,expires_in_s=180,extension_path=str(Path(__file__).with_name('chrome_extension')),
                message='Mở tab Flow trong hồ sơ Chrome có Pro, bấm tiện ích Xưởng IR và nhập mã này. Không cần đăng nhập lại.')

    def pair(self,x):
        with self.lock:
            require(self.pin and time.monotonic()<self.pin_until and secrets.compare_digest(str(x.get('code','')),self.pin),'Mã kết nối sai hoặc đã hết hạn; lấy mã mới trong tool.')
            eid=x.get('extension_id','');require(re.fullmatch(r'[a-p]{32}',eid),'Mã tiện ích Chrome không hợp lệ.')
            self.pin=None;self.token=secrets.token_urlsafe(32);self.extension_id=eid;self.attached=True;self.last_seen=time.monotonic()
            self._persist()
            return dict(token=self.token,connected=True)

    def auth(self,token,eid):
        self._persist()
        actual=hashlib.sha256((token or '').encode()).hexdigest()
        require(getattr(self,'token_hash',None) and secrets.compare_digest(actual,self.token_hash) and eid==self.extension_id,'Kết nối tiện ích chưa được cấp quyền hoặc đã hết hiệu lực.')

    def status(self):
        with self.lock:
            self._persist()
            if not self.attached or time.monotonic()-self.last_seen>150:
                return dict(state='not_connected',message='Kết nối tab Flow đang mở trong hồ sơ Chrome của bạn; không đăng nhập lại vào cửa sổ tự động.')
            info=dict(self.info or dict(state='connected',message='Đã kết nối tiện ích; đang đọc trạng thái tab Flow.'))
            info['seconds_since_heartbeat']=round(time.monotonic()-self.last_seen,1)
            return info

    def heartbeat(self,x):
        with self.condition:
            self.last_seen=time.monotonic()
            if x.get('snapshot'):
                snapshot=x['snapshot']
                allowed={'state','message','controls','editor_count','capabilities','path','origin','protocol','elements','editors','assets','tooltips','challenges','panels','viewer','file_inputs','runtime_revision','document_visibility','submission_journal'}
                self.info={k:v for k,v in snapshot.items() if k in allowed}
            for c in self.commands.values():
                if c['state']=='queued':
                    if time.monotonic()>c['deadline']:c['state']='expired';continue
                    c['state']='claimed'
                    return dict(command={k:v for k,v in c.items() if k in {'id','op','payload'}})
            return dict(command=None)

    def result(self,x):
        with self.condition:
            c=self.commands.get(x.get('id'))
            require(c is not None and c['state'] in {'claimed','done','unknown'},'Lệnh không còn chờ kết quả; không thực hiện lại.')
            if c['state']=='done':return dict(saved=True,duplicate=True)
            c.update(state='done',result=x.get('result'),error=x.get('error'))
            self.last_seen=time.monotonic();self.condition.notify_all()
            return dict(saved=True)

    def request(self,op,payload=None,timeout=90):
        require(op in {'inspect','configure','prepare','submit','poll'},'Không hỗ trợ lệnh này qua tiện ích.')
        with self.condition:
            require(self.attached and time.monotonic()-self.last_seen<150,'Tiện ích chưa nối vào tab Flow. Dùng tài khoản hiện có trong Chrome, không cần đăng nhập lại.')
            cid=ident('command');c=dict(id=cid,op=op,payload=payload or {},state='queued',deadline=time.monotonic()+timeout)
            self.commands[cid]=c
            while c['state'] not in {'done','expired'}:
                remaining=c['deadline']-time.monotonic()
                if remaining<=0:
                    c['state']='unknown' if c['state']=='claimed' else 'expired';break
                self.condition.wait(remaining)
            require(c['state']=='done','Tab Flow chưa trả kết quả. Nếu là lần gửi thì giữ trạng thái chưa rõ, không gửi lần hai.')
            require(not c.get('error'),str(c.get('error','Lỗi tiện ích.')))
            response=c['result'];c['result']=None  # keep only a duplicate-result tombstone, never retain video base64
            return response

    def disconnect(self):
        with self.condition:
            self.attached=False;self.token=None;self.info=None
            self.token_hash=None
            path=self._session_path()
            if path.is_file():write(path,dict(token_hash=None,extension_id=None,expires_at=0))
            for c in self.commands.values():
                if c['state']=='queued':c['state']='expired'
            self.condition.notify_all()


class ExtensionFlow:
    name='flow_managed'
    def __init__(self,w,bridge):self.w=w;self.bridge=bridge
    def inspect(self):return self.bridge.status()

    def selectors(self):
        configured=self.w.config.get('flow',{}).get('observed_selectors',{})
        if configured:return configured
        info=self.bridge.status() if hasattr(self.bridge,'status') else {}
        if info.get('protocol')==3 and info.get('origin')=='https://flow.google.com':
            return read(Path(__file__).with_name('chrome_extension')/'observed_controls.json')
        return {}

    def prepare(self,t):
        selectors=self.selectors()
        require(all(selectors.get(k) for k in ['model_value','duration_value','resolution_value','outputs_value','quote','generate','result_cards','result_id_attribute']),
                'Đã có cầu tab Chrome hiện có, nhưng cần kiểm các điều khiển Flow thật trước khi điền/gửi. Chưa tải ảnh hay bấm tạo.')
        refs=[]
        for rid in t['reference_ids']:
            r=self.w.store.get('reference',rid)
            require(self.w.reference_ready(r) and r['upload_permission']=='approved' and r['permission_evidence'],'Ảnh chưa đủ quyền hoặc chưa được chọn phù hợp để gửi Flow.')
            require(sha(r['path'])==r['png_sha256'],'Ảnh đã đổi trước gửi.')
            refs.append(dict(name=Path(r['path']).name,role=r['reference_role'],mime='image/png',data=base64.b64encode(Path(r['path']).read_bytes()).decode()))
        response=self.bridge.request('prepare',dict(prompt=t['prompt'],references=refs,
            selectors=selectors,expected=dict(model=MODEL,duration_s=t['duration_s'],resolution=t['resolution'],outputs=t['outputs_per_request'])))
        from .flow_driver import parse_credits
        require(response.get('verified_model')==MODEL and response.get('duration_s')==8 and response.get('resolution')=='720p' and response.get('outputs')==1,'Tab Flow chưa xác nhận đúng model/thiết lập; chưa gửi.')
        credits=parse_credits(response['quote_text'])
        require(credits>0,'Giá trên Flow chưa rõ; chưa bấm tạo.')
        return dict(model=MODEL,outputs=1,request_hash=self.w.request_hash(t),verified=True,per_output_credits=credits,
            per_output_usd=0,evidence='Đọc DOM tab Flow do người dùng chọn trong Chrome hiện có',live_quote_text=response['quote_text'],ui_marker=response['marker'],reference_transport=response.get('reference_transport'))

    def submit(self,t,quote):
        return self.bridge.request('submit',dict(prompt=t['prompt'],marker=quote['ui_marker'],
            selectors=self.selectors()),timeout=180)

    def poll(self,a):
        from .flow_downloads import download
        return download(self.w,self.bridge,a['provider_job_id'],self.selectors())
