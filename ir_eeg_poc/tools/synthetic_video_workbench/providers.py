"""Bộ nối khai báo khả năng riêng; không tự chuyển model hay tự thử lại khi gửi mơ hồ."""
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .core import MODEL
from .storage import Invalid, require, now, read, write, sha

API_BASE = 'https://generativelanguage.googleapis.com/v1beta/interactions'


class ManualImport:
    name='manual_import'
    capabilities=dict(image_reference=True,video_reference=False,first_frame='manual_check',last_frame=False,
                      duration_s='verify_in_service',resolutions='verify_in_service',aspect_ratios='verify_in_service',
                      outputs='verify_in_service',quote=False,create=False,status=False,direct_return=False,download=False,cancel=False,
                      verification='package_export_and_mapped_local_import')


class GeminiAPI:
    name='gemini_api'
    capabilities=dict(model=MODEL,image_reference=True,max_reference_images=6,video_reference=False,
                      first_frame='prompt_guided_not_guaranteed',last_frame=False,duration_s=list(range(3,16)),
                      resolutions=['360p','720p','1080p','4k'],aspect_ratios=['16:9','9:16'],outputs=[1],
                      quote=False,create=True,status=True,direct_return=True,download=True,cancel=False,
                      verification='official_docs_verified_transport_fixture_tested_no_paid_live_call',
                      documentation='https://ai.google.dev/gemini-api/docs/omni')

    def __init__(self,workbench,transport=None):
        self.w=workbench
        self.transport=transport

    def _request(self,method,url,payload=None):
        require(url==API_BASE or url.startswith(API_BASE+'/'),'Endpoint không đúng hợp đồng Interactions API.')
        if self.transport:
            return self.transport(method,url,payload)
        key=os.environ.get(self.w.config['gemini_key_env'])
        require(key,'Chưa có khóa trong biến môi trường; không lưu khóa vào repo.')
        headers={'x-goog-api-key':key,'Content-Type':'application/json'}
        data=json.dumps(payload).encode() if payload is not None else None
        req=urllib.request.Request(url,data=data,headers=headers,method=method)
        try:
            with urllib.request.urlopen(req,timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            # Do not log URLs, payloads, headers or response text containing credentials/media.
            raise Invalid(f'API trả HTTP {e.code}; cần đối soát lần gửi trước khi thử lại.') from None
        except Exception:
            raise Invalid('Kết nối API bị gián đoạn; chưa biết đã tạo hay chưa. Cần đối soát, không tự gửi lại.') from None

    def payload(self,t):
        require(t['model']==MODEL,'Sai model. Không chuyển sang 1.1 hay Veo.')
        require(t['duration_s'] in self.capabilities['duration_s'] and t['resolution'] in self.capabilities['resolutions'],'Thiết lập chưa được hỗ trợ.')
        require(t['outputs_per_request']==1,'API này chỉ được xác minh hợp đồng một video/yêu cầu.')
        require(len(t['reference_ids'])<=6,'Tối đa 6 ảnh theo hợp đồng đã đọc.')
        inputs=[]
        for i,rid in enumerate(t['reference_ids']):
            r=self.w.store.get('reference',rid)
            require(r['reference_role']!='motion','Ảnh tĩnh chưa xác minh là tham chiếu chuyển động; chọn adapter hỗ trợ rõ vai trò.')
            require(sha(r['path'])==r['png_sha256'],'Ảnh đã đổi trước gửi.')
            from PIL import Image
            with Image.open(r['path']) as image:
                expected=16/9 if t.get('aspect_ratio','16:9')=='16:9' else 9/16
                require(abs(image.width/image.height-expected)<.003,'Tỷ lệ ảnh khác đầu ra; pad/crop có tọa độ rồi người duyệt lại trước gửi.')
            inputs.extend([{'type':'text','text':f'Image {i+1} role: {r["reference_role"]}.'},
                           {'type':'image','data':base64.b64encode(Path(r['path']).read_bytes()).decode(),'mime_type':'image/png'}])
        inputs.append({'type':'text','text':t['prompt']})
        return dict(model=MODEL,input=inputs,background=False,store=True,stream=False,
                    response_format=dict(type='video',resolution=t['resolution'],duration=str(t['duration_s'])+'s',aspect_ratio=t.get('aspect_ratio','16:9')))

    def prepare(self,t):
        require(self.w.config['external_execution_enabled'],'Gửi dịch vụ đang tắt trong config; chưa có phạm vi chi tiền.')
        require(os.environ.get(self.w.config['gemini_key_env']) or self.transport,'Thiếu khóa API; chỉ hoàn tất phần cục bộ.')
        return self.payload(t)

    def submit(self,t):
        payload=self.payload(t)
        return self._request('POST',API_BASE,payload)

    def status(self,job_id):
        require(job_id and all(c.isalnum() or c in '_-' for c in job_id),'Mã interaction không hợp lệ.')
        return self._request('GET',API_BASE+'/'+job_id)

    def download(self,response,attempt_id):
        require(response.get('model',MODEL)==MODEL,'Dịch vụ trả model khác yêu cầu; giữ bằng chứng, không tự chấp nhận.')
        outputs=[]
        # REST returns model_output content in steps. output_video is SDK-only.
        for step in response.get('steps',[]):
            if step.get('type')=='model_output':
                outputs.extend(v for v in step.get('content',[]) if v.get('type')=='video')
        require(outputs,'API chưa trả video nhúng. Đã giữ mã interaction để đối soát; không gửi lại.')
        result=[]
        for i,v in enumerate(outputs):
            require(v.get('mime_type')=='video/mp4' and v.get('data'),'Chỉ tải video MP4 nhúng đã xác minh; URI cần thêm hợp đồng tải.')
            path=self.w.root/'downloads'/f'{attempt_id}_{i}.mp4';path.parent.mkdir(exist_ok=True)
            path.write_bytes(base64.b64decode(v['data'],validate=True))
            result.append(path)
        return result


class FlowBrowser:
    """Cầu Playwright tùy chọn. Locator chỉ được điền sau quan sát UI; chưa live-test.

    Kết nối phiên CDP do người dùng mở, không đọc cookie/token hay gọi endpoint nội bộ Flow.
    """
    name='flow_browser'
    capabilities=dict(model=MODEL,image_reference='requires_verified_file_input',video_reference=False,
                      first_frame='requires_live_check',last_frame=False,duration_s='requires_live_check',
                      resolutions='requires_live_check',aspect_ratios='requires_live_check',outputs='requires_live_check',
                      quote=True,create=True,status=True,direct_return=False,download=True,cancel=False,
                      verification='scaffold_not_live_tested_browser_host_blocked')

    def __init__(self,w): self.w=w

    def session(self):
        from playwright.sync_api import sync_playwright
        cfg=self.w.config['flow']
        address=os.environ.get(cfg['cdp_url_env'],'')
        u=urlsplit(address)
        require(u.scheme=='http' and u.hostname in {'127.0.0.1','localhost'},'Chưa cấu hình phiên trình duyệt CDP cục bộ do người dùng mở.')
        require(cfg.get('verified_session') and cfg.get('locators'),'Chưa kiểm giao diện Flow thật; không dùng selector phỏng đoán.')
        pw=sync_playwright().start()
        try:
            browser=pw.chromium.connect_over_cdp(address)
            pages=[p for c in browser.contexts for p in c.pages if urlsplit(p.url).hostname=='labs.google' and '/flow' in urlsplit(p.url).path]
            require(len(pages)==1,'Cần đúng một tab Flow để ánh xạ yêu cầu chắc chắn.')
            return pw,pages[0]
        except BaseException:
            pw.stop();raise

    def one(self,page,key):
        selector=self.w.config['flow']['locators'].get(key)
        require(selector,'Chưa xác minh locator '+key)
        loc=page.locator(selector)
        require(loc.count()==1,'Giao diện thay đổi hoặc locator không duy nhất: '+key)
        return loc

    def guard(self,page):
        require(urlsplit(page.url).hostname=='labs.google' and '/flow' in urlsplit(page.url).path,'Tab không còn ở Flow.')
        cfg=self.w.config['flow']
        for key in ['login_required','captcha']:
            selector=cfg['locators'].get(key)
            if selector and page.locator(selector).is_visible():
                raise Invalid('Cần người dùng xử lý đăng nhập/CAPTCHA; tiến độ giữ lại, không tự vượt.')

    def probe(self,t=None):
        pw,page=self.session()
        try:
            self.guard(page)
            model=self.one(page,'model_value').inner_text().strip()
            duration=self.one(page,'duration_value').inner_text().strip()
            resolution=self.one(page,'resolution_value').inner_text().strip()
            count=self.one(page,'outputs_value').inner_text().strip()
            quote=self.one(page,'quote').inner_text().strip()
            require(model=='Gemini Omni 1.2 Flash','Model Flow không đúng Omni 1.2 Flash; không fallback.')
            return dict(model=model,duration=duration,resolution=resolution,outputs=count,quote=quote,at=now(),live_checked=True)
        finally: pw.stop()

    def prepare(self,t):
        require(self.w.config['external_execution_enabled'],'Gửi dịch vụ đang tắt.')
        require(t['outputs_per_request']==1,'Cầu Flow bản đầu chỉ cho 1 đầu ra.')
        pw,page=self.session()
        try:
            self.guard(page)
            # Setting controls requires explicitly verified select elements. Custom menus need another bridge.
            for key,value in [('model_select','Gemini Omni 1.2 Flash'),('duration_select',str(t['duration_s'])),('resolution_select',t['resolution']),('outputs_select','1')]:
                self.one(page,key).select_option(label=value)
            self.one(page,'prompt').fill(t['prompt'])
            if t['reference_ids']:
                paths=[self.w.store.get('reference',r)['path'] for r in t['reference_ids']]
                self.one(page,'file_input').set_input_files(paths)
                require(self.one(page,'attached_count').inner_text().strip()==str(len(paths)),'Chưa xác nhận đủ ảnh đính kèm.')
            require(self.one(page,'prompt').input_value()==t['prompt'],'Prompt Flow không khớp.')
        finally: pw.stop()
        return self.probe(t)

    def submit(self,t):
        pw,page=self.session()
        try:
            self.guard(page)
            require(self.one(page,'model_value').inner_text().strip()=='Gemini Omni 1.2 Flash','Model bị đổi trước gửi.')
            require(self.one(page,'duration_value').inner_text().strip()==str(t['duration_s'])+'s','Thời lượng bị đổi trước gửi.')
            require(self.one(page,'resolution_value').inner_text().strip()==t['resolution'],'Độ phân giải bị đổi trước gửi.')
            require(self.one(page,'outputs_value').inner_text().strip()=='1','Số đầu ra bị đổi trước gửi.')
            require(self.one(page,'prompt').input_value()==t['prompt'],'Prompt bị đổi trước gửi.')
            quote=self.one(page,'quote').inner_text().strip()
            require(quote==t.get('live_quote_text'),'Báo giá Flow thay đổi; cần lấy lại báo giá.')
            self.one(page,'submit').click()
            job=self.one(page,'job_id').inner_text().strip()
            require(job,'Không đọc được mã job sau gửi; phải đối soát, không gửi lại.')
            return dict(id=job,status='running')
        finally: pw.stop()

    def download(self,job_id,attempt_id):
        pw,page=self.session()
        try:
            self.guard(page)
            require(self.one(page,'result_job_id').inner_text().strip()==job_id,'Kết quả chưa ánh xạ chắc tới job; cần đối soát.')
            with page.expect_download() as info:
                self.one(page,'download').click()
            dest=self.w.root/'downloads'/(attempt_id+'.mp4');dest.parent.mkdir(exist_ok=True)
            info.value.save_as(str(dest))
            return [dest]
        finally: pw.stop()


class MockFixture:
    name='mock_fixture'
    capabilities=dict(model=MODEL,image_reference=True,duration_s='fixture_only',resolutions='fixture_only',
                      outputs='fixture_only',quote=True,create=True,status=False,direct_return=True,download=True,cancel=False,
                      verification='local_fixture_not_generated_content')
    def __init__(self,w): self.w=w
    def prepare(self,t):
        path=self.w.config.get('mock_fixture_path')
        require(path,'Thiếu mock_fixture_path: phải chỉ rõ video dữ liệu thử.')
        return self.w.allowed(path)
    def submit(self,t):
        return dict(id='fixture_'+t['id'],status='completed',fixture_path=str(self.prepare(t)),fixture=True)


def adapter(w,name):
    require(name in {'manual_import','gemini_api','flow_browser','mock_fixture'},'Không có bộ nối này.')
    return {'manual_import':ManualImport,'gemini_api':GeminiAPI,'flow_browser':FlowBrowser,'mock_fixture':MockFixture}[name](w) if name!='manual_import' else ManualImport()


def run_one(w,task_id,provider,quote):
    require(provider!='manual_import','Xuất gói manual, đánh dấu lần gửi rồi nhập video có ánh xạ.')
    t=w.store.get('task',task_id)
    errors=w.blockers(t,external=provider!='mock_fixture')
    require(not errors,'\n'.join(errors))
    a=adapter(w,provider)
    # Preflight is before reservation and submission. Flow preparation may attach authorized assets.
    preflight=a.prepare(t)
    if provider=='flow_browser':
        t['live_quote_text']=preflight['quote']
        require(quote.get('live_quote_text')==preflight['quote'],'Báo giá phải khớp văn bản trong phiên Flow.')
    attempt=w.reserve(task_id,provider,quote)
    try:
        response=a.submit(t)
        job=response.get('id')
        w.attempt_state(attempt['id'],'running',job)
        if response.get('status') not in {'completed','succeeded'}:
            return dict(attempt_id=attempt['id'],provider_job_id=job,status='running')
        paths=[Path(response['fixture_path'])]*t['outputs_per_request'] if provider=='mock_fixture' else a.download(response,attempt['id'])
        # Never discard unanticipated extra billable outputs. Retain, quarantine and reconcile charge.
        results=[]
        for i,path in enumerate(paths):
            results.append(w.import_clip(dict(path=str(path),task_id=task_id,attempt_id=attempt['id'],
                              origin='mock_fixture' if provider=='mock_fixture' else 'synthetic_provider',
                              provider_asset_id=f'{job}:{i}',mapping_evidence='provider direct response for request hash '+attempt['request_hash'])))
        if len(paths)!=t['outputs_per_request']:
            w.attempt_state(attempt['id'],'submitted_or_unknown',job,'Số đầu ra khác báo giá; giữ mọi đầu ra và tiền chờ đối soát.')
            return dict(attempt_id=attempt['id'],status='submitted_or_unknown',clips=results)
        w.reconcile(dict(attempt_id=attempt['id'],outcome='downloaded',reviewer_id='worker_direct_response',
                         evidence='Direct response outputs match quote; charge reserved conservatively pending usage reconciliation',
                         charged_credits=attempt['reserved_credits'],charged_usd=attempt['reserved_usd']))
        return dict(attempt_id=attempt['id'],status='downloaded',clips=results)
    except Exception as e:
        w.attempt_state(attempt['id'],'submitted_or_unknown',reason='Gửi/tải bị gián đoạn; xem mã lỗi cục bộ, đối soát trước khi gửi lại.')
        raise Invalid(f'Lần gửi {attempt["id"]} chưa rõ kết quả ({type(e).__name__}); không tự thử lại.') from None


def provider_status(w):
    descriptions={'manual_import':'Đã kiểm gói cục bộ và nhập video; chưa gửi gói tạo video mới trên Flow.',
                  'flow_browser':'Chưa kiểm phiên thật. Có khung cầu Playwright; thiếu phiên và điều khiển giao diện đã xác minh.',
                  'gemini_api':'Đã đối chiếu hợp đồng Omni 1.2 và kiểm bằng phản hồi giả lập. Chưa gọi dịch vụ tính phí.',
                  'mock_fixture':'Chỉ dữ liệu thử phần mềm cục bộ, không phải video được AI sinh mới.'}
    result=[dict(name=a.name,description_vi=descriptions[a.name],capabilities=a.capabilities) for a in [ManualImport(),FlowBrowser(w),GeminiAPI(w),MockFixture(w)]]
    live=w.config.get('flow',{}).get('live_verification',{})
    result.insert(0,dict(name='flow_managed',description_vi='Cầu tab Chrome hiện có trên màn hình tự động. '+live.get('summary','Cần nối tab và kiểm phiên thật.'),
        capabilities=dict(model=MODEL,transport='selected_tab_extension',create=True,download=True,
            generation_live_tested=bool(live.get('new_generation')),existing_download_live_tested=bool(live.get('existing_download')),
            reference_upload_live_tested=bool(live.get('reference_upload')),verification=live)))
    return result
