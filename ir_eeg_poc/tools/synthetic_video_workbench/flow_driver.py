"""Điều khiển DOM công khai của Flow. Dừng nếu không chứng minh được thiết lập/ánh xạ.

Không dùng endpoint nội bộ, không đọc cookie/token, không thay model.
"""
import re
from pathlib import Path
from urllib.parse import urlsplit

from .browser_host import browser_host
from .core import MODEL
from .storage import Invalid,require,now,digest,sha


def parse_credits(text):
    patterns=[r'(\d+(?:[.,]\d+)?)\s*(?:credits?|tín dụng)',r'(?:cost|chi phí)\s*[:：]?\s*(\d+(?:[.,]\d+)?)']
    for p in patterns:
        found=re.findall(p,text,re.I)
        if len(found)==1:return float(found[0].replace(',','.'))
    raise Invalid('Flow chưa hiển thị một báo giá rõ cho yêu cầu này. Chưa bấm tạo.')


class ManagedFlow:
    name='flow_managed'

    def __init__(self,w,host=None):self.w=w;self.host=host or browser_host(w)

    def inspect(self):return self.host.inspect()

    def _guard(self,page):
        u=urlsplit(page.url)
        require(u.hostname=='flow.google.com' or (u.hostname=='labs.google' and '/flow' in u.path),'Cần đăng nhập và mở một dự án Flow trong cửa sổ riêng.')
        captcha=page.locator('iframe[src*="recaptcha"],iframe[src*="hcaptcha"]')
        require(not any(captcha.nth(i).is_visible() for i in range(captcha.count())), 'Flow đang yêu cầu CAPTCHA; bạn cần xử lý trong cửa sổ Flow.')
        require(not self._visible(page.get_by_role('button',name=re.compile(r'^(Sign in|Đăng nhập)$',re.I))),'Flow cần bạn đăng nhập.')

    def _visible(self,locator):return [locator.nth(i) for i in range(locator.count()) if locator.nth(i).is_visible()]

    def _one(self,page,key):
        cfg=self.w.config.get('flow',{}).get('observed_selectors',{})
        selector=cfg.get(key)
        if selector:
            matches=self._visible(page.locator(selector))
        elif key=='prompt':
            matches=self._visible(page.locator('textarea,[contenteditable=true],[role=textbox]'))
        elif key=='generate':
            matches=self._visible(page.get_by_role('button',name=re.compile(r'^(Generate|Create|Tạo|Tạo video)(\s+.*)?$',re.I)))
        elif key=='settings':
            matches=self._visible(page.get_by_role('button',name=re.compile(r'(Omni|Veo|Nano Banana|Video settings|Cài đặt video)',re.I)))
        else:
            matches=[]
        require(len(matches)==1,'Chưa xác định chắc nút '+key+' trong Flow. Tiến trình giữ nguyên, cần kiểm giao diện.')
        return matches[0]

    def _choose(self,page,patterns):
        for pattern in patterns:
            for role in ['option','menuitem','radio','tab','button']:
                matches=self._visible(page.get_by_role(role,name=re.compile(pattern,re.I)))
                if len(matches)==1:matches[0].click();return
        raise Invalid('Flow không có lựa chọn thiết lập cần dùng; chưa gửi tạo video.')

    def _settings(self,page,t):
        self._guard(page)
        self._one(page,'settings').click()
        self._choose(page,[r'^Video$'])
        self._choose(page,[r'^(Gemini\s+)?Omni\s+(1[.,]2\s+)?Flash(\s+1[.,]2)?$'])
        self._choose(page,[r'^720p$'])
        self._choose(page,[r'^8\s*(s|sec|seconds|giây)$'])
        self._choose(page,[r'^(1|x1|1 output|1 video|1 đầu ra)$'])
        self._choose(page,[r'^(16\s*:\s*9|Landscape|Ngang)$'])
        page.keyboard.press('Escape')

    def prepare(self,t):return self.host.call(self._prepare,t)

    def _prepare(self,t):
        page=self.host.page
        require(page is not None,'Bấm Kết nối Flow một lần để mở cửa sổ riêng.')
        self._settings(page,t)
        editor=self._one(page,'prompt')
        editor.fill(t['prompt'])
        if t['reference_ids']:
            paths=[self.w.store.get('reference',rid)['path'] for rid in t['reference_ids']]
            files=self._visible(page.locator('input[type=file]'))
            # Hidden file inputs are valid DOM upload targets, but must be unique.
            if not files:files=[page.locator('input[type=file]').nth(i) for i in range(page.locator('input[type=file]').count())]
            require(len(files)==1,'Chưa xác định chắc ô gắn ảnh của Flow. Chưa tải ảnh lên.')
            files[0].set_input_files(paths)
            names=files[0].evaluate('(el)=>Array.from(el.files||[]).map(f=>f.name)')
            require(names==[Path(p).name for p in paths],'Danh sách ảnh Flow không khớp nguồn đã duyệt.')
        return self._quote(page,t)

    def _quote(self,page,t):
        self._guard(page)
        config=self.w.config.get('flow',{}).get('observed_selectors',{})
        require(all(config.get(k) for k in ['model_value','duration_value','resolution_value','outputs_value','quote']),
                'Chưa xác minh các ô hiển thị model, thời lượng và báo giá trong phiên Flow này. Chưa bấm tạo.')
        values={k:page.locator(config[k]).inner_text().strip() for k in ['model_value','duration_value','resolution_value','outputs_value','quote']}
        require(re.search(r'Omni.*1[.,]2.*Flash|Omni.*Flash.*1[.,]2',values['model_value'],re.I),'Flow chưa xác nhận rõ Omni 1.2 Flash; không dùng model khác.')
        require(values['resolution_value']=='720p' and re.fullmatch(r'8\s*(s|sec|seconds|giây)',values['duration_value'],re.I),'Thiết lập Flow chưa đúng 8 giây / 720p.')
        require(re.fullmatch(r'(1|x1|1 output|1 video|1 đầu ra)',values['outputs_value'],re.I),'Flow chưa xác nhận một đầu ra.')
        cost=parse_credits(values['quote'])
        require(cost>0,'Chưa xác minh giá thật; không coi giá chưa biết là miễn phí.')
        marker=digest(dict(request_hash=self.w.request_hash(t),values=values))
        return dict(model=MODEL,outputs=1,verified=True,request_hash=self.w.request_hash(t),
                    per_output_credits=cost,per_output_usd=0,evidence='Đọc trực tiếp thiết lập và báo giá trên DOM Flow',
                    live_quote_text=values['quote'],ui_marker=marker,verified_at=now())

    def submit(self,t,quote):return self.host.call(self._submit,t,quote)

    def _submit(self,t,quote):
        page=self.host.page
        fresh=self._quote(page,t)
        require(fresh['ui_marker']==quote['ui_marker'],'Thiết lập/báo giá đổi trước gửi; chưa bấm tạo.')
        editor=self._one(page,'prompt')
        actual=editor.input_value() if editor.evaluate('(e)=>e.tagName')=='TEXTAREA' else editor.inner_text()
        require(actual==t['prompt'],'Nội dung Flow đã đổi trước gửi; chưa bấm tạo.')
        cfg=self.w.config['flow']['observed_selectors']
        require(cfg.get('result_cards') and cfg.get('result_id_attribute'),'Chưa xác minh cách nối video kết quả với lần gửi; chưa bấm tạo.')
        cards=page.locator(cfg['result_cards'])
        before={cards.nth(i).get_attribute(cfg['result_id_attribute']) for i in range(cards.count())}
        self._one(page,'generate').click()
        page.wait_for_function('''({selector,attr,before})=>Array.from(document.querySelectorAll(selector)).some(e=>e.getAttribute(attr)&&!before.includes(e.getAttribute(attr)))''',
               arg=dict(selector=cfg['result_cards'],attr=cfg['result_id_attribute'],before=list(before)),timeout=20000)
        new=[cards.nth(i).get_attribute(cfg['result_id_attribute']) for i in range(cards.count()) if cards.nth(i).get_attribute(cfg['result_id_attribute']) not in before]
        require(len(new)==1 and new[0],'Đã bấm tạo nhưng chưa ánh xạ chắc kết quả; đối soát trước khi gửi lại.')
        return dict(id=new[0],status='running')

    def poll(self,a):return self.host.call(self._poll,a)

    def _poll(self,a):
        page=self.host.page;require(page is not None,'Mở lại cửa sổ Flow để theo dõi yêu cầu đã gửi.')
        self._guard(page);cfg=self.w.config['flow']['observed_selectors']
        cards=page.locator(cfg['result_cards']);attr=cfg['result_id_attribute']
        matches=[cards.nth(i) for i in range(cards.count()) if cards.nth(i).get_attribute(attr)==a['provider_job_id']]
        require(len(matches)==1,'Chưa tìm lại đúng video của lần gửi; không tự tạo lần hai.')
        card=matches[0]
        if card.locator(cfg.get('failed_state','[data-state="failed"]')).count():
            return dict(status='failed_needs_reconciliation',message='Flow báo lỗi; chưa xác minh hoàn credit.')
        download=card.locator(cfg.get('download_button','button[aria-label="Download"]'))
        if download.count()!=1 or not download.is_visible():return dict(status='running')
        with page.expect_download(timeout=30000) as info:download.click()
        path=self.w.root/'downloads'/(a['id']+'.mp4');path.parent.mkdir(exist_ok=True)
        info.value.save_as(str(path))
        return dict(status='completed',paths=[str(path)],asset_id=a['provider_job_id'])
