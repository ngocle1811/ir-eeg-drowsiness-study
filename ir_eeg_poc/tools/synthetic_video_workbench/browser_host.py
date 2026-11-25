"""Một Chrome riêng của tool; mọi lệnh Playwright chạy trên cùng một luồng.

Không đọc phiên Chrome cá nhân, cookie, token, hay API nội bộ Flow.
"""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from .storage import Invalid, require


class BrowserHost:
    def __init__(self, profile=None, headless=False):
        self.profile=Path(profile or Path(os.environ.get('LOCALAPPDATA',str(Path.home()))) / 'IRVideoWorkbench/FlowBrowser')
        self.headless=headless
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='ir-flow-browser')
        self.pw=None;self.context=None;self.page=None

    def call(self,fn,*args,timeout=50):
        return self.executor.submit(fn,*args).result(timeout=timeout)

    def open(self):
        raise Invalid('Đường mở Chrome riêng đã ngừng dùng vì Google chặn đăng nhập tự động. Nối tab Flow trong hồ sơ Chrome hiện có bằng tiện ích Xưởng IR; không nhập lại tài khoản ở cửa sổ tự động.')

    def _open(self):
        from playwright.sync_api import sync_playwright
        if not self.context:
            self.profile.mkdir(parents=True,exist_ok=True)
            self.pw=sync_playwright().start()
            try:
                self.context=self.pw.chromium.launch_persistent_context(str(self.profile),channel='chrome',
                    headless=self.headless,accept_downloads=True,viewport={'width':1440,'height':1000})
            except Exception:
                self.pw.stop();self.pw=None
                raise Invalid('Chưa mở được Chrome riêng của tool. Đóng cửa sổ Flow do tool mở trước đó rồi thử lại.') from None
            self.page=self.context.pages[0] if self.context.pages else self.context.new_page()
            self.page.goto('https://labs.google/fx/tools/flow',wait_until='domcontentloaded',timeout=45000)
        if self.page.is_closed(): self.page=self.context.new_page();self.page.goto('https://labs.google/fx/tools/flow')
        if not self.headless:self.page.bring_to_front()
        return self._inspect()

    def inspect(self): return self.call(self._inspect)

    def _inspect(self):
        if not self.page or self.page.is_closed():return dict(state='not_open',message='Mở Flow một lần để kết nối tài khoản.')
        page=self.page;url=urlsplit(page.url)
        if url.hostname=='accounts.google.com':return dict(state='login_required',message='Đăng nhập Google trong cửa sổ Flow vừa mở. Tool không nhập mật khẩu.')
        if not (url.hostname=='flow.google.com' or (url.hostname=='labs.google' and '/flow' in url.path)):
            return dict(state='wrong_page',message='Cửa sổ riêng chưa ở trang Flow.',origin=f'{url.scheme}://{url.hostname}',path=url.path)
        text=page.locator('body').inner_text(timeout=10000)
        # Report control labels, not account names, email addresses or page content.
        labels=page.locator('button,[role=button],[role=tab],[role=option],select').evaluate_all(
            "els=>els.filter(e=>e.getClientRects().length).map(e=>(e.innerText||e.getAttribute('aria-label')||'').trim()).filter(Boolean)")
        markers=['Sign in','Đăng nhập','Create with Flow','Tạo bằng Flow','New project','Dự án mới']
        visible=[m for m in markers if m.lower() in text.lower()]
        editors=page.locator('textarea,[contenteditable=true],[role=textbox]').count()
        state='login_required' if any(m in visible for m in ['Sign in','Đăng nhập']) and not editors else ('editor_ready' if editors else 'project_required')
        return dict(state=state,message={'login_required':'Đăng nhập Google trong cửa sổ Flow.',
                'editor_ready':'Đã thấy ô nhập trong Flow; đang kiểm model và thiết lập.',
                'project_required':'Chọn hoặc tạo một dự án Flow trong cửa sổ vừa mở.'}[state],
                origin=f'{url.scheme}://{url.hostname}',path=url.path,controls=[s for s in labels if '@' not in s and len(s)<160][:100],
                editors=editors,live_browser_open=True)

    def close(self):
        def shutdown():
            if self.context:self.context.close();self.context=None;self.page=None
            if self.pw:self.pw.stop();self.pw=None
        self.call(shutdown)
        self.executor.shutdown(wait=False)


_hosts={}
_lock=threading.Lock()


def browser_host(w):
    # One browser per server process; separate isolated host can be injected in tests.
    key=str(w.root)
    with _lock:
        if key not in _hosts:_hosts[key]=BrowserHost()
        return _hosts[key]
