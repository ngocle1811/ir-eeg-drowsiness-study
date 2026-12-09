"""Read-only real-media smoke test; decisions are never sent."""
from __future__ import annotations
import argparse
import hashlib
import json
import tempfile
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer
from server import Review, handler, DEFAULT_PROPOSALS


def run(out):
    results=[]
    with tempfile.TemporaryDirectory(prefix='assisted_real_readonly_') as temp:
        app=Review(work=Path(temp)/'work')
        http=ThreadingHTTPServer(('127.0.0.1',0),handler(app));http.daemon_threads=True
        t=threading.Thread(target=http.serve_forever,daemon=True);t.start()
        url=f'http://127.0.0.1:{http.server_port}'
        try:
            from playwright.sync_api import sync_playwright,expect
            with sync_playwright() as p:
                browser=p.chromium.launch(channel='chrome',headless=True)
                page=browser.new_page(viewport={'width':1440,'height':1050})
                errors=[];posts=[]
                page.on('pageerror',lambda e:errors.append(str(e)))
                page.on('request',lambda r:posts.append(r.url) if r.method=='POST' else None)
                page.goto(url,wait_until='networkidle')
                for clip in app.bootstrap()['clips']:
                    page.locator('#clipSelect').select_option(clip['id'])
                    def ready():
                        data=page.locator('#video').evaluate('(v)=>({ready:v.readyState,seeking:v.seeking,src:v.currentSrc,time:v.currentTime,error:v.error?.message})')
                        return data if data['ready']>=2 and not data['seeking'] and data['src'].endswith(clip['video']) else None
                    for _ in range(150):
                        data=ready()
                        if data: break
                        page.wait_for_timeout(100)
                    else:
                        failure=page.locator('#video').evaluate('(v)=>({ready:v.readyState,seeking:v.seeking,src:v.currentSrc,time:v.currentTime,error:v.error?.message,code:v.error?.code})')
                        raise AssertionError(clip['id']+': media did not load: '+json.dumps(failure))
                    assert not data.get('error'),data
                    # Exercise actual decoding near the midpoint as well as the first proposal.
                    middle=(clip['start_s']+clip['end_s'])/2
                    page.locator('#seek').evaluate('(v,t)=>{v.value=t;v.dispatchEvent(new Event("input",{bubbles:true}));}',middle)
                    for _ in range(100):
                        frame=ready()
                        if frame and abs(frame['time']-middle)<.05: break
                        page.wait_for_timeout(50)
                    else: raise AssertionError(clip['id']+': midpoint seek failed')
                    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                    results.append(dict(clip_id=clip['id'],decoded=True,midpoint_seek=True))
                    if clip['id']=='EV001':
                        out.parent.mkdir(parents=True,exist_ok=True)
                        page.screenshot(path=str(out.parent/'ui_real_readonly.png'),full_page=True)
                assert not errors,errors
                assert not posts,posts
                assert app.snapshot()[2]==[]
                browser.close()
        finally:
            http.shutdown();http.server_close();t.join(timeout=3)
    result=dict(status='pass',clip_count=len(results),checks=results,all_media_decoded=True,
                human_decisions_created=0,requests_mutating_data=0,
                proposals_sha256=hashlib.sha256(DEFAULT_PROPOSALS.read_bytes()).hexdigest())
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
