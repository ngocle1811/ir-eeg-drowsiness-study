"""Browser checks against an isolated SQLite backup; no provider actions."""
import json
import shutil
import threading
import xml.etree.ElementTree as ET

from pathlib import Path
from werkzeug.serving import make_server, WSGIRequestHandler
from playwright.sync_api import sync_playwright

from .compare_streams_20261112 import OUT, ROOT
from .synthetic_video_workbench.core import Workbench
from .synthetic_video_workbench.storage import read, write, digest, sha
from .synthetic_video_workbench.web import create_app


def main():
    source=Workbench(OUT/'workbench_snapshot')
    ui=OUT/'ui_fixture'
    if (ui/'workbench.sqlite3').exists():
        # Repeated QA uses a fresh fixture directory; never remove live data.
        import time
        ui=OUT/('ui_fixture_'+str(time.time_ns()))
    ui.mkdir(exist_ok=True)
    if not (ui/'workbench.sqlite3').exists():source.store.backup(ui/'workbench.sqlite3')
    shutil.copy2(source.config_path,ui/'config.json')
    w=Workbench(ui)
    a=w.store.get('automation','main'); a.update(mode='paused')
    w.store.put('automation',a,a['version'])
    app=create_app(w)
    class QuietHandler(WSGIRequestHandler):
        def log(self,*args,**kwargs):pass
    server=make_server('127.0.0.1',18766,app,threaded=True,request_handler=QuietHandler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    assertions=[];errors=[]
    def check(name,condition):
        assertions.append(dict(name=name,passed=bool(condition)))
        assert condition,name
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel='chrome',headless=True)
            context=browser.new_context(viewport=dict(width=1440,height=1000))
            page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto('http://127.0.0.1:18766/comparison')
            page.wait_for_function("document.querySelectorAll('#clip-list button').length === 49")
            check('all_49_clips_present',page.locator('#clip-list button').count()==49)
            cid='clip_bc6d4e3a8bde'
            def select(id):
                page.get_by_role('button',name=id,exact=False).click()
                page.wait_for_function("id => document.querySelector('#clip-title').textContent === id",arg=id)
            select(cid)
            page.wait_for_selector('#clip-detail:not([hidden])')
            check('source_first_predictions_hidden',page.locator('#branch-detail').is_hidden())
            check('existing_content_visible',len(page.locator('#source-review').inner_text())>20)
            check('source_video_link_valid',page.request.get('http://127.0.0.1:18766/media/clip/'+cid).ok)
            page.wait_for_function("document.querySelector('#source-video').readyState >= 2")
            check('source_video_decodes_in_browser',page.locator('#source-video').evaluate('v=>v.videoWidth>0 && v.duration>0'))
            page.locator('#source-video').evaluate('v=>{v.currentTime=1}')
            page.wait_for_function("Math.abs(document.querySelector('#source-video').currentTime-1)<0.1 && document.querySelector('#source-video').readyState>=2")
            check('source_video_seeks_by_seconds',True)
            form=page.locator('#content-form')
            form.locator('[name=reviewer_id]').fill('SOFTWARE_TEST_ONLY')
            form.locator('[name=note]').fill('Nháp thử phần mềm; không phải nhãn nghiên cứu.')
            page.reload()
            page.wait_for_selector('#clip-list button')
            select(cid)
            check('draft_survives_reload',form.locator('[name=note]').input_value()=='Nháp thử phần mềm; không phải nhãn nghiên cứu.')
            # Intentionally stale token: session.js must renew without losing form data.
            page.evaluate("window.WB_TOKEN='old-software-test-session'")
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.startsWith('Đã lưu.')")
            check('real_save_without_intervals',w.store.get('content_annotation',cid)['note'].startswith('Nháp thử'))
            check('session_renewed',page.evaluate("window.WB_TOKEN !== 'old-software-test-session'"))
            page.reload();page.wait_for_selector('#clip-list button');select(cid)
            check('saved_note_survives_reload',form.locator('[name=note]').input_value().startswith('Nháp thử'))
            # A concurrent writer saves after this page loaded its base version.
            from .synthetic_video_workbench.comparison import Comparison
            ann=w.store.get('content_annotation',cid)
            Comparison(w).annotate(dict(clip_id=cid,version=ann['version'],reviewer_id='SOFTWARE_TEST_OTHER_WINDOW',reviewer_type='human',note='Bản cửa sổ khác — fixture'))
            form.locator('[name=note]').fill('Giữ nháp khi xung đột — fixture')
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.includes('phiên khác')")
            check('conflict_preserves_draft',form.locator('[name=note]').input_value()=='Giữ nháp khi xung đột — fixture')
            check('conflict_does_not_overwrite_other_window',w.store.get('content_annotation',cid)['note']=='Bản cửa sổ khác — fixture')
            page.get_by_role('button',name='Đã đối chiếu bản mới · giữ nháp để lưu tiếp').click()
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.startsWith('Đã lưu.')")
            check('explicit_conflict_resolution_keeps_history',len([r for r in w.store.history('content_annotation') if r['clip_id']==cid])==3)
            page.locator('#show-branches').click()
            check('missing_phong_explained','chưa có đầu ra PFLD' in page.locator('#branch-detail').inner_text())
            page.wait_for_function("Array.from(document.querySelectorAll('#branch-detail img')).every(i=>i.complete && i.naturalWidth>0)")
            check('source_and_actual_model_inputs_loaded',page.locator('#branch-detail img').count()>=12)
            check('two_old_approvals_preserved',len(w.store.all('input_review'))==2)
            page.screenshot(path=str(OUT/'comparison_desktop.png'),full_page=True)
            page.reload();page.wait_for_selector('#clip-list button');select(cid)
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.startsWith('Đã lưu.')")
            check('model_assistance_survives_reload','model_outputs_viewed' in w.store.get('content_annotation',cid)['assisted_by'])
            # Switching clips must not leak the other clip's note.
            select('clip_1d279c4884eb')
            check('switch_clip_has_separate_draft',form.locator('[name=note]').input_value()=='')
            select(cid)
            check('switch_back_keeps_saved_note',form.locator('[name=note]').input_value()=='Giữ nháp khi xung đột — fixture')
            page.set_viewport_size(dict(width=390,height=844))
            check('mobile_no_horizontal_overflow',page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
            page.screenshot(path=str(OUT/'comparison_mobile.png'),full_page=True)
            check('no_browser_errors',not errors)
            browser.close()
    finally:
        server.shutdown();thread.join(timeout=5)
        write(OUT/'frontend_verification.json',dict(assertions=assertions,errors=errors,passed=bool(assertions) and all(x['passed'] for x in assertions) and not errors,fixture_only=True,provider_calls=0))
    report=ET.parse(OUT/'pytest_all.xml').getroot()
    suites=list(report.iter('testsuite'))
    tests=sum(int(s.get('tests',0)) for s in suites)
    failures=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
    write(OUT/'verification.json',dict(at=read(OUT/'technical_results.json')['at'],passed=not failures and tests>0 and all(x['passed'] for x in assertions),
        pytest_tests=tests,pytest_failures=failures,frontend_checks=len(assertions),frontend_errors=errors,
        historical_sources_preserved=all(sha(path)==value for path,value in read(OUT/'protected_sources.json').items() if Path(path).name!='TASK_STATUS.csv'),
        intentional_plan_updates=['TASK_STATUS.csv'],
        software_tests_are_not_model_quality=True))
    print(json.dumps(read(OUT/'verification.json')))


if __name__=='__main__':main()
