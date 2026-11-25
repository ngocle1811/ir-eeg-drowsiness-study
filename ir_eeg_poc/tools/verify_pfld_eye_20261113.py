"""UI and delivery checks in a disposable SQLite copy, without provider actions."""
import json
import shutil
import threading
import time
import xml.etree.ElementTree as ET

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server, WSGIRequestHandler

from .run_pfld_eye_20261113 import OUT
from .synthetic_video_workbench.core import Workbench
from .synthetic_video_workbench.comparison import Comparison
from .synthetic_video_workbench.storage import read,write,digest,sha,now
from .synthetic_video_workbench.web import create_app


def main():
    source=Workbench(OUT/'workbench_snapshot')
    ui=OUT/('ui_fixture_'+str(time.time_ns()))
    ui.mkdir()
    source.store.backup(ui/'workbench.sqlite3')
    shutil.copy2(source.config_path,ui/'config.json')
    w=Workbench(ui)
    protected={k:digest(source.store.all(k)) for k in ('review','clip','input_review','task','attempt','content_annotation')}
    app=create_app(w,review_only=True)
    class Quiet(WSGIRequestHandler):
        def log(self,*args,**kwargs):pass
    server=make_server('127.0.0.1',18768,app,threaded=True,request_handler=Quiet)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    checks=[]
    errors=[]
    completed=False
    def check(name,condition):
        checks.append(dict(name=name,passed=bool(condition)))
        assert condition,name
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel='chrome',headless=True)
            context=browser.new_context(viewport=dict(width=1440,height=1100))
            page=context.new_page()
            page.on('pageerror',lambda e:errors.append(str(e)))
            cid='clip_bc6d4e3a8bde'
            page.goto('http://127.0.0.1:18768/comparison?clip='+cid+'&frame=96')
            page.wait_for_selector('#clip-detail:not([hidden])')
            check('all_existing_clips_retained',page.locator('#clip-list button').count()==49)
            check('source_first_machine_hidden',page.locator('#branch-detail').is_hidden())
            page.wait_for_function("document.querySelector('#source-video').readyState>=2")
            check('source_video_decodes',page.locator('#source-video').evaluate('v=>v.videoWidth>0 && v.duration>0'))
            page.wait_for_function("Math.abs(document.querySelector('#source-video').currentTime-4)<.05")
            check('deep_link_uses_exact_frame_pts',True)
            form=page.locator('#content-form')
            form.locator('[name=reviewer_id]').fill('SOFTWARE_FIXTURE_ONLY')
            form.locator('[name=note]').fill('Nháp thử phần mềm, chưa xác định mốc.')
            page.reload()
            page.wait_for_selector('#clip-detail:not([hidden])')
            check('draft_survives_reload',form.locator('[name=note]').input_value().startswith('Nháp thử'))
            page.evaluate("window.WB_TOKEN='stale-fixture-token'")
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.startsWith('Đã lưu.')")
            check('untimed_note_real_save',w.store.get('content_annotation',cid)['eye_labels']==[])
            check('session_renewed',page.evaluate("window.WB_TOKEN!=='stale-fixture-token'"))
            page.reload()
            page.wait_for_selector('#clip-detail:not([hidden])')
            check('note_persists_after_save_reload',form.locator('[name=note]').input_value().startswith('Nháp thử'))
            page.locator('#show-branches').click()
            page.wait_for_function("Array.from(document.querySelectorAll('#branch-detail img')).every(i=>i.complete && i.naturalWidth>0)")
            check('reference_status_visible','chưa xác nhận tương đương bản ESP' in page.locator('#branch-detail').inner_text())
            check('ear_visible','EAR' in page.locator('#branch-detail').inner_text())
            check('no_fabricated_confidence','độ tin cậy 0.' not in page.locator('#branch-detail').inner_text())
            ranges=page.locator('#branch-detail input[type=range]')
            check('two_dense_branches_have_timeline',ranges.count()==2)
            page.wait_for_function("Array.from(document.querySelectorAll('#branch-detail input[type=range]')).every(r=>r.value==='96')")
            check('open_predictions_at_current_paused_frame',True)
            page.locator('#source-video').evaluate('v=>{v.pause();v.currentTime=2}')
            page.wait_for_function("Array.from(document.querySelectorAll('#branch-detail input[type=range]')).every(r=>r.value==='48')")
            check('both_branches_same_frame_after_seek',page.locator('.branch input[type=range]').evaluate_all("rs=>rs.every(r=>r.parentElement.querySelector('.input-pair').dataset.frameIndex==='48')"))
            check('actual_input_assets_decode',page.locator('#branch-detail img').count()>=15)
            page.screenshot(path=str(OUT/'comparison_desktop.png'),full_page=True)
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.startsWith('Đã lưu.')")
            check('machine_assistance_tracked','model_outputs_viewed' in w.store.get('content_annotation',cid)['assisted_by'])
            ann=w.store.get('content_annotation',cid)
            Comparison(w).annotate(dict(clip_id=cid,version=ann['version'],reviewer_type='human',reviewer_id='SOFTWARE_FIXTURE_OTHER_WINDOW',note='Bản cửa sổ khác'))
            form.locator('[name=note]').fill('Giữ nháp khi xung đột')
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.includes('phiên khác')")
            check('conflict_keeps_draft',form.locator('[name=note]').input_value()=='Giữ nháp khi xung đột')
            check('conflict_keeps_other_window',w.store.get('content_annotation',cid)['note']=='Bản cửa sổ khác')
            page.get_by_role('button',name='Đã đối chiếu bản mới · giữ nháp để lưu tiếp').click()
            form.get_by_role('button',name='Lưu nhận xét',exact=True).click()
            page.wait_for_function("document.querySelector('#comparison-status').textContent.startsWith('Đã lưu.')")
            check('history_retained',len(w.store.history('content_annotation'))==4)
            check('visibility_field_separate',form.locator('[name=visibility] option').count()==4)
            exported=Comparison(w).export()
            check('export_contains_missing_and_reference',exported['clips']==49 and exported['rows']==147)
            check('reference_training_not_enabled',not any(r['readiness']['eye_training'] for r in Comparison(w).manifest() if r['configuration_status']=='desktop_checked'))
            page.set_viewport_size(dict(width=390,height=844))
            page.locator('#show-branches').click()
            page.wait_for_timeout(500)
            check('mobile_no_horizontal_overflow',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
            page.screenshot(path=str(OUT/'comparison_mobile.png'),full_page=True)
            # The report is independently usable as a local file with relative assets.
            report=context.new_page()
            report.on('pageerror',lambda e:errors.append(str(e)))
            report.goto((OUT/'XEM_KET_QUA.html').as_uri()+'?source=4-2&frame=4146')
            report.wait_for_function("document.querySelector('#video').readyState>=2")
            window=next(w for w in read(OUT/'preview_manifest.json')['windows']['4-2'] if w['start_capture_seconds']<=276.4<=w['end_capture_seconds'])
            report.wait_for_function("target=>Math.abs(document.querySelector('#video').currentTime-target)<.02",arg=276.4-window['start_capture_seconds'])
            check('report_decodes_real_source_and_correct_player_time',True)
            check('report_shows_separate_source_time','285.091' in report.locator('#sync').inner_text())
            check('report_source_first',report.locator('#machine').is_hidden())
            report.locator('#show').click()
            report.wait_for_function("document.querySelector('#face').complete && document.querySelector('#face').naturalWidth===112")
            check('report_face_input_and_eyes_decode',report.locator('#eyes img').count()==2)
            check('report_canvas_source_and_points',report.locator('#canvas').evaluate('c=>c.width===512 && c.height===424'))
            report.set_viewport_size(dict(width=1440,height=1100))
            report.screenshot(path=str(OUT/'report_desktop.png'),full_page=True)
            report.set_viewport_size(dict(width=390,height=844))
            check('report_mobile_no_horizontal_overflow',report.evaluate('document.documentElement.scrollWidth<=innerWidth'))
            report.screenshot(path=str(OUT/'report_mobile.png'),full_page=True)
            check('source_research_store_unchanged',protected=={k:digest(source.store.all(k)) for k in protected})
            check('no_generation_thread',app.extensions['ir_automation'].thread is None)
            check('no_javascript_errors',not errors)
            browser.close()
            completed=True
    except BaseException as exc:
        errors.append(str(exc))
        raise
    finally:
        server.shutdown()
        thread.join(timeout=5)
        write(OUT/'frontend_verification.json',dict(at=now(),passed=completed and bool(checks) and all(c['passed'] for c in checks) and not errors,checks=checks,errors=errors,
            fixture_only=True,fixture_path=str(ui),human_test_values_are_not_research_labels=True,provider_calls=0))
    suites=ET.parse(OUT/'pytest_all.xml').getroot().findall('.//testsuite')
    tests=sum(int(s.get('tests','0')) for s in suites)
    failures=sum(int(s.get('failures','0'))+int(s.get('errors','0')) for s in suites)
    historical_preserved=all(sha(path)==value for path,value in read(OUT/'protected_sources.json').items())
    frame_rows=read(OUT/'frame_results.json')
    write(OUT/'verification.json',dict(at=now(),passed=not failures and tests>0 and historical_preserved and all(c['passed'] for c in checks) and not errors,
        pytest_tests=tests,pytest_failures=failures,frontend_checks=len(checks),frontend_errors=errors,historical_sources_preserved=historical_preserved,
        frames=len(frame_rows),unique_frames=len({(r['source_id'],r['frame_index']) for r in frame_rows}),shared_face_detection=True,provider_calls=0,
        checks_are_software_evidence=True,model_accuracy_claim_separate=True))
    print(json.dumps(read(OUT/'verification.json')))


if __name__=='__main__':main()
