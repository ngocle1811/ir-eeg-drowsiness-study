"""Storage/HTTP checks use disposable synthetic data, never user decisions."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from http.server import ThreadingHTTPServer
import cv2
import numpy as np
from server import Review, APP_ID, DEFAULT_PACKAGE, Conflict, handler, blank


def fixture(root):
    package = root/'package'
    package.mkdir()
    (package/'schema_nhan.json').write_bytes((DEFAULT_PACKAGE/'schema_nhan.json').read_bytes())
    raw, video = root/'synthetic.avi', root/'synthetic.mp4'
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 360))
    assert writer.isOpened()
    for i in range(80):
        frame = np.full((360, 640, 3), (38, 54, 70), dtype=np.uint8)
        cv2.putText(frame, 'SYNTHETIC TEST - NOT A PERSON', (25, 130), cv2.FONT_HERSHEY_SIMPLEX, .8, (220, 240, 230), 2)
        cv2.putText(frame, f'{i/10:.1f} s', (260, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (100, 230, 180), 2)
        writer.write(frame)
    writer.release()
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(raw), '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)], check=True, capture_output=True)
    catalog = {'phien_ban': 1, 'doan': {
        'EV001': dict(video=str(video), dau_xem_s=1., het_xem_s=7.5),
        'EV002': dict(video=str(video), dau_xem_s=0., het_xem_s=4.)}}
    (package/'danh_sach.json').write_text(json.dumps(catalog), 'utf-8')
    proposals = dict(format='camera_event_proposals_v1', recipe=dict(name='SYNTHETIC_ONLY'), provenance={},
                     clips={k: dict(proposals=[], frame_times_s=np.round(np.arange(v['dau_xem_s'],v['het_xem_s'],.1),3).tolist(),
                                    gap_intervals_s=[], source_gap_intervals_s=[], warnings=[]) for k,v in catalog['doan'].items()})
    proposals['clips']['EV001']['proposals'] = [
        dict(id='EV001-P001',start_s=2.,end_s=3.,context_start_s=1.,context_end_s=4.,
             boundary_uncertain=False,reason='Gợi ý giả lập để kiểm giao diện.',source_resolution_s=.1,source_duration_s=1.),
        dict(id='EV001-P002',start_s=5.,end_s=6.,context_start_s=4.,context_end_s=7.5,
             boundary_uncertain=True,reason='Gợi ý giả lập có khoảng thiếu hình.',source_resolution_s=.1,source_duration_s=1.)]
    proposals['clips']['EV001']['gap_intervals_s'] = [[5.4,5.7]]
    proposals['clips']['EV001']['source_gap_intervals_s'] = [[5.4,5.7]]
    path = root/'proposals.json'
    path.write_text(json.dumps(proposals), 'utf-8')
    return package, path, video


def run(out=None):
    checks = []
    def check(name, condition):
        assert condition, name
        checks.append(name)
    def rejects(name, callback, kind=ValueError):
        try:
            callback()
        except kind:
            checks.append(name)
        else:
            raise AssertionError(name)
    with tempfile.TemporaryDirectory(prefix='assisted_review_test_') as temp:
        root=Path(temp)
        package, proposals, video=fixture(root)
        initial={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [proposals,*package.iterdir()]}
        a=Review(package,proposals,root/'A','A')
        b=Review(package,proposals,root/'B','B')
        data=a.bootstrap()
        check('initial_state_has_no_human_decisions', data['records']=={} and data['reviewer']=='')
        check('ui_has_no_private_paths_or_labels', not any(s in json.dumps(data) for s in [str(video),'existing_label','kss_raw','source_key']))
        item=blank('EV001')
        item['viewed_proposals']=['EV001-P001']
        item['decisions']['EV001-P001']=dict(choice='yes',start_s=2.,end_s=3.,boundary='approximate',note='',viewed=True)
        payload=dict(item=item,reviewer='TEST_A',expected_revision=0,watched_full=False)
        record=a.save(payload)
        check('accept_does_not_certify_precise_onset',record['item']['decisions']['EV001-P001']['boundary']=='approximate')
        check('decision_is_explicitly_assisted',record['review_mode']=='machine_assisted' and record['independent_blind'] is False)
        rejects('stale_revision_never_overwrites',lambda:a.save(payload),Conflict)
        payload['expected_revision']=1
        bad=copy.deepcopy(payload);bad['item']['decisions']['EV001-P001']['start_s']=0
        rejects('out_of_range_rejected',lambda:a.save(bad))
        bad=copy.deepcopy(payload);bad['item']['decisions']['EV001-P001']['start_s']=float('nan')
        rejects('nonfinite_time_rejected',lambda:a.save(bad))
        bad=copy.deepcopy(payload);bad['item']['viewed_proposals']=[]
        rejects('unseen_suggestion_cannot_be_accepted',lambda:a.save(bad))
        bad=copy.deepcopy(payload);bad['item']['coverage']='full'
        rejects('full_requires_watched_attestation',lambda:a.save(bad))
        bad['watched_full']=True
        rejects('full_requires_all_suggestions_decided',lambda:a.save(bad))
        bad=copy.deepcopy(payload);bad['item']['coverage']='unclear'
        rejects('unclear_clip_needs_reason',lambda:a.save(bad))
        bad=copy.deepcopy(payload);bad['item']['viewed_proposals'].append('EV001-P002')
        bad['item']['decisions']['EV001-P002']=dict(choice='yes',start_s=5.,end_s=6.,boundary='confirmed',note='',viewed=True)
        rejects('gap_cannot_be_confirmed_as_continuous',lambda:a.save(bad))
        bad=copy.deepcopy(payload);bad['item']['decisions']['EV001-P001'].update(start_s=1.,boundary='confirmed')
        rejects('clip_edge_cannot_be_precise_onset',lambda:a.save(bad))
        bad=copy.deepcopy(payload);bad['reviewer']='SOMEONE_ELSE'
        rejects('reviewer_lock_preserves_identity',lambda:a.save(bad))
        rejects('round_cannot_reuse_other_storage',lambda:Review(package,proposals,root/'A','B'))
        check('second_round_has_no_first_round_decisions',b.bootstrap()['records']=={})
        removed=copy.deepcopy(payload);removed['item']['decisions']={};removed['item']['viewed_proposals']=[]
        result=a.save(removed)
        check('exposure_cannot_be_erased_by_undo',result['item']['viewed_proposals']==['EV001-P001'])
        payload['expected_revision']=2
        payload['item']['viewed_proposals'].append('EV001-P002')
        payload['item']['decisions']['EV001-P002']=dict(choice='uncertain',start_s=5.,end_s=6.,boundary='unknown',note='',viewed=True)
        payload['item']['added_events']=[dict(id='manual-1',choice='uncertain',start_s=6.5,end_s=7.,boundary='unknown',note='Mờ')]
        payload['item']['coverage']='full';payload['watched_full']=True
        a.save(payload)
        exported=json.loads(a.export()[0])
        check('export_keeps_machine_and_human_separate','machine_proposals' in exported and 'human_decisions' in exported)
        check('candidate_review_not_treated_as_miss_rate',exported['interpretation']['candidate_only_review_measures_miss_rate'] is False)
        check('unvisited_clip_stays_pending',exported['human_decisions']['EV002']['coverage']=='pending')
        check('uncertain_added_region_is_preserved',exported['human_decisions']['EV001']['added_events'][0]['choice']=='uncertain')
        check('export_not_compatible_with_blind_sheet',exported['format']==APP_ID and 'phien_ban' not in exported)
        check('history_preserves_each_revision',len(exported['revisions'])==3)
        reopened=Review(package,proposals,root/'A','A')
        check('restart_recovers_decisions',reopened.bootstrap()['records']['EV001']==exported['human_decisions']['EV001'])
        http=ThreadingHTTPServer(('127.0.0.1',0),handler(b));http.daemon_threads=True
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        url=f'http://127.0.0.1:{http.server_port}'
        try:
            with urllib.request.urlopen(url+'/api/health') as response:
                check('assisted_app_identifies_itself',json.load(response)['app_id']==APP_ID)
            with urllib.request.urlopen(urllib.request.Request(url+'/media/EV001.mp4',headers={'Range':'bytes=10-30'})) as response:
                check('video_seek_byte_range_works',response.status==206 and response.read()==video.read_bytes()[10:31])
            for name,path,headers,body in [
                ('host_spoof_rejected','/api/state',{'Host':'evil.example'},None),
                ('save_without_token_rejected','/api/save',{'Content-Type':'application/json'},b'{}'),
                ('private_mapping_not_served','/chi_dieu_phoi/khoa_ghep_nhan_cu.json',{},None)]:
                try: urllib.request.urlopen(urllib.request.Request(url+path,headers=headers,data=body))
                except urllib.error.HTTPError as error: check(name,error.code in (403,404))
                else: raise AssertionError(name)
            from playwright.sync_api import sync_playwright, expect
            with sync_playwright() as p:
                browser=p.chromium.launch(channel='chrome',headless=True)
                context=browser.new_context(viewport={'width':1360,'height':980})
                page=context.new_page()
                def until(predicate):
                    for _ in range(100):
                        if predicate(): return
                        page.wait_for_timeout(100)
                    raise AssertionError('Browser did not reach expected state: '+page.locator('#status').inner_text())
                errors=[]
                page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(url,wait_until='networkidle')
                until(lambda:page.locator('#video').evaluate('(v)=>v.readyState')>=2)
                expect(page.locator('#decisionYes')).to_be_enabled()
                check('browser_opens_at_context_start',abs(page.locator('#video').evaluate('(v)=>v.currentTime')-1.)<.05)
                page.locator('#reviewer').fill('TEST_B')
                page.locator('#reviewer').press('Tab')
                # Confirm ordinary acceptance needs no typed boundaries.
                page.locator('#playContext').click()
                until(lambda:page.locator('#video').evaluate('(v)=>v.currentTime')>1.15)
                page.locator('#togglePlayback').click()
                check('context_video_really_plays',page.locator('#video').evaluate('(v)=>v.currentTime')>1.15)
                page.locator('#decisionYes').click()
                expect(page.locator('#status')).to_contain_text('Đã lưu')
                expect(page.locator('#proposalCount')).to_have_text('2 / 2')
                check('decision_saved_before_auto_advance',b.snapshot()[1]['EV001']['item']['decisions']['EV001-P001']['choice']=='yes')
                check('browser_reviewer_locked',page.locator('#reviewer').is_disabled())
                expect(page.locator('#decisionUncertain')).to_be_enabled()
                # Network failure must preserve the selected answer and expose retry.
                page.route('**/api/save',lambda route:route.fulfill(status=500,content_type='application/json',body='{"error":"TEST: offline"}'))
                page.locator('#decisionUncertain').click()
                expect(page.locator('#retrySave')).to_be_visible()
                check('failed_save_keeps_browser_backup',page.evaluate('Object.keys(localStorage).some(k=>k.startsWith("assisted-review:draft:"))'))
                check('failed_save_not_committed',len(b.snapshot()[1]['EV001']['item']['decisions'])==1)
                page.unroute('**/api/save')
                page.locator('#retrySave').click()
                expect(page.locator('#status')).to_contain_text('Đã lưu')
                check('retry_recovers_uncertain_choice',b.snapshot()[1]['EV001']['item']['decisions']['EV001-P002']['choice']=='uncertain')
                page.reload(wait_until='networkidle')
                expect(page.locator('#progress')).to_contain_text('2/2')
                check('browser_reload_restores_saved_progress',b.snapshot()[1]['EV001']['revision']==2)
                # Add an uncertain interval missed by the candidate generator.
                page.locator('#manualEvent > summary').click()
                page.locator('#manualStart').fill('6.5')
                page.locator('#manualEnd').fill('7')
                page.locator('#addedChoice').select_option('uncertain')
                page.locator('#addEvent').click()
                expect(page.locator('#status')).to_contain_text('Đã lưu')
                check('manual_unclear_interval_can_be_added',len(b.snapshot()[1]['EV001']['item']['added_events'])==1)
                page.locator('#addedEvents button').click()
                expect(page.locator('#status')).to_contain_text('Đã xóa')
                check('accidental_manual_interval_can_be_removed',b.snapshot()[1]['EV001']['item']['added_events']==[])
                # Check that fixed frames can be confirmed without artificial edits.
                page.locator('#adjustBoundary > summary').click()
                expect(page.locator('#proposalConfirmed')).to_be_enabled()
                page.locator('#proposalConfirmed').check()
                page.locator('#decisionYes').click()
                expect(page.locator('#status')).to_contain_text('Đã lưu')
                check('correct_proposed_boundaries_need_no_fake_edit',b.snapshot()[1]['EV001']['item']['decisions']['EV001-P001']['boundary']=='confirmed')
                # A second tab must not silently overwrite the first tab.
                second=page.context.new_page()
                second.goto(url,wait_until='networkidle')
                expect(second.locator('#decisionNo')).to_be_enabled()
                page.locator('#decisionNo').click()
                expect(page.locator('#status')).to_contain_text('Đã lưu')
                second.locator('#decisionYes').click()
                expect(second.locator('#reloadState')).to_be_visible()
                check('two_tabs_show_conflict_without_overwrite',b.snapshot()[1]['EV001']['item']['decisions']['EV001-P001']['choice']=='no')
                second.locator('#reloadState').click()
                expect(second.locator('#discardDraft')).to_be_visible()
                second.locator('#discardDraft').click()
                expect(second.locator('#status')).to_contain_text('Đang dùng')
                second.close()
                page.locator('#playFull').click()
                page.locator('#togglePlayback').click()
                page.locator('#watchedFull').check()
                page.locator('#coverage').select_option('full')
                page.locator('#saveCoverage').click()
                expect(page.locator('#status')).to_contain_text('Đã lưu')
                check('whole_clip_completion_explicit',b.snapshot()[1]['EV001']['item']['coverage']=='full')
                with page.expect_download() as download:
                    page.locator('#export').click()
                download.value.save_as(root/'download.json')
                check('browser_download_has_assisted_provenance',json.loads((root/'download.json').read_text('utf-8'))['review_mode']=='machine_assisted')
                if out:
                    folder=Path(out).parent
                    folder.mkdir(parents=True,exist_ok=True)
                    page.screenshot(path=str(folder/'ui_synthetic_desktop.png'),full_page=True)
                # The zero-candidate route must remain reviewable and not auto-negative.
                page.locator('#clipSelect').select_option('EV002')
                expect(page.locator('#noProposals')).to_be_visible()
                check('zero_candidates_remain_unreviewed',b.bootstrap()['records'].get('EV002',{}).get('coverage','pending')=='pending')
                page.set_viewport_size({'width':900,'height':900})
                check('no_horizontal_overflow_at_900px',page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
                if out: page.screenshot(path=str(Path(out).parent/'ui_synthetic_900.png'),full_page=True)
                page.set_viewport_size({'width':430,'height':900})
                check('no_horizontal_overflow_at_430px',page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
                check('no_browser_javascript_errors',not errors)
                browser.close()
        finally:
            http.shutdown();http.server_close();thread.join(timeout=3)
        check('source_templates_and_proposals_unchanged',initial=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in initial})
    result=dict(status='pass',check_count=len(checks),checks=checks,synthetic_only=True,
                real_human_labels_created=0,camera_opened=False)
    result['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('server.py'),*Path(__file__).with_name('web').glob('*')]}
    if out:
        Path(out).parent.mkdir(parents=True,exist_ok=True)
        Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(result,ensure_ascii=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    run(args.out)
