"""Toàn bộ dịch vụ sinh trong tệp này là giả lập; không dùng tài khoản Google."""
import threading
import time
import json
import io
import zipfile

import pytest

from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w,quote
from ir_eeg_poc.tools.synthetic_video_workbench.automation import Automation
from ir_eeg_poc.tools.synthetic_video_workbench.extension_bridge import ExtensionBridge
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Invalid,read,write
from ir_eeg_poc.tools.synthetic_video_workbench.web import create_app


class FixtureFlow:
    def __init__(self,w):self.w=w;self.sends=[];self.reads=[];self.fail_after_send=False
    def inspect(self):return dict(state='editor_ready',message='LOCAL FIXTURE, NOT FLOW')
    def prepare(self,t):self.reads.append(t['id']);return quote(self.w,t['id'])
    def submit(self,t,q):
        self.sends.append(t['id'])
        if self.fail_after_send:raise TimeoutError('SIMULATED lost reply')
        return dict(id='fixture_job_'+t['id'],status='running')
    def poll(self,a):return dict(status='completed',paths=[str(self.w.root/'fixture.mp4')],asset_id=a['provider_job_id'])


def start(w,driver,budget=300):
    auto=Automation(w,driver=driver,background=False)
    auto.start(dict(provider='flow_managed',budget=budget,reviewer_id='fixture-human'))
    return auto


def test_automation_prepares_all_A_without_human_microsteps(w):
    auto=Automation(w,driver=FixtureFlow(w),background=False)
    auto.prepare()
    tasks=[t for t in w.store.all('task') if t['stage'].startswith('A')]
    assert len(tasks)==8 and all(t['prompt'] for t in tasks)
    assert all(t['profile_id'] for t in tasks)
    decisions=auto.snapshot()['decisions']
    assert len(decisions)==1 and decisions[0]['kind']=='reference'
    assert not w.store.all('attempt')


def test_automation_ref_needs_actual_human_and_permission(w):
    auto=start(w,FixtureFlow(w));auto.prepare()
    d=next(d for d in auto.snapshot()['decisions'] if d['kind']=='reference')
    with pytest.raises(Invalid):auto.answer_reference(dict(id=d['id'],approved=True,reviewer_id='human'))
    assert not w.store.get('reference',d['reference_id'])['human_approved']
    auto.answer_reference(dict(id=d['id'],approved=True,reviewer_id='fixture-human',upload_allowed=True,permission_evidence='SIMULATED fixture permission'))
    assert w.store.get('reference',d['reference_id'])['human_approved']


def test_automation_sends_downloads_checks_and_stops_for_review(w):
    driver=FixtureFlow(w);auto=start(w,driver);auto.prepare()
    d=next(d for d in auto.snapshot()['decisions'] if d['kind']=='reference')
    auto.answer_reference(dict(id=d['id'],approved=True,reviewer_id='fixture-human',upload_allowed=True,permission_evidence='SIMULATED ONLY'))
    for i in range(20):auto.tick()
    assert len(driver.sends)==8 and len(set(driver.sends))==8
    assert len(w.store.all('clip'))==8
    assert len([d for d in auto.snapshot()['decisions'] if d['kind']=='video'])==8
    assert all(c['decision']=='needs_review' for c in w.store.all('clip'))
    assert len(w.store.all('proposal'))==8
    assert w.export()['dataset_rows']==0
    assert not any(t.startswith('B') for t in driver.sends)


def test_automation_budget_is_user_envelope_not_auto_increased(w):
    driver=FixtureFlow(w);auto=start(w,driver,budget=24)
    auto.tick();auto.tick();auto.tick()
    assert len(driver.sends)==1
    assert any(d['kind']=='budget' for d in auto.snapshot()['decisions'])
    assert w.store.get('batch','pilot20')['credits_limit']==24


def test_automation_mid_send_error_never_retries(w):
    driver=FixtureFlow(w);driver.fail_after_send=True;auto=start(w,driver)
    auto.tick()
    for _ in range(3):auto.tick()
    assert len(driver.sends)==1 and w.store.all('attempt')[0]['state']=='submitted_or_unknown'
    assert w.costs()['currencies']['credits']['reserved']==24
    assert any(d['kind']=='reconcile' for d in auto.snapshot()['decisions'])


def test_pause_allows_download_but_blocks_next_send(w):
    driver=FixtureFlow(w);auto=start(w,driver);auto.tick();auto.pause()
    auto.tick();auto.tick()
    assert len(driver.sends)==1 and len(w.store.all('clip'))==1
    assert auto.record()['mode']=='paused'


def test_bridge_pair_pin_one_use_bound_to_extension_no_broad_permissions(w):
    bridge=ExtensionBridge(w);code=bridge.pairing()['code'];eid='a'*32
    with pytest.raises(Invalid):bridge.pair(dict(code='wrong',extension_id=eid))
    result=bridge.pair(dict(code=code,extension_id=eid));assert result['connected']
    bridge.auth(result['token'],eid)
    with pytest.raises(Invalid):bridge.auth(result['token'],'b'*32)
    with pytest.raises(Invalid):bridge.pair(dict(code=code,extension_id=eid))
    from pathlib import Path
    manifest=read(Path(__file__).parents[1]/'chrome_extension/manifest.json')
    assert set(manifest['permissions'])=={'activeTab','scripting','storage'}
    assert manifest['host_permissions']==['http://127.0.0.1:8766/*']


def test_bridge_claim_once_and_duplicate_result_idempotent(w):
    bridge=ExtensionBridge(w);p=bridge.pairing();bridge.pair(dict(code=p['code'],extension_id='a'*32))
    received={}
    def requester():received['result']=bridge.request('inspect',timeout=3)
    t=threading.Thread(target=requester);t.start()
    for _ in range(100):
        command=bridge.heartbeat({})['command']
        if command:break
        time.sleep(.005)
    assert bridge.heartbeat({})['command'] is None
    assert bridge.result(dict(id=command['id'],result={'state':'editor_ready'}))['saved']
    assert bridge.result(dict(id=command['id'],result={'state':'editor_ready'}))['duplicate']
    t.join();assert received['result']['state']=='editor_ready'


def test_bridge_timeout_does_not_reissue_submit(w):
    bridge=ExtensionBridge(w);p=bridge.pairing();bridge.pair(dict(code=p['code'],extension_id='a'*32))
    with pytest.raises(Invalid):bridge.request('submit',{},timeout=.01)
    assert bridge.heartbeat({})['command'] is None


def test_bridge_api_rejects_web_origin_and_needs_secret(w):
    app=create_app(w);client=app.test_client();bridge=app.extensions['ir_flow_bridge']
    p=bridge.pairing();eid='a'*32;headers={'X-IR-Extension-Id':eid,'Origin':'chrome-extension://'+eid}
    response=client.post('/bridge/pair',json=dict(code=p['code'],extension_id=eid),headers={**headers,'Origin':'https://flow.google.com'})
    assert response.status_code==403
    r=client.post('/bridge/pair',json=dict(code=p['code'],extension_id=eid),headers=headers)
    assert r.status_code==200;token=r.json['token']
    assert client.post('/bridge/heartbeat',json={},headers=headers).status_code==400
    r=client.post('/bridge/heartbeat',json={'snapshot':{'state':'editor_ready','cookie':'MUST_NOT_STORE'}},headers={**headers,'Authorization':'Bearer '+token})
    assert r.status_code==200 and 'cookie' not in bridge.status()


def test_home_single_workflow_and_no_new_browser_login(w):
    app=create_app(w);c=app.test_client();html=c.get('/').data.decode()
    assert 'Bắt đầu tự động' in html and 'Cần bạn xử lý' in html
    assert 'Không nhập email hay mật khẩu vào cửa sổ Chrome tự động' in html
    assert '<aside>' not in html
    response=c.get('/download/flow-extension.zip');assert response.status_code==200
    with zipfile.ZipFile(io.BytesIO(response.data)) as z:assert {'manifest.json','flow_dom.js','worker.js'}<=set(z.namelist())


def test_old_browser_login_disabled(w):
    from ir_eeg_poc.tools.synthetic_video_workbench.browser_host import BrowserHost
    h=BrowserHost(profile=w.root/'never_opened')
    with pytest.raises(Invalid,match='ngừng dùng'):h.open()
    assert not (w.root/'never_opened').exists()
    h.executor.shutdown()


def test_extension_requires_verified_controls_before_any_asset_or_prompt(w):
    from ir_eeg_poc.tools.synthetic_video_workbench.extension_bridge import ExtensionFlow
    class NoSend:
        def request(self,*args,**kwargs):raise AssertionError('must not transmit before UI verification')
    driver=ExtensionFlow(w,NoSend())
    with pytest.raises(Invalid,match='kiểm các điều khiển'):driver.prepare(w.store.get('task','A-E01-text_only-r1'))


def test_all_scenarios_plan_idempotent_and_does_not_open_generation_gate(w):
    auto=Automation(w,driver=FixtureFlow(w),background=False)
    auto.update(goal='all_available');one=auto.plan_library();two=auto.plan_library()
    assert len(one['created'])==52 and two['created']==[]
    assert len(w.store.all('task'))==72 and not w.store.all('attempt')
    assert len(one['pending_real_capture'])==7 and len(one['pending_local_transform'])==3 and len(one['deferred'])==2
    tasks=[t for t in w.store.all('task') if auto.in_stage(t,'C')]
    assert len(tasks)==52 and all(t['stage']=='custom_after_pilot' for t in tasks)
    assert all(any('đối chứng' in error for error in w.blockers(t)) for t in tasks)


def test_padding_preserves_image_permission_without_faking_human_review(w):
    r=w.fixture_reference
    r=w.reference_permission(dict(id=r['id'],version=r['version'],reviewer_id='human',upload_permission='approved',permission_evidence='PNG permitted for generation'))
    r=w.select_scene_reference(dict(id=r['id'],version=r['version'],reviewer_id='assistant',evidence='Fixture scene inspected'))
    padded=w.adapt_reference(dict(reference_id=r['id'],size=[1280,720],mode='pad'))
    assert padded['upload_permission']=='approved' and w.reference_ready(padded)
    assert not padded['human_approved'] and not padded['first_frame_confirmed']
    assert padded['permission_scope']['parent_sha256']==r['png_sha256']
