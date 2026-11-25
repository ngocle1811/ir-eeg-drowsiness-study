"""Cầu và trình duyệt giả lập cô lập; không gọi Flow thật hay tiêu credit."""
import time
from pathlib import Path

import pytest

from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w,make_video
from ir_eeg_poc.tools.synthetic_video_workbench.extension_bridge import ExtensionBridge
from ir_eeg_poc.tools.synthetic_video_workbench.flow_downloads import begin,receive,download
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Invalid,read,write


def test_pair_survives_server_restart_as_hash_and_disconnect_revokes(w):
    a=ExtensionBridge(w);eid='a'*32
    token=a.pair({'code':a.pairing()['code'],'extension_id':eid})['token']
    assert token not in a._session_path().read_text()
    b=ExtensionBridge(w);b.auth(token,eid)
    assert b.status()['state']=='not_connected'  # heartbeat must be REAL, never restored as fresh
    b.heartbeat({'snapshot':{'state':'editor_ready'}})
    b.last_seen=time.monotonic()-65
    assert b.status()['state']=='editor_ready'  # background tabs throttle to ~60 s
    b.last_seen=time.monotonic()-151
    assert b.status()['state']=='not_connected'
    b.disconnect()
    with pytest.raises(Invalid):ExtensionBridge(w).auth(token,eid)


def test_expired_pair_file_does_not_authorize(w):
    a=ExtensionBridge(w);eid='a'*32
    token=a.pair({'code':a.pairing()['code'],'extension_id':eid})['token']
    record=read(a._session_path());record['expires_at']=time.time()-1;write(a._session_path(),record)
    with pytest.raises(Invalid):ExtensionBridge(w).auth(token,eid)


def test_one_reference_permission_never_grants_whole_source(w):
    first=w.fixture_reference;second=w.extract(w.fixture_source['id'],5)
    w.reference_permission(dict(id=first['id'],version=first['version'],reviewer_id='human',upload_permission='approved',permission_evidence='Permission for this exact fixture PNG only'))
    assert w.store.get('reference',first['id'])['upload_permission']=='approved'
    assert w.store.get('reference',second['id'])['upload_permission']=='unknown'
    assert w.store.get('source',w.fixture_source['id'])['upload_permission']=='unknown'


def test_assisted_scene_selection_requires_permission_never_becomes_human(w):
    r=w.fixture_reference
    with pytest.raises(Invalid):w.select_scene_reference(dict(id=r['id'],version=r['version'],reviewer_id='assistant',evidence='Looked at fixture'))
    r=w.reference_permission(dict(id=r['id'],version=r['version'],reviewer_id='human',upload_permission='approved',permission_evidence='This PNG only'))
    r=w.select_scene_reference(dict(id=r['id'],version=r['version'],reviewer_id='assistant',evidence='Scene framing and lighting reviewed; no action labels'))
    assert w.reference_ready(r) and not r['human_approved']
    assert not r['generation_selection']['human_reviewed']
    r['reference_role']='first_frame'
    assert not w.reference_ready(r)


def folder(w):
    directory=w.root/'browser_downloads';directory.mkdir()
    w.config.setdefault('flow',{})['download_dir']=str(directory)
    return directory


def test_download_ignores_old_files_waits_partial_and_survives_restart(w):
    directory=folder(w);make_video(directory/'old.mp4')
    r=begin(w,'existing-asset',verification=True)
    r['asset_id']='existing-asset';r=w.store.put('flow_download',r,r['version'])
    assert receive(w,r)['status']=='running'
    make_video(directory/'new.mp4');(directory/'new.mp4.crdownload').touch()
    assert receive(w,r)['status']=='running'
    (directory/'new.mp4.crdownload').unlink()
    class NeverClickAgain:
        def request(self,*args,**kwargs):raise AssertionError('must not click download twice')
    result=download(w,NeverClickAgain(),'existing-asset',{},verification=True)
    assert result['status']=='completed' and Path(result['paths'][0]).exists()
    assert not w.store.all('attempt') and not w.store.all('clip')
    assert result['media']['decoded_frames']==30


def test_ambiguous_download_stops_instead_of_picking_latest(w):
    directory=folder(w);r=begin(w,'unknown',verification=True);r['asset_id']='unknown'
    make_video(directory/'one.mp4');make_video(directory/'two.mp4')
    with pytest.raises(Invalid,match='nhiều video'):receive(w,r)
    assert not (w.root/'connection_checks').exists()


def test_wrong_resolution_not_imported_as_paid_result(w):
    directory=folder(w);r=begin(w,'paid');r['asset_id']='paid'
    make_video(directory/'wrong_resolution.mp4')
    with pytest.raises(Invalid,match='720p'):receive(w,r)


@pytest.fixture(scope='module')
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b=p.chromium.launch(channel='chrome',headless=True)
        yield b
        b.close()


@pytest.fixture
def page(browser):
    p=browser.new_page()
    p.route('**/*',lambda route:route.fulfill(status=200,content_type='text/html',body='<html><body>LOCAL FIXTURE</body></html>'))
    p.goto('https://flow.google.com/project/fixture')
    yield p
    p.close()


DOM=Path(__file__).parents[1]/'chrome_extension/flow_dom.js'


def test_captcha_badge_allowed_but_visible_challenge_stops(page):
    page.set_content('<div class="grecaptcha-logo"><iframe src="https://www.google.com/recaptcha/enterprise/anchor"></iframe></div>')
    page.add_script_tag(path=str(DOM))
    page.evaluate("IRFlowDOM.execute({op:'configure',payload:{actions:[]}})")
    page.evaluate("document.querySelector('iframe').src='https://www.google.com/recaptcha/enterprise/bframe'")
    with pytest.raises(Exception,match='thử thách'):page.evaluate("IRFlowDOM.execute({op:'configure',payload:{actions:[]}})")
    assert page.evaluate('IRFlowDOM.inspect().challenges.length')==1


def test_missing_mapping_after_page_reload_never_downloads_or_generates(page):
    page.add_script_tag(path=str(DOM))
    with pytest.raises(Exception,match='đối soát'):
        page.evaluate("IRFlowDOM.execute({op:'poll',payload:{job_id:'dom:lost',selectors:{result_mode:'flow_edit_route'}}})")


def test_original_download_is_requested_once_never_upscaled(page):
    asset='11111111-1111-1111-1111-111111111111'
    page.goto('https://flow.google.com/project/fixture/edit/'+asset)
    page.set_content('''<button aria-label="Tải xuống"></button><button role="menuitem" onclick="window.original=(window.original||0)+1">360p<br>Kích thước gốc</button><button role="menuitem" onclick="window.upscaled=1">720p<br>Đã tăng độ phân giải</button>''')
    page.add_script_tag(path=str(DOM))
    payload={'op':'poll','payload':{'job_id':asset,'verification_only':True,'selectors':{'result_mode':'flow_edit_route'}}}
    for _ in range(2):assert page.evaluate('x=>IRFlowDOM.execute(x)',payload)['status']=='download_started'
    assert page.evaluate('window.original')==1 and not page.evaluate('window.upscaled')


def setup_editor(page):
    page.set_content('''<button aria-label="Điều kiện kích hoạt cài đặt" onclick="document.querySelector('flow-prompt-box-settings').hidden=!document.querySelector('flow-prompt-box-settings').hidden">Settings</button>
    <flow-rich-text-editor><div role="textbox" contenteditable="true"></div></flow-rich-text-editor>
    <button aria-label="Bắt đầu tạo" onclick="window.paidClicks=(window.paidClicks||0)+1">Generate</button>
    <flow-prompt-box-settings style="display:block">
    <button aria-label="Chọn nhóm mô hình">Omni 1.2 Flash</button><span class="duration-slider-value">8 giây</span>
    <flow-toggles aria-label="Chế độ"><button role="radio" aria-checked="true"><span class="toggle-text">Video</span></button></flow-toggles>
    <flow-toggles aria-label="Độ phân giải video"><button role="radio" aria-checked="true"><span class="toggle-text">720p</span></button></flow-toggles>
    <flow-toggles aria-label="Số lượng kết quả đầu ra"><button role="radio" aria-checked="true"><span class="toggle-text">x1</span></button></flow-toggles>
    <a class="credit-cost-link">24 tín dụng</a></flow-prompt-box-settings>''')
    page.evaluate('''document.addEventListener('input',e=>{if(e.target.matches('[role="textbox"]')){const fresh=e.target.cloneNode(true);fresh.textContent=e.target.textContent.replace(/\\n/g,' ');e.target.replaceWith(fresh);}})''')
    page.add_script_tag(path=str(DOM))
    cfg=read(DOM.with_name('observed_controls.json'))
    return cfg


def test_prompt_rerender_normalizes_only_whitespace_and_changes_block_submit(page):
    cfg=setup_editor(page)
    command={'op':'prepare','payload':{'prompt':'Eyes remain open.\nKeep natural movement.\n','references':[],'selectors':cfg,'expected':{'model':'gemini-omni-1.2-flash','duration_s':8,'resolution':'720p','outputs':1}}}
    q=page.evaluate('x=>IRFlowDOM.execute(x)',command)
    assert q['quote_text']=='24 tín dụng'
    page.locator('[role="textbox"]').evaluate("e=>e.textContent='Eyes close. Keep natural movement.'")
    with pytest.raises(Exception,match='Câu lệnh đã đổi'):
        page.evaluate('x=>IRFlowDOM.execute(x)',{'op':'submit','payload':{'prompt':command['payload']['prompt'],'marker':q['marker'],'selectors':cfg}})
    assert not page.evaluate('window.paidClicks')


def test_flow_remounts_old_cards_but_only_new_prompt_maps_to_one_send(page):
    cfg=setup_editor(page);prompt='Eyes remain open. Keep natural movement.'
    page.evaluate('''prompt=>{
        document.body.insertAdjacentHTML('beforeend','<flow-video-tile id="old"><img src="https://flow.google.com/old.png"></flow-video-tile>');
        document.querySelector('[aria-label="Bắt đầu tạo"]').addEventListener('click',()=>{
            document.querySelector('#old').remove();
            const old=document.createElement('flow-video-tile');old.id='old-remounted';old.innerHTML='<img src="https://flow.google.com/old.png">';document.body.append(old);
            const fresh=document.createElement('flow-video-tile');fresh.id='new';fresh.textContent='35% '+prompt;document.body.append(fresh);
        });
    }''',prompt)
    q=page.evaluate('x=>IRFlowDOM.execute(x)',{'op':'prepare','payload':{'prompt':prompt,'references':[],'selectors':cfg,'expected':{'model':'gemini-omni-1.2-flash','duration_s':8,'resolution':'720p','outputs':1}}})
    result=page.evaluate('x=>IRFlowDOM.execute(x)',{'op':'submit','payload':{'prompt':prompt,'marker':q['marker'],'selectors':cfg}})
    assert result['id']==page.locator('#new').get_attribute('data-ir-result-id')
    assert result['id']!=page.locator('#old-remounted').get_attribute('data-ir-result-id')
    assert page.evaluate('window.paidClicks')==1
    assert page.evaluate('IRFlowDOM.inspect().submission_journal.matched_by')=='new_pending_card_full_prompt'


def test_ui_wait_uses_extension_clock_when_available(page):
    cfg=setup_editor(page)
    page.evaluate("window.clockCalls=[];chrome.runtime={sendMessage:async m=>{clockCalls.push(m);return {waited:true};}}")
    page.evaluate('x=>IRFlowDOM.execute(x)',{'op':'configure','payload':{'actions':[{'kind':'settings','selector':cfg['settings'],'expected_label':'Điều kiện kích hoạt cài đặt'}]}})
    calls=page.evaluate('window.clockCalls')
    assert calls and all(c['type']=='ir_delay' and c['ms']<=500 for c in calls)


@pytest.mark.parametrize('provider_gray,valid',[(64,True),(240,False)])
def test_reference_pixels_must_match_even_when_filename_and_url_match(page,provider_gray,valid):
    import io,base64
    from PIL import Image
    cfg=setup_editor(page)
    def png(gray):
        buffer=io.BytesIO();Image.new('RGB',(16,9),(gray,gray,gray)).save(buffer,format='PNG');return buffer.getvalue()
    original=png(64);provider=png(provider_gray)
    page.route('**/image/fixture',lambda route:route.fulfill(status=200,content_type='image/png',headers={'Access-Control-Allow-Origin':'*'},body=provider))
    page.evaluate('''()=>{
        document.body.insertAdjacentHTML('beforeend','<flow-add-menu-side-nav>Assets</flow-add-menu-side-nav><flow-add-menu-asset-list><button role="option" aria-label="fixture.png"><img src="https://flow-content.google/image/fixture"></button></flow-add-menu-asset-list>');
        document.querySelector('[role="option"]').onclick=()=>{
            const bar=document.createElement('flow-ingredient-bar');bar.innerHTML='<img src="https://flow-content.google/image/fixture">';document.body.append(bar);
            document.querySelector('flow-add-menu-asset-list').remove();document.querySelector('flow-add-menu-side-nav').remove();
        };
    }''')
    command={'op':'prepare','payload':{'prompt':'Keep the scene.','references':[{'name':'fixture.png','role':'scene_style','mime':'image/png','data':base64.b64encode(original).decode()}],'selectors':cfg,'expected':{'model':'gemini-omni-1.2-flash','duration_s':8,'resolution':'720p','outputs':1}}}
    if valid:
        result=page.evaluate('x=>IRFlowDOM.execute(x)',command)
        assert result['reference_transport']['checks'][0]['mean_absolute_error_0_255']==0
    else:
        with pytest.raises(Exception,match='chưa khớp PNG'):page.evaluate('x=>IRFlowDOM.execute(x)',command)
    assert not page.evaluate('window.paidClicks')
