"""Browser acceptance checks on the local app; never clicks Start camera."""
from common_runtime import *
from playwright.sync_api import sync_playwright
import urllib.request,urllib.error


def main():
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport=dict(width=1360,height=1000),device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)))
        # The app polls every 500 ms; network idleness is not a readiness signal.
        # Wait below for the actual session list and decoded video instead.
        page.goto('http://127.0.0.1:8768',wait_until='domcontentloaded')
        page.wait_for_function("document.querySelectorAll('#session option').length===36")
        page.wait_for_function("document.querySelector('video').readyState>=2 && document.querySelector('video').videoWidth>0",timeout=120000)
        assert 'Chưa đủ 120 giây' in page.locator('#kssStatus').inner_text()
        start_time=page.locator('video').evaluate('(v)=>v.currentTime')
        page.locator('#play').click()
        page.wait_for_function('document.querySelector("video").currentTime>1')
        playback_time=page.locator('video').evaluate('(v)=>{v.pause();return v.currentTime}')
        assert playback_time>start_time+0.5
        page.locator('#jump120').click()
        page.wait_for_function("document.querySelector('#kssDetail').textContent.includes('Xuất tại giây 120')")
        page.wait_for_function("!document.querySelector('video').seeking && document.querySelector('video').readyState>=2")
        pixels=page.evaluate("""(()=>{const v=document.querySelector('video'),c=document.createElement('canvas');c.width=128;c.height=106;const x=c.getContext('2d');x.drawImage(v,0,0,128,106);const a=x.getImageData(0,0,128,106).data;let lo=255,hi=0;for(let i=0;i<a.length;i+=4){lo=Math.min(lo,a[i]);hi=Math.max(hi,a[i])}return {range:hi-lo,width:v.videoWidth,height:v.videoHeight}})()""")
        assert pixels['range']>40 and pixels['width']>0
        assert '150–180' in page.locator('#pvtDetail').inner_text()
        assert 'chờ đến giây 180' in page.locator('#answer').inner_text()
        assert 'Đáp án mới nhất' in page.locator('#answer').inner_text()  # 90–120 has just matured
        page.screenshot(path=str(OUT/'demo_120s.png'),full_page=True)
        page.evaluate("seek(179.9)")
        page.wait_for_function("Number(document.querySelector('#clock').textContent.split(' ')[0])>179")
        page.wait_for_timeout(800)
        assert 'khoảng 150–180 giây:' not in page.locator('#answer').inner_text()
        page.evaluate("seek(180.05)")
        page.wait_for_function("document.querySelector('#answer').textContent.includes('khoảng 150–180 giây:')")
        page.wait_for_function("!document.querySelector('video').seeking && document.querySelector('video').readyState>=2")
        assert '210–240' in page.locator('#pvtDetail').inner_text()
        page.screenshot(path=str(OUT/'demo_180s.png'),full_page=True)
        page.locator('#arm').select_option('rolling');page.wait_for_timeout(800)
        assert not page.locator('#error').inner_text()
        page.locator('#session').select_option('4-1')
        page.wait_for_function("key==='4-1' && mapping!==null")
        page.wait_for_function("!document.querySelector('#jump120').disabled && document.querySelector('video').readyState>=2",timeout=120000)
        page.locator('#jump120').click()
        page.wait_for_function("document.querySelector('#kssStatus').textContent==='Chưa đủ dữ liệu'")
        page.wait_for_function("!document.querySelector('video').seeking")
        seek_mapping=page.evaluate("""(()=>{const expected=predecessor(mapping.source_s,120.05),actual=predecessor(mapping.media_s,document.querySelector('video').currentTime);return {expected,actual,source_s:sourceTime(),media_s:document.querySelector('video').currentTime}})()""")
        assert seek_mapping['expected']==seek_mapping['actual']
        assert 120<=seek_mapping['source_s']<=120.05
        assert 'Mốc 120 giây' in page.locator('#kssDetail').inner_text()
        page.locator('#liveMode').click()
        page.wait_for_function("!document.querySelector('#liveControls').classList.contains('hidden')")
        assert page.locator('#startCamera').is_visible()
        assert 'Chưa tích hợp PVT trực tiếp' in page.locator('#pvtStatus').inner_text()
        assert page.locator('#cameraPlaceholder').is_visible()
        assert not page.locator('#cam').is_visible()
        assert not page.locator('#videoStatus').is_visible()
        state=json.load(urllib.request.urlopen('http://127.0.0.1:8768/api/live'))
        assert not state['running'] and state['status']=='idle'
        page.screenshot(path=str(OUT/'demo_webcam_idle.png'),full_page=True)
        page.locator('#replayMode').click()
        page.set_viewport_size(dict(width=430,height=900))
        page.screenshot(path=str(OUT/'demo_mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth+1')
        browser.close()
    assert not errors,errors
    req=urllib.request.Request('http://127.0.0.1:8768/api/start',data=b'{}',method='POST')
    try:urllib.request.urlopen(req);raise AssertionError('Missing local token accepted')
    except urllib.error.HTTPError as exc:assert exc.code==403
    req=urllib.request.Request('http://127.0.0.1:8768/video?key=2-1',headers={'Range':'bytes=0-99'})
    with urllib.request.urlopen(req) as response:
        assert response.status==206 and len(response.read())==100
    dump(OUT/'ui_verification.json',dict(status='passed',browser='headless Edge',
        screenshots=['demo_120s.png','demo_180s.png','demo_webcam_idle.png','demo_mobile.png'],
        before120_pending=True,first120_visible=True,future_answers_hidden_until_target_end=True,
        last_completed_PVT_answer_visible=True,unknown_gap_session=True,model_switch=True,
        desktop_and_mobile_layout=True,video_byte_ranges=True,local_start_token_required=True,
        camera_opened=False,javascript_errors=errors,decoded_video_pixels=pixels,
        playback_advanced_s=playback_time-start_time,seek_mapping_regression=seek_mapping))
    print('UI PASSED; no camera opened',flush=True)


if __name__=='__main__':
    dump(OUT/'ui_verification.json',dict(status='running',camera_opened=False))
    try:main()
    except Exception as exc:
        dump(OUT/'ui_verification.json',dict(status='failed',error=str(exc),camera_opened=False))
        raise
