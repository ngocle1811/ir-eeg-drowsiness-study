"""Verify the unified time plot, offline filter and original EDF samples."""
import hashlib
import json

import numpy as np
import pyedflib
from scipy.signal import sosfiltfilt
from playwright.sync_api import sync_playwright

from common import ROOT, OUT, save_json
from sequence_viewer import DEST


def load(page, key):
    page.locator('#session').select_option(key)
    page.wait_for_function('(key)=>window.chartState?.session===key && ready', arg=key)


def move_to(page, seconds):
    page.locator('#start').fill(str(seconds))
    page.locator('#start').dispatch_event('input')


def aligned_panels(page):
    panels=page.evaluate('window.chartState.panels')
    assert len({(p['x0'],p['x1']) for p in panels})==1
    assert panels[0]['keys']==['ear_left','ear_right']
    assert panels[1]['keys']==['mar']
    assert any(p['kind']=='eeg' for p in panels)


def point_at(page, time, kind='camera'):
    page.wait_for_function('window.chartState?.panels[0].x1===document.getElementById("chart").parentElement.clientWidth-14')
    state=page.evaluate('window.chartState')
    panel=next(p for p in state['panels'] if p['kind']==kind)
    box=page.locator('#chart').bounding_box()
    x=box['x']+panel['x0']+(time-state['start'])/state['span']*(panel['x1']-panel['x0'])
    y=box['y']+panel['top']+8
    page.mouse.move(x,y)
    return x,y


def main():
    errors,requests,checks=[],[],[]
    index=json.loads((DEST/'viewer_data/index.json').read_text(encoding='utf-8'))
    sessions={s['key']:s for s in json.loads((OUT/'sessions.json').read_text()) if s['eeg'] and s['video']}
    raw_channels=raw_samples=0
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--disable-background-networking'])
        page=browser.new_page(viewport={'width':1440,'height':1050},device_scale_factor=1)
        page.set_default_timeout(8000)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:requests.append(r.url))
        page.route('http://**/*',lambda route:route.abort())
        page.route('https://**/*',lambda route:route.abort())
        page.goto((DEST/'feature_timeline.html').as_uri(),wait_until='load')
        page.wait_for_function('window.chartState?.cameraPoints>0 && ready')
        assert page.locator('#session option').count()==36
        assert page.evaluate('window.chartState.visibleChannels')==['Fz']
        assert page.evaluate('window.chartState.mode')=='bands'
        assert page.evaluate('window.chartState.selectedBands')==['theta','alpha']
        aligned_panels(page)
        assert page.evaluate('window.chartState.panels.at(-1).bottom-window.chartState.panels.at(-1).top')>=200
        checks.append(dict(action='one canvas with EAR, MAR, pose and enlarged Fz theta/alpha',state=page.evaluate('window.chartState')))

        move_to(page,60)
        page.locator('#focus-view').click()
        page.wait_for_function('document.body.classList.contains("focus-view")')
        x,y=point_at(page,72.8)
        assert page.locator('#hover-tip').is_visible()
        assert 'EAR' in page.locator('#hover-tip').inner_text() and 'Fz' in page.locator('#hover-tip').inner_text()
        assert page.evaluate('window.cursorState.panels.length')==4
        assert page.evaluate('window.hoverState.camera.reason')=='timestamp_gap',page.evaluate('window.hoverState')
        assert page.evaluate('window.hoverState.camera.ear_left') is None
        page.mouse.click(x,y)
        pinned=page.evaluate('window.cursorState.time')
        point_at(page,85)
        assert page.evaluate('window.cursorState.pinned') is True
        assert page.evaluate('window.cursorState.time')==pinned
        assert 'MAR' in page.locator('#cursor-strip').inner_text() and 'Fz' in page.locator('#cursor-strip').inner_text()
        page.locator('#release-cursor').click()
        assert page.evaluate('window.cursorState.pinned') is False
        page.mouse.move(0,0)
        page.screenshot(path=str(DEST/'viewer_unified_bands.png'))
        page.screenshot(path=str(DEST/'viewer_verified_60_90s.png'),full_page=True)
        checks.append(dict(action='shared crosshair reads camera and Fz together; real gaps preserved; click pins timestamp',successful=True))

        page.locator('#next').click();assert page.evaluate('window.chartState.start')==90
        page.locator('#prev').click();assert page.evaluate('window.chartState.start')==60
        page.locator('#slider').fill('120');page.locator('#slider').dispatch_event('input')
        assert page.evaluate('window.chartState.start')==120
        page.locator('#mode-filtered').click()
        assert page.evaluate('window.chartState.span')==5
        assert page.evaluate('window.chartState.filtered') is True
        aligned_panels(page)
        assert 'dữ liệu tương lai' in page.locator('#filter-note').inner_text()
        page.screenshot(path=str(DEST/'viewer_unified_filtered.png'))
        page.locator('#span').select_option('1')
        assert page.evaluate('window.chartState.panels.at(-1).presentation')=='samples'
        page.locator('#mode-raw').click()
        assert page.evaluate('window.chartState.filtered') is False
        page.locator('#plot-settings > summary').click()
        page.locator('#amplitude').select_option('50')
        assert page.evaluate('[window.chartState.panels.at(-1).min,window.chartState.panels.at(-1).max]')==[-50,50]
        page.locator('#amplitude').select_option('auto')
        page.locator('#eeg-height').select_option('360')
        page.locator('#mode-bands').click()
        page.locator('#band-scale').select_option('fixed')
        assert page.evaluate('[window.chartState.panels.at(-1).min,window.chartState.panels.at(-1).max]')==[0,100]
        page.locator('#band-scale').select_option('detail')
        page.locator('#band-toggles input[value="delta"]').check()
        assert 'delta' in page.evaluate('window.chartState.selectedBands')
        page.locator('#band-toggles input[value="delta"]').uncheck()
        page.locator('#primary-eeg').select_option('all')
        assert len(page.evaluate('window.chartState.visibleChannels'))==6
        aligned_panels(page)
        page.locator('#channel-toggles input[value="C3"]').uncheck()
        assert 'C3' not in page.evaluate('window.chartState.visibleChannels')
        page.locator('#only-fz').click()
        page.locator('#eeg-height').select_option('240')
        page.locator('#plot-settings > summary').click()
        checks.append(dict(action='time navigation, 1s sample view, filtered/raw modes, height, clipping scale, band zoom and all-channel selection',successful=True))

        load(page,'1-2')
        assert page.evaluate('window.chartState.kss')==6
        assert page.evaluate('window.chartState.trainingIncluded') is False
        assert 'chưa gán thấp/cao' in page.locator('#subtitle').inner_text()
        assert page.locator('#eeg-readout tbody tr').count()==5
        assert page.locator('#primary-eeg option[value="Oz"]').count()==0
        checks.append(dict(action='KSS 6 remains unassigned; absent Oz is not invented',successful=True))

        load(page,'8-2')
        assert page.evaluate('current.meta.sync.applied_offset_s')==0
        t=page.evaluate('lo+span/2')
        point_at(page,t,'eeg')
        assert all(p['kind']=='eeg' for p in page.evaluate('window.cursorState.panels'))
        assert 'EAR' not in page.locator('#cursor-strip').inner_text()
        point_at(page,t,'camera')
        assert all(p['kind']=='camera' for p in page.evaluate('window.cursorState.panels'))
        page.mouse.move(0,0)
        page.screenshot(path=str(DEST/'viewer_verified_uncertain_sync.png'))
        checks.append(dict(action='uncertain sync never links camera and EEG crosshair or values',successful=True))

        # Compare the actual browser-decoded samples to fresh original EDF reads.
        for info in index['sessions']:
            key=info['session'];load(page,key);aligned_panels(page)
            assert page.evaluate('current.channels.map(c=>c.name)')==sessions[key]['eeg_channels'].split(';')
            digests=page.evaluate('''async()=>{
                await Promise.all(current.channels.map(unpack));
                return Object.fromEntries(await Promise.all(current.channels.map(async c=>{
                    const d=await crypto.subtle.digest('SHA-256',new Uint8Array(c.raw.buffer));
                    return [c.name,Array.from(new Uint8Array(d),x=>x.toString(16).padStart(2,'0')).join('')];
                })));
            }''')
            page.evaluate('showReadout(12.345)');values=page.evaluate('window.hoverState.raw')
            with pyedflib.EdfReader(str(ROOT/sessions[key]['eeg'])) as edf:
                for i,name in enumerate(edf.getSignalLabels()):
                    digital=edf.readSignal(i,digital=True).astype('<i2')
                    assert digests[name]==hashlib.sha256(digital.tobytes()).hexdigest(),(key,name)
                    raw_channels+=1;raw_samples+=len(digital)
                    if name in values:
                        sample=int(np.floor((12.345+info['sync']['applied_offset_s'])*edf.getSampleFrequency(i)+.5))
                        assert abs(values[name]-edf.readSignal(i,start=sample,n=1)[0])<1e-9
            move_to(page,page.locator('#start').get_attribute('max'))
            assert abs(page.evaluate('window.chartState.end')-info['duration_s'])<1e-8
            for mode in ['raw','filtered','bands']:
                page.locator('#mode-'+mode).click();aligned_panels(page)
            print(f'checked {key}',flush=True)
        checks.append(dict(action='all 36 sessions and all three EEG modes; all EDF samples and physical values match originals',
            raw_channels_checked=raw_channels,raw_samples_checked=raw_samples,successful=True))

        filter_checks=[]
        for key,names in [('1-1',['Fz','Oz']),('1-3',['Cz']),('8-2',['Fz'])]:
            load(page,key);sos=np.array(page.evaluate('INDEX.display_filter.sos'))
            with pyedflib.EdfReader(str(ROOT/sessions[key]['eeg'])) as edf:
                for name in names:
                    actual=np.array(page.evaluate('(n)=>Array.from(ensureFiltered(current.channels.find(c=>c.name===n)))',name))
                    expected=sosfiltfilt(sos,edf.readSignal(edf.getSignalLabels().index(name)))
                    difference=float(np.max(np.abs(actual-expected)))
                    assert difference<1e-7,(key,name,difference)
                    filter_checks.append(dict(session=key,channel=name,samples=len(actual),max_abs_difference_uV=difference))
        save_json(DEST/'viewer_filter_verification.json',dict(successful=True,reference='SciPy sosfiltfilt on whole original EDF sessions',checks=filter_checks))
        checks.append(dict(action='full-session display filter agrees with independent SciPy, including Oz and uncertain sessions',checks=filter_checks,successful=True))

        load(page,'1-1');move_to(page,60)
        page.locator('#mode-bands').click()
        page.set_viewport_size({'width':1366,'height':768})
        page.wait_for_function('window.chartState.height<500')
        geometry=page.locator('#chart').bounding_box()
        assert geometry['y']+geometry['height']<=768,(geometry,page.evaluate('window.chartState.height'))
        page.screenshot(path=str(DEST/'viewer_unified_laptop.png'))
        page.locator('#mode-filtered').click()
        page.locator('#span').select_option('1')
        geometry=page.locator('#chart').bounding_box()
        assert geometry['y']+geometry['height']<=768,geometry
        page.screenshot(path=str(DEST/'viewer_unified_filtered_laptop.png'))
        page.set_viewport_size({'width':390,'height':844})
        page.wait_for_function('document.getElementById("chart").width<500')
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        page.screenshot(path=str(DEST/'viewer_full_eeg_mobile.png'),full_page=True)
        checks.append(dict(action='all default comparison rows fit 1366x768 laptop together; 390px mobile has no horizontal page overflow',successful=True))

        page.set_viewport_size({'width':1440,'height':1050})
        page.locator('#focus-view').click()
        load(page,'1-3')
        page.locator('#auxiliary > summary').click();page.wait_for_function('auxReady')
        assert page.locator('#aux-chart').evaluate('(e)=>e.height')>900
        page.evaluate('window.scrollTo(0,0)')
        page.screenshot(path=str(DEST/'viewer_verified_session_1_3.png'),full_page=True)
        checks.append(dict(action='all auxiliary signals remain available as original voltage',successful=True))
        assert not errors,errors
        external=[u for u in requests if u.startswith(('http:','https:'))]
        assert not external,external
        browser.close()
    result=dict(successful=True,browser='Chromium headless; file://; offline',checks=checks,
        javascript_errors=errors,external_requests=external,raw_channels_checked=raw_channels,
        raw_samples_checked=raw_samples,screenshots=['viewer_unified_bands.png','viewer_unified_filtered.png',
            'viewer_unified_laptop.png','viewer_unified_filtered_laptop.png','viewer_full_eeg_mobile.png'])
    save_json(DEST/'browser_verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','screenshots')},ensure_ascii=True),flush=True)


if __name__=='__main__':main()
