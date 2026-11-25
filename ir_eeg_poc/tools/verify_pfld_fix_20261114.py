"""Verify denominators, protected inputs and desktop/mobile report rendering."""
import json
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from .run_pfld_fix_20261114 import OUT, FOCUS, read, write, sha, csvread


def main():
    checks=[]
    def check(name,condition):
        checks.append(dict(name=name,passed=bool(condition)))
        assert condition,name
    rows=read(OUT/'predictions.json');samples=read(OUT/'decoded_sample_manifest.json')
    check('81_unique_samples',len(rows)==len(samples)==81 and len({(r['source_id'],r['frame_index']) for r in rows})==81)
    check('exact_5_closed_focus',{(r['source_id'],r['frame_index']) for r in rows if r['role']=='focus'}==set(FOCUS))
    check('48_historical_labels_31_unknown_2_event',sum(r.get('label_record') is not None for r in rows)==48 and sum(r['label'] is None for r in rows)==31 and sum(r['role']=='accepted_event_context' and r['label']=='closed' for r in rows)==2)
    for r in rows:
        check(f'image_hash_{r["source_id"]}_{r["frame_index"]}',sha(OUT/r['image'])==r['image_sha256'])
    for kind,count in [('old68',68),('new98',98)]:
        good=[r for r in rows if r['models'][kind]['status']=='ok']
        check('75_available_'+kind,len(good)==75)
        check('seven_finite_variants_'+kind,all(len(r['models'][kind]['variants'])==7 and all(np.array(v['points']).shape==(count,2) and np.isfinite(v['points']).all() for v in r['models'][kind]['variants'].values()) for r in good))
        m=next(x for x in read(OUT/'metrics.json')['image_classifier'] if x['model']==kind)
        labelled=[r for r in rows if r.get('label_record')]
        def state(r):return r['models'][kind].get('variants',{}).get('base',{}).get('image_classifier_state','unknown')
        check('independent_metric_recount_'+kind,m['closed_total']==5 and m['open_total']==43 and m['closed_correct']==sum(r['label']=='closed' and state(r)=='closed' for r in labelled) and m['open_false_closed']==sum(r['label']=='open' and state(r)=='closed' for r in labelled) and m['missing']==sum(state(r)=='unknown' for r in labelled)==6)
    check('no_ear_threshold_or_invented_confidence',read(OUT/'run_config.json')['ear_threshold'] is None and read(OUT/'model_manifest.json')['confidence_output'] is None)
    check('all_csv_rows_have_machine_note',len(csvread(OUT/'comparison.csv'))==81 and all(r['machine_note'] and r['human_confirmed_new']=='False' for r in csvread(OUT/'comparison.csv')))
    check('historical_files_unchanged',all(sha(p)==h for p,h in read(OUT/'protected_hashes.json').items()))
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport=dict(width=1440,height=1100))
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((OUT/'SO_SANH_TRUOC_SAU.html').as_uri())
        page.wait_for_function('Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)')
        check('all_images_load',page.locator('img').count()>400)
        check('default_5_focus',page.locator('article:visible').count()==5)
        check('five_focus_notes_present',all(page.locator(f'#case-{sid}_{i} .note').inner_text().strip() for sid,i in FOCUS))
        page.screenshot(path=str(OUT/'report_desktop.png'),full_page=False)
        page.locator('article:visible').first.screenshot(path=str(OUT/'first_case_desktop.png'))
        page.locator('button[data-filter="open"]').click();check('43_open_controls',page.locator('article:visible').count()==43)
        page.locator('button[data-filter="context"]').click();check('33_context_frames',page.locator('article:visible').count()==33)
        page.locator('button[data-filter="all"]').click();check('81_total_cards',page.locator('article:visible').count()==81)
        check('desktop_no_horizontal_overflow',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.set_viewport_size(dict(width=390,height=844));page.locator('button[data-filter="focus"]').click()
        page.evaluate('scrollTo(0,0)');check('mobile_no_horizontal_overflow',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.screenshot(path=str(OUT/'report_mobile.png'),full_page=False)
        page.locator('article:visible').first.screenshot(path=str(OUT/'first_case_mobile.png'))
        check('no_javascript_errors',not errors)
        browser.close()
    write(OUT/'verification.json',dict(passed=True,checks=checks,javascript_errors=errors,independent_validation=False,target_hardware_measured=False))
    print(json.dumps(dict(passed=True,checks=len(checks)),ensure_ascii=False))


if __name__=='__main__':main()
