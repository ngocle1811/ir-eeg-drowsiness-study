"""Independent recounts, numeric heatmap decoding and local report rendering."""
import csv
import json
import xml.etree.ElementTree as ET

import numpy as np
from playwright.sync_api import sync_playwright

from .run_elg_eye_20261115 import ROOT,BASE,OUT,FOCUS,read,write,sha


def main():
    checks=[]
    def check(name,condition):
        checks.append(dict(name=name,passed=bool(condition)))
        assert condition,name
    rows=read(OUT/'predictions.json');samples=read(OUT/'sample_manifest.json');cfg=read(OUT/'run_config.json');records=read(OUT/'classification_results.json')
    check('same_81_frozen_ids',[(r['source_id'],r['frame_index']) for r in rows]==[(r['source_id'],r['frame_index']) for r in read(BASE/'decoded_sample_manifest.json')])
    check('exact_five_focus',set(FOCUS)=={(r['source_id'],r['frame_index']) for r in rows if r['role']=='focus'})
    check('label_scopes_separate',sum(bool(r.get('label_record')) for r in rows)==48 and sum(r['label'] is None for r in rows)==31 and sum(r['role']=='accepted_event_context' and r['label']=='closed' for r in rows)==2)
    check('all_source_png_hashes',all(sha(OUT/r['image'])==r['image_sha256'] for r in rows))
    check('seven_variants_per_available_arm',all(len(a['variants'])==7 for r in rows for a in r['arms'].values() if a['status']=='ok'))
    check('all_18_coordinates_finite',all(np.array(e['points']).shape==(18,2) and np.isfinite(e['points']).all() for r in rows for a in r['arms'].values() if a['status']=='ok' for v in a['variants'].values() if v['status']=='ok' for e in v['eyes']))
    check('75_landmark_pairs_per_arm',all(sum(r['arms'][a]['status']=='ok' for r in rows)==75 for a in cfg['arms']))
    metrics=read(OUT/'metrics.json')
    for m in metrics['ELG']:
        selected=[r for r in records if r['arm']==m['arm'] and r['role'] in ['focus','labelled_control']]
        key='image_classifier_state' if m['branch']=='raw_classifier' else 'usable_image_state'
        check('metric_recount_'+m['arm']+'_'+m['branch'],m['closed_total']==5 and m['open_total']==43 and m['total']==48 and
            m['closed_correct']==sum(r['label']=='closed' and r[key]=='closed' for r in selected) and
            m['open_false_closed']==sum(r['label']=='open' and r[key]=='closed' for r in selected) and
            m['missing']==sum(r[key]=='unknown' for r in selected))
    # Decode every retained heatmap with independent float64 NumPy arithmetic.
    # Match the source's float32 reference grid and beta multiplication, then
    # decode independently in float64. Allow 0.001 input pixel for the original
    # float32 reductions; this is three orders smaller than one input pixel.
    xx,yy=np.meshgrid(np.linspace(0,1,60).astype(np.float32),np.linspace(0,1,36).astype(np.float32))
    maximum=0.;count=0
    for path in sorted((OUT/'heatmaps').glob('*.npz')):
        with np.load(path) as d:
            logits=(d['heatmaps']*100).astype(np.float64);logits-=logits.max(axis=(1,2),keepdims=True)
            p=np.exp(logits);p/=p.sum(axis=(1,2),keepdims=True)
            expected=np.stack([(p*xx[None,:,:,None]).sum(axis=(1,2))*59+.5,(p*yy[None,:,:,None]).sum(axis=(1,2))*35+.5],axis=2)
            maximum=max(maximum,float(np.max(np.abs(expected-d['landmarks']))));count+=1
    check('150_heatmap_files_decode_to_reported_points',count==150 and maximum<1e-3)
    check('same_batch_original_graph_exact',read(OUT/'graph_equivalence_on_real_inputs.json')['max_coordinate_difference_input_px']==0 and len(read(OUT/'graph_equivalence_on_real_inputs.json')['records'])==150)
    check('all_568_checkpoint_variables_restored',read(OUT/'model_technical_probe.json')['checkpoint_variables']==568 and read(OUT/'model_technical_probe.json')['all_restored_arrays_equal_to_checkpoint'])
    check('no_threshold_fit_or_new_labels',cfg['ear_threshold'] is None and cfg['ear_threshold_trials']==0 and cfg['new_human_labels']==0)
    check('resolution_probe_is_posthoc_and_unlabelled',read(OUT/'resolution_probe_contract.json')['role']=='posthoc_mechanism_diagnostic_after_main_results' and len(read(OUT/'resolution_probe.json')['frames'])==10 and all(r['label'] is None for r in read(OUT/'resolution_probe.json')['frames']))
    check('benchmark_two_eyes_120_iterations',read(OUT/'benchmark.json')['iterations']==120 and len(read(OUT/'benchmark.json')['raw_iterations'])==120)
    check('historical_sources_unchanged',all(sha(p)==h for p,h in read(OUT/'protected_hashes.json').items()))
    with (OUT/'comparison.csv').open(encoding='utf-8-sig',newline='') as f:csvrows=list(csv.DictReader(f))
    check('162_arm_rows_with_notes',len(csvrows)==162 and all(r['machine_note'] and r['new_human_label']=='False' for r in csvrows))
    tests=ET.parse(OUT/'pytest_reference.xml').getroot()
    check('seven_adapter_tests_pass',sum(int(t.get('tests',0)) for t in tests.findall('testsuite'))==7 and sum(int(t.get('failures',0))+int(t.get('errors',0)) for t in tests.findall('testsuite'))==0)
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport=dict(width=1440,height=1100));page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((OUT/'SO_SANH_TRUOC_SAU.html').as_uri())
        page.wait_for_function('Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)')
        check('all_report_images_load',page.locator('img').count()>500)
        check('default_five_focus',page.locator('article:visible').count()==5)
        check('five_focus_have_machine_notes',all(page.locator(f'#case-{sid}_{i} .note').inner_text() for sid,i in FOCUS))
        check('all_local_report_links_exist',page.locator('a[href]').evaluate_all('(xs)=>xs.map(x=>x.getAttribute("href"))') is not None and all((OUT/a).exists() for a in page.locator('a[href]').evaluate_all('(xs)=>xs.map(x=>x.getAttribute("href"))')))
        page.screenshot(path=str(OUT/'report_desktop.png'),full_page=False);page.locator('article:visible').first.screenshot(path=str(OUT/'first_case_desktop.png'))
        for mode,n in [('open',43),('context',33),('all',81)]:
            page.locator(f'button[data-filter="{mode}"]').click();check('filter_'+mode,page.locator('article:visible').count()==n)
        check('desktop_no_overflow',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.set_viewport_size(dict(width=390,height=844));page.locator('button[data-filter="focus"]').click();page.evaluate('scrollTo(0,0)')
        check('mobile_no_overflow',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.screenshot(path=str(OUT/'report_mobile.png'),full_page=False);page.locator('article:visible').first.screenshot(path=str(OUT/'first_case_mobile.png'))
        check('no_javascript_errors',not errors);browser.close()
    write(OUT/'verification.json',dict(passed=True,checks=checks,heatmap_numpy_max_coordinate_difference_input_px=maximum,numpy_float64_vs_tf_float32_tolerance_input_px=.001,
        javascript_errors=errors,scope='Software/evidence checks, not independent model accuracy validation'))
    print(json.dumps(dict(passed=True,checks=len(checks),numpy_decode_max_difference=maximum)),flush=True)


if __name__=='__main__':main()
