"""Check preservation, person separation, source mapping, saved models and report UI."""
import hashlib
import json
from pathlib import Path

import cv2
import av
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from . import crop_adapter_20261115 as base
from .crop_classifier_adapt_20261115 import architecture,ARMS

OUT=base.OUT


def main():
    checks=[]
    base.save('verification.json',dict(status='running',passed=False))
    def check(name,value):
        checks.append(dict(name=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    for n,h in base.read(OUT/'frozen_inputs.json').items():check('frozen '+n,base.sha(OUT/n)==h)
    lock=base.read(OUT/'model_locked_before_evaluation.json');check('adapter locked before evaluation',base.sha(OUT/'adapter.json')==lock['adapter_sha256'])
    training=base.read(OUT/'training_rows.json');good=[r for r in training if r['status']=='ok']
    check('all five geometry training people',set(r['subject_id'] for r in good)=={6,7,9,12,13})
    check('geometry excludes focus people and person1',not set(r['subject_id'] for r in good)&{1,2,4,11})
    check('240 attempted,161 usable',len(training)==240 and len(good)==161)
    old=base.read(OUT/'comparison.json');hist=[r for r in old if r['historical_exact_label']];held=[r for r in hist if int(r['subject_id']) in [2,4,11]]
    check('48 historical,24 held-out,5 closed',len(hist)==48 and len(held)==24 and sum(r['label']=='closed' for r in held)==5)
    check('training frames not historical frames',not {(r['source_id'],r['frame_index']) for r in training}&{(r['source_id'],r['frame_index']) for r in hist})
    check('all81 source copies hash match',all(base.sha(OUT/r['image'])==r['image_sha256'] for r in old))
    check('all old data/model files unchanged',all(base.sha(p)==h for p,h in base.read(OUT/'protected_before.json').items()))
    adapt=OUT/'classifier_adaptation';rows=base.read(adapt/'collected.json')
    check('all87 E4A source pixel reconstructions exact',len(rows)==87 and all(r['e4a_exact_pixels'] for r in rows))
    check('manual labels only,person1excluded',all(r['subject']!=1 and r['label_scope']=='both_eyes_manually_labelled' for r in rows))
    integrity=base.read(adapt/'training_integrity.json');check('46open+2closed strict fitting',integrity['training_pairs']==48 and integrity['training_open']==46 and integrity['training_closed']==2)
    for n,h in base.read(adapt/'frozen_inputs.json').items():check('classifier frozen '+n,base.sha(adapt/n)==h)
    for p,h in base.read(adapt/'source_hashes.json').items():check('classifier source unchanged '+Path(p).name,base.sha(p)==h)
    for arm,h in base.read(adapt/'data_hashes.json').items():check('training pixels '+arm,base.sha(adapt/f'{arm}.npy')==h)
    cross=base.read(adapt/'crossfit/runs.json');check('27 crossfit model runs',len(cross)==27)
    check('each crossfit classifier excludes evaluated people',all(not set(r['training_people'])&set(r['test_people']) and 1 not in r['training_people'] for r in cross))
    all_runs=base.read(adapt/'runs.json');check('45 fixed-budget model fits',len(cross)+len(all_runs)==45)
    dfit=OUT/'dlib68/classifier_adaptation';dfit_runs=base.read(dfit/'runs.json')
    check('63 total fixed-budget fits',len(cross)+len(all_runs)+len(dfit_runs)==63)
    check('dlib final fit person disjoint',all(not set(r['training_people'])&set(r['evaluation_people']) and 1 not in r['training_people'] for r in dfit_runs))
    check('all87 dlib crops valid',len(base.read(dfit/'eligibility.json'))==87 and all(r['valid'] for r in base.read(dfit/'eligibility.json')))
    for fold in [0,1,2]:
        for seed in [11,29,47]:
            group=[r for r in dfit_runs if r['fold']==fold and r['seed']==seed]
            check(f'dlib paired init/draws fold{fold}seed{seed}',len(group)==2 and len({(r['initial_hash'],r['batch_hash']) for r in group})==1)
    check('300updates each and no nonfinite losses',all(len(r['history'])==6 and r['history'][-1]['update']==300 and all(np.isfinite(h['loss']) for h in r['history']) for r in cross+all_runs))
    for f in [0,1,2]:
        for seed in [11,29,47]:
            group=[r for r in cross if r['fold']==f and r['seed']==seed]
            check(f'matched init/batches fold{f}seed{seed}',len({(r['initial_hash'],r['batch_hash']) for r in group})==1)
    manual=base.read(OUT/'dlib68/manual_samples.json');mapping=base.read(OUT/'dlib68/manual_mapping_summary.json')
    check('159 exact time matches,zero approximate',len(manual)==159 and mapping['unmatched']==0)
    check('one historical frame overlaps manual coordinates',mapping['historical_48_overlap']==[dict(source_id='4-2',frame_index=0,manual_index=22)])
    check('no coordinate-only frame turned into categorical eye label',all(r['label'] is None and r['label_scope']=='manual_coordinates_only_no_eye_state' for r in manual))
    check('all manual evaluation images hash match',all(base.sha(OUT/r['image'])==r['image_sha256'] for r in manual))
    stamp_cache={};manual_cache={};manual_time_cache={}
    for p in base.read(OUT/'dlib68/manual_provenance.json'):
        for field,h in [('video','video_sha256'),('timestamps','timestamps_sha256'),('manual_annotation','manual_annotation_sha256'),('manual_timestamps','manual_timestamps_sha256')]:
            check('manual source unchanged '+p['source_id']+' '+field,base.sha(p[field])==p[h])
        times=np.loadtxt(p['timestamps']);stamp_cache[p['source_id']]=times
        manual_cache[p['source_id']]=np.loadtxt(p['manual_annotation']).reshape(-1,68,2)
        manual_time_cache[p['source_id']]=np.loadtxt(p['manual_timestamps']).astype(int)
        with av.open(p['video']) as video:
            check('one timestamp per encoded frame '+p['source_id'],video.streams.video[0].frames==len(times))
    check('all159 exact timestamps independently rejoined',all(np.array_equal(stamp_cache[r['source_id']][r['frame_index'],:7].astype(int),r['manual_timestamp']) and np.array_equal(manual_time_cache[r['source_id']][r['manual_index'],1:],r['manual_timestamp']) for r in manual))
    check('all159 manual point arrays equal original rows',all(np.array_equal(manual_cache[r['source_id']][r['manual_index']],r['manual_points']) for r in manual))
    check('dlib full weight hash matches',base.sha(OUT/'dlib68/shape_predictor_68_face_landmarks.dat')==base.read(OUT/'dlib68/model_manifest.json')['sha256'])
    # Recompute true-coordinate errors, so a point-order mistake cannot silently pass.
    gt={(r['source_id'],r['frame_index']):np.asarray(r['manual_points']) for r in manual}
    errors={(r['source_id'],r['frame_index']):r for r in base.read(OUT/'dlib68/manual_coordinate_errors.json')}
    n=0
    for r in base.read(OUT/'dlib68/comparison.json'):
        if r['kind']!='manual_coordinates' or r['points'] is None:continue
        k=r['source_id'],r['frame_index'];e=np.linalg.norm(np.asarray(r['points'])[36:48]-gt[k][36:48],axis=1)
        check('manual12point distance '+str(k),np.allclose(e,errors[k]['eye_point_errors_px'],rtol=0,atol=1e-10));n+=1
    check('manual distances all covered',n==len(errors))
    # Replay saved classifiers on held-out examples, including every difficult closure.
    model_class=architecture();torch.set_num_threads(2);preds=base.read(adapt/'crossfit/predictions.json')
    lookup={(r['key'],r['frame_index']):i for i,r in enumerate(rows)}
    for fold in [1,2]:
        arm='calibrated_primary';items=[r for r in preds if r['fold']==fold and r['arm']==arm and r['partition']=='held_out_people']
        indices=[lookup[r['source_id'],r['frame_index']] for r in items];raw=np.load(adapt/f'{arm}.npy')[indices].astype(np.float32)/255;values=[]
        for seed in [11,29,47]:
            c=torch.load(adapt/f'crossfit/models/fold{fold}_{arm}_seed{seed}.pt',map_location='cpu',weights_only=False);m=model_class();m.load_state_dict(c['state_dict']);m.eval()
            x=torch.from_numpy((raw-c['info']['mean'])/c['info']['std'])
            with torch.inference_mode():values.append(m(x).softmax(-1)[:,1].numpy())
        expected=[r['score'] for r in items]
        check('saved ensemble replay fold'+str(fold),np.allclose(np.mean(values,axis=0),expected,atol=1e-6,rtol=0))
    for fold in [1,2]:
        arm='dlib_HOG';items=[r for r in base.read(dfit/'predictions.json') if r['fold']==fold and r['arm']==arm and r['partition']=='held_out_people']
        indices=[lookup[r['source_id'],r['frame_index']] for r in items];raw=np.load(dfit/'dlib_HOG_uint8.npy')[indices].astype(np.float32)/255;values=[]
        for seed in [11,29,47]:
            c=torch.load(dfit/f'models/fold{fold}_{arm}_seed{seed}.pt',map_location='cpu',weights_only=False);m=model_class();m.load_state_dict(c['state_dict']);m.eval()
            x=torch.from_numpy((raw-c['info']['mean'])/c['info']['std'])
            with torch.inference_mode():values.append(m(x).softmax(-1)[:,1].numpy())
        check('saved dlib ensemble replay fold'+str(fold),np.allclose(np.mean(values,axis=0),[r['score'] for r in items],atol=1e-6,rtol=0))
    combined=base.read(OUT/'combined_comparison.json');check('81 image cards readable',len(combined)==81)
    for r in combined:
        with Image.open(OUT/r['card']) as im:im.verify()
    # Browser checks measure actual filtering, broken images, overflow and local links.
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True);page=browser.new_page(viewport=dict(width=1440,height=1000));errors_ui=[]
        page.on('pageerror',lambda e:errors_ui.append(str(e)));page.goto((OUT/'SO_SANH_TRUOC_SAU.html').as_uri());page.wait_for_timeout(200)
        for scope,count in [('focus',5),('held',24),('hist',48),('context',33),('all',81)]:
            page.select_option('#scope',scope);check('UI filter '+scope,page.locator('article:visible').count()==count)
        for img in page.locator('img').all():img.evaluate("e=>e.loading='eager'")
        page.wait_for_function("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
        check('all browser images loaded',True)
        for href in page.locator('a').evaluate_all('(a)=>a.map(e=>e.getAttribute("href"))'):
            if not href.startswith('http'):check('report link '+href,(OUT/href).exists())
        page.select_option('#scope','focus');page.screenshot(path=str(OUT/'report_desktop.png'),full_page=True)
        page.set_viewport_size(dict(width=390,height=844));check('mobile page no horizontal overflow',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.screenshot(path=str(OUT/'report_mobile.png'),full_page=True);check('browser no JS errors',not errors_ui);browser.close()
    for n,h in base.read(OUT/'delivered_code/manifest.json').items():check('snapshot '+n,base.sha(OUT/'delivered_code'/n)==h and base.sha(base.ROOT/'tools'/n)==h)
    base.save('verification.json',dict(passed=True,checks=len(checks),details=checks,new_human_labels=0,production_replacement=False))
    required=['KET_LUAN_DE_DOC.md','SO_SANH_TRUOC_SAU.html','SO_SANH_TONG_HOP.csv','NAM_CA_KHO.png','decision.json','verification.json','CHAY_LAI.ps1','adapter.json','dlib68/metrics.json','classifier_adaptation/crossfit/metrics.json']
    base.save('delivery_manifest.json',dict(complete=True,artifacts={n:base.sha(OUT/n) for n in required},verification_checks=len(checks),
        stored_classifier_weights=54,fixed_budget_training_runs=63,manual_coordinate_frames=159))
    print('VERIFIED',len(checks),'checks',flush=True)


if __name__=='__main__':main()
