"""Independent artifact replay, split/provenance/geometry checks and HTML QA."""
import csv
import json
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from . import eye_crop_localizer_20261115 as core

OUT=core.OUT


def main():
    checks=[];core.save('verification.json',dict(status='running',passed=False))
    def check(name,ok):
        checks.append(dict(name=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    for name,h in core.read(OUT/'frozen_inputs.json').items():check('frozen '+name,core.sha(OUT/name)==h)
    for name,h in core.read(OUT/'data_hashes.json').items():check('data '+name,core.sha(OUT/name)==h)
    protected=core.read(OUT/'protected_before.json');check('all historical outputs,manual labels and classifier files unchanged',all(core.sha(p)==h for p,h in protected.items()))
    protocol=core.read(OUT/'protocol.json');rows=core.read(OUT/'samples.json')
    sets={s:{r['subject_id'] for r in rows if r['split']==s} for s in ['fit','selection','evaluation']}
    check('person groups exactly as frozen',sets=={'fit':{5,6,7,8,9,12,13,14},'selection':{3,10},'evaluation':{2,4,11}})
    check('all groups disjoint,person1 excluded',not(sets['fit']&sets['selection'] or sets['fit']&sets['evaluation'] or sets['selection']&sets['evaluation']) and 1 not in set.union(*sets.values()))
    check('659 manual rows kept',len(rows)==659)
    check('397/103/159 split counts',all(sum(r['split']==s for r in rows)==n for s,n in [('fit',397),('selection',103),('evaluation',159)]))
    check('318/100/155 valid input counts',all(sum(r['split']==s and r['status']=='ok' for r in rows)==n for s,n in [('fit',318),('selection',100),('evaluation',155)]))
    check('no categorical states created from coordinates',all(r['label_scope']=='manual_coordinates_only_no_eye_state' and 'label' not in r for r in rows))
    # Independently rejoin original manual timestamps and original video row indices.
    times={};points={};stamps={}
    for p in core.read(OUT/'source_provenance.json'):
        check('source bytes '+p['source_id'],core.sha(p['video'])==p['video_sha256'] and core.sha(p['timestamps'])==p['timestamps_sha256'])
        times[p['source_id']]=np.loadtxt(p['timestamps'])
        with av.open(p['video']) as video:check('one timestamp per frame '+p['source_id'],video.streams.video[0].frames==len(times[p['source_id']]))
    for person in range(2,15):
        folder=core.ROOT/f'data/DROZY/annotations-manual/{person}'
        points[person]=np.loadtxt(folder/'annot-s2.txt').reshape(-1,68,2);stamps[person]=np.loadtxt(folder/'annot-timestamps.txt').astype(int)
    for r in rows:
        check('exact timestamp and manual coordinates '+r['id'],np.array_equal(times[r['source_id']][r['frame_index'],:7].astype(int),r['manual_timestamp']) and
              np.array_equal(stamps[r['subject_id']][r['manual_index'],1:],r['manual_timestamp']) and
              np.array_equal(points[r['subject_id']][r['manual_index']],r['manual_points']))
        check('source image hash '+r['id'],core.sha(OUT/r['image'])==r['image_sha256'])
    pixels=np.load(OUT/'base_pairs_uint8.npy');targets=np.load(OUT/'targets_patch_xy.npy');inverse=np.load(OUT/'patch_to_source.npy')
    check('array shapes and types',pixels.shape==(659,2,48,80) and pixels.dtype==np.uint8 and targets.shape==(659,2,2,2) and inverse.shape==(659,2,3,3))
    reconstructed=core.to_source_batch(targets,inverse);roundtrip=[]
    for i,r in enumerate(rows):
        if r['status']!='ok':continue
        truth=np.array([np.asarray(r['manual_points'])[list(g)] for _,g,_ in core.EYES]);roundtrip.append(float(abs(reconstructed[i]-truth).max()))
    check('all573 real-image affine/flip roundtrips',max(roundtrip)<1e-10)
    # Additional translated,rotated,scaled crops must keep source-coordinate labels unchanged.
    rng=np.random.default_rng(20261115);jitter_errors=[]
    for i in [i for i,r in enumerate(rows) if r['status']=='ok'][:12]:
        r=rows[i];gray=cv2.imread(str(OUT/r['image']),cv2.IMREAD_GRAYSCALE)
        for eye in [0,1]:
            jitter=(rng.uniform(-.08,.08),rng.uniform(-.08,.08),rng.uniform(.9,1.1),rng.uniform(-np.pi/36,np.pi/36))
            _,target,inv=core.eye_patch(gray,r['face'],eye,r['manual_points'],jitter)
            jitter_errors.append(float(abs(core.decode_corners(target,inv)-np.asarray(r['manual_points'])[list(core.EYES[eye][1])]).max()))
    check('augmentation transforms labels correctly',max(jitter_errors)<1e-10)
    # Pixel-center mirroring: an impulse in the source must appear at its labelled output position.
    gray=np.zeros((424,512),dtype=np.uint8);face=[220,130,75,110,240,180,272,180,256,204,244,224,268,224,.99]
    p=np.zeros((68,2));p[42]=[267,180];p[45]=[277,180];p[39]=[245,180];p[36]=[235,180]
    for eye,point in [(0,42),(1,39)]:
        image=gray.copy();x,y=p[point].astype(int);image[y,x]=255
        patch,t,_=core.eye_patch(image,face,eye,p);expected=t[0]*[core.WIDTH,core.HEIGHT]+[(core.WIDTH-1)/2,(core.HEIGHT-1)/2]
        yy,xx=np.where(patch>0);check('image and target mirror convention eye'+str(eye),len(xx)>0 and np.min(np.linalg.norm(np.c_[xx,yy]-expected,axis=1))<1.)
    mean=np.mean([targets[[i for i,r in enumerate(rows) if r['split']=='fit' and r['status']=='ok' and r['subject_id']==person]].mean(axis=(0,1)) for person in protocol['fit_people']],axis=0).reshape(4)
    check('baseline uses fit people only,person balanced',np.allclose(mean,core.read(OUT/'manual_mean_baseline.json')['mean_patch_corners'],atol=1e-12,rtol=0))
    trained=core.read(OUT/'training_complete.json');models=core.load_models();lock=core.read(OUT/'models_locked_before_evaluation.json')
    check('3models,97212params each',len(models)==3 and all(sum(p.numel() for p in m.parameters())==97212 for m in models))
    check('manual baseline locked before evaluation',core.sha(OUT/'manual_mean_baseline.json')==lock['baseline_sha256'])
    val=[i for i,r in enumerate(rows) if r['split']=='selection' and r['status']=='ok'];truth=np.array([[np.asarray(rows[i]['manual_points'])[list(g)] for _,g,_ in core.EYES] for i in val])
    for model,info in zip(models,trained['models']):
        history=core.read(OUT/f'training_history_seed{info["seed"]}.json');best=min(history,key=lambda x:x['selection_corner_error_px'])
        check('checkpoint selected only by recorded validation seed'+str(info['seed']),len(history)==21 and history[-1]['update']==2000 and best['update']==info['selected_update'] and best['selection_corner_error_px']==info['selected_selection_corner_error_px'])
        c=torch.load(OUT/info['checkpoint'],map_location='cpu',weights_only=False)
        check('checkpoint protocol/data binding seed'+str(info['seed']),c['protocol_sha256']==core.sha(OUT/'protocol.json') and c['data_sha256']==core.sha(OUT/'samples.json'))
        pred=core.to_source_batch(core.predict_array(model,pixels[val]),inverse[val]);errors=np.linalg.norm(pred-truth,axis=-1).mean(axis=(1,2))
        metric=np.mean([errors[[j for j,i in enumerate(val) if rows[i]['subject_id']==person]].mean() for person in [3,10]])
        check('selected metric replay seed'+str(info['seed']),abs(metric-info['selected_selection_corner_error_px'])<1e-5)
    # Replay unseen-person corners directly from the delivered models.
    test=[i for i,r in enumerate(rows) if r['split']=='evaluation' and r['status']=='ok'];pr=np.mean([core.predict_array(m,pixels[test]) for m in models],axis=0);source=core.to_source_batch(pr,inverse[test])
    stored={(r['id'],r['arm']):r for r in core.read(OUT/'manual_geometry_predictions.json')}
    for i,q in zip(test,source):check('evaluation corners replay '+rows[i]['id'],np.allclose(q,stored[rows[i]['id'],'cnn_ensemble']['geometry']['corners'],atol=1e-5,rtol=0))
    predictions=core.read(OUT/'state_predictions.json');historical=[r for r in predictions if r['historical_exact_label']]
    check('48state labels,5closed,43open,33context',len(predictions)==81 and len(historical)==48 and sum(r['label']=='closed' for r in historical)==5 and sum(r['label']=='open' for r in historical)==43)
    eye_models=core.legacy.load_eye_models();max_score_delta=0.
    for r in predictions:
        gray=cv2.cvtColor(cv2.imread(str(OUT/r['image'])),cv2.COLOR_BGR2GRAY)
        if r['face'] is None:
            check('missing face stays missing '+r['source_id']+str(r['frame_index']),all(x['score'] is None and x['status']=='missing_face' for x in r['localizer'].values()));continue
        if r['historical_exact_label']:
            folds={m['fold'] for _,m in eye_models.values() if int(r['subject_id']) in m['evaluation_subjects']}
            check('classifier person disjoint '+r['source_id']+str(r['frame_index']),len(folds)==1 and all(int(r['subject_id']) not in m['training_subjects'] for _,m in eye_models.values() if m['fold'] in folds))
        for arm,item in r['localizer'].items():
            patches,boxes,status=core.pair_crops(gray,np.asarray(item['corners']),r['face'])
            check('crop geometry replay '+str((r['source_id'],r['frame_index'],arm)),boxes==item['boxes'] and status==item['status'])
            score=core.classifier(eye_models,patches,r['subject_id'])
            if score is None:check('missing classifier retained '+str((r['source_id'],r['frame_index'],arm)),item['score'] is None)
            else:max_score_delta=max(max_score_delta,abs(score-item['score']))
            if patches is not None:
                saved=cv2.imread(str(OUT/f'crops/{r["source_id"]}_{r["frame_index"]}_{arm}.png'),cv2.IMREAD_GRAYSCALE)
                check('raw gray classifier pixels unchanged '+str((r['source_id'],r['frame_index'],arm)),np.array_equal(saved,np.concatenate(patches,axis=1)))
    check('unchanged classifiers reproduce all scores',max_score_delta<1e-6)
    exported=core.read(OUT/'onnx_export.json')
    check('ONNX artifact hash',core.sha(OUT/exported['path'])==exported['sha256'])
    check('ONNX matches PyTorch on573 manual frames',exported['compared_manual_frames']==573 and exported['max_source_coordinate_error_px']<.001)
    check('ONNX unchanged crop boxes on all available historical/context frames',exported['historical_or_context_crop_box_changes']==[])
    metrics=core.read(OUT/'state_metrics.json')
    for scope,selected in [('historical_48',historical),('focus_people_24',[r for r in historical if int(r['subject_id']) in [2,4,11]])]:
        for arm in ['manual_mean','cnn_ensemble']:
            actual=core.state_metrics([dict(r,score=r['localizer'][arm]['score']) for r in selected],'score');check('state denominators recomputed '+scope+arm,actual==metrics[scope][arm])
    combined=core.read(OUT/'combined_comparison.json');check('81cards present',len(combined)==81)
    for r in combined:
        with Image.open(OUT/r['card']) as image:image.verify()
    with (OUT/'SO_SANH_81_KHUNG.csv').open(encoding='utf-8-sig',newline='') as f:check('81 CSV rows',len(list(csv.DictReader(f)))==81)
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True);page=browser.new_page(viewport=dict(width=1440,height=1000));errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((OUT/'SO_SANH_TRUOC_SAU.html').as_uri())
        for value,count in [('focus',5),('held',24),('hist',48),('context',33),('all',81)]:
            page.select_option('#scope',value);check('UI filter '+value,page.locator('article:visible').count()==count)
        page.locator('img').evaluate_all("images=>images.forEach(i=>i.loading='eager')")
        page.wait_for_function('Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)');check('all report images decoded',True)
        hrefs=page.locator('a').evaluate_all('a=>a.map(e=>e.getAttribute("href"))')
        check('all local links exist',all((OUT/h).exists() for h in hrefs if not h.startswith('http')))
        page.select_option('#scope','focus');page.screenshot(path=str(OUT/'report_desktop.png'),full_page=True)
        page.set_viewport_size(dict(width=390,height=844));check('mobile has no page overflow',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        check('mobile tables allow scrolling',page.locator('.table').first.evaluate('e=>e.scrollWidth>e.clientWidth'))
        page.screenshot(path=str(OUT/'report_mobile.png'),full_page=True);check('no JavaScript errors',not errors);browser.close()
    for n,h in core.read(OUT/'delivered_code/manifest.json').items():check('code snapshot '+n,core.sha(OUT/'delivered_code'/n)==h and core.sha(core.ROOT/'tools'/n)==h)
    core.save('verification.json',dict(passed=True,checks=len(checks),details=checks,max_affine_roundtrip_error_px=max(roundtrip),max_augmented_roundtrip_error_px=max(jitter_errors),max_classifier_replay_error=max_score_delta,
        historical_sources_unchanged=len(protected),new_human_labels=0,production_replacement=False))
    names=['KET_LUAN_DE_DOC.md','SO_SANH_TRUOC_SAU.html','SO_SANH_81_KHUNG.csv','SAI_SO_159_KHUNG.csv','NAM_CA_KHO.png','manual_geometry_metrics.json','state_metrics.json','training_complete.json','benchmark.json','decision.json','verification.json','CHAY_LAI.ps1','eye_crop_ensemble.onnx','onnx_export.json']
    core.save('delivery_manifest.json',dict(complete=True,artifacts={n:core.sha(OUT/n) for n in names},model_files=lock['models'],checks=len(checks),production_replacement=False))
    print('VERIFIED',len(checks),'checks',flush=True)


if __name__=='__main__':main()
