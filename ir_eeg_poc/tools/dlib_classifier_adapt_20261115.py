"""Final fixed-budget follow-up: classifiers matched to native dlib HOG crops."""
import argparse
import json

import cv2
import numpy as np
import torch

from . import crop_adapter_20261115 as base
from . import crop_classifier_adapt_20261115 as fit

OUT=base.OUT/'dlib68/classifier_adaptation'


def save(n,x):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def freeze():
    assert not (OUT/'protocol.json').exists()
    save('protocol.json',dict(reason='dlib HOG reduced true coordinate error but its crops failed with the old image classifier. Last planned diagnostic: train on this crop distribution.',
        primary='dlib_HOG',control='E4A_matched',folds=base.read(fit.OUT/'crossfit/protocol.json')['folds'],
        excluded_subjects=[1],labels='Same87 old manual pair labels; no event-inherited labels and no eye-state labels derived from coordinate labels.',
        updates=300,seeds=[11,29,47],threshold=.5,architecture='Unchanged original EyePair; scratch,paired initializations/draws; training-only normalization per arm.',
        matching='Training rows valid under both dlib and E4A. Every evaluation classifier excludes the evaluated person. No geometry fitting.',
        evaluation='Same24 focus-person manual frames; also48 old and87 full manual labels. All sets already examined; not independent final accuracy.',
        selection='No hyperparameter/threshold/best-seed selection; average all3seeds; no more trials in this batch.'))
    save('frozen_inputs.json',dict(manual_samples_sha256=base.sha(fit.OUT/'collected.json'),
        dlib_weights_sha256=base.sha(base.OUT/'dlib68/shape_predictor_68_face_landmarks.dat'),
        manual_label_source_sha256=base.sha(fit.SOURCE/'old_labels.json')))
    print('FINAL DLIB ADAPTATION PROTOCOL FROZEN',flush=True)


def run():
    assert not (OUT/'predictions.json').exists()
    protocol=base.read(OUT/'protocol.json');rows=base.read(fit.OUT/'collected.json')
    landmarks={(r['source_id'],r['frame_index']):r for r in base.read(base.OUT/'dlib68/classifier_landmarks.json')}
    labels=np.array([r['label'] for r in rows]);subjects=np.array([r['subject'] for r in rows]);valid=[];pixels=[];eligibility=[]
    for r in rows:
        prediction=landmarks[r['key'],r['frame_index']];p=prediction['points'];patches=[];boxes=[];status='missing_face'
        gray=cv2.imread(str(fit.OUT/r['image']),cv2.IMREAD_GRAYSCALE)
        if p is not None:
            p=np.asarray(p);status='ok'
            for a,z in [(42,45),(36,39)]:
                box=base.make_box((p[a]+p[z])/2,np.linalg.norm(p[a]-p[z]));x0,y0,x1,y1=box;boxes.append(box)
                if x0<0 or y0<0 or x1>gray.shape[1] or y1>gray.shape[0]:status='box_outside_frame';break
                q=p[a:a+6]
                if not ((q[:,0]>=x0)&(q[:,0]<x1)&(q[:,1]>=y0)&(q[:,1]<y1)).all():status='eye_points_outside_box';break
                patches.append(cv2.resize(gray[y0:y1,x0:x1],(32,16),interpolation=cv2.INTER_LINEAR))
        good=status=='ok';valid.append(good);pixels.append(np.asarray(patches) if good else np.zeros((2,16,32),dtype=np.uint8))
        eligibility.append(dict(source_id=r['key'],frame_index=r['frame_index'],valid=good,status=status,boxes=boxes,label=r['label'],subject_id=r['subject']))
    save('eligibility.json',eligibility);np.save(OUT/'dlib_HOG_uint8.npy',np.stack(pixels));valid=np.array(valid)
    data={'dlib_HOG':np.stack(pixels).astype(np.float32)/255,'E4A_matched':np.load(fit.OUT/'E4A_control.npy').astype(np.float32)/255}
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    model_class=fit.architecture();runs=[];predictions=[];paired={}
    for f in protocol['folds']:
        tr=np.flatnonzero(valid & ~np.isin(subjects,f['test_subjects']));te=np.flatnonzero(np.isin(subjects,f['test_subjects']))
        assert not set(subjects[tr])&set(subjects[te])
        for arm,raw in data.items():
            scores=[]
            for seed in protocol['seeds']:
                model,s,info=fit.train_one(raw,labels,tr,seed,model_class);scores.append(s)
                info.update(fold=f['fold'],arm=arm,seed=seed,training_people=sorted(set(map(int,subjects[tr]))),evaluation_people=sorted(set(map(int,subjects[te]))),training_indices=tr.tolist(),training_closed=int(labels[tr].sum()))
                runs.append(info);paired.setdefault((f['fold'],seed),[]).append((info['initial_hash'],info['batch_hash']))
                (OUT/'models').mkdir(exist_ok=True)
                torch.save(dict(state_dict=model.state_dict(),info=info,protocol_sha256=base.sha(OUT/'protocol.json')),OUT/f"models/fold{f['fold']}_{arm}_seed{seed}.pt")
            avg=np.mean(scores,axis=0)
            for j in te:
                score=float(avg[j]) if valid[j] or arm=='E4A_matched' else None
                predictions.append(dict(arm=arm,fold=f['fold'],source_id=rows[j]['key'],frame_index=rows[j]['frame_index'],subject_id=rows[j]['subject'],
                    label='closed' if labels[j] else 'open',partition=rows[j]['partition'],score=score,
                    seed_scores=[float(s[j]) for s in scores] if score is not None else None,status=eligibility[j]['status']))
            print('FINAL DLIB FIT',f['fold'],arm,'training',len(tr),'closed',int(labels[tr].sum()),flush=True)
    assert all(len(set(v))==1 for v in paired.values())
    hist={(r['source_id'],r['frame_index']) for r in base.read(base.OUT/'comparison.json') if r['historical_exact_label']}
    metrics={}
    for scope in ['focus_people_24','historical_48','all_manual_87']:
        metrics[scope]={}
        for arm in data:
            rr=[r for r in predictions if r['arm']==arm and (scope=='all_manual_87' or scope=='focus_people_24' and r['partition']=='held_out_people' or scope=='historical_48' and (r['source_id'],r['frame_index']) in hist)]
            metrics[scope][arm]=base.metrics(rr,'score')
            metrics[scope][arm]['individual_seeds']={str(seed):base.metrics([dict(r,score=r['seed_scores'][j] if r['seed_scores'] is not None else None) for r in rr],'score') for j,seed in enumerate(protocol['seeds'])}
    save('runs.json',runs);save('predictions.json',predictions);save('metrics.json',metrics)
    save('integrity.json',dict(models=18,paired_initializations_and_sampling=True,person_disjoint=True,
        no_threshold_selection=True,no_manual_coordinate_training=True,training_dlib_points_not_human_labels=True))
    print('FINAL DLIB ADAPT METRICS',json.dumps(metrics['focus_people_24'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);a=p.parse_args();globals()[a.stage]()
