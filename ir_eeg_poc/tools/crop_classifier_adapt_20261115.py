"""Matched small classifier retraining with existing manual pair labels only."""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter

import av
import cv2
import numpy as np
import torch

from . import crop_adapter_20261115 as base
from . import run_pfld_eye_20261113 as legacy
from .synthetic_video_workbench.pfld_reference import yunet_eye_pair

OUT = base.OUT/'classifier_adaptation'
SOURCE = base.ROOT/'outputs/eye_detail_ab_20261109_run01'
ARMS = ['E4A_control','raw_YuNet','calibrated_primary']


def save(name, x):
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def read(name): return base.read(OUT/name)


def freeze():
    assert not (OUT/'protocol.json').exists()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol = dict(reason='Post-calibration hypothesis: the image classifier must learn the new crop distribution. Earlier geometry-only evaluation already known; diagnostic experiment, not untouched test.',
        training_subjects=[3,5,6,7,8,9,10,12,13,14],evaluation_subjects=[2,4,11],excluded_subjects=[1],
        labels='Only old manually reviewed both-open/both-closed pairs. Exclude all 114 event-inherited frames and all focus people from fitting.',
        expected_training_before_face_failures=dict(pairs=63,open=60,closed=3),
        paired_training='All three arms use identical rows, balanced draws, initialization and 300 updates. Match YuNet-valid training pairs for all arms.',
        arms=ARMS,primary='calibrated_primary',architecture='Original shared tiny EyePair encoder; trained from scratch, no old checkpoint loading.',
        updates=300,batch_size=32,learning_rate=.001,optimizer='Adam',seeds=[11,29,47],
        normalizer='Own arm training pixels only; never evaluation pixels.',threshold=.5,
        development='Leave each of positive-label people 8,10,14 out in turn, seed11, each arm. Diagnostic only; no model/threshold/update selection.',
        primary_evaluation='Frozen 24 manual pair frames from people 2,4,11: 5 closed,19 open. Average probabilities of three seeds; missing is retained.',
        scope='Pair-level open/closed classification, not precise eyelid coordinates, per-eye laterality or drowsiness.',
        stop='One fixed training budget; report negative outcomes and seed variation, no tuning on the five difficult closed frames.')
    save('protocol.json',protocol)
    rows = base.read(SOURCE/'samples.json')
    selected = [dict(r,original_index=i) for i,r in enumerate(rows) if r['source']=='old' and r['subject']!=1]
    assert len(selected)==87 and all(r['label_scope']=='both_eyes_manually_labelled' for r in selected)
    save('manual_samples.json',selected)
    protected={str(p):base.sha(p) for p in [SOURCE/'samples.json',SOURCE/'old_labels.json',SOURCE/'eye_pairs_uint8.npy',base.OUT/'adapter.json']}
    save('source_hashes.json',protected)
    save('frozen_inputs.json',{n:base.sha(OUT/n) for n in ['protocol.json','manual_samples.json','source_hashes.json']})
    print('CLASSIFIER PROTOCOL FROZEN',len(selected),'manual frames; 63 fit candidates +24 held-out',flush=True)


def collect():
    assert not (OUT/'collected.json').exists()
    rows=read('manual_samples.json'); adapter=base.read(base.OUT/'adapter.json')
    detector=legacy.detector(); old=np.load(SOURCE/'eye_pairs_uint8.npy',mmap_mode='r')
    pixel_lists={a:[] for a in ARMS}; output=[]
    for sid in sorted({r['key'] for r in rows}):
        video=base.ROOT/f'data/DROZY/videos_i8/{sid}.mp4'
        lm=base.ROOT/f'data/DROZY/annotations-auto/{sid}-s2.txt'
        points=np.loadtxt(lm).reshape(-1,68,2)
        with av.open(str(video)) as c:
            stream=c.streams.video[0]
            assert stream.average_rate in [15,30] and stream.time_base.numerator==1 and stream.time_base.denominator==15360
            ticks_per_frame = 1 / (stream.average_rate * stream.time_base)
            assert ticks_per_frame.denominator == 1
            for source_row in [r for r in rows if r['key']==sid]:
                r=dict(source_row);i=r['frame_index']; tick=i*int(ticks_per_frame)
                c.seek(tick,stream=stream,backward=True)
                f=next(f for f in c.decode(stream) if f.pts>=tick);assert f.pts==tick
                bgr=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
                face,count=legacy.detect(detector,bgr)
                ref=np.array(old[r['original_index']]);reference_boxes=[]
                # Exact E4A reconstruction checks source-frame correspondence for every pair.
                for eye,(a,z) in enumerate([(42,45),(36,39)]):
                    box=base.make_box((points[i,a]+points[i,z])/2,np.linalg.norm(points[i,a]-points[i,z]))
                    x0,y0,x1,y1=box;reference_boxes.append(box)
                    patch=cv2.resize(gray[y0:y1,x0:x1],(32,16),interpolation=cv2.INTER_LINEAR)
                    assert np.array_equal(patch,ref[eye]),f'E4A pixel mismatch {sid}/{i}'
                cal=None;raw=None;boxes=[];rawboxes=[];status='missing_face'
                if face is not None:
                    raw,rawboxes=yunet_eye_pair(bgr,face)
                    cal,boxes,status=base.calibrated_pair(gray,face,adapter)
                    if raw.shape!=(2,16,32):raw=None;status='invalid_raw_pair'
                valid=raw is not None and cal is not None
                r.update(status=status,valid=valid,face=face.tolist() if face is not None else None,
                    face_count=count,calibrated_boxes=boxes,raw_boxes=rawboxes,reference_boxes=reference_boxes,
                    video_sha256=None,pts_ticks=f.pts,time_base=str(f.time_base),e4a_exact_pixels=True,
                    partition='held_out_people' if r['subject'] in [2,4,11] else 'training_people')
                for arm,px in zip(ARMS,[ref,raw,cal]):pixel_lists[arm].append(px if px is not None else np.zeros((2,16,32),dtype=np.uint8))
                output.append(r)
                p=OUT/f'source/{sid}_{i}.png';p.parent.mkdir(exist_ok=True);assert cv2.imwrite(str(p),bgr)
                r['image']=str(p.relative_to(OUT));r['image_sha256']=base.sha(p)
        for r in output:
            if r['key']==sid:r['video_sha256']=base.sha(video)
        save('collection_progress.json',dict(last_source=sid,frames=len(output)))
        print('CLASSIFIER COLLECT',sid,len([r for r in output if r['key']==sid]),flush=True)
    for arm,px in pixel_lists.items():np.save(OUT/f'{arm}.npy',np.stack(px))
    save('collected.json',output)
    save('data_hashes.json',{a:base.sha(OUT/f'{a}.npy') for a in ARMS})
    counts=Counter((r['partition'],r['label'],r['valid']) for r in output)
    print('CLASSIFIER DATA',dict(counts),flush=True)


def architecture():
    sys.path.insert(0,str(base.ROOT/'experiments/20261030_E4A_eye_from_scratch'))
    p=legacy.OLD/'detector_v1/historical_eye_model.py'
    spec=importlib.util.spec_from_file_location('adapt_eye_architecture',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.EyePair


def train_one(raw,labels,train,seed,model_class):
    mean=float(raw[train].mean());std=max(float(raw[train].std()),1e-6)
    x=torch.from_numpy((raw-mean)/std); y=torch.tensor(labels,dtype=torch.long)
    torch.manual_seed(seed);m=model_class();m.train()
    initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
    opt=torch.optim.Adam(m.parameters(),lr=.001);rng=np.random.default_rng(seed)
    opens=train[labels[train]==0];closed=train[labels[train]==1]
    assert len(opens)>0 and len(closed)>0
    batch_hash=hashlib.sha256();history=[];t=time.perf_counter()
    for update in range(300):
        ix=np.r_[rng.choice(opens,16,replace=True),rng.choice(closed,16,replace=True)]
        batch_hash.update(ix.tobytes());opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(m(x[ix]),y[ix]);assert torch.isfinite(loss)
        loss.backward();opt.step()
        if (update+1)%50==0:history.append(dict(update=update+1,loss=float(loss.detach())))
    m.eval()
    with torch.inference_mode():scores=m(x).softmax(-1)[:,1].numpy()
    return m,scores,dict(mean=mean,std=std,initial_hash=initial,batch_hash=batch_hash.hexdigest(),history=history,seconds=time.perf_counter()-t)


def train():
    assert not (OUT/'predictions.json').exists()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    protocol=read('protocol.json');rows=read('collected.json');labels=np.array([r['label'] for r in rows])
    subjects=np.array([r['subject'] for r in rows]);valid=np.array([r['valid'] for r in rows])
    train_idx=np.flatnonzero(valid & ~np.isin(subjects,[2,4,11]))
    assert set(subjects[train_idx])==set(protocol['training_subjects'])
    assert (labels[train_idx]==1).sum()>=2
    save('eligibility_after_face_detection.json',dict(
        candidates_before_face_detection=63,eligible_pairs=len(train_idx),
        eligible_open=int((labels[train_idx]==0).sum()),eligible_closed=int((labels[train_idx]==1).sum()),
        excluded=[dict(id=r['id'],label=r['label'],status=r['status']) for r in rows if r['partition']=='training_people' and not r['valid']],
        note='Subject14 closed frame has no YuNet face. No detector-threshold change or offline-reference fallback. The expected 3 positives before face failures becomes 2 valid positives.'))
    model_class=architecture();runs=[];predictions=[];development=[];pair_checks={}
    for arm in ARMS:
        assert base.sha(OUT/f'{arm}.npy')==read('data_hashes.json')[arm]
        raw=np.load(OUT/f'{arm}.npy').astype(np.float32)/255
        for held in [8,10,14]:
            tr=train_idx[subjects[train_idx]!=held];te=train_idx[subjects[train_idx]==held]
            m,s,info=train_one(raw,labels,tr,11,model_class)
            info.update(arm=arm,stage='development',held_out_person=held,training_people=sorted(set(map(int,subjects[tr]))))
            runs.append(info)
            for j in te:development.append(dict(arm=arm,source_id=rows[j]['key'],frame_index=rows[j]['frame_index'],subject_id=rows[j]['subject'],label='closed' if labels[j] else 'open',score=float(s[j])))
            print('DEVELOPMENT',arm,held,'seconds',round(info['seconds'],2),flush=True)
        arm_scores=[]
        for seed in protocol['seeds']:
            m,s,info=train_one(raw,labels,train_idx,seed,model_class)
            info.update(arm=arm,stage='final',seed=seed,training_people=sorted(set(map(int,subjects[train_idx]))),training_indices=train_idx.tolist())
            runs.append(info);arm_scores.append(s)
            (OUT/'models').mkdir(exist_ok=True)
            torch.save(dict(state_dict=m.state_dict(),info=info,protocol_sha256=base.sha(OUT/'protocol.json')),OUT/f'models/{arm}_seed{seed}.pt')
            pair_checks.setdefault(seed,[]).append((info['initial_hash'],info['batch_hash']))
            print('FINAL',arm,seed,'seconds',round(info['seconds'],2),flush=True)
        average=np.mean(arm_scores,axis=0)
        for j,r in enumerate(rows):
            score=float(average[j]) if r['valid'] or arm=='E4A_control' else None
            predictions.append(dict(arm=arm,source_id=r['key'],frame_index=r['frame_index'],subject_id=r['subject'],
                label='closed' if r['label'] else 'open',partition=r['partition'],score=score,
                seed_scores=[float(s[j]) for s in arm_scores] if score is not None else None,status=r['status']))
        save('training_progress.json',dict(arm_complete=arm,models=len(runs)))
    assert all(len(set(v))==1 for v in pair_checks.values()),'Matched initializations/batches must agree.'
    save('runs.json',runs);save('development_predictions.json',development);save('predictions.json',predictions)
    metrics={}
    for arm in ARMS:
        te=[r for r in predictions if r['arm']==arm and r['partition']=='held_out_people']
        metrics[arm]=base.metrics(te,'score')
        metrics[arm]['individual_seeds']={str(seed):base.metrics([dict(r,score=r['seed_scores'][j] if r['seed_scores'] is not None else None) for r in te],'score') for j,seed in enumerate(protocol['seeds'])}
    save('metrics.json',metrics)
    save('development_metrics.json',{arm:base.metrics([r for r in development if r['arm']==arm],'score') for arm in ARMS})
    save('training_integrity.json',dict(paired_initialization_and_sampling=True, training_people=sorted(set(map(int,subjects[train_idx]))),
        training_pairs=len(train_idx),training_open=int((labels[train_idx]==0).sum()),training_closed=int((labels[train_idx]==1).sum()),
        held_out_people=[2,4,11],no_weak_event_labels=True,no_threshold_selection=True,models=18,
        sources_unchanged={p:base.sha(p)==h for p,h in read('source_hashes.json').items()}))
    print('CLASSIFIER METRICS',json.dumps(metrics,ensure_ascii=False),flush=True)


def crossfit():
    """Fixed follow-up: original person groups; every prediction is person-disjoint."""
    assert not (OUT/'crossfit/predictions.json').exists()
    protocol = dict(reason='Preceding pooled holdout experiment had only 2 valid positive training pairs. Reuse original person groups to use more labels per held-out prediction. Post-hoc follow-up, no tuning or independent-test claim.',
        folds=[dict(fold=f['fold'],test_subjects=f['test_subjects']) for f in base.read(SOURCE/'splits.json')],
        excluded_people=[1], arms=ARMS, primary='calibrated_primary',seeds=[11,29,47],updates=300,threshold=.5,
        selection='No selection across seeds, crops, thresholds or updates. Mean of 3 seeds for each predeclared arm.',
        matching='Identical face-valid training rows, initialization, random draws and update count for all arms. Per-arm training-only normalization.',
        geometry_adapter='Unchanged; fitted on people 6,7,9,12,13. Full pipeline person-separation holds on people 2,4,11, but not the other historical people.',
        primary_evaluation='Same 24 historical manual frames from people 2,4,11. Also report 48 historical and all87 manual frames, with scope limitations.')
    save('crossfit/protocol.json',protocol)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    rows=read('collected.json');labels=np.array([r['label'] for r in rows]);subjects=np.array([r['subject'] for r in rows]);valid=np.array([r['valid'] for r in rows])
    model_class=architecture();runs=[];predictions=[];matches={}
    for f in protocol['folds']:
        tr=np.flatnonzero(valid & ~np.isin(subjects,f['test_subjects']))
        te=np.flatnonzero(np.isin(subjects,f['test_subjects']))
        assert not set(subjects[tr]) & set(subjects[te])
        for arm in ARMS:
            raw=np.load(OUT/f'{arm}.npy').astype(np.float32)/255;scores=[]
            for seed in protocol['seeds']:
                m,s,info=train_one(raw,labels,tr,seed,model_class);scores.append(s)
                info.update(arm=arm,fold=f['fold'],seed=seed,training_people=sorted(set(map(int,subjects[tr]))),test_people=sorted(set(map(int,subjects[te]))),
                    training_pairs=len(tr),training_closed=int(labels[tr].sum()),training_indices=tr.tolist())
                runs.append(info);matches.setdefault((f['fold'],seed),[]).append((info['initial_hash'],info['batch_hash']))
                (OUT/'crossfit/models').mkdir(parents=True,exist_ok=True)
                torch.save(dict(state_dict=m.state_dict(),info=info,protocol_sha256=base.sha(OUT/'crossfit/protocol.json')),OUT/f"crossfit/models/fold{f['fold']}_{arm}_seed{seed}.pt")
            avg=np.mean(scores,axis=0)
            for j in te:
                score=float(avg[j]) if rows[j]['valid'] or arm=='E4A_control' else None
                predictions.append(dict(arm=arm,fold=f['fold'],source_id=rows[j]['key'],frame_index=rows[j]['frame_index'],subject_id=rows[j]['subject'],
                    label='closed' if labels[j] else 'open',partition=rows[j]['partition'],score=score,
                    seed_scores=[float(s[j]) for s in scores] if score is not None else None,status=rows[j]['status']))
            save('crossfit/progress.json',dict(fold=f['fold'],arm=arm,models=len(runs)))
            print('CROSSFIT',f['fold'],arm,'training',len(tr),'positive',int(labels[tr].sum()),flush=True)
    assert all(len(set(v))==1 for v in matches.values())
    historical={(r['source_id'],r['frame_index']) for r in base.read(base.OUT/'comparison.json') if r['historical_exact_label']}
    metrics={}
    for split in ['focus_people_24','historical_48','all_manual_87']:
        metrics[split]={}
        for arm in ARMS:
            rr=[r for r in predictions if r['arm']==arm and (split=='all_manual_87' or (split=='focus_people_24' and r['partition']=='held_out_people') or (split=='historical_48' and (r['source_id'],r['frame_index']) in historical))]
            metrics[split][arm]=base.metrics(rr,'score')
            metrics[split][arm]['individual_seeds']={str(seed):base.metrics([dict(r,score=r['seed_scores'][j] if r['seed_scores'] is not None else None) for r in rr],'score') for j,seed in enumerate(protocol['seeds'])}
    save('crossfit/runs.json',runs);save('crossfit/predictions.json',predictions);save('crossfit/metrics.json',metrics)
    save('crossfit/integrity.json',dict(models=27,every_classifier_prediction_subject_disjoint=True,paired_initialization_and_sampling=True,
        unchanged_geometry_sha256=base.sha(base.OUT/'adapter.json'),no_weak_event_labels=True,no_person1=True,no_threshold_tuning=True))
    print('CROSSFIT PRIMARY',json.dumps(metrics['focus_people_24'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','collect','train','crossfit']);a=p.parse_args();globals()[a.stage]()
