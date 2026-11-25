"""Paired, subject-disjoint eye-state feasibility experiment; historical data only.

Writes only to a fresh output directory. Does not change annotations or deployed models.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
import cv2
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
E4 = ROOT/'experiments/20261030_E4A_eye_from_scratch'
sys.path.insert(0, str(E4))
from data import EYES, eye_box, crop

OLD = ROOT/'outputs/research_next_steps_20261031/human_review_original.json'
JOIN = ROOT/'outputs/e4a_human_ear_e30_audit_20261101/label_ear_join.json'
NEW = ROOT/'outputs/assisted_review_20261108/user_review_20261109/review_export.json'
BUNDLE = Path('D:/ChamnhanA/review_A')
SESSION_KEYS = {'S01':'1-2','S02':'1-3','S03':'2-1','S04':'4-2','S05':'4-3','S06':'6-1'}
PROTOCOL = dict(
    status='exploratory_reused_data_not_untouched_final_test',
    task='pair-level eye-closure evidence, not per-eye labels or drowsiness',
    baseline='human saved old open/closed eye pairs',
    treatment='same old pairs plus user-approved new eye_closed event interior samples',
    pair_label='old both-open=0, both-closed=1; new approved closure event=1 at pair level; side unknown preserved',
    new_sample_fractions=[.25,.5,.75], new_sample_status='weak_frame_labels_inherited_from_user_accepted_machine_event_bounds',
    missing_labels='never convert unlabelled intervals, O0, low KSS or rejected nods to open eyes',
    split='reuse historical E4A three subject groups; all sessions/frames of a person stay together',
    primary='pooled held-out OLD pairs in folds whose training contains new-label subject4 (folds0,1)',
    control='fold2 has no new-label subject in training; A and B must match exactly',
    seeds=[11,29,47], optimizer='Adam', learning_rate=.001, updates=300, batch_size=32,
    sampler='each update 16 old open and 16 closed; B closed slots alternate 8 old and 8 new; uniform event then uniform interior sample',
    normalizer='old training pairs only, identical for A and B',
    architecture='shared E4A 920-parameter image encoder; concatenate two 8-feature eye embeddings; Linear16->2',
    initialization='scratch, paired identical state; no historical trained checkpoint',
    threshold=.5, selection='fixed budget and threshold, no held-out tuning or early stopping',
    metrics=['closed_recall','open_false_positive_rate','balanced_accuracy','roc_auc'],
    compute='CPU 4 threads, deterministic; three paired random seeds',
    scope_limit='No sleepiness/head-nod training, no claim about precise event timing or camera robustness',
)

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p, obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def table(p, rows):
    if not rows: return
    with Path(p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

class EyePair(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,4,3,2,1),nn.ReLU(),nn.Conv2d(4,8,3,2,1),nn.ReLU(),
                                   nn.Conv2d(8,8,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.head=nn.Linear(16,2)
    def forward(self,x):
        return self.head(self.encoder(x.reshape(-1,1,16,32)).reshape(len(x),16))

def state_hash(m):
    return hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in m.state_dict().values())).hexdigest()

def prepare(out):
    assert not out.exists(), 'Use a fresh output directory'
    out.mkdir(parents=True)
    save(out/'protocol_locked.json',PROTOCOL)
    shutil.copyfile(__file__,out/'run_frozen.py')
    protected={str(p):sha(p) for p in [OLD,JOIN,NEW,E4/'artifacts/splits.json',E4/'data.py']}
    for name,source in [('old_labels.json',OLD),('approved_review_export.json',NEW)]:shutil.copyfile(source,out/name)
    labels=read(OLD)['records'];joins=read(JOIN)
    by_sample={}
    for r in joins: by_sample.setdefault(r['sample_id'],[]).append(r)
    images=np.load(E4/'artifacts/eyes_uint8.npy',mmap_mode='r')
    masks=np.load(E4/'artifacts/eye_valid.npy',mmap_mode='r')
    rows=[];pixels=[];exclusions=[]
    for sid,r in sorted(labels.items()):
        assert r['human_review_completed']
        if r['left_state'] != r['right_state'] or r['left_state'] not in ['open','closed']:
            exclusions.append(dict(id=sid,reason='ambiguous_or_different_eye_states'));continue
        if any(r[f'{e}_{q}'] for e in ['left','right'] for q in ['occluded','wrong_crop','missing_image']):
            exclusions.append(dict(id=sid,reason='human_quality_failure'));continue
        pair=by_sample[sid];a=pair[0];c,j=a['cache_index'],a['sample_index']
        assert len(pair)==2 and all(x['cache_index']==c and x['sample_index']==j and x['cache_pixel_match'] for x in pair)
        assert masks[c,j].all()
        rows.append(dict(id=sid,source='old',subject=int(r['subject']),key=r['key'],frame_index=r['frame_index'],
                         seconds=r['actual_time_s'],label=int(r['left_state']=='closed'),event_id=sid,
                         label_scope='both_eyes_manually_labelled',blur=bool(r['left_blur'] or r['right_blur'])))
        pixels.append(np.array(images[c,j]))
    nold=len(rows)
    export=read(NEW)
    events=[r for r in export['confirmed_events'] if r['type']=='eye_closed']
    assert len(events)==38
    old_indices={(r['key'],r['frame_index']) for r in rows}
    sources=[];decode_checks=[]
    for session in sorted({e['session_id'] for e in events}):
        key=SESSION_KEYS[session]
        mp=BUNDLE/f'dataset/{session}.json';mapping=read(mp)
        video=ROOT/f'data/DROZY/videos_i8/{key}.mp4'
        lm=ROOT/f'data/DROZY/annotations-auto/{key}-s2.txt'
        ts=ROOT/f'data/DROZY/timestamps/{key}.txt'
        expected=next(x for x in export['input']['sessions'] if x['id']==session)
        for p,expected_hash in [(mp,expected['map_sha256']),(video,expected['source_hashes']['video']),
                                (ts,expected['source_hashes']['timestamps']),
                                (lm,export['input']['stats'][session]['landmark_sha256'])]:
            actual=sha(p);assert actual==expected_hash,(p,actual,expected_hash);protected[str(p)]=actual
        points=np.loadtxt(lm).reshape(-1,68,2);times=np.loadtxt(ts)[:,-1]/1000
        frames=mapping['frames'];assert len(frames)==len(times)==len(points)
        assert np.allclose(times,[f['source_seconds'] for f in frames],atol=1e-6,rtol=0)
        requested={}
        for e in [x for x in events if x['session_id']==session]:
            # Event annotations do not establish laterality. Keep their label on the pair.
            assert e['boundary_source']=='machine_proposal_accepted_by_user'
            assert not any(g['start']<e['end'] and g['end']>e['start'] for g in mapping['missing_ranges'])
            idx=np.where((times>=e['start']) & (times<e['end']))[0]
            selected=sorted({int(idx[np.argmin(abs(times[idx]-(e['start']+f*(e['end']-e['start']))))]) for f in PROTOCOL['new_sample_fractions']})
            for i in selected:
                if (key,i) in old_indices:
                    exclusions.append(dict(id=e['id'],frame_index=i,reason='already_in_old_labels'));continue
                assert i not in requested,'overlapping event sample'
                requested[i]=e
        cap=cv2.VideoCapture(str(video));current=-1
        for i,e in sorted(requested.items()):
            while current<i: assert cap.grab();current+=1
            ok,frame=cap.retrieve();assert ok and frame.shape[:2]==(424,512)
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);patches=[];boxes=[]
            for name,a,b in EYES:
                box,why=eye_box(points[i],a,b)
                if box is None:break
                patches.append(crop(gray,box));boxes.append(box)
            if len(patches)!=2:
                exclusions.append(dict(id=e['id'],frame_index=i,reason='technical_eye_crop_failure'));continue
            rows.append(dict(id=f"new:{session}:{i}",source='new',subject=int(key.split('-')[0]),key=key,
                             frame_index=i,seconds=float(times[i]),label=1,event_id=e['id'],
                             start=e['start'],end=e['end'],label_scope='event_inherited_pair_label_side_unknown',
                             boxes=boxes,original_pts_ticks=frames[i]['original_pts_ticks']))
            pixels.append(np.stack(patches))
            if len(decode_checks)<6 and (len(decode_checks)<3 or session=='S05'):
                import av
                with av.open(str(video)) as container:
                    stream=container.streams.video[0];tick=frames[i]['original_pts_ticks']
                    container.seek(tick,stream=stream,backward=True)
                    found=next(f for f in container.decode(stream) if f.pts>=tick)
                    assert found.pts==tick
                    other=found.to_ndarray(format='bgr24');assert np.array_equal(other,frame)
                    decode_checks.append(dict(session=session,frame=i,pts=tick,pixels_equal=True))
        cap.release()
        sources.append(dict(session=session,key=key,video=str(video),frames=len(times)))
    assert len({r['subject'] for r in rows[nold:]})==1
    pixels=np.stack(pixels);np.save(out/'eye_pairs_uint8.npy',pixels)
    save(out/'samples.json',rows);table(out/'samples.csv',rows)
    folds=[dict(fold=f['fold'],test_subjects=f['test_subjects']) for f in read(E4/'artifacts/splits.json')]
    for f in folds:
        f['old_train']=[i for i,r in enumerate(rows[:nold]) if r['subject'] not in f['test_subjects']]
        f['test']=[i for i,r in enumerate(rows[:nold]) if r['subject'] in f['test_subjects']]
        f['new_train']=[i for i,r in enumerate(rows) if r['source']=='new' and r['subject'] not in f['test_subjects']]
        f['new_train_events']=len({rows[i]['event_id'] for i in f['new_train']})
        train_subjects={rows[i]['subject'] for i in f['old_train']+f['new_train']}
        assert not train_subjects.intersection(f['test_subjects'])
        assert {rows[i]['label'] for i in f['old_train']}=={0,1}
    save(out/'splits.json',folds)
    save(out/'source_hashes.json',protected)
    save(out/'preflight.json',dict(old_pairs=nold,old_states=dict(Counter(r['label'] for r in rows[:nold])),
        new_events=len(events),new_pairs=len(rows)-nold,new_subjects=sorted({r['subject'] for r in rows[nold:]}),
        sources=sources,exclusions=exclusions,decode_checks=decode_checks,
        protocol_sha256=sha(out/'protocol_locked.json'),data_sha256=sha(out/'eye_pairs_uint8.npy'),
        subject_disjoint=True,unlabelled_not_used_as_negative=True,created_at=datetime.now(timezone.utc).isoformat()))
    print('PREPARED',nold,'old pairs;',len(rows)-nold,'new interior samples;',len(events),'events',flush=True)

def metrics(y,p):
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=.5,labels=[0,1]).ravel())
    recall=tp/(tp+fn) if tp+fn else None;fpr=fp/(tn+fp) if tn+fp else None
    return dict(n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,closed_recall=recall,open_false_positive_rate=fpr,
        balanced_accuracy=(recall+1-fpr)/2 if recall is not None and fpr is not None else None,
        roc_auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None)

def train(out):
    assert not (out/'complete.json').exists()
    assert read(out/'protocol_locked.json')==PROTOCOL
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    rows=read(out/'samples.json');raw=np.load(out/'eye_pairs_uint8.npy').astype(np.float32)/255
    labels=np.array([r['label'] for r in rows]);folds=read(out/'splits.json');predictions=[];runs=[]
    for f in folds:
        tr=np.array(f['old_train']);te=np.array(f['test']);extra=np.array(f['new_train'],dtype=int)
        mean=float(raw[tr].mean());std=max(float(raw[tr].std()),1e-6);x=torch.from_numpy((raw-mean)/std)
        opens=tr[labels[tr]==0];closed=tr[labels[tr]==1]
        groups={r['event_id']:[] for i,r in enumerate(rows) if i in set(extra)}
        for i in extra:groups[rows[i]['event_id']].append(int(i))
        group_names=sorted(groups)
        for seed in PROTOCOL['seeds']:
            initial=None;paired_scores={}
            for arm in ['A','B']:
                prefix=out/f"fold{f['fold']}_{arm}_seed{seed}"
                torch.manual_seed(seed);model=EyePair();init=state_hash(model)
                if initial is None:initial=init
                else:assert init==initial
                opt=torch.optim.Adam(model.parameters(),lr=PROTOCOL['learning_rate'])
                # Shared random draws give identical A/B open samples and old closed candidates.
                rng=np.random.default_rng(seed);new_rng=np.random.default_rng(seed+10000)
                start=time.perf_counter();hist=[];batch_hash=hashlib.sha256()
                for step in range(PROTOCOL['updates']):
                    op=rng.choice(opens,16,replace=True);cl=rng.choice(closed,16,replace=True)
                    if arm=='B' and len(extra):
                        chosen=new_rng.choice(group_names,8,replace=True)
                        cl[1::2]=[new_rng.choice(groups[g]) for g in chosen]
                    ix=np.concatenate([op,cl]);batch_hash.update(ix.tobytes())
                    y=torch.tensor(labels[ix],dtype=torch.long)
                    model.train();opt.zero_grad(set_to_none=True)
                    loss=nn.functional.cross_entropy(model(x[ix]),y);assert torch.isfinite(loss)
                    loss.backward();opt.step()
                    if (step+1)%50==0:hist.append(dict(update=step+1,loss=float(loss.detach())))
                model.eval()
                with torch.inference_mode():p=model(x[te]).softmax(-1)[:,1].numpy()
                paired_scores[arm]=p
                info=dict(fold=f['fold'],arm=arm,seed=seed,old_train_pairs=len(tr),new_train_pairs=len(extra) if arm=='B' else 0,
                          new_train_events=f['new_train_events'] if arm=='B' else 0,test_subjects=f['test_subjects'],
                          training_subjects=sorted({rows[i]['subject'] for i in tr}),normalizer=dict(mean=mean,std=std),
                          initial_hash=init,final_hash=state_hash(model),batch_hash=batch_hash.hexdigest(),
                          seconds=time.perf_counter()-start,metrics=metrics(labels[te],p),history=hist)
                torch.save(dict(state_dict=model.state_dict(),info=info,protocol_sha256=sha(out/'protocol_locked.json')),prefix.with_suffix('.pt'))
                save(prefix.with_suffix('.json'),info);runs.append(info)
                for i,score in zip(te,p):
                    predictions.append(dict(fold=f['fold'],arm=arm,seed=seed,id=rows[i]['id'],subject=rows[i]['subject'],
                         key=rows[i]['key'],frame_index=rows[i]['frame_index'],seconds=rows[i]['seconds'],
                         label=int(labels[i]),probability=float(score),prediction=int(score>=.5),
                         receives_new_labels=bool(len(extra))))
                save(out/'progress.json',dict(completed_models=len(runs),total_models=18,latest=info))
                print('TRAINED',f['fold'],arm,seed,info['metrics'],'seconds',round(info['seconds'],2),flush=True)
            if not len(extra):assert np.array_equal(paired_scores['A'],paired_scores['B'])
    table(out/'predictions.csv',predictions);save(out/'predictions.json',predictions);save(out/'runs.json',runs)
    summaries=[]
    for scope in ['primary_new_labels_available','all_folds']:
        for seed in PROTOCOL['seeds']:
            for arm in ['A','B']:
                rr=[r for r in predictions if r['seed']==seed and r['arm']==arm and (scope=='all_folds' or r['receives_new_labels'])]
                summaries.append(dict(scope=scope,arm=arm,seed=seed,**metrics(np.array([r['label'] for r in rr]),np.array([r['probability'] for r in rr]))))
    table(out/'metrics.csv',summaries);save(out/'metrics.json',summaries)
    preservation={p:sha(p)==v for p,v in read(out/'source_hashes.json').items()};assert all(preservation.values())
    save(out/'complete.json',dict(models=len(runs),same_initialization=True,no_new_data_control_identical=True,
          sources_unchanged=preservation,finished_at=datetime.now(timezone.utc).isoformat(),
          torch_version=torch.__version__,numpy_version=np.__version__,python=sys.version))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--prepare-only',action='store_true');p.add_argument('--train-prepared',action='store_true');a=p.parse_args()
    if not a.train_prepared:prepare(a.output)
    if not a.prepare_only:train(a.output)

if __name__=='__main__':main()
