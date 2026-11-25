import time
from collections import Counter

import cv2
import numpy as np
from sklearn.model_selection import GroupKFold

from utils import ROOT, CFG, read, save, csvsave, longest, memory, sha


def bounds(pts):
    if not np.isfinite(pts).all() or not ((pts >= 0).all() and (pts[:, 0] < 512).all() and (pts[:, 1] < 424).all()):
        return None
    lo, hi = pts.min(0), pts.max(0)
    centre, side = (lo + hi) / 2, max(hi - lo) * 1.25
    x0, y0 = np.maximum((centre - side/2).astype(int), 0)
    x1, y1 = np.minimum((centre + side/2).astype(int), [512, 424])
    return [int(x0), int(y0), int(x1), int(y1)] if min(x1-x0, y1-y0) >= 8 else None


def ear(pts, horizontal, vertical):
    w = np.linalg.norm(pts[horizontal[0]] - pts[horizontal[1]])
    if w < 1e-6:
        return np.nan
    v = float(np.mean([np.linalg.norm(pts[a]-pts[b]) for a,b in vertical]) / w)
    return v if 0 <= v <= 1.5 else np.nan


def acceptable(mask):
    if mask.ndim == 1:
        mask = mask[:, None]
    reasons = []
    if np.any(mask.mean(0) < CFG['minimum_valid_fraction_per_channel'] - 1e-12):
        reasons.append('valid_fraction_below_90pct')
    if max(longest(~mask[:, j]) for j in range(mask.shape[1])) / 5 > CFG['maximum_missing_run_seconds'] + 1e-12:
        reasons.append('missing_run_over_1s')
    return reasons


def prepare(out):
    assert not (out/'prepare_summary.json').exists(), 'Do not overwrite completed preparation'
    start = time.perf_counter()
    cv2.setNumThreads(1)
    old = read(ROOT/'outputs/sessions.json')
    kss = np.loadtxt(ROOT/'data/DROZY/KSS.txt', dtype=int)
    rows, sessions, images, geometries, image_masks = [], [], [], [], []
    for s in old:
        assert s['kss'] == kss[s['subject']-1, s['session']-1]
        label = 0 if 1 <= s['kss'] <= 5 else 1 if 7 <= s['kss'] <= 9 else -1
        assert label == s['label']
        record = {k: s[k] for k in ['key','subject','session','kss','label','usable','status','video','timestamp','landmarks']}
        missing = [k for k in ['video','timestamp','landmarks'] if not s[k] or not (ROOT/s[k]).is_file()]
        record.update(camera_eligible=False, reason='missing_'+'_'.join(missing) if missing else '')
        if missing:
            sessions.append(record)
            continue
        ts = np.loadtxt(ROOT/s['timestamp'])[:, -1] / 1000
        pts = np.loadtxt(ROOT/s['landmarks']).reshape(-1, 68, 2)
        assert len(ts) == len(pts) == s['decoded_frames'] and np.all(np.diff(ts) > 0)
        assert np.isfinite(ts).all()
        ends = np.arange(30, int(np.floor(ts[-1]/30))*30+1, 30)
        record.update(duration_s=float(ts[-1]), expected_scoring_times=len(ends), trailing_unscored_seconds=float(ts[-1]-(ends[-1] if len(ends) else 0)),
                      camera_eligible=label >= 0, reason='excluded_KSS_6' if label < 0 else 'ok',
                      hashes={k: sha(ROOT/s[k]) for k in ['timestamp','landmarks']})
        # Prepare exact index/time metadata even for excluded KSS sessions.
        local = []
        needed = set()
        for end in ends:
            targets = end - 30 + (np.arange(150)+.5)/5
            ix = np.searchsorted(ts, targets, side='right')-1
            actual = np.where(ix >= 0, ts[np.maximum(ix,0)], np.nan)
            times = (ix >= 0) & (actual >= end-30) & (actual <= targets) & (targets-actual <= .1+1e-9) & (actual < end)
            im = np.zeros(150, bool)
            geo = np.full((150, 2), np.nan, np.float32)
            boxes = {}
            for j in np.flatnonzero(times):
                p = pts[ix[j]]
                box = bounds(p)
                if box is None:
                    continue
                im[j] = True
                boxes[int(ix[j])] = box
                geo[j] = [ear(p, (42,45), [(43,47),(44,46)]), ear(p, (36,39), [(37,41),(38,40)])]
                if label >= 0:
                    needed.add(int(ix[j]))
            # The 5s view is exactly the last 25 samples, with a separate history-boundary guard.
            short_guard = actual[-25:] >= end-5
            im[-25:] &= short_guard
            geo[-25:][~short_guard] = np.nan
            meta = dict(window_id=f"{s['key']}@{int(end):04d}", subject=s['subject'],session=s['session'],key=s['key'],
                        score_time_s=int(end), history_start_30_s=int(end-30),history_start_5_s=int(end-5),history_end_s=int(end),
                        kss=s['kss'],label=label, targets_30_s=targets.tolist(),frame_indices_30=ix.tolist(),
                        actual_frame_times_30_s=[float(v) if np.isfinite(v) else None for v in actual],
                        targets_5_s=targets[-25:].tolist(),frame_indices_5=ix[-25:].tolist(),
                        actual_frame_times_5_s=[float(v) if np.isfinite(v) else None for v in actual[-25:]],
                        source_video=s['video'],source_landmarks=s['landmarks'],source_timestamp=s['timestamp'],
                        old_session_usable=s['usable'])
            local.append((meta, ix, im, geo, boxes))
        selected = {}
        cap = cv2.VideoCapture(str(ROOT/s['video']))
        current = -1
        for i in sorted(needed):
            while current < i:
                assert cap.grab(), f"{s['key']}: decode failed at {current+1}"
                current += 1
            ok, img = cap.retrieve()
            assert ok and img.shape[:2] == (424,512)
            box = bounds(pts[i])
            x0,y0,x1,y1 = box
            gray = cv2.cvtColor(img[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
            selected[i] = cv2.resize(gray, (64,64), interpolation=cv2.INTER_AREA)
        # Read to end as a fresh check of timestamp <-> decoded-frame count.
        if label >= 0:
            while cap.grab():
                current += 1
            assert current+1 == len(ts), f"{s['key']}: full decode count mismatch"
        cap.release()
        for meta, ix, im, geo, boxes in local:
            validity = {}
            all_reasons = []
            for kind, mask in [('I5',im[-25:]),('G5',np.isfinite(geo[-25:])),('I30',im),('G30',np.isfinite(geo))]:
                reasons = acceptable(mask)
                if label < 0:
                    reasons.insert(0, 'excluded_KSS_6')
                validity[kind] = not reasons
                all_reasons += [kind+':'+r for r in reasons]
            meta.update(validity=validity, common_valid=all(validity.values()), exclusion_reasons=all_reasons,
                        image_valid_fraction_30=float(im.mean()), image_valid_fraction_5=float(im[-25:].mean()),
                        ear_valid_fraction_30=np.isfinite(geo).mean(0).tolist(),ear_valid_fraction_5=np.isfinite(geo[-25:]).mean(0).tolist(),
                        missing_image_mask_30=(~im).astype(int).tolist(),missing_ear_mask_30=(~np.isfinite(geo)).astype(int).tolist(),
                        cache_index=None)
            if label >= 0:
                x = np.zeros((150,64,64), np.uint8)
                for j in np.flatnonzero(im):
                    x[j] = selected[int(ix[j])]
                meta['cache_index'] = len(images)
                images.append(x); geometries.append(geo); image_masks.append(im)
            rows.append(meta)
        record.update(common_windows=sum(m['common_valid'] for m, *_ in local), decoded_frames_checked=len(ts) if label>=0 else 0)
        sessions.append(record)
        print('prepare',s['key'],'label',label,'windows',len(local),'elapsed_s',round(time.perf_counter()-start,1),flush=True)
    np.save(out/'images_uint8.npy', np.stack(images))
    np.savez_compressed(out/'camera_arrays.npz', geometry=np.stack(geometries), image_valid=np.stack(image_masks))
    save(out/'master_windows.json', rows); csvsave(out/'master_windows.csv', rows)
    save(out/'session_inventory.json',sessions); csvsave(out/'session_inventory.csv',sessions)
    eligible = [r for r in rows if r['label']>=0]
    common = [r for r in eligible if r['common_valid']]
    summary = dict(all_subjects=14,subject_session_slots=len(sessions),existing_video_sessions=sum(bool(s['video']) for s in sessions),
        camera_sessions=sum(s['camera_eligible'] for s in sessions),old_usable_sessions=sum(s['usable'] for s in sessions),
        expanded_sessions=[s['key'] for s in sessions if s['camera_eligible'] and not s['usable']],
        total_scoring_rows=len(rows),camera_label_eligible_windows=len(eligible),common_windows=len(common),
        common_subjects=len(set(r['subject'] for r in common)),common_sessions=len(set(r['key'] for r in common)),
        low_windows=sum(r['label']==0 for r in common),high_windows=sum(r['label']==1 for r in common),
        excluded_KSS_rows=sum(r['label']<0 for r in rows),quality_excluded_windows=len(eligible)-len(common),
        coverage=len(common)/len(eligible),expanded_windows=sum(not r['old_session_usable'] for r in common),
        individual_coverage={m:sum(r['validity'][m] for r in eligible)/len(eligible) for m in ['I5','G5','I30','G30']},
        exclusion_reason_counts=dict(Counter(reason for r in eligible for reason in r['exclusion_reasons'])),
        image_shape=[len(images),150,64,64],seconds=time.perf_counter()-start,memory=memory())
    save(out/'prepare_summary.json',summary)
    make_splits(out,common)
    print('prepare_complete',summary,flush=True)


def make_splits(out, rows):
    groups = np.array([r['subject'] for r in rows]); labels=np.array([r['label'] for r in rows])
    splits=[]
    for old in read(ROOT/'outputs/training/splits.json'):
        te=np.flatnonzero(np.isin(groups,old['test_subjects'])); dev=np.flatnonzero(~np.isin(groups,old['test_subjects']))
        inner=[]
        for j,(a,b) in enumerate(GroupKFold(3).split(dev,labels[dev],groups[dev])):
            tr,va=dev[a],dev[b]
            assert not set(groups[tr])&set(groups[va]) and not set(groups[te])&set(groups[tr]) and not set(groups[te])&set(groups[va])
            assert all(len(np.unique(labels[ix]))==2 for ix in [tr,va,te])
            inner.append(dict(inner=j,train=tr.tolist(),validation=va.tolist(),
                              train_subjects=sorted(set(groups[tr].tolist())),validation_subjects=sorted(set(groups[va].tolist()))))
        assert sorted(i for f in inner for i in f['validation'])==sorted(dev.tolist())
        splits.append(dict(fold=old['fold'],test_subjects=old['test_subjects'],development_subjects=sorted(set(groups[dev].tolist())),
                           development=dev.tolist(),test=te.tolist(),inner=inner))
    assert sorted(i for f in splits for i in f['test'])==list(range(len(rows)))
    save(out/'splits.json',splits)
    summary=[]
    for f in splits:
        for name,ix in [('development',f['development']),('test',f['test'])]+[(f"inner{j['inner']}_{name}",j[name]) for j in f['inner'] for name in ['train','validation']]:
            summary.append(dict(fold=f['fold'],group=name,subjects=sorted(set(groups[ix].tolist())),people=len(set(groups[ix])),
                                windows=len(ix),low=int(sum(labels[ix]==0)),high=int(sum(labels[ix]==1))))
    csvsave(out/'split_counts.csv',summary); save(out/'split_counts.json',summary)


class Dataset:
    def __init__(self,out):
        self.out=out
        self.master=read(out/'master_windows.json')
        self.rows=[r for r in self.master if r['common_valid']]
        self.cache=np.array([r['cache_index'] for r in self.rows])
        self.images=np.load(out/'images_uint8.npy',mmap_mode='r')
        a=np.load(out/'camera_arrays.npz')
        self.geometry=a['geometry'][self.cache]
        self.image_valid=a['image_valid'][self.cache]
        self.y=np.array([r['label'] for r in self.rows]); self.groups=np.array([r['subject'] for r in self.rows])

    def fit_normalizer(self,train,model):
        n=25 if model.endswith('5') else 150
        if model.startswith('I'):
            total=total2=cnt=0.
            for ix in np.array_split(np.asarray(train),max(1,int(np.ceil(len(train)/16)))):
                z=self.images[self.cache[ix],-n:].astype(np.float64)/255
                mask=self.image_valid[ix,-n:]
                z=z[mask]
                total+=z.sum();total2+=np.square(z).sum();cnt+=z.size
            mean=total/cnt; std=max(np.sqrt(max(total2/cnt-mean*mean,0)),1e-6)
            return dict(mean=float(mean),std=float(std),fit_subjects=sorted(set(self.groups[train].tolist())))
        z=self.geometry[train,-n:]
        return dict(mean=np.nanmean(z,axis=(0,1)).tolist(),std=np.maximum(np.nanstd(z,axis=(0,1)),1e-6).tolist(),
                    fit_subjects=sorted(set(self.groups[train].tolist())))

    def batch(self,ix,model,norm):
        import torch
        n=25 if model.endswith('5') else 150
        if model.startswith('I'):
            x=self.images[self.cache[ix],-n:].astype(np.float32)/255
            mask=self.image_valid[ix,-n:]
            x=(x-norm['mean'])/norm['std'];x[~mask]=0
            return torch.from_numpy(x[:,:,None]),torch.from_numpy((~mask).astype(np.float32))
        raw=self.geometry[ix,-n:];mask=~np.isfinite(raw)
        mean=np.asarray(norm['mean'],np.float32);std=np.asarray(norm['std'],np.float32)
        x=(np.where(mask,mean,raw)-mean)/std
        return torch.from_numpy(np.concatenate([x,mask.astype(np.float32)],axis=-1)),None

    def statistics(self):
        # Per-window descriptive EAR statistics, not validated blink/PERCLOS measures.
        x=self.geometry
        values=[]; names=[]
        for j,eye in enumerate(['left','right']):
            z=x[:,:,j]
            for name,fn in [('mean',np.nanmean),('std',np.nanstd),('min',np.nanmin),('max',np.nanmax),
                            ('q10',lambda a,axis:np.nanquantile(a,.1,axis=axis)),('q50',np.nanmedian),
                            ('q90',lambda a,axis:np.nanquantile(a,.9,axis=axis))]:
                values.append(fn(z,axis=1));names.append(eye+'_'+name)
            values.append(np.mean(~np.isfinite(z),axis=1));names.append(eye+'_missing_fraction')
        return np.stack(values,axis=1),names
