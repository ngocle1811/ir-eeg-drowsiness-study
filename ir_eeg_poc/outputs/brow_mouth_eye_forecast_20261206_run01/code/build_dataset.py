"""Reuse observed face traces and past-only EEG; rebuild the +30s PVT target.

No training, pickle loading, raw face extraction, or label imputation.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
V2 = ROOT / 'outputs/fullface_eeg_distill_v2_20261126_run01'
V3 = ROOT / 'outputs/v3_2_pc_first_20261128'
RUN01 = ROOT / 'outputs/camera_eeg_target_study_20261125_run01'
NAMES = ['brow_std','brow_p95_minus_median','mar_p95','yawn_fraction',
         'closed_fraction','p_closed_mean','closure_episodes_per_minute',
         'closure_duration_mean','closure_duration_p90','long_closure_fraction']


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def ema(values, valid):
    out = np.full(len(values), np.nan)
    prev = np.nan
    for i, x in enumerate(values):
        if valid[i] and np.isfinite(x):
            prev = x if not np.isfinite(prev) else .5*x+.5*prev
            out[i] = prev
    return out


def face_series(trace):
    t = trace['source_s'].astype(float)
    assert np.all(np.diff(t) > 0)
    ok = ((trace['status_code'] == 0) & trace['mouth_ok'] &
          np.isfinite(trace['brow_eye_norm']) & np.isfinite(trace['mar_inner']))
    return {'t':t, 'valid':ok,
            'brow':ema(trace['brow_eye_norm'], ok),
            'mar':ema(trace['mar_inner'], ok)}


def eye_series(cache):
    t = np.asarray(cache['t'], dtype=float)
    p = np.asarray(cache['p_pair'], dtype=float)
    ok = np.asarray(cache['valid'], dtype=bool) & np.isfinite(p)
    assert np.all(np.diff(t) > 0)
    assert np.all((p[ok] >= 0) & (p[ok] <= 1))
    closed = np.zeros(len(t), bool)
    state = False
    smooth = np.nan
    for i in range(len(t)):
        if not ok[i] or (i and t[i]-t[i-1] > .6):
            state = False
            smooth = np.nan
        if ok[i]:
            smooth = p[i] if not np.isfinite(smooth) else .5*p[i]+.5*smooth
            state = smooth > (.4 if state else .6)
            closed[i] = state
    return {'t':t,'p':p,'valid':ok,'closed':closed}


def coverage(t, valid, a, b, max_support):
    m = (t >= a) & (t < b)
    ts = t[m]
    if not len(ts):
        return 0.
    # End support never uses an observation after b. Unobserved gaps are not filled.
    dt = np.minimum(np.diff(np.r_[ts, b]), max_support)
    return float(np.sum(dt[valid[m]])/(b-a))


def summaries(face, eye, a, b, baseline):
    fm = (face['t'] >= a) & (face['t'] < b) & face['valid']
    f = np.full(4, np.nan)
    if fm.any():
        brow, mar = face['brow'][fm], face['mar'][fm]
        f = np.array([np.std(brow),np.percentile(brow,95)-np.median(brow),
                      np.percentile(mar,95),np.mean(mar > baseline+.15)])
    em = (eye['t'] >= a) & (eye['t'] < b)
    et, p, valid, closed = (eye[k][em] for k in ('t','p','valid','closed'))
    e = np.full(6, np.nan)
    if len(et) and valid.any():
        dt = np.minimum(np.diff(np.r_[et,b]), .25)
        observed = dt[valid].sum()
        if observed > 0:
            episodes = []
            current = 0.
            for i in range(len(et)):
                if i and et[i]-et[i-1] > .6 and current:
                    episodes.append(current)
                    current = 0.
                if valid[i] and closed[i]:
                    current += dt[i]
                elif current:
                    episodes.append(current)
                    current = 0.
            if current:
                episodes.append(current)
            durations = np.asarray(episodes)
            e = np.array([np.sum(dt[valid & closed])/observed,
                          np.sum(dt[valid]*p[valid])/observed,
                          len(durations)*60/(b-a),
                          np.mean(durations) if len(durations) else 0.,
                          np.percentile(durations,90) if len(durations) else 0.,
                          durations[durations > .5].sum()/observed])
    return np.r_[f,e]


def features(face, eye, t):
    bm = (face['t'] < 60) & face['valid']
    if not bm.any():
        return None
    baseline = float(np.median(face['mar'][bm]))
    global_x = summaries(face, eye, t-60, t, baseline)
    sequence = np.stack([summaries(face,eye,a,a+2,baseline) for a in np.arange(t-60,t,2)])
    return global_x, sequence


def prepare(inventory=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rt_path = RUN01/'s0_dev_rt_events.csv'
    rt_all = rows(rt_path)
    rt_map = {}
    for r in rt_all:
        if int(r['subject']) == 1:
            raise ValueError('Unexpected Person1 in development event source')
        rt_map.setdefault(r['key'], []).append([float(r['stim_s']),float(r['resp_s']),float(r['local_rt'])])
    rt_map = {k:np.asarray(v) for k,v in rt_map.items()}
    sync = {r['key']:r for r in rows(RUN01/'sync_audit.csv')}
    source_eeg = V2/'p3_eeg_teacher/drozy_m1a_eeg_psg_v2.npz'
    eeg = np.load(source_eeg,allow_pickle=False)
    ids = eeg['fc_sample_ids'].astype(str)
    eeg_map = {}
    for i, sample_id in enumerate(ids):
        key, interval = sample_id.removeprefix('M1a_forecast_').split('_m')
        t = int(interval.split('_')[0])
        eeg_map[(key,t)] = i
    old_manifest = {r['sample_id']:r for r in rows(V3/'v2_ref_snapshot/sample_manifest_v2.csv')}
    for i, sample_id in enumerate(ids):
        row = old_manifest[sample_id]
        key,t = next((k for k,v in eeg_map.items() if v == i))
        assert float(row['input_end_s']) == t
        assert float(row['input_start_s']) == t-30
        assert row['eligible_joint_eeg_mode0'] == 'True'
    keys = sorted({k for k,t in eeg_map}, key=lambda x:tuple(map(int,x.split('-'))))
    all_records, excluded, values = [], [], []
    source_hashes = {}
    missing_eye_keys = []
    causal_checks = []
    for key in keys:
        subject = int(key.split('-')[0])
        assert 2 <= subject <= 14
        trace_path = V2/'p1_fullface/traces'/f'{key}.npz'
        trace = dict(np.load(trace_path,allow_pickle=False))
        face = face_series(trace)
        source_hashes[str(trace_path)] = sha(trace_path)
        epath = OUT/'eye_cache'/f'{key}.npz'
        if epath.exists():
            edict = dict(np.load(epath,allow_pickle=False))
            eye = eye_series(edict)
            source_hashes[str(epath)] = sha(epath)
        else:
            missing_eye_keys.append(key)
            if not inventory:
                continue
            # Inventory only: never export legacy probabilities as new ResNet features.
            eye = eye_series({'t':trace['source_s'], 'p_pair':trace['p_closed_pair'],
                              'valid':trace['status_code']==0})
        events = rt_map[key]
        for t in range(60,541,60):
            record = {'key':key,'subject':subject,'t':t,'input_start':t-60,'input_end':t,
                      'label_start':t+30,'label_end':t+60}
            reason = []
            sy = sync[key]
            if not (sy['cam_ok']=='True' and float(sy['resp_p95_ms'])<=30 and float(sy['resp_uniq'])>=.95):
                reason.append('sync')
            if (key,t) not in eeg_map:
                reason.append('missing_cached_past_EEG')
            label_mask = ((events[:,0]>=t+30)&(events[:,1]<t+60)&(events[:,2]>=.1))
            future_rt = events[label_mask,2]
            if len(future_rt)<3:
                reason.append('fewer_than3_future_responses')
            record['n_label_responses'] = len(future_rt)
            if len(future_rt):
                record['mean_future_rt_s'] = float(future_rt.mean())
                record['y'] = int(future_rt.mean() >= .450)
            for a,b in [(t-60,t-30),(t-30,t)]:
                cv = coverage(face['t'],face['valid'],a,b,.1)
                record[f'camera_coverage_{a}_{b}'] = cv
                if cv < .8:
                    reason.append('camera_coverage')
                ev = coverage(eye['t'],eye['valid'],a,b,.25)
                record[f'eye_coverage_{a}_{b}'] = ev
                if not inventory and ev < .8:
                    reason.append('eye_coverage')
            past_mask = ((events[:,0]>=t-60)&(events[:,1]<t)&(events[:,2]>=.1))
            pr = events[past_mask,2]
            if len(pr)<3:
                reason.append('fewer_than3_past_responses')
            output = features(face,eye,t)
            if output is None or not np.isfinite(output[0]).all():
                reason.append('missing_features')
            if reason:
                excluded.append(dict(record,reasons=sorted(set(reason))))
                continue
            x,xseq = output
            past_pvt = np.array([pr.mean(),np.mean(pr>=.5),pr.std(),np.log1p(len(pr))])
            record['sample_id'] = f'F30_{key}_t{t:03d}'
            record['past_pvt_max_response_s'] = float(events[past_mask,1].max())
            assert record['past_pvt_max_response_s'] < t
            idx = eeg_map[(key,t)]
            raw_eeg = eeg['fc_eeg_m0'][idx].astype(float)
            assert np.isfinite(raw_eeg).all()
            all_records.append(record)
            values.append((x,xseq,past_pvt,raw_eeg))
            # Direct replay after deleting every observation at/after prediction time.
            if t in (60,300,540):
                fc = {k:v[face['t']<t] for k,v in face.items()}
                ec = {k:v[eye['t']<t] for k,v in eye.items()}
                cut = features(fc,ec,t)
                assert np.allclose(x,cut[0],atol=0,rtol=0,equal_nan=True)
                assert np.allclose(xseq,cut[1],atol=0,rtol=0,equal_nan=True)
                causal_checks.append(record['sample_id'])
    if missing_eye_keys and not inventory:
        raise RuntimeError(f'Eye extraction pending for {missing_eye_keys}')
    counts = Counter(r['subject'] for r in all_records)
    summary = {'inventory_only':inventory,'candidate_cached_EEG_windows':len(eeg_map),
               'n':len(all_records),'positive':sum(r['y'] for r in all_records),
               'subjects':dict(sorted(counts.items())),
               'per_subject':{str(s):{'n':counts[s],'positive':sum(r['y'] for r in all_records if r['subject']==s)} for s in sorted(counts)},
               'missing_eye_cache':missing_eye_keys,'excluded':excluded,
               'causal_truncation_checks':causal_checks}
    if inventory:
        dump(OUT/'inventory.json',summary)
        print(json.dumps({k:v for k,v in summary.items() if k!='excluded'},ensure_ascii=False))
        return
    assert len(counts)==13 and all(s!=1 for s in counts)
    X = np.stack([v[0] for v in values]).astype(np.float32)
    Xseq = np.stack([v[1] for v in values]).astype(np.float32)
    np.savez_compressed(OUT/'dataset.npz',X0=X[:,:4],X1=X,Xseq=Xseq,
        PVT=np.stack([v[2] for v in values]),EEG=np.stack([v[3] for v in values]),
        y=np.array([r['y'] for r in all_records]),subjects=np.array([r['subject'] for r in all_records]),
        keys=np.array([r['key'] for r in all_records]),sample_ids=np.array([r['sample_id'] for r in all_records]),
        t=np.array([r['t'] for r in all_records]),feature_names=np.array(NAMES))
    dump(OUT/'sample_manifest.json',all_records)
    dump(OUT/'dataset_checks.json',summary)
    source_hashes[str(source_eeg)] = sha(source_eeg)
    source_hashes[str(rt_path)] = sha(rt_path)
    source_hashes[str(Path(__file__))] = sha(__file__)
    dump(OUT/'dataset_sources.json',source_hashes)
    split_path = V3/'v2_ref_snapshot/split_manifest_v2.json'
    (OUT/'split.json').write_bytes(split_path.read_bytes())
    dump(OUT/'dataset_signature.json',{'dataset_sha256':sha(OUT/'dataset.npz'),
         'split_sha256':sha(OUT/'split.json'),'nan_sequence_values':int(np.isnan(Xseq).sum()),
         'static_features_finite':bool(np.isfinite(X).all()),
         'new_eye_reader':'ResNet18 IR96 frozen MRL checkpoint',
         'EEG_input':'cached one-way filtered spectral features from [t-30,t), no stored old labels used',
         'geometry_source':'existing v2 YuNet/PFLD traces; same group semantics, not an exact Phong replay',
         'sequence_note':'same signal groups in 30 two-second summaries; R2 changes temporal representation and architecture',
         'task':'past60s camera -> meanRT>=450ms in [t+30,t+60), >=3 completed responses',
         'scope':'development LOPO, not independent new-person confirmation or onset forecast'})
    print(json.dumps({'n':len(all_records),'positive':summary['positive'],'subjects':list(counts),
                      'nan_seq':int(np.isnan(Xseq).sum()),'sha':sha(OUT/'dataset.npz')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inventory',action='store_true')
    prepare(parser.parse_args().inventory)
