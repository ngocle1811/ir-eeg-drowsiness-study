"""Causal geometry extraction; all new artifacts stay in sequence_extension."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyedflib

from common import ROOT, OUT, CFG, save_csv, save_json, nearest_indices
from prepare import eeg_features
from plot_feature_timeline import ratio

DEST = OUT / 'sequence_extension'
SCFG = json.loads((ROOT / 'sequence_config.json').read_text(encoding='utf-8'))
FEATURES = SCFG['camera_features']
MEASURED = ['ear_left', 'ear_right', 'mar']
POSE = ['pitch', 'yaw', 'roll']
MODEL_3D = np.array([[0,0,0], [0,330,65], [-225,-170,135],
                     [225,-170,135], [-150,150,125], [150,150,125]], dtype=float)
ANCHORS = [30,8,36,45,48,54]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def preserve_baseline():
    """Never update this snapshot during later stages."""
    DEST.mkdir(exist_ok=True)
    path = DEST / 'original_artifact_hashes.json'
    if not path.exists():
        files = [p for folder in (OUT, ROOT/'reports') for p in folder.rglob('*')
                 if p.is_file() and DEST not in p.parents]
        files += [p for p in ROOT.glob('*.py') if not p.name.startswith('sequence')] + [ROOT/'config.json', ROOT/'requirements-lock.txt']
        save_json(path, {str(p.relative_to(ROOT)): sha(p) for p in files})


def calibration():
    f = cv2.FileStorage(str(ROOT/CFG['data_root']/'kinect-intrinsics.yaml'), cv2.FILE_STORAGE_READ)
    camera = f.getNode('intrinsics').mat().astype(float)
    k = f.getNode('k').mat().ravel(); p = f.getNode('p').mat().ravel()
    f.release()
    return camera, np.array([k[0], k[1], p[0], p[1], k[2]])


def pose(points, camera, distortion):
    try:
        ok, r, t = cv2.solvePnP(MODEL_3D, points[ANCHORS], camera, distortion,
                              flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or not np.isfinite(r).all() or not np.isfinite(t).all() or t[2,0] <= 0:
            return [None]*3, None, 'pnp_failure_or_behind_camera'
        angles = cv2.RQDecomp3x3(cv2.Rodrigues(r)[0])[0]
        proj = cv2.projectPoints(MODEL_3D, r, t, camera, distortion)[0].reshape(-1,2)
        error = float(np.sqrt(np.mean(np.sum((proj-points[ANCHORS])**2, axis=1))))
        if not np.isfinite(angles).all() or error > 5 or max(abs(a) for a in angles) > 85:
            return [None]*3, error, 'display_guard'
        return list(map(float, angles)), error, 'ok_approximate'
    except cv2.error:
        return [None]*3, None, 'opencv_error'


def geometry(points):
    """Zero-based iBUG 68 indices; each result checked independently."""
    return [ratio(points, [(43,47),(44,46)], (42,45)),
            ratio(points, [(37,41),(38,40)], (36,39)),
            ratio(points, [(61,67),(62,66),(63,65)], (60,64))]


def past_indices(ts, targets):
    return np.searchsorted(ts, targets, side='right')-1


def extract_camera(session):
    ts = np.loadtxt(ROOT/session['timestamp'])[:,-1]/1000
    shapes = np.loadtxt(ROOT/session['landmarks']).reshape(-1,68,2)
    if len(ts) != len(shapes) or not np.all(np.diff(ts)>0):
        raise ValueError('Non-monotone or inconsistent frame mapping')
    if len(ts) != session['decoded_frames']:
        raise ValueError('Mapping differs from original full video decode')
    camera, distortion = calibration()
    # Integer ticks avoid floating point drift. Right edge includes current time.
    ticks = np.arange(1, int(np.floor(ts[-1]*SCFG['sampling_hz']+1e-8))+1)
    targets = ticks / SCFG['sampling_hz']
    indices = past_indices(ts, targets)
    rows = []
    for tick, target, i in zip(ticks, targets, indices):
        actual = float(ts[i]) if i>=0 else None
        age = float(target-actual) if actual is not None else None
        valid_time = i>=0 and age <= SCFG['max_frame_age_seconds']+1e-9
        r = dict(key=session['key'], tick=int(tick), t=float(target), measured_t=actual,
                 frame_index=int(i) if i>=0 else None, frame_age_s=age,
                 valid_time=bool(valid_time), valid=False, reason='timestamp_gap',
                 **{k:None for k in MEASURED+POSE}, pose_reprojection_px=None,
                 pose_reason='no_valid_frame')
        if valid_time:
            pts=shapes[i]
            # 512x424 comes from DROZY README and is checked again on overlay images.
            finite=np.isfinite(pts).all()
            in_frame=finite and np.all((pts[:,0]>=0)&(pts[:,0]<512)&(pts[:,1]>=0)&(pts[:,1]<424))
            if in_frame:
                values=geometry(pts)
                # Broad, fixed geometry guards; not event thresholds or validated confidence.
                values=[v if v is not None and 0<=v<=1.5 else None for v in values]
                r.update(zip(MEASURED,values)); r['valid']=all(v is not None for v in values)
                r['reason']='ok' if r['valid'] else 'degenerate_or_ratio_guard'
                angles,error,status=pose(pts,camera,distortion)
                r.update(zip(POSE,angles)); r['pose_reprojection_px']=error; r['pose_reason']=status
            else:
                r['reason']='nonfinite_or_outside_image'
        rows.append(r)
    return rows, ts, shapes


def extract_eeg(session, duration):
    offset=session['sync_offset_ms']/1000
    sync=np.load(OUT/f"sync_{session['key']}.npz")
    if abs(float(sync['offset_seconds'])-offset)>1e-9:
        raise ValueError('Sync cache offset mismatch')
    # Recheck stored offset against actual Cam-Sync transitions, not MP4 time.
    with pyedflib.EdfReader(str(ROOT/session['eeg'])) as f:
        labels=f.getSignalLabels()
        fs=f.getSampleFrequency(labels.index('Fz'))
        if any(f.getSampleFrequency(labels.index(ch))!=fs for ch in CFG['eeg_channels']):
            raise ValueError('EEG channel sample rates differ')
        sig=np.stack([f.readSignal(labels.index(ch)) for ch in CFG['eeg_channels']])
        cs=f.readSignal(labels.index('Cam-Sync')); cfs=f.getSampleFrequency(labels.index('Cam-Sync'))
        unit=f.getPhysicalDimension(labels.index('Fz'))
    edges=(np.flatnonzero(np.diff(cs>0)!=0)+1)/cfs
    ts=sync['video_seconds']; delta=edges[nearest_indices(edges,ts)]-ts
    if abs(float(np.median(delta))-offset)>1e-9:
        raise ValueError('Actual Cam-Sync offset differs from stored offset')
    rows=[]; vectors=[]
    for start in np.arange(0, duration-5+1e-8, 5):
        lo=int(round((start+offset)*fs)); hi=lo+int(round(5*fs))
        valid=lo>=0 and hi<=sig.shape[-1]
        reason='ok' if valid else 'eeg_boundary'
        ef=None
        if valid:
            segment=sig[:,lo:hi]
            valid=bool(np.isfinite(segment).all() and np.all(np.std(segment,axis=1)>1e-9))
            reason='ok' if valid else 'nonfinite_or_flat_eeg'
            if valid: ef=eeg_features(segment,fs)
        rows.append(dict(key=session['key'],start=float(start),end=float(start+5),
                         eeg_start_s=float(start+offset),eeg_end_s=float(start+5+offset),
                         sample_start=lo,sample_end=hi,valid=bool(valid),reason=reason,
                         theta=float(100*np.exp(ef[1])) if valid else None,
                         alpha=float(100*np.exp(ef[2])) if valid else None,
                         physical_unit=unit))
        vectors.append(ef if valid else np.full(25,np.nan,dtype='float32'))
    return rows,np.array(vectors,dtype='float32'),dict(offset_s=offset,fs=fs,
        recomputed_offset_s=float(np.median(delta)),p95_abs_residual_s=float(np.quantile(abs(delta),.95)),
        max_sample_rounding_error_s=float(max(abs(r['sample_start']/fs-r['eeg_start_s']) for r in rows)))


def longest_run(mask):
    best=run=0
    for v in mask:
        run=run+1 if v else 0; best=max(best,run)
    return best


def audit_legacy():
    folder=OUT/'feature_timeline'
    required=[ROOT/'plot_feature_timeline.py',folder/'features.json',folder/'camera_features.csv',folder/'eeg_features.csv']
    result={'exists':{str(p.relative_to(ROOT)):p.exists() for p in required}}
    payload=json.loads((folder/'features.json').read_text(encoding='utf-8'))
    s=next(s for s in json.loads((OUT/'sessions.json').read_text()) if s['key']==payload['meta']['session'])
    shapes=np.loadtxt(ROOT/s['landmarks']).reshape(-1,68,2)
    camera,distortion=calibration(); diffs=[]; pdiffs=[]
    for r in payload['camera']:
        if r['valid']:
            vals=geometry(shapes[r['frame_index']])
            diffs.extend(abs(v-r[k]) for k,v in zip(MEASURED,vals) if v is not None and r[k] is not None)
            angles,_,_=pose(shapes[r['frame_index']],camera,distortion)
            pdiffs.extend(abs(v-r[k]) for k,v in zip(POSE,angles) if v is not None and r[k] is not None)
    import csv
    cr=list(csv.DictReader((folder/'camera_features.csv').open(encoding='utf-8-sig')))
    er=list(csv.DictReader((folder/'eeg_features.csv').open(encoding='utf-8-sig')))
    csv_match=all((cr[i][k]=='' if v is None else cr[i][k]==str(v)) for i,r in enumerate(payload['camera']) for k,v in r.items())
    eeg,_,_=extract_eeg(s,payload['meta']['duration_s'])
    e_diffs=[]
    for r in payload['eeg']:
        z=next(v for v in eeg if v['start']==r['start'])
        e_diffs += [abs(z[k]-r[k]) for k in ('theta','alpha')]
    result.update(session=s['key'],camera_rows=len(cr),eeg_rows=len(er),
        camera_formula_max_abs_diff=max(diffs),pose_recompute_max_abs_diff=max(pdiffs),
        eeg_recompute_max_percentage_point_diff=max(e_diffs),camera_csv_json_equal=csv_match,
        eeg_csv_json_equal=all(er[i][k]==str(v) for i,r in enumerate(payload['eeg']) for k,v in r.items()),
        selected_future_frames=sum(r['measured_t']>r['t']+1e-9 for r in payload['camera'] if r['valid']),
        findings=['Correct automatic 68-point source, EAR/MAR formula and existing Cam-Sync offset',
                  'Nearest-frame sampling can use future image; replaced with latest-past sampling in new experiment',
                  'valid describes time matching, not per-feature confidence; new masks added',
                  'Pose guards are display guards only, not validated head-angle accuracy',
                  'Legacy export has no standalone offline viewer; new viewer embeds exported data'])
    save_json(DEST/'legacy_audit.json',result)
    return result


def overlays(session, rows, ts, shapes, out):
    out.mkdir(parents=True,exist_ok=True)
    good=[r for r in rows if r['valid']]
    chosen=[('normal',min(good,key=lambda r:abs(r['ear_left']-np.median([x['ear_left'] for x in good])))),
            ('eye_min',min(good,key=lambda r:r['ear_left'])),
            ('eye_max',max(good,key=lambda r:r['ear_left'])),
            ('mouth_max',max(good,key=lambda r:r['mar']))]
    bad=next((r for r in rows if not r['valid_time']),None)
    if bad is not None: chosen.append(('missing_previous_context',bad))
    records=[]
    for kind,r in chosen:
        i=r['frame_index']
        if i is None: continue
        cap=cv2.VideoCapture(str(ROOT/session['video'])); cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,img=cap.read(); cap.release()
        if not ok or img.shape[:2]!=(424,512): raise ValueError('Overlay decode/size failed')
        for j,(x,y) in enumerate(shapes[i]):
            if not np.isfinite([x,y]).all(): continue
            color=(0,255,0) if j in range(36,48) else (0,180,255) if j in range(60,68) else (180,100,80)
            cv2.circle(img,(round(x),round(y)),1,color,-1)
            if j in range(36,48) or j in range(60,68) or j in ANCHORS:
                cv2.putText(img,str(j),(round(x),round(y)),cv2.FONT_HERSHEY_SIMPLEX,.22,color,1)
        text=f"{session['key']} {kind} request={r['t']:.2f}s actual={ts[i]:.3f}s"
        cv2.rectangle(img,(0,0),(512,24),(0,0,0),-1)
        cv2.putText(img,text,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.34,(255,255,255),1)
        path=out/f'{kind}.png'; cv2.imwrite(str(path),img)
        records.append(dict(kind=kind,image=str(path.relative_to(DEST)),**r,
            note='Previous frame is context only; no image exists at requested time' if not r['valid_time'] else 'Actual chosen frame'))
    save_json(out/'index.json',records)


def extract(session):
    out=DEST/'sessions'/session['key']; out.mkdir(parents=True,exist_ok=True)
    rows,ts,shapes=extract_camera(session)
    eeg,ev,sync=extract_eeg(session,float(ts[-1]))
    save_csv(out/'camera_features.csv',rows); save_csv(out/'eeg_features.csv',eeg)
    save_json(out/'features.json',dict(meta=dict(session=session['key'],kss=session['kss'],label=session['label'],
        duration_s=float(ts[-1]),camera_source=session['landmarks'],eeg_source=session['eeg'],
        sampling_hz=SCFG['sampling_hz'],time_rule='latest frame at or before requested timestamp',
        pose_use=SCFG['pose_use'],sync=sync),camera=rows,eeg=eeg))
    np.save(out/'eeg_5s_vectors.npy',ev)
    audit=dict(key=session['key'],subject=session['subject'],kss=session['kss'],label=session['label'],
        sampled_points=len(rows),valid_geometry=sum(r['valid'] for r in rows),
        missing_time=sum(not r['valid_time'] for r in rows),valid_pose=sum(r['pitch'] is not None for r in rows),
        longest_missing_geometry_s=longest_run([not r['valid'] for r in rows])/SCFG['sampling_hz'],
        geometry_coverage=float(np.mean([r['valid'] for r in rows])),
        pose_coverage=float(np.mean([r['pitch'] is not None for r in rows])),sync=sync,
        source_hashes={k:sha(ROOT/session[k]) for k in ('timestamp','landmarks','eeg','video')})
    save_json(out/'audit.json',audit)
    return rows,eeg,ev,ts,shapes,audit


def build_sequences():
    sessions=[s for s in json.loads((OUT/'sessions.json').read_text()) if s['usable']]
    arrays=[]; eeg_vectors=[]; meta=[]; rejected=[]; summaries=[]
    for s in sessions:
        out=DEST/'sessions'/s['key']
        payload=json.loads((out/'features.json').read_text(encoding='utf-8'))
        rows=payload['camera']; ev=np.load(out/'eeg_5s_vectors.npy')
        summaries.append(json.loads((out/'audit.json').read_text()))
        n=SCFG['window_seconds']*SCFG['sampling_hz']
        for a in np.arange(0,payload['meta']['duration_s']-SCFG['window_seconds']+1e-8,SCFG['stride_seconds']):
            first=int(round(a*SCFG['sampling_hz'])); part=rows[first:first+n]
            x=np.array([[r[k] if r[k] is not None else np.nan for k in FEATURES] for r in part],dtype='float32')
            valid=np.isfinite(x); reasons=[]
            if x.shape!=(n,len(FEATURES)): reasons.append('incomplete_camera_history')
            elif np.any(valid.mean(0)<SCFG['minimum_feature_fraction']): reasons.append('camera_coverage_below_90pct')
            elif max(longest_run(~valid[:,j]) for j in range(len(FEATURES)))/SCFG['sampling_hz']>SCFG['maximum_missing_run_seconds']:
                reasons.append('camera_missing_run_over_1s')
            e=ev[int(a/5):int(a/5)+6]
            if e.shape!=(6,25) or not np.isfinite(e).all(): reasons.append('incomplete_six_eeg_blocks')
            record=dict(key=s['key'],subject=s['subject'],session=s['session'],kss=s['kss'],label=s['label'],
                start_s=float(a),end_s=float(a+SCFG['window_seconds']),
                valid_fraction=float(valid.mean()),missing_points=int((~valid).any(1).sum()))
            if reasons: rejected.append(dict(**record,reason=';'.join(reasons))); continue
            assert part[0]['tick']==first+1 and part[-1]['tick']==first+n
            assert all(r['measured_t'] is None or r['measured_t']<=r['t']+1e-9 for r in part)
            assert all(r['measured_t'] is None or r['measured_t']<=record['end_s']+1e-9 for r in part)
            arrays.append(x); eeg_vectors.append(e.mean(0)); meta.append(dict(index=len(meta),**record))
    np.savez_compressed(DEST/'sequences.npz',camera=np.stack(arrays),eeg=np.stack(eeg_vectors),
        labels=np.array([r['label'] for r in meta]),subjects=np.array([r['subject'] for r in meta]),
        config_sha256=sha(ROOT/'sequence_config.json'))
    save_json(DEST/'windows.json',meta); save_csv(DEST/'windows.csv',meta)
    save_csv(DEST/'rejected_windows.csv',rejected); save_json(DEST/'rejected_windows.json',rejected)
    save_csv(DEST/'session_quality.csv',[{k:v for k,v in r.items() if k not in ('sync','source_hashes')} for r in summaries])
    excluded=[dict(key=s['key'],status=s['status'],kss=s['kss'],label=s['label'],
        reason='missing_files' if not s['video'] else ';'.join(([s['status']] if s['status']!='ok' else [])+(['excluded_kss'] if s['label']<0 else [])))
        for s in json.loads((OUT/'sessions.json').read_text()) if not s['usable']]
    save_csv(DEST/'excluded_sessions.csv',excluded)
    summary=dict(sessions=len(summaries),subjects=len(set(r['subject'] for r in meta)),
        kept_windows=len(meta),rejected_windows=len(rejected),
        low_windows=sum(r['label']==0 for r in meta),high_windows=sum(r['label']==1 for r in meta),
        geometry_valid=sum(r['valid_geometry'] for r in summaries),sampled_points=sum(r['sampled_points'] for r in summaries),
        valid_pose=sum(r['valid_pose'] for r in summaries),excluded_sessions=excluded,
        shape=list(np.stack(arrays).shape),feature_names=FEATURES,
        rule='No overlap; full 30s history; >=90% valid each feature; no missing run >1s; six valid aligned EEG blocks')
    save_json(DEST/'prepare_summary.json',summary); print(summary,flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['pilot','all','build'])
    args=parser.parse_args(); preserve_baseline()
    # Freeze before accessing any new final-test predictions.
    cfgpath=DEST/'frozen_config.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=SCFG: raise ValueError('Use new output directory for changed config')
    save_json(cfgpath,SCFG)
    if args.stage=='pilot':
        audit_legacy()
        s=next(s for s in json.loads((OUT/'sessions.json').read_text()) if s['key']=='1-1')
        rows,eeg,ev,ts,shapes,audit=extract(s)
        overlays(s,rows,ts,shapes,DEST/'pilot_overlays')
        print(json.dumps(audit,ensure_ascii=False),flush=True)
    elif args.stage=='all':
        gate=DEST/'pilot_review.json'
        if not gate.exists() or not json.loads(gate.read_text())['geometry_accepted']:
            raise RuntimeError('Review real pilot overlays before expanding')
        for s in json.loads((OUT/'sessions.json').read_text()):
            if s['usable']:
                result=extract(s)
                # Per-session extreme and gap samples support coverage claims.
                rows,_,_,ts,shapes,audit=result
                overlays(s,rows,ts,shapes,DEST/'overlays'/s['key'])
                print(s['key'],'coverage',round(audit['geometry_coverage'],4),flush=True)
        build_sequences()
    else: build_sequences()


if __name__=='__main__': main()
