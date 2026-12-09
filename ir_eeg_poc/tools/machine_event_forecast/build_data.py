from core import *
from collections import Counter

def main():
    RUN.mkdir(parents=True,exist_ok=True)
    write(RUN/'status.json',{'state':'running','phase':'building causal features','human_labels_created':0})
    waves,offsets,wave_audit=load_waves()
    sync_path=ROOT/'outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv'
    sync={r['key']:r for r in csvrows(sync_path)}
    sources=wave_audit['sources']+[str(sync_path),str(PLAN/'assisted_review/proposals.json'),
        str(ROOT/'outputs/v3_2_pc_first_20261128/v2_ref_snapshot/code/p3_extract_eeg_psg.py'),
        str(RUN/'protocol.json')]
    for name in ('assisted_event_review_20261207','blind_event_review_20261207'):
        sources += [str(p) for p in (ROOT/'outputs'/name).glob('round_*/history.sqlite3')]
    rows=[]; events=[]; sessions=[]; camera=[]; eeg=[]; eog=[]; checks=[]
    for path in sorted((OLD/'p1_fullface/traces').glob('*.npz')):
        key=path.stem
        if int(key.split('-')[0]) not in range(2,15):
            continue
        sources.append(str(path))
        with np.load(path,allow_pickle=False) as z:
            tr={k:z[k] for k in ('source_s','frame_index','status_code','p_closed_pair','p_closed_36','p_closed_42','stride')}
        es=events_from_trace(key,tr); events.extend(es)
        clean=blocks(tr)
        spans=[(float(tr['source_s'][b[0]]),float(tr['source_s'][b[-1]])) for b in clean]
        s=dict(session=key,subject=int(key.split('-')[0]),raw_span_s=float(tr['source_s'][-1]-tr['source_s'][0]),
            machine_candidates=len(es),complete_long_events=sum(e['complete'] and e['duration_s']>=1-1e-9 for e in es),
            camera_input_grid=0,joint_input_grid=0,skip_reason=None)
        if key not in waves or sync[key]['cam_ok']!='True':
            s['skip_reason']='no_usable_wave_cache_or_camera_sync'
        for t in range(10,int(np.floor(tr['source_s'][-1]))+1):
            c=eye_features(tr,float(t))
            if c is None:
                continue
            s['camera_input_grid']+=1
            if s['skip_reason']:
                continue
            end=int(np.floor((t+offsets[key])*128)); start=end-1280
            wave=waves[key]
            if start<0 or end>wave.shape[1]:
                continue
            x=wave[:,start:end]
            if x.shape!=(7,1280) or not np.isfinite(x).all():
                continue
            s['joint_input_grid']+=1
            future=any(a<=t and b>=t+11.2 for a,b in spans)
            rows.append(dict(session=key,subject=s['subject'],t_s=float(t),future_observed=future,
                eeg_start_index=start,eeg_end_exclusive=end,offset_s=offsets[key]))
            camera.append(c); eeg.append(signal_features(x[:5])); eog.append(signal_features(x[5:],False))
            if len(checks)<20 or (t==300 and not any(q['session']==key for q in checks)):
                prefix={k:(v[:np.searchsorted(tr['source_s'],t)] if np.ndim(v)==1 else v) for k,v in tr.items()}
                assert np.array_equal(c,eye_features(prefix,float(t)))
                assert (end-1)/128-offsets[key] < t
                checks.append(dict(session=key,t_s=t,prefix_equal=True,last_wave_source_s=(end-1)/128-offsets[key]))
        sessions.append(s)
        print(key,'long=',s['complete_long_events'],'joint_grid=',s['joint_input_grid'],flush=True)
    Xc=np.asarray(camera); Xe=np.asarray(eeg); Xo=np.asarray(eog)
    y,negative=target_rows(rows,events)
    np.savez_compressed(RUN/'features.npz',camera=Xc,eeg=Xe,eog=Xo,y=y,negative=negative,
        subject=np.array([r['subject'] for r in rows]),time=np.array([r['t_s'] for r in rows]),
        session=np.array([r['session'] for r in rows]))
    write(RUN/'rows.json',rows); write(RUN/'machine_events.json',events)
    write(RUN/'source_manifest.json',{p:digest(p) for p in sorted(set(sources))})
    write(RUN/'data_audit.json',dict(sessions=sessions,feature_shapes=dict(camera=list(Xc.shape),eeg=list(Xe.shape),eog=list(Xo.shape)),
        label_counts=dict(Counter(str(v) for v in y)),proxy_negative_hours=float(negative.sum()/3600),
        prefix_checks=checks,wave_reconstruction=wave_audit,human_negative_hours=None,
        note='Full-session cached traces; no human confirmation. Future coverage is scoring-only, never an input.'))
    print('BUILT',len(rows),dict(Counter(y)),flush=True)

if __name__=='__main__':
    main()
