"""Reproducible preparation; never changes DROZY source files."""
import argparse
import json
import shutil
import statistics
from fractions import Fraction
from pathlib import Path
import av
from core import atomic_json, digest, file_hash, windows

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parents[1]
DEFAULT_OUT = PROJECT / 'outputs/temporal_annotation_20261104'
# A declared development split, not a newly established untouched final evaluation.
PILOT = ['1-2','1-3','2-1','4-2','4-3','6-1']
PRACTICE = ['5-1']
RESERVED = [3,8,10,14]

def read_rows(path, cast=float):
    return [[cast(v) for v in l.split()] for l in Path(path).read_text().splitlines() if l.strip()]

def reference_missing_ranges(ix):
    result=[]
    for j,row in enumerate(ix):
        if row[2] != 1:
            if result and result[-1]['end_slot_exclusive']==j:result[-1]['end_slot_exclusive']=j+1
            else:result.append(dict(start_slot=j,end_slot_exclusive=j+1))
    return result

def verify_indices(rows, n, source_times):
    exact = [int(r[0]) for r in rows if r[2] == 1 and r[1] == 0]
    candidates = []
    for base in [0,1]:
        refs = [int(r[0]) for r in rows] + [int(r[1]) for r in rows if r[2] != 1]
        good = all(0 <= i-base < n for i in refs) and min(refs) == base and max(refs) == n-1+base
        if good:candidates.append(base)
    if candidates != [1]:
        raise ValueError(f'Index base not uniquely verified: {candidates}')
    residual = [j/30-source_times[int(r[0])-1] for j,r in enumerate(rows) if r[2]==1 and r[1]==0]
    # 30 here is only the documented PVT reference grid, NEVER decoded frame time.
    return dict(index_base=1, evidence='All referenced indices are in 1..N, including both endpoints; second-column zero is a sentinel only at weight=1. Base 0 fails on frame N. Exact grid rows need not visit every source frame.',
                exact_rows=len(exact), unique_exact_frames=len(set(exact)),
                reference_grid_hz=30, interpolated_grid_slots=sum(r[2]!=1 for r in rows),
                grid_residual_seconds=dict(min=min(residual),median=statistics.median(residual),max=max(residual)))

def prepare_session(key, sid, data, common, role):
    video = data / 'videos_i8' / (key+'.mp4')
    ts_path = data / 'timestamps' / (key+'.txt')
    ix_path = data / 'interpIndices' / (key+'.txt')
    ts=read_rows(ts_path,int); ix=read_rows(ix_path)
    times=[r[-1]/1000 for r in ts]
    if not all(b>a for a,b in zip(times,times[1:])):raise ValueError('Non-monotonic source timestamps')
    delta=statistics.median(b-a for a,b in zip(times,times[1:]))
    evidence=verify_indices(ix,len(times),times)
    original=common/'media'/(sid+'-source.mp4')
    player=common/'media'/(sid+'.mp4')
    shutil.copy2(video,original)
    frames=[]
    print(f'{sid}: decoding and creating VFR viewing copy ({len(times)} frames)',flush=True)
    with av.open(str(video)) as inp, av.open(str(player),'w') as out:
        vs=inp.streams.video[0]
        rate=vs.average_rate
        stream=out.add_stream('libx264',rate=rate)
        stream.width=vs.width;stream.height=vs.height;stream.pix_fmt='yuv420p'
        stream.time_base=Fraction(1,1000)
        stream.codec_context.time_base=Fraction(1,1000)
        stream.options={'crf':'18','preset':'fast','bf':'0'}
        for i,f in enumerate(inp.decode(video=0)):
            if i>=len(times):raise ValueError('Decoded frames exceed timestamp rows')
            pts=float(f.pts*f.time_base)
            frames.append(dict(decoded_id=i,interp_index=i+1,source_seconds=times[i],original_pts=pts,
                               original_pts_ticks=f.pts,original_time_base=str(f.time_base),
                               player_pts=round(times[i]-times[0],3)))
            f=f.reformat(format='yuv420p');f.pts=round((times[i]-times[0])*1000);f.time_base=Fraction(1,1000)
            for packet in stream.encode(f):out.mux(packet)
        for packet in stream.encode():out.mux(packet)
    if len(frames)!=len(times):raise ValueError('Decoded frame count differs from timestamp count')
    # Verify every output frame timestamp, not just container metadata.
    with av.open(str(player)) as v:
        actual=[float(f.pts*f.time_base) for f in v.decode(video=0)]
    if len(actual)!=len(frames):raise ValueError('Viewing copy dropped/duplicated frames')
    err=max(abs(a-f['player_pts']) for a,f in zip(actual,frames))
    if err>0.001:raise ValueError(f'Viewing PTS drift {err}')
    gaps=[dict(start=a,end=b,before_frame=i,after_frame=i+1,reason='timestamp_gap',duration=b-a)
          for i,(a,b) in enumerate(zip(times,times[1:])) if b-a>delta*1.5]
    grid_missing=reference_missing_ranges(ix)
    # Conservative valid interval ends at final observed timestamp, no invented trailing support.
    duration=times[-1]
    mapping=dict(time_map_version='source_elapsed_v1',source_origin='PVT elapsedtime column / 1000; seconds',
                 interval='[start,end)',duration=duration,leading_unobserved=[0,times[0]],
                 final_frame_support='No extrapolation after final observed timestamp',
                 median_source_interval=delta,frames=frames,missing_ranges=gaps,index_verification=evidence,
                 unobserved_reference_grid_ranges=grid_missing,
                 unobserved_reference_grid_note='All interpIndices rows with weight != 1. Reference grid is 30Hz, includes normal 15Hz sampling; these are not all recording failures. No interpolated images are produced.',
                 sync_status='verified_video_timestamp_mapping',
                 limitation='Video ↔ timestamps verified; no new verification against EEG/Cam-Sync. Missing intervals remain unobserved.')
    atomic_json(common/'dataset'/(sid+'.json'),mapping)
    samples=sorted(set([0,len(frames)//2,len(frames)-1]+[g['before_frame'] for g in gaps[:2]]+[g['after_frame'] for g in gaps[:2]]))
    session=dict(id=sid,role=role,duration=duration,source_fps_nominal=float(rate),sync_status=mapping['sync_status'],
                 source_hashes=dict(video=file_hash(video),timestamps=file_hash(ts_path),interp_indices=file_hash(ix_path)),
                 player_sha256=file_hash(player),map_sha256=file_hash(common/'dataset'/(sid+'.json')),
                 source_file=f'media/{sid}-source.mp4',player_file=f'media/{sid}.mp4')
    audit=dict(id=sid,original_key=key,role=role,decoded_count=len(frames),timestamp_count=len(times),
               original_duration=frames[-1]['original_pts'],source_end=duration,view_pts_max_error=err,
               missing_gap_count=len(gaps),max_gap_seconds=max((g['duration'] for g in gaps),default=0),
               samples=[frames[i] for i in samples],index_verification=evidence,
               validation='All source and player frames decoded; all PTS checked; samples exported for human visual review, not annotation ground truth.')
    return session,audit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=DEFAULT_OUT);ap.add_argument('--no-packages',action='store_true');args=ap.parse_args()
    dest=args.output.resolve();dest.mkdir(parents=True,exist_ok=True)
    common=dest/'prepared';(common/'media').mkdir(parents=True,exist_ok=True);(common/'dataset').mkdir(exist_ok=True)
    data=PROJECT/'data/DROZY'
    kss=read_rows(data/'KSS.txt',int)
    split=json.loads((PROJECT/'experiments/20261028_camera_screening_v1/artifacts/splits.json').read_text())[0]
    assert split['test_subjects']==RESERVED
    inventory=[]
    for p in sorted((data/'videos_i8').glob('*.mp4')):
        subj,test=map(int,p.stem.split('-'))
        reason='pilot' if p.stem in PILOT else 'practice' if p.stem in PRACTICE else 'reserved_fold0' if subj in RESERVED else 'not_selected_development'
        with av.open(str(p)) as v:s=v.streams.video[0];count=s.frames;fps=float(s.average_rate)
        inventory.append(dict(key=p.stem,subject=subj,session=test,kss_self_report=kss[subj-1][test-1],bytes=p.stat().st_size,
                              declared_frame_count=count,nominal_encoded_fps=fps,selection=reason))
    protocol=SOURCE/'protocol_v0.md';shutil.copy2(protocol,common/'dataset/protocol_v0.md')
    sessions=[];audits=[];rejected=[];private=[]
    for n,key in enumerate(PILOT+PRACTICE,1):
        sid=f'S{n:02}';role='pilot' if key in PILOT else 'practice'
        cached=common/'dataset'/(sid+'.prepared.json')
        try:
            if cached.exists():
                cached_data=json.loads(cached.read_text('utf-8'));s,a=cached_data['session'],cached_data['audit']
                map_path=common/'dataset'/(sid+'.json')
                mapping=json.loads(map_path.read_text('utf-8'))
                if 'unobserved_reference_grid_ranges' not in mapping:
                    mapping['unobserved_reference_grid_ranges']=reference_missing_ranges(read_rows(data/'interpIndices'/(key+'.txt')))
                    mapping['unobserved_reference_grid_note']='All interpIndices rows with weight != 1. Reference grid is 30Hz, includes normal 15Hz sampling; these are not all recording failures. No interpolated images are produced.'
                    atomic_json(map_path,mapping);s['map_sha256']=file_hash(map_path)
                    atomic_json(cached,dict(session=s,audit=a))
            else:
                s,a=prepare_session(key,sid,data,common,role);atomic_json(cached,dict(session=s,audit=a))
            sessions.append(s);audits.append(a)
            subject,test=map(int,key.split('-'))
            private.append(dict(session_id=sid,source_key=key,subject=subject,kss_self_report=kss[subject-1][test-1],role=role,
                                reason='Development fold 0; fixed keys cover KSS 2,3,6,7,8,9 across four people; practice person 5 separate. Revalidated independently of old usable flag.'))
        except Exception as e:
            rejected.append(dict(key=key,reason=str(e)))
            print('QUARANTINED',key,str(e),flush=True)
    manifest=dict(schema_version=1,dataset_id='drozy_temporal_pilot_20261104',manifest_version=1,
                  protocol_version='protocol_v0',protocol_sha256=file_hash(protocol),time_map_version='source_elapsed_v1',
                  sessions=sessions,observer_tasks=[],task_assignments={'A':'same_pilot_and_practice','B':'same_pilot_and_practice'},
                  viewing_copy_changes='H264 CRF18, source frame sequence unchanged, VFR PTS = source elapsed minus first elapsed. Originals retained for exact-frame inspection.',
                  training_dataset_generated=False)
    manifest['dataset_hash']=digest(manifest);atomic_json(common/'dataset/manifest.json',manifest)
    private_dir=dest/'coordinator_private';private_dir.mkdir(exist_ok=True)
    available={x['key'] for x in inventory}
    unavailable=[dict(key=f'{subject}-{test}',reason='Not conducted (README)' if (subject,test)==(7,1) else 'Missing due to backup incidents (README)')
                 for subject in range(1,15) for test in range(1,4) if f'{subject}-{test}' not in available]
    atomic_json(private_dir/'selection.json',dict(selection=private,excluded_or_not_assigned=inventory,rejected=rejected,
        unavailable_slots=unavailable,
        reserved_subjects=RESERVED,split_reference='camera_screening_v1 fold 0',
        limitation='Existing work used rotating folds: no globally untouched final holdout is established. This annotation set is development only. Reserve fold0 subjects for future work; do not call this a final model evaluation.',
        strategy='Fixed sorted keys, no random sampling, no dependence on old usable or model predictions.'))
    atomic_json(dest/'sync_audit.json',dict(source_video_count=len(inventory),source_video_bytes=sum(x['bytes'] for x in inventory),sessions=audits,rejected=rejected))
    atomic_json(dest/'pilot_manifest_coordinator.json',dict(public_manifest=manifest,private_selection=private))
    if not args.no_packages:
        from package import build_packages
        build_packages(dest)
    print('Prepared:',dest,flush=True)

if __name__=='__main__':main()
