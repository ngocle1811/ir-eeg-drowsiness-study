"""Execute the handed-over eye closeout: freeze, audit, video, small A/B, verify, report."""
import argparse
import collections
import csv
import ctypes
import hashlib
import html
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from .eye_closeout_runtime_20261115 import ROOT, ARMS, SEEDS, Runtime, Events, model_manifest, decode_segment, write
from . import face_eye_recovery_20261115 as p

REC = ROOT / 'outputs/face_eye_recovery_20261115_run01'
DETAIL = ROOT / 'outputs/eye_detail_ab_20261109_run01'
NEW = ROOT / 'outputs/real_data_03_20261111_run02'
OLDVIDEO = ROOT / 'outputs/pfld_eye_20261113_run01'
PLAN = ROOT / 'plans/20261110_canh_bao_som'


def rd(path):
    return json.loads(Path(path).read_text('utf-8'))


def csvout(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def memory():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in
            ['PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
             'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage']]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = ctypes.c_void_p
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not get(process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return dict(working_set_bytes=counters.WorkingSetSize, peak_working_set_bytes=counters.PeakWorkingSetSize,
                private_commit_bytes=counters.PagefileUsage, method='Windows GetProcessMemoryInfo, current process')


def freeze(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / 'source_snapshot').mkdir()
    read_sources = [REC / n for n in ['protocol.json', 'decision.json', 'reader_runs.json', 'reader_selections.json',
                    'real_samples.json', 'real_pairs_uint8.npy', 'reader_predictions.json', 'verification.json']]
    read_sources += [DETAIL / n for n in ['samples.json', 'approved_review_export.json']]
    read_sources += [NEW / n for n in ['review_export.json', 'review_receipt.json', 'quality_review.json']]
    read_sources += [p.LOCALIZER / n for n in ['samples.json', 'onnx_export.json', 'protocol.json', 'eye_crop_ensemble.onnx']]
    read_sources += [p.SYNTHETIC / n for n in ['weak_synthetic_samples.json', 'synthetic_matched_uint8.npy', 'inventory.json']]
    read_sources += [ROOT / 'outputs/project_status_20261115_run01' / n for n in ['camera_smoke.json', 'camera_contract.json']]
    read_sources += [ROOT.parent / 'AGENTS.md', ROOT / 'plans/20261115_chot_nhanh_mat/KE_HOACH_GIAO_CODEX.md']
    read_sources += [PLAN / n for n in ['11_HOP_DONG_NHAN_VA_DANH_GIA.md', '12_PHAM_VI_MAT_VA_GOC_NHIN.md']]
    read_sources += [ROOT/f'data/DROZY/{folder}/{session}.{extension}'
                     for session in ['4-2','4-3'] for folder,extension in [('videos_i8','mp4'),('timestamps','txt')]]
    manifests = {split: model_manifest(split) for split in ['original_fold0', 'person11']}
    write(out / 'model_manifest.json', manifests)
    for manifest in manifests.values():
        read_sources.extend(Path(x['path']) for x in manifest['models'])
        read_sources.append(Path(manifest['detector']['path']))
    # Freeze source code for an executable reproduction independent of later edits.
    for name in ['eye_closeout_20261115.py', 'eye_closeout_runtime_20261115.py']:
        shutil.copy2(Path(__file__).parent / name, out / 'source_snapshot' / name)
    write(out / 'protected_before.json', {str(x): p.sha(x) for x in sorted(set(read_sources))})
    original = rd(DETAIL / 'samples.json')
    supplements = [x for x in original if x['source'] == 'new' and x['subject'] != 1]
    real = rd(REC / 'real_samples.json')
    coords = rd(p.LOCALIZER / 'samples.json')
    exact = {(x['source_id'], x['frame_index']): x for x in real}
    coordkey = {(x['source_id'], x['frame_index']): x for x in coords}
    overlap = [dict(source_id=x['source_id'], frame_index=x['frame_index'], subject_id=x['subject_id'],
                    label=exact[x['source_id'], x['frame_index']]['label'], coordinate_split=x['split'])
               for x in coords if (x['source_id'], x['frame_index']) in exact]
    inherited_overlap = [dict(source_id=x['key'], frame_index=x['frame_index'], subject_id=x['subject'],
                              event_id=x['event_id'], coordinate_split=coordkey[x['key'], x['frame_index']]['split'])
                         for x in supplements if (x['key'], x['frame_index']) in coordkey]
    write(out / 'eyelid_label_intersection.json', dict(exact_frame_state_and_manual_coordinates=overlap,
        by_person=dict(collections.Counter(str(x['subject_id']) for x in overlap)),
        event_inherited_and_manual_coordinates=inherited_overlap,
        interpretation='Only manual68 coordinates count; event inheritance remains a distinct label scope. No state label is derived from coordinates.',
        conclusion='Chưa giải quyết đường mí; hiện dùng bộ đọc ảnh. Giữ kết quả PFLD/ELG/Dlib cũ, không học lại điểm mí.'))
    newevents = rd(NEW / 'review_export.json')['confirmed_events']
    oldevents = rd(DETAIL / 'approved_review_export.json')['confirmed_events']
    write(out / 'accepted_events.json', newevents + [x for x in oldevents if x.get('session_id') == 'S04'])
    sources = rd(OLDVIDEO / 'sources.json')
    # Twelve label/source-driven intervals, fixed before any new predictions.
    segments = []
    for event in newevents:
        source_id = '7-3' if event['session_id'] == 'N07' else '9-3'
        segments.append(dict(id=f'E{len(segments)+1:02d}', source_id=source_id,
            start=max(0., event['start'] - 5), end=event['end'] + 5,
            reason='Sự kiện mắt đã xác nhận và bối cảnh trước/sau; không gán nhãn các khung xung quanh.', event_id=event['id']))
    segments += [dict(id='N11', source_id='11-3', start=340., end=355., reason='Nhận xét đã nhận 345–350 giây: không chớp; kiểm kính/góc, không tự coi mọi khung là mở.'),
                 dict(id='TURN09', source_id='9-3', start=260., end=275., reason='Đoạn đổi tư thế đã có nhận xét; trạng thái/độ nhìn rõ theo khung chưa xác nhận.'),
                 dict(id='P04', source_id='4-2', start=160., end=175., reason='Có ảnh kế thừa sự kiện đầu tiên trong 114 ảnh người4; nguồn học bổ sung, chỉ chẩn đoán.'),
                 dict(id='OPEN14', source_id='14-2', start=0., end=15., reason='Ảnh mở 14-2/2 có nhãn thật, ca báo nhầm đã biết; các khung lân cận chưa có nhãn.'),
                 dict(id='CLOSE08', source_id='8-1', start=278., end=293., reason='Ảnh nhắm 8-1/8505 có nhãn thật, ca bỏ sót đã biết; lân cận chưa có nhãn.'),
                 dict(id='OPEN03', source_id='3-1', start=278., end=293., reason='Ảnh mở 3-1/8500 có nhãn thật; bối cảnh lân cận chưa có nhãn.'),
                 dict(id='S_TURN', source_id='clip_b87436e82d6a', start=0., end=8., reason='Nguồn đổi góc cũ; chưa có nhãn trạng thái/độ nhìn rõ theo thời gian.'),
                 dict(id='S_GAP', source_id='clip_8081cc6bd692', start=0., end=8.041666666666666, reason='Bản biến đổi mất khung cũ; giữ riêng nguồn sinh và khoảng PTS ngắt.')]
    syninventory = {x['clip_id']: x for x in rd(p.SYNTHETIC / 'inventory.json')}
    for segment in segments:
        sid = segment['source_id']
        if sid not in sources:
            sources[sid] = dict(id=sid, path=str(ROOT / f'data/DROZY/videos_i8/{sid}.mp4'),
                               dataset='DROZY', subject_id=int(sid.split('-')[0]),
                               time_file=str(ROOT / f'data/DROZY/timestamps/{sid}.txt'))
        source = sources[sid]
        assert str(source.get('subject_id')) != '1'
        path = Path(source['path'])
        actual = p.sha(path)
        assert source.get('sha256', actual) == actual
        source['sha256'] = actual
        if source.get('time_file'):
            actual = p.sha(source['time_file'])
            assert source.get('time_file_sha256', actual) == actual
            source['time_file_sha256'] = actual
            times = np.loadtxt(source['time_file'])[:, -1] / 1000
            nominal = float(np.median(np.diff(times)))
        else:
            nominal = source['technical']['median_frame_interval_s']
            source['source_subjects'] = syninventory.get(sid, {}).get('subject_ids', [])
            source['source_groups'] = syninventory.get(sid, {}).get('source_groups', [source['source_component']])
            source['identity_provenance'] = 'existing synthetic inventory; unknown identity if absent'
        # One fixed checkpoint set per source cohort. No output-dependent switching.
        segment.update(nominal_interval=nominal, gap_limit=1.5 * nominal,
                       model_split='person11' if str(source.get('subject_id')) == '11' else 'original_fold0')
        segment['source'] = source
    write(out / 'segments.json', segments)
    source_rows = []
    for segment in segments:
        source = segment['source']
        subject = int(source['subject_id']) if source.get('subject_id') is not None else None
        model = manifests[segment['model_split']]['models'][0]
        source_rows.append(dict(segment=segment['id'], source=segment['source_id'], subject=subject,
            frame_or_event_labels='accepted_event' if segment.get('event_id') else 'sparse_frame_or_hint_only',
            confirmed_by='machine_proposal_accepted_by_user' if segment.get('event_id') else 'original_human_frame_labels_or_hint_separate',
            reader_training_person=subject in model['training_people'] if subject else 'synthetic_source_groups_training_diagnostics',
            localizer_usage=next((x['split'] for x in coords if x['subject_id'] == subject), 'synthetic_reference_or_unknown'),
            status='diagnostic_already_examined', usable_measurement='technical_coverage_raw_runs; exact_label_scope_only', independent_final=False))
    write(out / 'source_inventory.json', dict(rows=source_rows,
        historical_real_pairs=len(real), inherited_supplements=len(supplements), inherited_events=len({x['event_id'] for x in supplements}),
        supplement_exact_overlap_latest_reader=[x['id'] for x in supplements if (x['key'], x['frame_index']) in exact],
        confirmed_new_events=[dict(id=x['id'], person=7 if x['session_id']=='N07' else 9,
                                  latest_reader_person_seen=True, localizer_person_seen=True,
                                  exact_event_used_latest_reader=False, label_scope='event_side_unknown_not_exact_pair_frame') for x in newevents],
        untouched_independent_sources=[], unresolved=['visibility frame labels', 'event boundary uncertainty not supplied', 'original camera video and eye labels'],
        person1='reserved_not_opened'))
    csvout(out / 'source_inventory.csv', source_rows)
    protocol = dict(version='eye-closeout-20261115-v1', frozen_before_predictions=True, threshold=.5, arms=ARMS, seeds=SEEDS,
        video_segments=len(segments), selected_seconds=sum(x['end']-x['start'] for x in segments),
        selection='Labels and documented error/gap situations, before new inference. Diagnostic sources, not a new final test.',
        models='Exactly one frozen3seed set per source cohort; person11 uses person11 evaluation, all others original_fold0 evaluation.',
        missing='No face,multiple faces,invalid crop,source-time gap,explicit inadequate quality => unknown. No reused previous score.',
        visibility='Geometry-valid raw score does not certify visibility. All unlabeled visibility remains unverified; accepted side-unknown events not pair-frame ground truth.',
        temporal='Raw threshold only,no smoothing. Gaps>1.5*source median interval break runs. Online uses current/past only. Runs are raw pair-score runs, not confirmed physical closures.',
        coverage='Each sample supports min(source nominal,next interval,segment end). Gap remainder unknown; no interpolation. Coverage is technical, visibility-unverified reported separately.',
        event_matching='Within source+segment,positive overlap,one-to-one maximum-total-overlap matching; no minimum length. Side unknown => limited temporal overlap only,not pair recall.',
        event_boundaries='Deltas to accepted machine bounds are diagnostic; boundary uncertainty not supplied,do not claim exact physiological duration.',
        false_alarms_per_hour=None, reason_no_hour_metric='No exhaustively labeled negative intervals.',
        supplement=dict(eligible=True, source='114 historical event-inherited frames person4,38 events; not in latest87real reader rows',
            labels='event_inherited_pair_label_side_unknown,not individually confirmed frames',
            control='matched baseline with existing weak synthetic matched-detail images', treatment='same plus person4 inherited pairs',
            split=dict(training_people=[2,4,5,6,7,9,12,13], selection_people=[11], diagnostic_evaluation_people=[3,8,10,14]),
            fits=6, seeds=SEEDS, updates=300, architecture_parameters=954, optimizer='Adam', lr=.001,
            normalizer='Old real fitting pixels only,identical both arms; fixed before supplemental sampling.',
            batch='32 pairs:8old real open,8synthetic open,8real closed,8synthetic closed. Treatment replaces last of8old closed by1supplement. Old real uniform person then event/frame; supplement uniform event then frame; synthetic uniform clip then frame.',
            supplemental_weight='1/32 total batch,1/8 real closed; only one extra person; no claim of many independent people.',
            source_rule='Synthetic reference people2/4/6 training only. Selection/evaluation people excluded from both arms. Crop localizer fit/selection overlap on3/8/10/14 remains diagnostic.',
            adoption='Need more closed correct,no more open false alarms,no loss of coverage on selection; selection with only1closed is insufficient to promote. No second tuning pass.'))
    write(out / 'protocol.json', protocol)
    write(out / 'protocol_lock.json', {n:p.sha(out/n) for n in ['protocol.json','segments.json','source_inventory.json','model_manifest.json']})
    print('FROZEN', len(segments), protocol['selected_seconds'], 'seconds; supplement eligible', flush=True)


def process_videos(out):
    manifest = rd(out / 'model_manifest.json')
    runtimes = {key: Runtime(value) for key,value in manifest.items()}
    allrows = []
    start_wall = time.perf_counter()
    for segment in rd(out / 'segments.json'):
        sid = segment['source_id']
        destination = out / 'video' / segment['id']
        destination.mkdir(parents=True, exist_ok=True)
        runtime = runtimes[segment['model_split']]
        # Validate current source bytes even on a cache hit, not just the saved manifest.
        source=segment['source']
        assert p.sha(source['path'])==source['sha256']
        if source.get('time_file'):
            assert p.sha(source['time_file'])==source['time_file_sha256']
        config_hash = hashlib.sha256(json.dumps(dict(segment=segment, manifest=runtime.manifest,
            runtime_source=p.sha(Path(__file__).parent/'eye_closeout_runtime_20261115.py')), sort_keys=True).encode()).hexdigest()
        cache = destination / 'frames.json'
        if cache.exists() and (destination/'cache_lock.json').exists() and rd(destination/'cache_lock.json')['config_sha256']==config_hash:
            assert p.sha(cache) == rd(destination/'cache_lock.json')['frames_sha256']
            rows = rd(cache)
            print('REUSE', segment['id'], len(rows), flush=True)
        else:
            rows=[]
            preview_path = destination/'comparison.mp4'
            writer=cv2.VideoWriter(str(preview_path),cv2.VideoWriter_fourcc(*'mp4v'), 1/segment['nominal_interval'],(960,600))
            assert writer.isOpened()
            try:
                for metadata,image,decode_ms in decode_segment(source,segment['start'],segment['end']):
                    row,pair=runtime.frame(image)
                    row.update(metadata,segment_id=segment['id'],source_id=sid,source_sha256=source['sha256'],
                               source_person=source.get('subject_id'), label=None)
                    row['timings']['decode_ms']=decode_ms
                    rows.append(row)
                    canvas=np.zeros((600,960,3),np.uint8)
                    picture=image.copy()
                    for box in row['boxes']:
                        cv2.rectangle(picture,tuple(box[:2]),tuple(box[2:]),(0,230,255),2)
                    # Only four corners. Never draw an invented eyelid contour.
                    if row['corners'] is not None:
                        for corner in np.asarray(row['corners']).reshape(-1,2):
                            cv2.circle(picture,tuple(np.rint(corner).astype(int)),2,(255,255,0),-1)
                    canvas[:424,:512]=cv2.resize(picture,(512,424))
                    if pair is not None:
                        canvas[80:208,528:784]=cv2.cvtColor(cv2.resize(np.concatenate(pair,axis=1),(256,128),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
                    texts=[f"{segment['id']} {sid} frame {row['frame_index']} source {row['source_seconds']:.3f}s",
                           f"PTS {row['pts_ticks']} timebase {row['time_base']} | {row['status']}",
                           'Corners/crop only; eyelid contour unresolved; visibility UNVERIFIED']
                    for arm in ARMS:
                        item=row['scores'].get(arm)
                        texts.append(f"{arm}: {item['mean']:.4f} {item['raw_state']}" if item else f'{arm}: unknown')
                    labels=[e for e in rd(out/'accepted_events.json') if
                            ((e['session_id']=='N07' and sid=='7-3') or (e['session_id']=='N09' and sid=='9-3') or (e['session_id']=='S04' and sid=='4-2'))
                            and e['start']<=row['source_seconds']<e['end']]
                    texts.append('Accepted event: side unknown; NOT frame-pair ground truth' if labels else 'No exact event label at this instant')
                    for j,text in enumerate(texts):
                        cv2.putText(canvas,text,(12,450+j*23),cv2.FONT_HERSHEY_SIMPLEX,.46,(230,230,230),1,cv2.LINE_AA)
                    writer.write(canvas)
                    if len(rows)==1 or len(rows)%30==0:
                        cv2.imwrite(str(destination/f'frame_{row["frame_index"]:06d}.jpg'),canvas)
            finally:
                writer.release()
            write(cache,rows)
            write(destination/'cache_lock.json',dict(config_sha256=config_hash,frames_sha256=p.sha(cache)))
            # Browser-compatible local H.264; source time remains displayed, playback is a review aid.
            ffmpeg=shutil.which('ffmpeg')
            if ffmpeg:
                result=subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(preview_path),'-c:v','libx264','-preset','fast','-crf','24','-pix_fmt','yuv420p',str(destination/'comparison_h264.mp4')],capture_output=True)
                assert result.returncode==0,result.stderr.decode(errors='replace')
            print('VIDEO',segment['id'],len(rows),dict(collections.Counter(x['status'] for x in rows)),flush=True)
        allrows.extend(rows)
        ensure_browser_video(destination)
    write(out/'frames.json',allrows)
    write(out/'video_run.json',dict(wall_seconds=time.perf_counter()-start_wall,frames=len(allrows),memory=memory(),
          machine=dict(platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count(),
                       python=sys.version,torch=torch.__version__,opencv=cv2.__version__,av=av.__version__,torch_threads=2,opencv_threads=1),
          timing_scope='Actual decode and six-reader frozen pipeline on this computer; per-frame times exclude review rendering/encoding,wall includes it. Not ESP speed.'))


def ensure_browser_video(folder):
    destination=folder/'comparison_h264.mp4'
    if destination.exists():return
    with av.open(str(folder/'comparison.mp4')) as source, av.open(str(destination),'w') as target:
        original=source.streams.video[0]
        stream=target.add_stream('libx264',rate=original.average_rate)
        stream.width=original.width;stream.height=original.height;stream.pix_fmt='yuv420p'
        stream.options={'preset':'fast','crf':'24'}
        for i,frame in enumerate(source.decode(video=0)):
            frame.pts=i;frame.time_base=1/original.average_rate
            for packet in stream.encode(frame):target.mux(packet)
        for packet in stream.encode():target.mux(packet)


def summarize(out):
    rows=rd(out/'frames.json')
    audit_and_labels(out, rows)
    raw_events=[]
    coverage=[]
    events_accepted=rd(out/'accepted_events.json')
    event_comparison=[]
    for segment in rd(out/'segments.json'):
        samples=[x for x in rows if x['segment_id']==segment['id']]
        assert samples and all(b['source_seconds']>a['source_seconds'] for a,b in zip(samples,samples[1:]))
        for arm in ARMS:
            tracker=Events(segment['nominal_interval'],segment['gap_limit'])
            valid_seconds=0.
            gaps=0.
            reasons=collections.Counter()
            for index,row in enumerate(samples):
                clock=time.perf_counter()
                t=row['source_seconds']
                score=row['scores'].get(arm,{}).get('mean')
                state,gap=tracker.step(t,score,row['status'])
                next_t=samples[index+1]['source_seconds'] if index+1<len(samples) else segment['end']
                support=max(0.,min(segment['nominal_interval'],next_t-t,segment['end']-t))
                if state!='unknown':valid_seconds+=support
                else:reasons[row['status']]+=support
                gaps+=max(0.,next_t-t-support)
                row.setdefault('temporal',{})[arm]=dict(state=state,gap_before=gap)
                if arm == ARMS[0]:row['timings']['temporal_ms']=0.
                row['timings']['temporal_ms']+=(time.perf_counter()-clock)*1000
            tracker.finish('segment_end')
            for index,event in enumerate(tracker.events):
                event.update(segment_id=segment['id'],source_id=segment['source_id'],arm=arm,
                             id=f'{segment["id"]}:{arm}:{index}',kind='raw_score_run_visibility_unverified')
            raw_events.extend(tracker.events)
            total=segment['end']-segment['start']
            initial=max(0.,samples[0]['source_seconds']-segment['start'])
            unknown=total-valid_seconds
            coverage.append(dict(segment=segment['id'],person=segment['source'].get('subject_id'),arm=arm,
                frames=len(samples),technical_prediction_frames=sum(x['status']=='ok' for x in samples),total_seconds=total,
                technical_prediction_seconds=valid_seconds,unknown_seconds=unknown,initial_missing_seconds=initial,
                gap_or_sampling_uncovered_seconds=gaps,missing_reasons=dict(reasons),
                visibility_confirmed_seconds=0.,visibility_unverified_prediction_seconds=valid_seconds,
                model_split=segment['model_split'],independent_final=False))
            sid=segment['source_id']
            accepted=[e for e in events_accepted if ((sid=='7-3' and e['session_id']=='N07') or
                      (sid=='9-3' and e['session_id']=='N09') or (sid=='4-2' and e['session_id']=='S04'))
                      and e['start']<segment['end'] and e['end']>segment['start']]
            # Global one-to-one maximum-overlap assignment; dummy columns allow unmatched labels.
            from scipy.optimize import linear_sum_assignment
            matrix=np.zeros((len(accepted),len(tracker.events)+len(accepted)))
            for i,e in enumerate(accepted):
                for j,predicted in enumerate(tracker.events):
                    matrix[i,j]=max(0.,min(e['end'],predicted['end_support'])-max(e['start'],predicted['start']))
            assignment={i:j for i,j in zip(*linear_sum_assignment(matrix,maximize=True))} if accepted else {}
            for i,e in enumerate(accepted):
                j=assignment[i]
                matched=bool(j<len(tracker.events) and matrix[i,j]>0)
                pred=tracker.events[j] if matched else None
                event_comparison.append(dict(segment=segment['id'],arm=arm,event_id=e['id'],label_start=e['start'],label_end=e['end'],
                    label_scope='accepted_event_side_unknown',boundary_source=e['boundary_source'],boundary_uncertainty_seconds=None,
                    temporal_overlap_observed=matched,overlap_seconds=float(matrix[i,j]) if matched else 0.,
                    predicted_run=pred['id'] if pred else None,
                    start_delta_seconds=pred['start']-e['start'] if pred else None,
                    end_delta_seconds=pred['end_support']-e['end'] if pred else None,
                    pair_event_recall=None,interpretation='Limited timing overlap,not proof of paired-eye correctness or exact boundary accuracy.'))
    write(out/'frames.json',rows)
    write(out/'events.json',raw_events)
    write(out/'event_comparison.json',event_comparison)
    csvout(out/'event_comparison.csv',event_comparison)
    write(out/'coverage.json',coverage)
    timings=[]
    for row in rows:
        item=row['timings']
        item['total_ms']=item['pipeline_ms']+item['decode_ms']+item['temporal_ms']
    for field in ['decode_ms','face_ms','localize_ms','crop_ms','reader_ms','temporal_ms','total_ms']:
        values=[x['timings'][field] for x in rows]
        timings.append(dict(stage=field,samples=len(values),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95))))
    write(out/'benchmark.json',dict(rows=timings,run=rd(out/'video_run.json'),
          total_definition='decode+single full pipeline call+temporal bookkeeping for both arms on same frame; initialization excluded; six small networks used for comparison.',
          clinical_visibility_gate='unverified; these are technical timing/coverage measurements'))
    # Reuse valid historical frame predictions, with per-person reporting and no conflation of checkpoint sets.
    old=[x for x in rd(REC/'reader_predictions.json') if x['stage']=='evaluation' and x['arm'] in ARMS]
    comparison=[]
    for split in ['original_fold0','person11']:
        for arm in ARMS:
            for subject in sorted({x['subject_id'] for x in old if x['split']==split}):
                subset=[x for x in old if x['split']==split and x['arm']==arm and x['subject_id']==subject]
                comparison.append(dict(split=split,arm=arm,person=subject,source='reused_verified_historical',
                    **p.geometry.state_metrics(subset,'score'),independent_final=False))
    write(out/'comparison_by_person.json',comparison)
    csvout(out/'comparison_by_person.csv',comparison)


def audit_and_labels(out, rows):
    """Attach only exact handed-over labels; trace exposure at frame/session/person level."""
    old=rd(REC/'real_samples.json')
    lookup={(x['source_id'],x['frame_index']):x for x in old}
    coordinates=rd(p.LOCALIZER/'samples.json')
    runs=rd(REC/'reader_runs.json')
    extra=[x for x in rd(DETAIL/'samples.json') if x['source']=='new' and x['subject']!=1]
    historical_samples=rd(DETAIL/'samples.json')
    historical_indices={x['id']:i for i,x in enumerate(historical_samples)}
    historical_splits=rd(DETAIL/'splits.json')
    audit=[]
    for sample in extra:
        exact=[x for x in coordinates if x['source_id']==sample['key'] and x['frame_index']==sample['frame_index']]
        session=[x for x in coordinates if x['source_id']==sample['key']]
        audit.append(dict(id=sample['id'],subject=sample['subject'],source_session=sample['key'],
            frame_index=sample['frame_index'],source_seconds=sample['seconds'],event_id=sample['event_id'],
            label_scope=sample['label_scope'],label_creator='machine_proposal_accepted_by_user_event_inheritance',
            latest_reader_exact_frame_used=(sample['key'],sample['frame_index']) in lookup,
            latest_reader_person_used_in=[f"{x['split']}:{x['stage']}" for x in runs if x['seed']==11 and x['arm']=='matched_baseline' and sample['subject'] in x['training_people']],
            localizer_exact_frame_used=bool(exact),localizer_same_session_rows=len(session),
            localizer_person_roles=sorted({x['split'] for x in coordinates if x['subject_id']==sample['subject']}),
            synthetic_reference_person=True,independent_final=False))
        audit[-1]['historical_eye_AB_usage']=[dict(fold=x['fold'],role='new_train_for_arm_B') for x in historical_splits
                                              if historical_indices[sample['id']] in x['new_train']]
    for event in rd(NEW/'review_export.json')['confirmed_events']:
        subject=7 if event['session_id']=='N07' else 9
        source_id=f'{subject}-3'
        times=np.loadtxt(ROOT/f'data/DROZY/timestamps/{source_id}.txt')[:,-1]/1000
        exact_reader=[x['id'] for x in old if x['source_id']==source_id and event['start']<=times[x['frame_index']]<event['end']]
        exact_coord=[x['id'] for x in coordinates if x['source_id']==source_id and event['start']<=x['source_seconds']<event['end']]
        audit.append(dict(id=event['id'],subject=subject,source_session=source_id,start=event['start'],end=event['end'],
            label_scope='accepted_event_side_unknown',label_creator=event['boundary_source'],
            latest_reader_exact_event_rows=exact_reader,localizer_exact_event_rows=exact_coord,
            latest_reader_person_used_in=[f"{x['split']}:{x['stage']}" for x in runs if x['seed']==11 and x['arm']=='matched_baseline' and subject in x['training_people']],
            localizer_person_roles=sorted({x['split'] for x in coordinates if x['subject_id']==subject}),independent_final=False))
    write(out/'label_exposure_audit.json',audit)
    frame_metrics=[];failures=[]
    for row in rows:
        truth=lookup.get((row['source_id'],row['frame_index']))
        if truth:
            row['label']=dict(value=truth['label'],scope='historical_human_real_eye_pair_exact_frame',
                              origin=truth['label_origin'],id=truth['id'],image_sha256=truth['image_sha256'])
            for arm in ARMS:
                score=row['scores'].get(arm,{}).get('mean')
                if score is not None and (score>=.5)!=bool(truth['label']):
                    failures.append(dict(id=truth['id'],segment=row['segment_id'],person=truth['subject_id'],arm=arm,
                        label=truth['label'],score=score,source_seconds=row['source_seconds'],image=truth['image'],
                        crop_boxes=row['boxes'],provenance=truth['label_origin'],independent_final=False))
    for segment in rd(out/'segments.json'):
        for arm in ARMS:
            samples=[dict(label='closed' if x['label']['value'] else 'open',status=x['status'],score=x['scores'].get(arm,{}).get('mean'))
                     for x in rows if x['segment_id']==segment['id'] and x['label'] is not None]
            if samples:
                frame_metrics.append(dict(segment=segment['id'],person=segment['source'].get('subject_id'),arm=arm,
                    model_split=segment['model_split'],scope='exact_old_pair_labels_only_already_examined',
                    **p.geometry.state_metrics(samples,'score'),independent_final=False))
    write(out/'video_exact_frame_metrics.json',frame_metrics)
    csvout(out/'video_exact_frame_metrics.csv',frame_metrics)
    (out/'failures').mkdir(exist_ok=True)
    for i,case in enumerate(failures):
        image=cv2.imread(case['image'])
        for box in case['crop_boxes']:
            cv2.rectangle(image,tuple(box[:2]),tuple(box[2:]),(0,230,255),1)
        destination=f'failures/case_{i:02d}.png'
        cv2.imwrite(str(out/destination),image)
        case['overlay']=destination
    write(out/'failure_cases.json',failures)


def prepare_supplement(out):
    samples=[x for x in rd(DETAIL/'samples.json') if x['source']=='new' and x['subject']!=1]
    assert len(samples)==114 and {x['subject'] for x in samples}=={4}
    runtime=Runtime(rd(out/'model_manifest.json')['original_fold0'])
    old={(x['source_id'],x['frame_index']) for x in rd(REC/'real_samples.json')}
    pairs=[]
    records=[]
    for key in sorted({x['key'] for x in samples}):
        source=ROOT/f'data/DROZY/videos_i8/{key}.mp4'
        source_hash=p.sha(source)
        times=np.loadtxt(ROOT/f'data/DROZY/timestamps/{key}.txt')[:,-1]/1000
        with av.open(str(source)) as container:
            stream=container.streams.video[0]
            tick=1/(stream.average_rate*stream.time_base)
            assert tick.denominator==1
            for row in [x for x in samples if x['key']==key]:
                assert (row['key'],row['frame_index']) not in old
                assert abs(times[row['frame_index']]-row['seconds'])<1e-6
                container.seek(row['frame_index']*int(tick),stream=stream,backward=True)
                frame=next(f for f in container.decode(stream) if f.pts>=row['frame_index']*int(tick))
                assert frame.pts==row['original_pts_ticks']==row['frame_index']*int(tick)
                result,pair=runtime.frame(frame.to_ndarray(format='bgr24'))
                records.append(dict(row,status=result['status'],boxes=result['boxes'],native_index=len(records),source_sha256=source_hash))
                pairs.append(pair if pair is not None else np.zeros((2,16,32),np.uint8))
    write(out/'supplement_samples.json',records)
    np.save(out/'supplement_pairs_uint8.npy',np.asarray(pairs))
    print('SUPPLEMENT',len(records),dict(collections.Counter(x['status'] for x in records)),flush=True)


def balanced_draw(rows,indices,label,rng,count):
    groups={}
    for i in indices:
        row=rows[i]
        if row['label']==label:
            subject=row.get('subject_id',row.get('subject'))
            groups.setdefault(subject,{}).setdefault(row.get('event_id',row['id']),[]).append(i)
    assert groups
    result=[]
    for _ in range(count):
        person=list(groups)[rng.integers(len(groups))]
        event=list(groups[person])[rng.integers(len(groups[person]))]
        result.append(rng.choice(groups[person][event]))
    return np.asarray(result)


def train_supplement(out):
    protocol=rd(out/'protocol.json')['supplement']
    assert protocol['eligible']
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows=rd(REC/'real_samples.json')
    people=np.asarray([x['subject_id'] for x in rows])
    indices=np.flatnonzero(np.asarray([x['status']=='ok' for x in rows]) & np.isin(people,protocol['split']['training_people']))
    raw=np.load(REC/'real_pairs_uint8.npy').astype(np.float32)/255
    mean,std=float(raw[indices].mean()),float(raw[indices].std())
    extra_rows=rd(out/'supplement_samples.json')
    extra=np.load(out/'supplement_pairs_uint8.npy').astype(np.float32)/255
    extra_indices=[i for i,x in enumerate(extra_rows) if x['status']=='ok']
    assert extra_indices
    syn=np.load(p.SYNTHETIC/'synthetic_matched_uint8.npy').astype(np.float32)/255
    groups={0:{},1:{}}
    held=protocol['split']['selection_people']+protocol['split']['diagnostic_evaluation_people']
    for row in rd(p.SYNTHETIC/'weak_synthetic_samples.json'):
        if row['label'] is None:continue
        assert not set(row['source_subjects'])&set(map(str,held))
        groups[row['label']].setdefault(row['clip_id'],[]).append(row['native_index'])
    runs=[];predictions=[]
    for arm in ['control','plus_inherited_real']:
        for seed in SEEDS:
            torch.manual_seed(seed)
            model=p.architecture()()
            initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            rng=np.random.default_rng(seed)
            srng=np.random.default_rng(seed+10000)
            erng=np.random.default_rng(seed+20000)
            draws=hashlib.sha256()
            history=[];clock=time.perf_counter()
            for step in range(300):
                op=balanced_draw(rows,indices,0,rng,8)
                cl=balanced_draw(rows,indices,1,rng,8)
                draws.update(op.tobytes()+cl.tobytes())
                sp=p.previous.sample_synthetic(groups[0],srng,8)
                sc=p.previous.sample_synthetic(groups[1],srng,8)
                real_closed=raw[cl].copy()
                # Extra draw occurs in both arms, preserving all paired RNG streams.
                ei=balanced_draw(extra_rows,extra_indices,1,erng,1)[0]
                if arm=='plus_inherited_real':real_closed[-1]=extra[ei]
                batch=np.concatenate([raw[op],syn[sp],real_closed,syn[sc]])
                image=torch.from_numpy((batch-mean)/std)
                target=torch.tensor([0]*16+[1]*16)
                model.train();optimizer.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(model(image),target)
                assert torch.isfinite(loss)
                loss.backward();optimizer.step()
                if (step+1)%50==0:history.append(dict(update=step+1,loss=float(loss.detach())))
            model.eval()
            with torch.inference_mode():scores=model(torch.from_numpy((raw-mean)/std)).softmax(-1)[:,1].numpy()
            info=dict(arm=arm,seed=seed,normalizer=dict(mean=mean,std=std),training_people=protocol['split']['training_people'],
                      synthetic_source_subjects=['2','4','6'],training_indices=indices.tolist(),
                      supplementary_training_ids=[x['id'] for x in extra_rows if x['status']=='ok'] if arm!='control' else [],
                      initial_hash=initial,real_draw_hash=draws.hexdigest(),history=history,seconds=time.perf_counter()-clock,
                      protocol_sha256=p.sha(out/'protocol.json'))
            path=out/f'models/supplement_{arm}_seed{seed}.pt';path.parent.mkdir(exist_ok=True)
            torch.save(dict(state_dict=model.state_dict(),info=info),path)
            info.update(checkpoint=str(path),checkpoint_sha256=p.sha(path));runs.append(info)
            for i,row in enumerate(rows):
                if row['subject_id'] not in held:continue
                predictions.append(dict(arm=arm,seed=seed,id=row['id'],subject_id=row['subject_id'],label='closed' if row['label'] else 'open',
                    role='selection' if row['subject_id'] in protocol['split']['selection_people'] else 'diagnostic_evaluation',
                    status=row['status'],score=float(scores[i]) if row['status']=='ok' else None))
            print('FIT',arm,seed,flush=True)
    averaged=[];metrics=[]
    for arm in ['control','plus_inherited_real']:
        ids=sorted({x['id'] for x in predictions if x['arm']==arm})
        for key in ids:
            group=[x for x in predictions if x['arm']==arm and x['id']==key]
            assert len(group)==3
            row=dict(group[0]);row.pop('seed');row['seed_scores']=[x['score'] for x in group]
            row['score']=float(np.mean(row['seed_scores'])) if row['status']=='ok' else None
            averaged.append(row)
        for role in ['selection','diagnostic_evaluation']:
            subset=[x for x in averaged if x['arm']==arm and x['role']==role]
            metrics.append(dict(arm=arm,role=role,**p.geometry.state_metrics(subset,'score')))
    write(out/'supplement_runs.json',runs)
    write(out/'supplement_predictions.json',dict(individual=predictions,ensemble=averaged))
    write(out/'supplement_metrics.json',metrics)
    csvout(out/'supplement_metrics.csv',metrics)
    write(out/'supplement_decision.json',dict(trained_models=6,adopt=False,
        reason='Selection has only1closed pair; no second tuning pass. Retain frozen matched_baseline reference regardless of diagnostic gains.',
        limited_label_scope='Supplemental labels inherited from accepted side-unknown events,not independently checked pair frames.'))


def verify(out):
    tests=[]
    def check(name,value):
        tests.append(dict(name=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    for name,value in rd(out/'protocol_lock.json').items():check('locked '+name,p.sha(out/name)==value)
    for path,value in rd(out/'protected_before.json').items():check('unchanged '+str(Path(path).name),p.sha(path)==value)
    # Fault injection is technical-only and never added to real/synthetic video metrics.
    for reason in ['missing_face','multiple_faces','box_outside_frame','quality_insufficient']:
        tracker=Events(.1,.15)
        tracker.step(0.,.9);state,_=tracker.step(.1,None,reason);tracker.step(.2,.9);tracker.step(.3,.1)
        check('unknown split '+reason,state=='unknown' and len(tracker.events)==2)
    tracker=Events(.1,.15);tracker.step(0.,.9);tracker.step(.5,.9);tracker.step(.6,.1)
    check('gap splits closure',len(tracker.events)==2 and tracker.events[0]['termination']=='source_time_gap')
    tracker=Events(.1,.15);tracker.step(0.,.9);state,_=tracker.step(.1,None)
    check('no stale score',state=='unknown')
    write(out/'fault_injection.json',dict(tests=tests[-6:],real_video_metric=False))
    runtime=Runtime(rd(out/'model_manifest.json')['original_fold0'])
    # Replay fixed saved image + all saved old pair predictions without rerunning the original experiments.
    camera=rd(ROOT/'outputs/project_status_20261115_run01/camera_smoke.json')['rows'][0]
    row,pair=runtime.frame(cv2.imread(camera['source']))
    error=max(abs(row['scores'][arm]['mean']-camera['scores'][arm]['mean']) for arm in ARMS)
    check('fixed_camera_weight_reload_score_match',error<1e-6)
    check('fixed_camera_boxes_match',row['boxes']==camera['boxes'])
    old=rd(REC/'real_samples.json');pixels=np.load(REC/'real_pairs_uint8.npy')
    oldpred=rd(REC/'reader_predictions.json')
    replay_error=0.
    for split,manifest in rd(out/'model_manifest.json').items():
        current=runtime if split=='original_fold0' else Runtime(manifest)
        scores=current.scores(pixels)
        for arm in ARMS:
            for item in [x for x in oldpred if x['split']==split and x['stage']=='evaluation' and x['arm']==arm and x['status']=='ok']:
                i=next(i for i,x in enumerate(old) if x['id']==item['id'])
                replay_error=max(replay_error,float(np.max(np.abs(scores[arm][i]-item['seed_scores']))))
    check('saved_historical_pair_replay',replay_error<1e-6)
    # Supplement checkpoints are also reloaded and compared to stored scores.
    extra=rd(out/'supplement_runs.json');pred=rd(out/'supplement_predictions.json')['individual']
    supplement_replay=0.
    for record in extra:
        check('supplement weight hash '+record['arm']+str(record['seed']),p.sha(record['checkpoint'])==record['checkpoint_sha256'])
        checkpoint=torch.load(record['checkpoint'],map_location='cpu',weights_only=False)
        model=p.architecture()();model.load_state_dict(checkpoint['state_dict']);model.eval()
        norm=record['normalizer']
        with torch.inference_mode():scores=model(torch.from_numpy((pixels.astype(np.float32)/255-norm['mean'])/norm['std'])).softmax(-1)[:,1].numpy()
        for item in [x for x in pred if x['arm']==record['arm'] and x['seed']==record['seed'] and x['score'] is not None]:
            i=next(i for i,x in enumerate(old) if x['id']==item['id'])
            supplement_replay=max(supplement_replay,abs(float(scores[i])-item['score']))
        check('held-out people '+record['arm']+str(record['seed']),not set(record['training_people'])&{11,3,8,10,14})
    check('supplement checkpoint replay',supplement_replay<1e-6)
    for seed in SEEDS:
        group=[x for x in extra if x['seed']==seed]
        check('paired initialization and old draws '+str(seed),len({(x['initial_hash'],x['real_draw_hash'],json.dumps(x['normalizer'])) for x in group})==1)
    frames=rd(out/'frames.json')
    check('unknown frames have no scores',all(not x['scores'] for x in frames if x['status']!='ok'))
    check('all valid scores finite',all(np.isfinite(v['mean']) and 0<=v['mean']<=1 for x in frames for v in x['scores'].values()))
    for segment in rd(out/'segments.json'):
        selected=[x for x in frames if x['segment_id']==segment['id']]
        ids=[x['frame_index'] for x in selected]
        if segment['source'].get('time_file'):
            times=np.loadtxt(segment['source']['time_file'])[:,-1]/1000
            expected=np.flatnonzero((times>=segment['start'])&(times<segment['end'])).tolist()
            check('complete full-frame source selection '+segment['id'],ids==expected)
        else:
            with av.open(segment['source']['path']) as container:
                expected=[f.pts for f in container.decode(video=0) if segment['start']<=float(f.pts*f.time_base)<segment['end']]
            check('complete PTS selection '+segment['id'],[x['pts_ticks'] for x in selected]==expected)
    for row in rd(out/'coverage.json'):
        check('coverage accounts '+row['segment']+row['arm'],abs(row['technical_prediction_seconds']+row['unknown_seconds']-row['total_seconds'])<1e-7)
    write(out/'verification.json',dict(passed=all(x['passed'] for x in tests),tests=tests,
          camera_max_score_error=error,historical_max_score_error=replay_error,supplement_max_score_error=supplement_replay,
          labels_changed=0,independent_final_test=False))
    print('VERIFIED',len(tests),flush=True)


def report(out):
    coverage=rd(out/'coverage.json');events=rd(out/'event_comparison.json');supp=rd(out/'supplement_metrics.json')
    frames=rd(out/'frames.json');bench=rd(out/'benchmark.json');inter=rd(out/'eyelid_label_intersection.json')
    protocol=rd(out/'protocol.json')
    chosen=[x for x in coverage if x['arm']=='matched_baseline']
    n=len(frames);valid=sum(x['status']=='ok' for x in frames)
    seconds=sum(x['total_seconds'] for x in chosen);pred_seconds=sum(x['technical_prediction_seconds'] for x in chosen)
    decision=dict(complete_this_run=True,project_complete=False,detector='keep_0.85',cropper='keep_current_ONNX',
        reader='keep_matched_baseline_as_reference_no_global_winner',hard50='retain_comparison_only',
        supplement='one_small_paired_AB_done_not_promoted',eyelid='unresolved_use_image_reader',
        video_frames=n,geometry_valid_frames=valid,selected_seconds=seconds,technical_prediction_seconds=pred_seconds,
        physical_visibility_confirmed=False,new_human_labels=0,forecast_O2_trained=False,person1_opened=False,
        independent_final_test=False)
    write(out/'decision.json',decision)
    lines=['# Kết quả chốt nhánh mắt ngày 15/11/2026','',
        f'Đã chạy {n:,} khung của 12 đoạn, tổng {seconds:.3f} giây nguồn; {valid:,} khung có vùng mắt và điểm của cả hai bộ đọc. Có lệnh chạy lại và kiểm nạp trọng số. Hoàn tất lượt này; chưa hoàn tất dự án hoặc xác nhận vận hành.','',
        '- **Bộ cắt:** giữ YuNet (mạng tìm mặt) ở ngưỡng 0,85 → EyeCropNet (mạng định vị vùng mắt) hiện có. Trọng số lưu ở định dạng ONNX để nạp lại. Dùng lại số đo 159/159 ảnh tọa độ, sai số bốn khóe khoảng 0,823 điểm ảnh. Vùng cắt hợp lệ chưa chứng minh mắt thực sự nhìn rõ.',
        '- **Bộ đọc:** giữ `matched_baseline` làm mốc. `hard_50pct` vẫn là đối chứng; chưa có bằng chứng chọn một bản thắng chung. Mỗi nguồn dùng một bộ trọng số cố định với ba lần khởi tạo 11, 29, 47; xem danh sách người học trong model_manifest.json.',
        f'- **Video/mất quan sát:** đã giải mã đủ từng khung trong khoảng khóa, kiểm thời gian nguồn, xuất dự đoán thô và các đoạn điểm nhắm. Thời gian có điểm kỹ thuật {pred_seconds:.3f}/{seconds:.3f} giây ({100*pred_seconds/seconds:.2f}%); phần còn lại {seconds-pred_seconds:.3f} giây là chưa biết. Toàn bộ thời gian có điểm vẫn chưa có nhãn xác nhận độ nhìn rõ.',
        '- **Điểm mí:** chưa giải quyết đường mí; hiện dùng bộ đọc ảnh. Chỉ vẽ bốn khóe/vùng cắt, không vẽ mí khép theo điểm nhắm. Không có căn cứ mới để học thêm ELG/PFLD hoặc đổi mô hình điểm.','',
        '## So sánh đã có và dùng lại','',
        '| Bộ trọng số riêng | Bộ đọc | Nhắm đúng/tổng nhắm | Mở báo nhầm/tổng mở |','|---|---|---:|---:|',
        '| original_fold0, người 3/8/10/14 | cơ bản | 2/3 | 1/27 |',
        '| original_fold0, người 3/8/10/14 | ảnh khó 50% | 3/3 | 1/27 |',
        '| person11, người 11 | cơ bản | 1/1 | 0/8 |',
        '| person11, người 11 | ảnh khó 50% | 1/1 | 1/8 |','',
        'Đây là các mô hình khác nhau theo phép chia người, từ dữ liệu chẩn đoán đã xem. Không cộng các hàng thành kết quả một mô hình. Các dự đoán cũ đã được đối chiếu bằng nạp lại trọng số. comparison_by_person.csv giữ từng người.','',
        '## Một phép học bổ sung đã thực hiện','',
        '114 ảnh người 4 thuộc 38 sự kiện chưa nằm trong 87 ảnh của lượt học mới nhất. Các ảnh này đã được dùng trong nhánh B của thí nghiệm eye_detail_ab ngày09/11, không phải dữ liệu chưa từng sử dụng. Nhãn kế thừa sự kiện, bên mắt chưa biết; không gọi là 114 nhãn khung độc lập do người chấm. Người 4 đã tham gia nguồn sinh và đánh giá bộ cắt. Cả hai bên được học lại cùng kiến trúc, chuẩn hóa, 300 bước cập nhật và ba số khởi tạo; tổng 6 lượt học. Một ảnh bổ sung chiếm 1/32 mỗi nhóm ảnh học; lấy đều theo sự kiện để đoạn dài không lấn át.','',
        '| Vai trò nguồn | Cấu hình | Nhắm đúng/tổng nhắm | Mở báo nhầm/tổng mở | Thiếu nhắm/mở |','|---|---|---:|---:|---:|']
    for row in supp:
        role={'selection':'Nhóm chọn (người 11)','diagnostic_evaluation':'Nhóm chẩn đoán (3/8/10/14)'}[row['role']]
        arm={'control':'Cơ bản học lại','plus_inherited_real':'Thêm ảnh kế thừa sự kiện'}[row['arm']]
        lines.append(f"| {role} | {arm} | {row['closed_correct']}/{row['closed_total']} | {row['open_false_alarm']}/{row['open_total']} | {row['closed_missing']}/{row['open_missing']} |")
    lines += ['', 'Nhóm chọn người 11 chỉ có một ảnh nhắm nên không đủ để nâng ứng viên làm bản chính. Nhóm 3/8/10/14 chỉ là chẩn đoán; một số người từng học/chọn bộ cắt. Giữ kết quả âm tính/đánh đổi trong bảng, không mở lượt chỉnh thứ hai. Nhãn bốn sự kiện 7/9 không được tự nhân thành nhãn cặp mắt từng khung để học.', '',
        '## Sự kiện, nhãn và giới hạn','',
        'Bốn sự kiện của người 7/9 có mốc máy được người dùng chấp nhận, chưa rõ bên mắt và chưa có khoảng bất định mốc. Chỉ báo việc đoạn điểm nhắm giao thời gian với sự kiện; không gọi đây là độ bắt đúng nhắm của cặp mắt. Mốc đầu/cuối chênh lệch trong event_comparison.csv là quan sát chẩn đoán. Không tính báo nhầm mỗi giờ vì chưa có khoảng âm tính được chấm đầy đủ.',
        'Đối chiếu nhãn cặp mắt đúng khung trong video tái hiện báo nhầm ở người7 và người14; bản cơ bản bỏ sót ảnh nhắm người8, bản ảnh khó bắt được ảnh này. Xem video_exact_frame_metrics.csv và failure_cases.json/ảnh trong failures. Đoạn E03 có phần điểm nhắm bắt đầu muộn hơn mốc nhãn khoảng3,4giây: có giao thời gian không có nghĩa đã đo đúng toàn sự kiện.','',
        '| Đoạn | Bộ đọc | Sự kiện giao đoạn điểm nhắm | Chênh đầu/cuối (giây) |','|---|---|---|---|']
    for e in events:
        delta=f"{e['start_delta_seconds']:+.3f} / {e['end_delta_seconds']:+.3f}" if e['temporal_overlap_observed'] else 'chưa có đoạn ghép'
        lines.append(f"| {e['segment']} | {e['arm']} | {e['temporal_overlap_observed']} | {delta} |")
    lines += ['',f"Giao nhãn tọa độ mí thật và trạng thái đúng khung: {len(inter['exact_frame_state_and_manual_coordinates'])} ảnh; theo người: {inter['by_person']}. Phần giao với nhãn kế thừa sự kiện: {len(inter['event_inherited_and_manual_coordinates'])} ảnh, giữ riêng. Không suy nhắm/mở từ tọa độ.", '',
        'Năm ảnh giao nhãn chỉ gồm một ảnh nhắm (người4) và bốn ảnh mở. Bằng chứng lịch sử ELG giữ nguyên: nhánh dùng điều kiện mí gốc thiếu cả5/5 ảnh nhắm trong nhóm48 ảnh; nhánh đọc ảnh thô chỉ đúng1/5 ảnh nhắm, báo nhầm5/43 ảnh mở và thiếu10 ảnh mở. Đây là nhóm/mô hình cũ, không cộng với87 ảnh của bộ đọc mới. Có thể xem metrics.json và SO_SANH_TRUOC_SAU.html trong ../elg_eye_20261115_run01. Lỗi còn ở khả năng điểm/điều kiện mí bám ảnh IR, chưa có lỗi đổi tọa độ mới được xác định để sửa trong lượt này.','',
        'Ca mất mặt, nhiều mặt, cắt lỗi và cờ chất lượng không đủ đã kiểm bằng đưa lỗi giả lập vào chương trình. Điểm nhắm bị ngắt khi mất ảnh và khi khoảng thời gian nguồn vượt 1,5 lần nhịp trung vị nguồn. Không dùng kết quả giả lập này làm thành tích video thật. Các đoạn điểm thô có thể ngắn hoặc vỡ; chưa thêm bộ lọc làm mượt vì thiếu nhãn chọn.',
        'Độ phủ thời gian được tính bảo thủ: mỗi khung chỉ hỗ trợ tối đa một nhịp trung vị nguồn, không kéo điểm cũ qua khoảng trống. Ví dụ nhịp 0,067 giây nhưng hai khung cách 0,4 giây thì tối đa 0,067 giây có điểm, phần 0,333 giây còn lại chưa biết. coverage.json tách mất mặt, phần đầu chưa có khung và khoảng không được khung hỗ trợ; các biến thiên nhỏ của nhịp cũng nằm trong phần này.','',
        '## Tốc độ trên máy đang dùng','',
        'Các số dưới đo cùng lần chạy với sáu mạng đọc nhỏ cho hai ứng viên. Trung vị là mức giữa các lần đo; p95 là mức 95% lần đo không chậm hơn. Tách giải mã, tìm mặt, định vị, cắt, đọc và xử lý thời gian. Không suy ra tốc độ ESP.','',
        '| Công đoạn | Số khung | Trung vị (ms/khung) | p95 (ms/khung) |','|---|---:|---:|---:|']
    for row in bench['rows']:lines.append(f"| {row['stage']} | {row['samples']} | {row['median_ms']:.3f} | {row['p95_ms']:.3f} |")
    mem=bench['run']['memory']
    lines += ['',f"Bộ nhớ tiến trình tại cuối lần chạy video: {mem['working_set_bytes']/1024**2:.1f} MiB; đỉnh từ khi tiến trình bắt đầu: {mem['peak_working_set_bytes']/1024**2:.1f} MiB. Cấu hình máy và phạm vi đo nằm trong benchmark.json. Tốc độ không gồm khởi tạo mạng hoặc tạo video minh họa; thời gian toàn lượt video (có tạo minh họa) {bench['run']['wall_seconds']:.2f} giây.", '',
        '## Điều kiện tiếp tục nhiệm vụ 06–07','',
        'Các đoạn thật 7/9 đủ để kiểm kỹ thuật chuỗi theo thời gian và đối chiếu sự kiện có giới hạn. Người này đã góp ảnh cho bộ đọc/bộ cắt nên không dùng làm kiểm cuối độc lập. Các đoạn ngắn trong lượt này không đủ đồng thời 60 giây quá khứ và 30 giây tương lai để chấm cảnh báo O2 (mức biểu hiện buồn ngủ do người quan sát chấm). Video gốc dài còn tồn tại nhưng nhãn O chỉ có các vùng đã duyệt, không phủ hết tương lai; chưa xác nhận O2 ở người mới giữ riêng. Không dùng mắt nhắm thay nhãn O2. Chưa học O2, KSS (thang tự báo buồn ngủ), EEG (điện não đồ), hoặc phần mềm thiết bị.','',
        '## Chạy lại','',
        'Xem CHAY_LAI.ps1 để chạy toàn lượt sang thư mục mới; CHAY_MAU.ps1 nạp trọng số chạy một ảnh cố định và so kết quả. HUONG_DAN_CHAY_LAI.md có lệnh ảnh/video riêng và ý nghĩa đầu ra. Tệp nguồn đã dùng được lưu trong source_snapshot; mã nhận dạng SHA-256 giúp phát hiện tệp thay đổi.']
    (out/'KET_LUAN.md').write_text('\n'.join(lines)+'\n','utf-8')
    write(out/'temporal_readiness.json',dict(task06=dict(technical_sequence_available=True,source_segments=12,
        sources_7_9='accepted events with unknown side; technical sequence and limited overlap diagnostics only',
        visibility_validation=False,learned_temporal_filter=False),
        task07=dict(history_seconds_required=60,future_seconds_required=30,
            selected_segments_with_90s_context=0,maximum_selected_segment_seconds=max(x['end']-x['start'] for x in rd(out/'segments.json')),
            continuous_original_videos_exist=True,exhaustive_future_O_labels=False,independent_new_subjects_with_full_O_context=False,
            training_started=False),camera=dict(previous_previews_reused=4,raw_source_video_provided=False,blink_duration_evaluable=False)))
    readiness=rd(out/'temporal_readiness.json')
    O_records=rd(NEW/'review_export.json')['observer_O_records']
    readiness['task07']['source_label_conditions']=[]
    for session in ['N07','N09','N11']:
        labels=[x for x in O_records if x['session_id']==session]
        person=int(session[1:]);source=f'{person}-3'
        times=np.loadtxt(ROOT/f'data/DROZY/timestamps/{source}.txt')[:,-1]/1000
        readiness['task07']['source_label_conditions'].append(dict(source=source,person=person,
            received_O_intervals=[{k:x[k] for k in ['start','end','value','forecast_training_eligible']} for x in labels],
            raw_video_60s_history_and_30s_future_available_at_received_scopes=all(x['start']-60>=times[0] and x['end']+30<=times[-1] for x in labels),
            contiguous_preceding_non_O2_and_full_negative_future_labels=False,
            all_received_records_forecast_ineligible=all(not x['forecast_training_eligible'] for x in labels),
            reader_training_seen_in_some_frozen_splits=person in [7,9,11],independent_final=False))
    write(out/'temporal_readiness.json',readiness)
    evidence=ROOT/'outputs/elg_eye_20261115_run01/metrics.json'
    write(out/'eyelid_historical_evidence.json',dict(source=str(evidence),sha256=p.sha(evidence),
        reused_without_rerunning=rd(evidence),exact_label_intersection=inter,
        overlay_report='../elg_eye_20261115_run01/SO_SANH_TRUOC_SAU.html',
        decision='Unresolved eyelid contour,retain image reader; no new coordinate-conversion defect established.'))
    missing='''# Đầu vào còn thiếu và câu hỏi cần giải đáp

1. Video camera gốc, thời gian từng khung, người/phiên, kính và ánh sáng: bộ đọc có còn ổn định và đo được thời lượng nhắm trên camera mục tiêu không? Bốn ảnh quay màn hình đã chạy chỉ là kiểm kỹ thuật; dùng lại camera_smoke.json, không đo chớp từ đó.
2. Nhãn nhìn rõ/khuất/mờ/phản xạ theo thời gian, đặc biệt N07 416–420 giây và N11 345–350 giây: khi có vùng cắt thì mắt có thật sự đủ thông tin để đọc không? Giữ trạng thái cặp mắt, chưa suy ra từng mắt.
3. Nhãn mở/nhắm của cặp mắt và khoảng bất định đầu/cuối trên người giữ riêng: ứng viên nào tăng nhắm đúng mà không tăng mở báo nhầm? Nhãn sự kiện bên mắt chưa biết không thay thế nhãn này.
4. Các khoảng mở/âm tính được duyệt đầy đủ: đo báo nhầm trên mỗi giờ với mẫu số hợp lệ; không dùng video chưa duyệt làm mẫu số.
5. Nhãn O0/O1/O2 liên tục quanh cửa sổ 60 giây quá khứ + 30 giây tương lai, gồm trạng thái chưa O2 trước sự kiện và người giữ riêng: có cơ hội chấm cảnh báo sớm thật không? Các đoạn ngắn và nhãn rời hiện có chưa đủ.
6. Nếu quay lại đo đường mí: tọa độ mí thật cùng nhãn trạng thái đúng khung và bằng chứng lợi ích cho đầu ra cần dùng; sai số bốn khóe không giải đáp đường mí. Tốc độ/bộ nhớ trên ESP và đối chiếu bản thiết bị còn thiếu ở nhiệm vụ10.

Hàng ưu tiên tối đa sáu đoạn (đây không phải toàn bộ phần thiếu): E02 có tay che; N11 có kính/góc và nhận xét tỉnh; OPEN14 báo nhầm đã biết; CLOSE08 ca nhắm khó; E03 sự kiện người9; S_TURN đổi góc chưa rõ độ nhìn mắt. Chưa yêu cầu duyệt trong lượt thực thi này. Các khoảng và toàn bộ danh mục còn thiếu giữ trong segments.json/source_inventory.json.
'''
    (out/'CAN_BO_SUNG.md').write_text(missing,'utf-8')
    write(out/'next_review_queue.json',[dict(segment_id=x,priority=i+1,requires='pair state+visibility+boundary uncertainty if applicable') for i,x in enumerate(['E02','N11','OPEN14','CLOSE08','E03','S_TURN'])])
    # Self-contained report uses already-local review media and precise source-time slider lookup.
    payload=json.dumps(dict(frames=frames,segments=rd(out/'segments.json')),ensure_ascii=False).replace('</','<\\/')
    cards=[]
    for segment in rd(out/'segments.json'):
        sid=segment['id'];folder=out/'video'/sid
        video=f'video/{sid}/'+('comparison_h264.mp4' if (folder/'comparison_h264.mp4').exists() else 'comparison.mp4')
        cards.append(f'<article><h3>{sid} · {html.escape(segment["source_id"])}</h3><p>{html.escape(segment["reason"])}</p><video controls preload="metadata" src="{video}"></video><label>Khung nguồn <input type="range" min="0" value="0" data-segment="{sid}"></label><pre id="detail-{sid}"></pre></article>')
    simple='\n'.join('<p>'+html.escape(x.replace('**','').replace('`',''))+'</p>' for x in lines[2:8] if x)
    role_names={'selection':'Nhóm chọn: người 11','diagnostic_evaluation':'Chẩn đoán: 3/8/10/14'}
    arm_names={'control':'Cơ bản học lại','plus_inherited_real':'Thêm ảnh kế thừa sự kiện'}
    table='<table><tr><th>Nguồn</th><th>Cấu hình</th><th>Nhắm đúng</th><th>Mở báo nhầm</th></tr>'+''.join(f'<tr><td>{role_names[x["role"]]}</td><td>{arm_names[x["arm"]]}</td><td>{x["closed_correct"]}/{x["closed_total"]}</td><td>{x["open_false_alarm"]}/{x["open_total"]}</td></tr>' for x in supp)+'</table>'
    document='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Chốt nhánh mắt 15/11/2026</title><style>body{font:16px/1.55 system-ui;background:#101923;color:#e4ecf4;margin:0}main{max-width:1200px;margin:auto;padding:24px}a{color:#81d5ff}h1,h2{line-height:1.2}article{padding:18px;background:#1a2938;border-radius:12px;margin:18px 0}video{width:100%;max-width:960px;background:black}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0b1420;padding:12px}input{width:100%}table{border-collapse:collapse;width:100%;display:block;overflow:auto}td,th{padding:10px;border:1px solid #425366}p{overflow-wrap:anywhere}.notice{border-left:4px solid #f4b556;padding:12px;background:#332a1b}</style><main><h1>Đã chốt lượt kỹ thuật phần mắt</h1><p class="notice">Kết quả chẩn đoán đã xem; chưa xác nhận vận hành. Vùng cắt hợp lệ khác với mắt nhìn rõ. Điểm nhắm chưa là xác suất đã kiểm. Không có nhãn O2 mới được suy từ mắt.</p>'''+simple+'''<p><a href="KET_LUAN.md">Báo cáo đầy đủ</a> · <a href="CAN_BO_SUNG.md">Đầu vào còn thiếu</a> · <a href="HUONG_DAN_CHAY_LAI.md">Chạy lại</a> · <a href="comparison_by_person.csv">So theo người</a> · <a href="benchmark.json">Tốc độ/bộ nhớ</a> · <a href="verification.json">Kiểm phần mềm</a> · <a href="source_inventory.csv">Nguồn/nhãn</a> · <a href="event_comparison.csv">Đối chiếu sự kiện</a></p><h2>Học bổ sung: cùng cách học, thêm ảnh kế thừa sự kiện</h2>'''+table+'''<p>6 lượt học, 3 số khởi tạo mỗi cấu hình. Nhóm chọn chỉ một ảnh nhắm; giữ bản cơ bản, không nâng ứng viên.</p><h2>Đối chiếu từng nguồn và từng thời điểm</h2><p>Video chỉ dùng để xem. Thời gian nguồn ghi trên ảnh và thanh khung bên dưới là mốc để đối chiếu. Video minh họa được phát theo nhịp trung vị, không dùng thời gian phát này để đo khoảng thiếu. Chấm xanh là bốn khóe dự đoán, hộp vàng là vùng cắt; chưa vẽ đường mí.</p>'''+''.join(cards)+f'<script id="data" type="application/json">{payload}</script>'+'''<script>const data=JSON.parse(document.querySelector('#data').textContent);for(const slider of document.querySelectorAll('input[data-segment]')){const rows=data.frames.filter(r=>r.segment_id===slider.dataset.segment);slider.max=rows.length-1;const show=()=>{const r=rows[+slider.value];document.getElementById('detail-'+slider.dataset.segment).textContent=JSON.stringify({frame:r.frame_index,source_seconds:r.source_seconds,PTS:r.pts_ticks,time_base:r.time_base,status:r.status,visibility:r.visibility,boxes:r.boxes,scores:r.scores,label:r.label,model_split:r.model_split},null,2)};slider.addEventListener('input',show);show()}</script></main></html>'''
    (out/'XEM_KET_QUA.html').write_text(document,'utf-8')
    # Keep metadata and review video on the same displayed decoded-frame index.
    syncscript='''<script>for(const slider of document.querySelectorAll('input[data-segment]')){const video=slider.closest('article').querySelector('video');const seg=data.segments.find(s=>s.id===slider.dataset.segment);const rows=data.frames.filter(r=>r.segment_id===seg.id);slider.addEventListener('input',()=>{video.pause();video.currentTime=(+slider.value+.05)*seg.nominal_interval});video.addEventListener('timeupdate',()=>{const i=Math.min(rows.length-1,Math.max(0,Math.floor(video.currentTime/seg.nominal_interval)));slider.value=i;const r=rows[i];document.getElementById('detail-'+seg.id).textContent=JSON.stringify({frame:r.frame_index,source_seconds:r.source_seconds,PTS:r.pts_ticks,time_base:r.time_base,status:r.status,visibility:r.visibility,boxes:r.boxes,scores:r.scores,label:r.label,model_split:r.model_split},null,2)})}</script>'''
    failures=rd(out/'failure_cases.json')
    gallery='<h2>Ca lỗi có nhãn đúng khung</h2>'+''.join(f'<article><p>{html.escape(x["id"])} · {x["arm"]} · nhãn {x["label"]} (0 mở, 1 nhắm) · điểm {x["score"]:.4f}</p><img loading="lazy" style="max-width:100%" src="{x["overlay"]}" alt="Ảnh nguồn với hộp cắt ở ca lỗi đã có nhãn"></article>' for x in failures)
    document=document.replace('</main>',gallery+syncscript+'</main>')
    (out/'XEM_KET_QUA.html').write_text(document,'utf-8')


def package(out):
    newout=f'ir_eeg_poc/outputs/{out.name}_replay'
    command=f"& '.\\ir_eeg_poc\\.venv\\Scripts\\python.exe' -m ir_eeg_poc.tools.eye_closeout_20261115 all --output '{newout}'"
    (out/'CHAY_LAI.ps1').write_text("$ErrorActionPreference = 'Stop'\nSet-Location -LiteralPath 'D:\\test_cam'\n"+command+"\nif ($LASTEXITCODE -ne 0) { throw 'Chạy lại thất bại' }\n",'utf-8-sig')
    camera=rd(ROOT/'outputs/project_status_20261115_run01/camera_smoke.json')['rows'][0]['source']
    sampleout=f'ir_eeg_poc/outputs/{out.name}_sample_replay'
    sample=f"& '.\\ir_eeg_poc\\.venv\\Scripts\\python.exe' -m ir_eeg_poc.tools.eye_closeout_runtime_20261115 --input '{camera}' --reference-camera 'ir_eeg_poc/outputs/project_status_20261115_run01/camera_smoke.json' --output '{sampleout}'"
    (out/'CHAY_MAU.ps1').write_text("$ErrorActionPreference = 'Stop'\nSet-Location -LiteralPath 'D:\\test_cam'\n"+sample+"\nif ($LASTEXITCODE -ne 0) { throw 'Chạy mẫu thất bại' }\n",'utf-8-sig')
    guide=f'''# Chạy lại từ D:\\test_cam

Mở PowerShell tại D:\\test_cam. Dùng Python sẵn có, không tải dữ liệu/mô hình mới.

Chạy toàn lượt, gồm khóa nguồn, video, 6 lượt học nhỏ, báo cáo và kiểm tra:

```powershell
{command}
```

Thư mục đầu ra phải mới; đổi tên hậu tố khi đã tồn tại. `all` không cập nhật kế hoạch tổng lần nữa. Bản hiện tại đã lưu mã nguồn trong source_snapshot và mã nhận dạng của trọng số trong model_manifest.json. Mã chạy cần các mô-đun cũ đang có trong repo; dependency_manifest.json ghi mã nhận dạng để kiểm chúng.

Chạy một ảnh camera cố định, nạp đủ sáu trọng số và chuẩn hóa lưu cùng trọng số:

```powershell
{sample}
```

Đối chiếu điểm với project_status_20261115_run01/camera_smoke.json; sai số chấp nhận 0,000001. verification.json ghi sai số đã đo. Camera chưa có nhãn trạng thái nên không tính độ đúng. Không truyền `--subject` nếu chưa biết danh tính; kết quả không được coi độc lập.

Chạy video thật theo thời gian nguồn (ví dụ người9,114–122 giây; mô hình đã từng học người9 nên chỉ chẩn đoán):

```powershell
& '.\\ir_eeg_poc\\.venv\\Scripts\\python.exe' -m ir_eeg_poc.tools.eye_closeout_runtime_20261115 --input 'ir_eeg_poc/data/DROZY/videos_i8/9-3.mp4' --timestamps 'ir_eeg_poc/data/DROZY/timestamps/9-3.txt' --subject 9 --start 114 --end 122 --output 'ir_eeg_poc/outputs/eye_single_video_replay'
```

Đầu ra `frames.json` giữ từng khung, thời gian nguồn, PTS (mốc thời gian trong luồng video), hộp cắt, điểm ba lần học và lý do thiếu. `events.json` giữ các đoạn điểm từ0,5, ngắt khi mất ảnh/khoảng thời gian nguồn. Đây chưa là nhãn sự kiện thật. `visibility=unverified` nghĩa là chưa có xác nhận mắt nhìn rõ; không được đọc thành đã đạt chất lượng.

Chạy lại kiểm tra và dựng báo cáo mà không học lại:

```powershell
& '.\\ir_eeg_poc\\.venv\\Scripts\\python.exe' -m ir_eeg_poc.tools.eye_closeout_20261115 verify --output '{out.relative_to(ROOT.parent).as_posix()}'
```

Nguồn video và cấu hình khóa được kiểm trước dùng lại bộ đệm. `video` chỉ chạy phần video; `report` dựng lại báo cáo. Nhãn gốc, người1 dự trữ và kết quả cũ được giữ nguyên.
'''
    (out/'HUONG_DAN_CHAY_LAI.md').write_text(guide,'utf-8')
    names=['face_eye_recovery_20261115.py','eye_crop_localizer_20261115.py','synthetic_eye_addition_20261115.py',
           'crop_classifier_adapt_20261115.py','run_pfld_eye_20261113.py','run_pfld_fix_20261114.py',
           'eye_closeout_runtime_20261115.py','eye_closeout_20261115.py']
    write(out/'dependency_manifest.json',{str(Path(__file__).parent/name):p.sha(Path(__file__).parent/name) for name in names})


def update_plans(out):
    files=['TASK_STATUS.csv','XEM_KE_HOACH.html','04_SINH_VIDEO_VA_DUYET.md','05_MAT_MIENG_DAU_CHAT_LUONG.md',
           '06_KET_HOP_CAMERA.md','10_KIEM_THUC_TE_VA_TRIEN_KHAI.md']
    backup=out/'before_plans';backup.mkdir(exist_ok=False)
    for name in files:shutil.copy2(PLAN/name,backup/name)
    updates={'04':('supplement_small_real_AB_completed_weak_synthetic_scope_retained','Đã học so thêm nhãn thật kế thừa sự kiện với ảnh sinh cũ; 6 lượt học nhỏ. Không sinh mới, không đổi nhãn máy thành nhãn người từng khung.'),
             '05':('eye_closeout_technical_complete_reader_generalization_pending','Đã có lệnh ảnh/video, so hai bộ đọc và một phép học bổ sung; giữ bộ cắt và cơ bản làm mốc. Đường mí chưa giải quyết; còn thiếu nhãn nhìn rõ/người giữ riêng.'),
             '06':('eye_video_raw_chain_verified_visibility_O2_validation_pending','Đã chạy12đoạn đầy đủ khung, xuất thời gian nguồn, điểm thô, ngắt khi thiếu và kiểm nối lại. Độ nhìn rõ và cảnh báo O2 chưa được xác nhận.'),
             '10':('computer_eye_pipeline_benchmarked_camera_raw_ESP_pending','Đã đo từng công đoạn/bộ nhớ trên máy tính và nạp lại trọng số; tận dụng4ảnh camera cũ. Cần video camera gốc, nhãn và đối chiếu thiết bị.')}
    with (PLAN/'TASK_STATUS.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);rows=list(reader);fields=reader.fieldnames
    old_rows={x['task_id']:dict(x) for x in rows}
    for row in rows:
        if row['task_id'] in updates:
            status,note=updates[row['task_id']]
            row.update(status=status,output_directory=out.relative_to(ROOT.parent).as_posix(),next_action=note)
            row['evidence']+=' | '+out.name+'/KET_LUAN.md | decision.json | verification.json'
    with (PLAN/'TASK_STATUS.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    link='../../outputs/'+out.name+'/XEM_KET_QUA.html'
    page=(PLAN/'XEM_KE_HOACH.html').read_text('utf-8')
    for task,(status,note) in updates.items():
        page=page.replace(old_rows[task]['status'],status)
        page=page.replace(html.escape(old_rows[task]['next_action']),html.escape(note))
        page=page.replace(old_rows[task]['next_action'],html.escape(note))
    page=page.replace('Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06.',
        'Đã chốt lượt kỹ thuật nhiệm vụ 05 và chạy chuỗi mắt mới của nhiệm vụ 06; còn thiếu xác nhận độ nhìn rõ và kiểm cảnh báo O2.')
    marker=f'<section style="padding:20px;border:2px solid #2789b5"><h2>Kết quả chốt nhánh mắt 15/11/2026</h2><p>Đã chạy 12 đoạn đầy đủ khung, kiểm mất quan sát, so bộ đọc và học bổ sung nhỏ. Giữ bộ cắt; bộ đọc chưa có ứng viên thắng chung, đường mí còn mở. Chưa xác nhận O2 hoặc camera vận hành. <a href="{link}">Mở kết quả và cách chạy lại</a>.</p></section>'
    page=page.replace('</body>',marker+'</body>') if '</body>' in page else page+marker
    (PLAN/'XEM_KE_HOACH.html').write_text(page,'utf-8')
    for task,name in [('04',files[2]),('05',files[3]),('06',files[4]),('10',files[5])]:
        path=PLAN/name;text=path.read_text('utf-8')
        path.write_text(text+f'\n\n## Bằng chứng chốt lượt mắt 15/11/2026\n\n{updates[task][1]} Xem [kết quả chạy lại được]({link}) và KET_LUAN.md cùng thư mục. Hoàn tất lượt kỹ thuật không đồng nghĩa hoàn tất nhiệm vụ hoặc toàn dự án.\n','utf-8')
    write(out/'plan_update.json',dict(backup=str(backup),updated=files,before={name:p.sha(backup/name) for name in files},after={name:p.sha(PLAN/name) for name in files}))


def verify_report(out):
    from playwright.sync_api import sync_playwright
    tests=[]
    def check(name,value):
        tests.append(dict(name=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    with sync_playwright() as browser_api:
        browser=browser_api.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport=dict(width=1440,height=1000))
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((out/'XEM_KET_QUA.html').as_uri(),wait_until='load')
        check('twelve review videos',page.locator('video').count()==12)
        for href in page.locator('a').evaluate_all('(els)=>els.map(x=>x.getAttribute("href"))'):
            check('local link '+href,(out/href).exists())
        for src in page.locator('video,img').evaluate_all('(els)=>els.map(x=>x.getAttribute("src"))'):
            check('local media '+src,(out/src).exists())
        page.locator('img').evaluate_all('(els)=>els.forEach(x=>x.loading="eager")')
        page.wait_for_function('Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)')
        check('failure images load',True)
        page.wait_for_function('Array.from(document.querySelectorAll("video")).every(x=>x.readyState>=1&&!x.error)',timeout=30000)
        check('all H264 media metadata load',True)
        page.locator('input[data-segment="CLOSE08"]').evaluate('(s)=>{s.value=Math.floor(s.max/2);s.dispatchEvent(new Event("input"))}')
        check('source metadata slider updates','source_seconds' in page.locator('#detail-CLOSE08').inner_text())
        video=page.locator('video').first
        video.evaluate('(v)=>{v.muted=true;return v.play()}')
        page.wait_for_function('document.querySelector("video").currentTime>0.05')
        video.evaluate('(v)=>v.pause()')
        check('review video decodes and plays',video.evaluate('(v)=>v.readyState>=2&&!v.error'))
        page.screenshot(path=str(out/'preview_desktop.png'),full_page=False)
        page.set_viewport_size(dict(width=390,height=844))
        check('mobile fits viewport',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.screenshot(path=str(out/'preview_mobile.png'),full_page=False)
        check('report JavaScript no errors',not errors)
        browser.close()
    write(out/'report_verification.json',dict(passed=True,tests=tests,errors=errors))
    print('REPORT VERIFIED',len(tests),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['all','freeze','video','supplement','summarize','verify','report','verify-report','update-plans'])
    parser.add_argument('--output',required=True)
    args=parser.parse_args();out=Path(args.output).resolve()
    if args.action in ['all','freeze']:freeze(out)
    if args.action in ['all','video']:process_videos(out)
    if args.action in ['all','summarize']:summarize(out)
    if args.action in ['all','supplement']:prepare_supplement(out);train_supplement(out)
    if args.action in ['all','verify']:verify(out)
    if args.action in ['all','report']:package(out);report(out)
    if args.action in ['all','verify-report']:verify_report(out)
    if args.action=='update-plans':update_plans(out)


if __name__=='__main__':main()
