"""Isolated synthetic checks: never open a camera or create human labels."""
import argparse
import json
import random
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from capture_core import PVT, Session, audit_session, read_jsonl, write_json


def verify():
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    events = []
    def emit(kind, stamp=None, **fields):
        events.append(dict(kind=kind, stamp=stamp, **fields))
    pvt = PVT(emit, random.Random(4), duration_s=600)
    pvt.start(0)
    check('stimulus_not_present_before_deadline', pvt.due(pvt.deadline-1) is None)
    check('stimulus_due_at_deadline', pvt.due(pvt.deadline)=='stimulus')
    onset = pvt.deadline
    pvt.present(onset-200_000, onset)
    pvt.press(onset+450_000_000)
    r = [e for e in events if e['kind']=='response'][-1]
    check('reaction_time_450ms_from_observed_draw_return', r['rt_ms']==450 and r['valid_rt'])
    pvt.press(onset+500_000_000)
    check('early_press_is_false_start_not_labeled_response', events[-1]['kind']=='false_start')
    onset = pvt.deadline
    pvt.present(onset-1, onset)
    pvt.press(onset+99_000_000)
    check('anticipation_under100ms_preserved_but_excluded', events[-1]['rt_ms']==99 and not events[-1]['valid_rt'])
    onset = pvt.deadline
    pvt.present(onset-1, onset)
    check('no_response_timeout_is_logged_missing', pvt.due(onset+10_000_000_000)=='timeout' and events[-1]['rt_ms'] is None)
    onset = pvt.deadline
    pvt.present(onset-1, onset)
    pvt.stop(onset+500_000_000, 'interrupted')
    check('interrupted_trial_not_a_negative_label', events[-2]['kind']=='trial_interrupted' and events[-1]['kind']=='pvt_ended')
    for offset in (-1, 0, 1):
        other = PVT(emit, random.Random(4), duration_s=600)
        other.start(0)
        other.present(1_999_000_000, 2_000_000_000)
        before_count = sum(e['kind']=='response' for e in events)
        result = other.press(12_000_000_000+offset)
        check(f'timeout_boundary_press_before_tick_{offset}',
              (result=='response' and sum(e['kind']=='response' for e in events)==before_count+1) if offset<0
              else (result=='late_press' and sum(e['kind']=='response' for e in events)==before_count))
    with tempfile.TemporaryDirectory(prefix='webcam_capture_test_') as tmp:
        ticks = [1_000_000_000]
        s = Session(tmp, 'SYNTHETIC', 'pvt', {'synthetic':True}, clock=lambda:ticks[0])
        origin = s.origin_ns
        s.event('pvt_started', stamp=origin, duration_s=600)
        examples = [(89.9,90.5),(90,90.1),(91,91.5),(92,92.7),(119.5,120),(93,93.05)]
        for i,(a,b) in enumerate(examples):
            s.event('stimulus', stamp=origin+int(a*1e9), trial=i)
            s.event('response', stamp=origin+int(b*1e9), trial=i,
                    onset_ns=origin+int(a*1e9), response_ns=origin+int(b*1e9),
                    rt_ms=round((b-a)*1000,6), valid_rt=b-a>=.1)
        s.event('pvt_ended', stamp=origin+600_000_000_000, reason='duration_complete')
        writer = cv2.VideoWriter(str(s.path/'face.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320,240))
        check('mp4_encoder_opens', writer.isOpened())
        with (s.path/'frame_times.jsonl').open('x', encoding='utf-8') as f:
            for i in range(24):
                image = np.full((240,320,3),i*10,dtype=np.uint8)
                writer.write(image)
                # Non-constant camera rate; container fps is deliberately different.
                read_end = origin + i*40_000_000
                f.write(json.dumps(dict(frame_index=i,read_start_ns=read_end-1_000_000,
                                        read_end_ns=read_end,t_read_end_s=i*.04))+'\n')
        writer.release()
        ticks[0] = origin+601_000_000_000
        s.finish('completed', video_file='face.mp4')
        audit = audit_session(s.path)
        check('mp4_decode_matches_frame_sidecar', audit['frames_logged']==audit['frames_decoded']==24)
        w = audit['potential_future_PVT_windows'][0]
        check('future_window_boundaries_and_minimum_count', w['n_completed_responses']==3 and w['meets_response_count_rule'] and abs(w['mean_future_rt_ms']-1300/3)<1e-6)
        check('host_timeline_not_invented_from_video_fps', abs(audit['host_measured_fps']-25)<1e-6)
        check('short_video_cannot_pass_long_task', 'camera_missing_task_end_over500ms' in audit['issues'])
        check('synthetic_fixture_never_external_validation', audit['synthetic'] and not audit['external_validation_eligible'])
        check('clock_and_video_fields_explicit', 'NOT hardware' in s.meta['clock'] and 'never frame_index' in s.meta['video_timing'])
        try:
            write_json(s.path/'session.json', {})
            prevented = False
        except FileExistsError:
            prevented = True
        check('never_overwrite_existing_session', prevented)
        try:
            Session(tmp, '../bad', 'pvt', {})
            prevented = False
        except ValueError:
            prevented = True
        check('participant_cannot_escape_output_folder', prevented)
        # Partial recording and truncation must be called out, never silently passed.
        interrupted = Session(tmp, 'SYNTHETIC_PARTIAL', 'camera_check', {'synthetic':True})
        interrupted.finish('stopped_by_user', video_file='face.mp4')
        partial = audit_session(interrupted.path)
        check('partial_or_missing_video_fail_technical_check', partial['technical_status']=='needs_review' and 'video_missing' in partial['issues'])
        check('missing_task_markers_cannot_pass', 'task_start_end_pair_missing_or_duplicated' in partial['issues'])
        missing = Session(tmp, 'SYNTHETIC_MARKERS', 'pvt', {'synthetic':True})
        missing.event('task_started', stamp=missing.origin_ns)
        missing.event('camera_recording_stopped', stamp=missing.origin_ns+600_000_000_000)
        (missing.path/'frame_times.jsonl').write_text('',encoding='utf-8')
        missing.finish('completed', video_file='face.mp4')
        check('generic_markers_cannot_replace_PVT_markers',
              'task_start_end_pair_missing_or_duplicated' in audit_session(missing.path,check_video=False)['issues'])
        import tkinter as tk
        from capture_app import App
        root = tk.Tk()
        root.withdraw()
        app = App(root, Path(tmp)/'GUI')
        root.update_idletasks()
        check('GUI_constructs_without_camera_or_recording', not app.camera.ready and app.session is None and not (Path(tmp)/'GUI').exists())
        check('Space_interceptor_precedes_button_class', app.start_btn.bindtags()[0]=='CaptureKeys')
        from unittest.mock import patch
        app.camera.ready=True
        app.consent.set(True)
        app.mode.set('PVT tự nhiên · 10 phút')
        with patch('capture_app.messagebox.showinfo') as prompt:
            app.start()
            check('PVT_waits_for_decoded_camera_check', prompt.called and app.session is None)
        app.camera_check_pass=True
        with patch('capture_app.messagebox.showinfo') as prompt:
            app.start()
            check('PVT_waits_for_completed_practice', prompt.called and app.session is None)
        app.camera.ready=False
        held = threading.Event()
        release = threading.Event()
        def block_writer():
            with app.camera.lock:
                held.set()
                release.wait(3)
        thread = threading.Thread(target=block_writer)
        thread.start()
        held.wait(1)
        app.camera.preview = np.zeros((60,80,3),dtype=np.uint8)
        try:
            start=time.perf_counter()
            app.tick()
            check('preview_never_blocks_GUI_on_writer_lock', time.perf_counter()-start<.5)
        finally:
            release.set()
            thread.join()
        root.destroy()
    return dict(status='pass', check_count=len(checks), checks=checks,
                synthetic_only=True, real_camera_opened=False, human_sessions_collected=0,
                physiological_or_physical_timing_validation=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
