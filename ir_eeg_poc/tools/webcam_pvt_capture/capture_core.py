"""Local technical collection. No predictions, training, or clinical sleep labels."""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 'webcam_pvt_technical_v1'
MODES = {'camera_check': 120, 'practice': 60, 'pvt': 600, 'behavior_check': 240}
# Prompts describe requested actions, never automatically become behavior labels.
BEHAVIOR_STEPS = (
    (0, 30, 'quiet_start', 'Nhìn thẳng, ngồi thoải mái, không nói; chớp mắt tự nhiên.'),
    (30, 60, 'speaking', 'Nói bình thường về một việc hôm nay. Cứ ngắt câu và lấy hơi tự nhiên.'),
    (60, 90, 'singing', 'Hát một đoạn ngắn quen thuộc, âm lượng thoải mái. Không cần hát hay.'),
    (90, 120, 'sustained_vowel', 'Ngân một âm ngắn vài lần, mỗi lần 2–3 giây rồi nghỉ. Không nín thở hay cố kéo dài.'),
    (120, 150, 'hand_near_mouth', 'Đưa tay che trước miệng 2–3 giây rồi hạ xuống; lặp vài lần, không dụi mặt.'),
    (150, 180, 'hand_near_eyes', 'Đưa tay ngang phía trước mắt 1–2 giây rồi hạ xuống; không chạm hoặc dụi mắt.'),
    (180, 210, 'gentle_head_turn', 'Quay đầu nhẹ trái/phải rồi nhìn thẳng; giữ kính và ánh sáng hiện tại, không cố gây chói.'),
    (210, 240, 'quiet_end', 'Trở về tư thế ban đầu, không nói, chớp mắt tự nhiên. Không cần cố tạo ngáp.'),
)


def behavior_step(elapsed_s):
    return next((step for step in BEHAVIOR_STEPS if step[0] <= elapsed_s < step[1]), None)


def now_ns():
    return time.perf_counter_ns()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


class Session:
    def __init__(self, base, participant, mode, metadata, clock=now_ns):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', participant):
            raise ValueError('Mã người chỉ gồm chữ không dấu, số, dấu _ hoặc -, tối đa 32 ký tự.')
        if mode not in MODES:
            raise ValueError('Unknown collection mode')
        self.clock = clock
        self.origin_ns = clock()
        self.lock = threading.RLock()
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.path = Path(base) / f'{participant}_{stamp}_{mode}'
        self.path.mkdir(parents=True, exist_ok=False)
        self.meta = dict(schema=SCHEMA, participant_id=participant, mode=mode,
                         role='technical_development', synthetic=bool(metadata.pop('synthetic', False)),
                         inference_performed=False, external_validation_eligible=False,
                         origin_monotonic_ns=self.origin_ns,
                         started_utc=datetime.now(timezone.utc).isoformat(),
                         duration_planned_s=MODES[mode],
                         clock='time.perf_counter_ns; host clock, NOT hardware capture/display time',
                         video_timing='Use frame_times.jsonl, never frame_index / nominal_fps',
                         physical_latency_calibrated=False,
                         target_camera='OV5647 NoIR; this recording uses a visible-light webcam',
                         **metadata)
        write_json(self.path / 'session.json', self.meta)
        self.events = (self.path / 'events.jsonl').open('x', encoding='utf-8')
        self.event_count = 0
        self.closed = False
        self.event('session_created')

    def seconds(self, stamp=None):
        return ((self.clock() if stamp is None else stamp) - self.origin_ns) / 1e9

    def event(self, kind, stamp=None, **fields):
        with self.lock:
            if self.closed:
                return
            stamp = self.clock() if stamp is None else stamp
            row = dict(seq=self.event_count, kind=kind, monotonic_ns=stamp,
                       t_s=self.seconds(stamp), **fields)
            self.events.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            self.events.flush()
            self.event_count += 1
            return row

    def finish(self, status, **fields):
        with self.lock:
            self.event('session_finished', status=status)
            self.events.close()
            self.closed = True
            write_json(self.path / 'session_final.json', dict(
                schema=SCHEMA, status=status, ended_s=self.seconds(),
                event_count=self.event_count, external_validation_eligible=False, **fields))


class PVT:
    """State machine with injected times; observed keyboard response, not hardware RT."""
    def __init__(self, emit, rng=None, duration_s=600):
        self.emit = emit
        self.rng = rng or random.SystemRandom()
        self.duration_s = duration_s
        self.state = 'idle'
        self.trial = 0
        self.deadline = None
        self.onset = None

    def start(self, stamp):
        self.start_ns = stamp
        self.end_ns = stamp + int(self.duration_s * 1e9)
        self.emit('pvt_started', stamp=stamp, duration_s=self.duration_s,
                  task_variant='red_circle_space_key_unvalidated',
                  reference='first60s_of_PVT_not_assumed_alert')
        self._wait(stamp)

    def _wait(self, stamp):
        self.state = 'waiting'
        self.onset = None
        self.trial += 1
        self.deadline = stamp + int(self.rng.uniform(2, 10) * 1e9)

    def due(self, stamp):
        if self.state == 'idle' or self.state == 'ended':
            return None
        if stamp >= self.end_ns:
            self.stop(stamp, 'duration_complete')
            return 'end'
        if self.state == 'waiting' and stamp >= self.deadline:
            return 'stimulus'
        if self.state == 'stimulus' and stamp - self.onset >= 10_000_000_000:
            self._timeout(stamp)
            return 'timeout'
        return None

    def _timeout(self, stamp):
        self.emit('no_response', stamp=stamp, trial=self.trial, onset_ns=self.onset,
                  deadline_ns=self.onset+10_000_000_000, timeout_s=10, rt_ms=None)
        self._wait(stamp)

    def present(self, before_ns, after_ns):
        if self.state != 'waiting':
            raise ValueError('Stimulus presented out of order')
        self.state = 'stimulus'
        self.onset = after_ns
        self.emit('stimulus', stamp=after_ns, trial=self.trial,
                  planned_draw_ns=self.deadline, schedule_delay_ms=(before_ns-self.deadline)/1e6,
                  draw_begin_ns=before_ns, draw_return_ns=after_ns,
                  onset_basis='Tk draw return; physical display onset unmeasured')

    def press(self, stamp):
        if self.state in ('idle', 'ended'):
            return None
        if stamp >= self.end_ns:
            self.stop(stamp, 'duration_complete')
            return 'end'
        if self.state == 'waiting':
            self.emit('false_start', stamp=stamp, trial=self.trial)
            self._wait(stamp)
            return 'false_start'
        if stamp-self.onset >= 10_000_000_000:
            trial = self.trial
            self._timeout(stamp)
            self.emit('late_press', stamp=stamp, expired_trial=trial, valid_rt=False)
            return 'late_press'
        rt = (stamp - self.onset) / 1e6
        self.emit('response', stamp=stamp, trial=self.trial,
                  onset_ns=self.onset, response_ns=stamp, rt_ms=rt,
                  valid_rt=bool(rt >= 100),
                  exclusion_reason=None if rt >= 100 else 'anticipation_lt100ms')
        self._wait(stamp)
        return 'response'

    def stop(self, stamp, reason):
        if self.state == 'ended':
            return
        if self.state == 'stimulus':
            self.emit('trial_interrupted', stamp=stamp, trial=self.trial, onset_ns=self.onset)
        self.state = 'ended'
        self.emit('pvt_ended', stamp=stamp, reason=reason)


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def audit_session(path, check_video=True):
    """Technical checks only. Export potential target windows, never model accuracy."""
    path = Path(path)
    meta = json.loads((path / 'session.json').read_text('utf-8'))
    final_path = path / 'session_final.json'
    final = json.loads(final_path.read_text('utf-8')) if final_path.exists() else {}
    log_errors = []
    def safe_read(name):
        try:
            return read_jsonl(path / name)
        except (OSError, json.JSONDecodeError):
            log_errors.append('missing_or_truncated_' + name)
            return []
    events = safe_read('events.jsonl')
    frames = safe_read('frame_times.jsonl')
    gaps = [(b['read_end_ns'] - a['read_end_ns']) / 1e9 for a, b in zip(frames, frames[1:])]
    issues = list(log_errors)
    if final.get('status') != 'completed':
        issues.append('session_not_completed')
    if len(frames) < 2:
        issues.append('insufficient_frames')
    if any(g <= 0 for g in gaps):
        issues.append('non_increasing_camera_clock')
    if any(row['frame_index'] != i for i, row in enumerate(frames)):
        issues.append('non_contiguous_frame_index')
    if any(row['seq'] != i for i, row in enumerate(events)):
        issues.append('non_contiguous_event_sequence')
    if final.get('frames_logged') is not None and final['frames_logged'] != len(frames):
        issues.append('final_frame_count_differs')
    if gaps and max(gaps) > .5:
        issues.append('camera_gap_over_500ms')
    if any(e['kind'] in ('camera_failure', 'focus_lost', 'application_error') for e in events):
        issues.append('capture_interruption')
    decoded = None
    video_path = path / final.get('video_file', 'face.mp4')
    if check_video and video_path.exists():
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        decoded = 0
        while cap.isOpened():
            ok, _ = cap.read()
            if not ok:
                break
            decoded += 1
        cap.release()
        if decoded != len(frames):
            issues.append('decoded_video_frame_count_differs')
    elif check_video:
        issues.append('video_missing')
    trials = [e for e in events if e['kind'] == 'response']
    if len({e['trial'] for e in trials}) != len(trials):
        issues.append('duplicate_trial_response')
    if any(abs(e['rt_ms'] - (e['response_ns']-e['onset_ns'])/1e6)>1e-6 for e in trials):
        issues.append('reaction_time_clock_mismatch')
    starts = [e for e in events if e['kind'] == 'pvt_started']
    task_starts = starts if meta['mode'] in ('pvt', 'practice') else [e for e in events if e['kind'] == 'task_started']
    task_ends = ([e for e in events if e['kind'] == 'pvt_ended'] if meta['mode'] in ('pvt', 'practice') else
                 [e for e in events if e['kind'] == 'camera_recording_stopped'])
    if len(task_starts) != 1 or len(task_ends) != 1:
        issues.append('task_start_end_pair_missing_or_duplicated')
    task_duration_s = None
    if len(task_starts) == len(task_ends) == 1:
        task_duration_s = (task_ends[0]['monotonic_ns']-task_starts[0]['monotonic_ns'])/1e9
        if final.get('status') == 'completed' and not (MODES[meta['mode']] <= task_duration_s <= MODES[meta['mode']]+2):
            issues.append('completed_task_duration_outside_expected')
    camera_task_span_s = None
    if task_starts and task_ends and frames:
        first = task_starts[0]['monotonic_ns']
        last = task_ends[-1]['monotonic_ns']
        camera_task_span_s = max(0, min(last, frames[-1]['read_end_ns']) -
                                 max(first, frames[0]['read_end_ns']))/1e9
        if frames[0]['read_end_ns'] > first+500_000_000:
            issues.append('camera_missing_task_start_over500ms')
        if frames[-1]['read_end_ns'] < last-500_000_000:
            issues.append('camera_missing_task_end_over500ms')
    windows = []
    if meta['mode'] == 'pvt' and len(starts) == 1:
        origin = starts[0]['monotonic_ns']
        stop = origin + 600_000_000_000
        ends = [e for e in events if e['kind'] == 'pvt_ended']
        actual_end = ends[-1]['monotonic_ns'] if ends else origin
        for cutoff in range(60, 541, 60):
            a = origin + (cutoff + 30) * 1_000_000_000
            b = origin + (cutoff + 60) * 1_000_000_000
            values = [e['rt_ms'] for e in trials if
                      e['onset_ns'] >= a and e['response_ns'] < b and e['rt_ms'] >= 100]
            complete = b <= min(stop, actual_end)
            windows.append(dict(history_end_s=cutoff, label_start_s=cutoff+30,
                                label_end_s=cutoff+60, n_completed_responses=len(values),
                                interval_complete=complete,
                                mean_future_rt_ms=sum(values)/len(values) if values else None,
                                meets_response_count_rule=len(values) >= 3 and complete,
                                usable_for_external_validation=False))
    return dict(schema=SCHEMA, technical_status=('needs_review' if issues else
                    ('pass' if check_video else 'preliminary_video_decode_pending')),
                issues=issues, role='technical_development',
                participant_id=meta['participant_id'], mode=meta['mode'],
                synthetic=bool(meta.get('synthetic', False)),
                frames_logged=len(frames), frames_decoded=decoded,
                max_frame_gap_s=max(gaps) if gaps else None,
                camera_task_span_s=camera_task_span_s,
                task_duration_s=task_duration_s, video_decode_checked=bool(check_video),
                host_measured_fps=(len(frames)-1)/sum(gaps) if gaps and sum(gaps)>0 else None,
                response_count=len(trials), anticipations=sum(e['rt_ms']<100 for e in trials),
                false_starts=sum(e['kind']=='false_start' for e in events),
                missed_trials=sum(e['kind']=='no_response' for e in events),
                potential_future_PVT_windows=windows,
                physical_latency_calibrated=False, image_domain_validated=False,
                external_validation_eligible=False,
                note='Technical checks do not validate sleep labels, camera transfer, physical timing, or model accuracy.')


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob('*.py')}
