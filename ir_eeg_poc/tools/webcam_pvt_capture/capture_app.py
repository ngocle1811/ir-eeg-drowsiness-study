"""Webcam + PVT-style pilot collector. Camera opens only after the user's click."""
from __future__ import annotations

import argparse
import json
import math
import platform
import queue
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

import cv2
from PIL import Image, ImageTk

from capture_core import MODES, BEHAVIOR_STEPS, behavior_step, PVT, Session, audit_session, now_ns, source_hashes, write_json
from framing_guide import FramingGuide, POLICY as FRAMING_POLICY, paint_guide

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / 'ir_eeg_poc/outputs/webcam_technical_20261208'


class Camera:
    def __init__(self):
        self.lock = threading.RLock()
        self.stop_flag = threading.Event()
        self.messages = queue.Queue()
        self.preview = None
        self.ready = False
        self.session = None
        self.writer = None
        self.frames_file = None
        self.index = 0
        self.info = {}
        self.last_frame_ns = None
        self.open_started_ns = None

    def open(self, index):
        self.open_started_ns = now_ns()
        self.thread = threading.Thread(target=self._run, args=(index,), daemon=True)
        self.thread.start()

    def _run(self, index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                raise RuntimeError('Không mở được webcam. Đóng Teams/Zoom/Camera và kiểm quyền camera của Windows.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            self.info = dict(camera_index=index, backend=cap.getBackendName(),
                             requested_width=1280, requested_height=720, requested_fps=30,
                             driver_width=cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                             driver_height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                             driver_fps=cap.get(cv2.CAP_PROP_FPS),
                             auto_exposure=cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                             exposure=cap.get(cv2.CAP_PROP_EXPOSURE),
                             sensor_capture_timestamps_available=False)
            failures = 0
            while not self.stop_flag.is_set():
                begin = now_ns()
                ok, frame = cap.read()
                end = now_ns()
                if not ok:
                    failures += 1
                    if failures > 10:
                        raise RuntimeError('Webcam ngừng trả hình. Phiên được giữ lại và đánh dấu gián đoạn.')
                    continue
                failures = 0
                self.last_frame_ns = end
                with self.lock:
                    self.preview = frame
                    self.ready = True
                    if self.session is not None:
                        before_write = now_ns()
                        self.writer.write(frame)
                        after_write = now_ns()
                        row = dict(frame_index=self.index, read_start_ns=begin, read_end_ns=end,
                                   t_read_start_s=self.session.seconds(begin),
                                   t_read_end_s=self.session.seconds(end),
                                   write_start_ns=before_write, write_end_ns=after_write,
                                   timing_basis='host_read_return_not_sensor_exposure')
                        self.frames_file.write(json.dumps(row) + '\n')
                        if self.index % 30 == 0:
                            self.frames_file.flush()
                        self.index += 1
        except Exception as exc:
            self.messages.put(str(exc))
        finally:
            cap.release()
            self.ready = False
            try:
                self.end()
            except RuntimeError:
                pass

    def begin(self, session):
        with self.lock:
            if not self.ready or self.preview is None:
                raise RuntimeError('Chờ webcam có hình trước khi ghi.')
            h, w = self.preview.shape[:2]
            self.video_name = 'face.mp4'
            self.writer = cv2.VideoWriter(str(session.path/self.video_name),
                                          cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
            if not self.writer.isOpened():
                self.writer.release()
                raise RuntimeError('Không khởi tạo được bộ ghi MP4; chưa bắt đầu phiên.')
            self.frames_file = (session.path/'frame_times.jsonl').open('x', encoding='utf-8')
            self.index = 0
            self.session = session
            session.event('camera_recording_started', width=w, height=h, nominal_container_fps=30,
                          video_file=self.video_name, **self.info)

    def end(self):
        if not self.lock.acquire(timeout=2):
            raise RuntimeError('Bộ ghi video chưa trả về; giữ phiên gián đoạn để kiểm, không tiếp tục bài.')
        try:
            n = self.index
            if self.writer is not None:
                self.writer.release()
                self.writer = None
            if self.frames_file is not None:
                self.frames_file.close()
                self.frames_file = None
            if self.session is not None:
                self.session.event('camera_recording_stopped', frames=n)
            self.session = None
            return n
        finally:
            self.lock.release()


class App:
    def __init__(self, root, output, quick_behavior=False):
        self.root, self.output = root, Path(output)
        self.quick_behavior = quick_behavior
        self.camera = Camera()
        self.session = None
        self.engine = None
        self.held = False
        self.last_preview_ns = 0
        self.framing = FramingGuide()
        self.last_framing_submit_ns = 0
        self.qc_messages = queue.Queue()
        self.camera_check_pass = False
        self.practice_pass = False
        self.root.title('Quay nhanh nói/hát/tay · 4 phút' if quick_behavior else 'Quay webcam + PVT · thử cách ghi')
        self.root.geometry('1080x790')
        self.root.minsize(900, 700)
        self.root.configure(bg='#f4f6f8')
        self.participant = tk.StringVar(value='P001')
        self.camera_index = tk.StringVar(value='0')
        self.camera_name = tk.StringVar(value='Webcam laptop/chưa rõ model')
        self.mode = tk.StringVar(value='Kiểm nói/hát/tay · 4 phút' if quick_behavior else 'Kiểm camera · 2 phút')
        self.consent = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Đồng ý ghi → Mở camera → Xem hình → Hình rõ — ghi 4 phút.' if quick_behavior else
                                 '1. Điền mã người. 2. Mở camera và chỉnh khung. 3. Chọn bài rồi bắt đầu.')
        self.build_ui()
        self.root.bind('<KeyPress-space>', self.press)
        self.root.bind('<KeyRelease-space>', lambda e: setattr(self, 'held', False))
        self.root.bind('<Escape>', lambda e: self.stop('stopped_by_user'))
        self.root.bind('<FocusOut>', self.focus_event)
        self.root.bind('<KeyPress-Tab>', lambda e: 'break' if self.session is not None else None)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after(30, self.tick)
        self.root.bind_class('CaptureKeys', '<KeyPress-space>', self.press)
        self.root.bind_class('CaptureKeys', '<KeyRelease-space>', self.release)
        def tag_tree(widget):
            widget.bindtags(('CaptureKeys',) + widget.bindtags())
            for child in widget.winfo_children():
                tag_tree(child)
        tag_tree(self.root)

    def build_ui(self):
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill='both', expand=True)
        ttk.Label(main, text='Quay nhanh nói / hát / tay · 4 phút' if self.quick_behavior else
                  'Ghi dữ liệu thử · webcam & thời gian phản ứng', font=('Segoe UI', 19, 'bold')).pack(anchor='w')
        ttk.Label(main, text='Làm theo 8 đoạn hướng dẫn. Video lưu trên máy, không ghi âm.' if self.quick_behavior else
                  'Dữ liệu lưu trên máy. Bản này kiểm cách ghi; chưa chấm mô hình hoặc chẩn đoán buồn ngủ.', wraplength=980).pack(anchor='w', pady=(6, 12))
        form = ttk.Frame(main)
        form.pack(fill='x')
        for col, (label, variable, width) in enumerate([
                ('Mã người (không dùng tên thật)', self.participant, 16),
                ('Camera số', self.camera_index, 8), ('Tên webcam', self.camera_name, 36)]):
            ttk.Label(form, text=label).grid(row=0, column=col, sticky='w', padx=(0, 14))
            ttk.Entry(form, textvariable=variable, width=width).grid(row=1, column=col, sticky='w', padx=(0, 14))
        self.open_btn = ttk.Button(form, text='Mở camera', command=self.open_camera)
        self.open_btn.grid(row=1, column=3, padx=12)
        ttk.Checkbutton(main, text='Tôi đồng ý ghi video khuôn mặt cho lượt kiểm này; có thể dừng bất cứ lúc nào.' if self.quick_behavior else
                        'Tôi đồng ý ghi khuôn mặt và phản ứng cho thử nghiệm này; có thể dừng bất cứ lúc nào.', variable=self.consent).pack(anchor='w', pady=12)
        row = ttk.Frame(main)
        row.pack(fill='x', pady=(0, 10))
        self.mode_box = ttk.Combobox(row, state='readonly', textvariable=self.mode, width=31,
                                   values=['Kiểm nói/hát/tay · 4 phút'] if self.quick_behavior else
                                   ['Kiểm camera · 2 phút', 'Làm quen PVT · 1 phút', 'PVT tự nhiên · 10 phút', 'Kiểm nói/hát/tay · 4 phút'])
        self.mode_box.pack(side='left')
        self.start_btn = ttk.Button(row, text='Hình rõ — ghi 4 phút' if self.quick_behavior else 'Bắt đầu ghi', command=self.start)
        self.start_btn.pack(side='left', padx=12)
        self.stop_btn = ttk.Button(row, text='Dừng và lưu (Esc)', command=lambda: self.stop('stopped_by_user'))
        self.stop_btn.pack(side='left')
        ttk.Button(row, text='Mở thư mục lưu', command=self.open_output).pack(side='right')
        self.stimulus = tk.Label(main, text='Chưa ghi', bg='#111b2e', fg='#f4f6f8', font=('Segoe UI', 32 if self.quick_behavior else 48), height=1 if self.quick_behavior else 2)
        self.stimulus.pack(fill='x', pady=8)
        self.hint = ttk.Label(main, text='Xem hình: cả hai mắt và miệng trong khung, đủ sáng, giữ kính. Khi hình rõ, bấm nút ghi; hướng dẫn sẽ tự đổi.' if self.quick_behavior else
                              'Khi làm PVT: bấm SPACE một lần ngay khi thấy vòng tròn đỏ. Không giữ phím hoặc đoán trước.',
                              wraplength=980, font=('Segoe UI', 13))
        self.hint.pack(anchor='w', pady=5)
        self.framing_label = ttk.Label(main, text='Bật camera để nhận nhắc: gần hơn, lùi ra hoặc đưa mặt vào giữa khung.',
                                       wraplength=840, font=('Segoe UI', 12, 'bold'), foreground='#5d6470')
        self.framing_label.pack(anchor='w', pady=(2, 2))
        self.preview = ttk.Label(main, text='Hình xem trước sẽ hiện ở đây sau khi bạn bấm Mở camera.', anchor='center')
        self.preview.pack(fill='both', expand=True, pady=8)
        ttk.Label(main, textvariable=self.status, wraplength=980, font=('Segoe UI', 10)).pack(anchor='w', pady=5)
        ttk.Label(main, text='Ngồi tại bàn, đủ sáng; đeo kính như bình thường. Không cần cố ngáp hoặc cố tạo buồn ngủ.' if self.quick_behavior else
                  'Ngồi tại bàn, đủ sáng. Không cần cố thức khuya hay cố tỏ ra buồn ngủ. PVT: bài bấm phím đo phản ứng.', wraplength=980).pack(anchor='w')

    def open_output(self):
        import os
        self.output.mkdir(parents=True, exist_ok=True)
        os.startfile(self.output)

    def open_camera(self):
        if not self.consent.get():
            messagebox.showinfo('Chưa mở camera', 'Đọc và đánh dấu đồng ý trước khi mở camera.', parent=self.root)
            return
        try:
            index = int(self.camera_index.get())
            if index < 0:
                raise ValueError()
        except ValueError:
            messagebox.showerror('Camera số', 'Nhập số 0, 1 hoặc 2 tương ứng camera của máy.', parent=self.root)
            return
        self.open_btn.configure(state='disabled')
        self.camera_check_pass = False
        self.practice_pass = False
        self.last_preview_ns = 0
        self.last_framing_submit_ns = 0
        self.framing.reset()
        if self.camera.stop_flag.is_set():
            self.camera = Camera()
        self.camera.open(index)
        self.status.set('Đang mở webcam. Khi có hình, đặt camera ngang tầm mắt; nhìn rõ cả mắt, lông mày và miệng.')

    def start(self):
        if self.session is not None:
            return
        if not self.consent.get() or not self.camera.ready:
            messagebox.showinfo('Chưa sẵn sàng', 'Cần đồng ý và có hình webcam trước khi ghi.', parent=self.root)
            return
        if shutil.disk_usage(self.output.parent if self.output.parent.exists() else ROOT).free < 3e9:
            messagebox.showerror('Thiếu chỗ lưu', 'Cần ít nhất 3 GB trống cho buổi thử.', parent=self.root)
            return
        mode = {'Kiểm camera · 2 phút':'camera_check', 'Làm quen PVT · 1 phút':'practice', 'PVT tự nhiên · 10 phút':'pvt',
                'Kiểm nói/hát/tay · 4 phút':'behavior_check'}[self.mode.get()]
        quick_preview = self.quick_behavior and mode == 'behavior_check'
        preview_now = now_ns()
        if quick_preview and (self.camera.preview is None or not self.last_preview_ns or
                              preview_now-self.last_preview_ns > 500_000_000 or
                              self.camera.last_frame_ns is None or preview_now-self.camera.last_frame_ns > 500_000_000):
            messagebox.showinfo('Chờ hình xem trước', 'Chờ webcam có hình mới và nhìn rõ mắt, miệng rồi bấm ghi.', parent=self.root)
            return
        if mode != 'camera_check' and not quick_preview and not self.camera_check_pass:
            messagebox.showinfo('Kiểm lượt camera trước', 'Hoàn tất lượt kiểm camera 2 phút và chờ thông báo kiểm tệp đạt trước khi đi tiếp.', parent=self.root)
            return
        if mode == 'pvt' and not self.practice_pass:
            messagebox.showinfo('Làm quen trước', 'Hoàn tất lượt tập bấm 1 phút và chờ kiểm tệp đạt trước bài 10 phút.', parent=self.root)
            return
        kss = None
        if mode == 'pvt':
            kss = simpledialog.askinteger('Mức buồn ngủ trước phiên',
                'Tự chọn KSS 1–9 theo bảng trong hướng dẫn.\n1: cực kỳ tỉnh táo; 9: rất buồn ngủ, phải cố để thức.\nĐây là cảm nhận của bạn, không phải điểm của máy.', minvalue=1, maxvalue=9, parent=self.root)
            if kss is None:
                return
        try:
            self.session = Session(self.output, self.participant.get().strip(), mode,
                                   dict(camera_description=self.camera_name.get().strip(),
                                        consent_recorded=True, kss_before=kss,
                                        code_sha256=source_hashes(),
                                        operating_system=platform.platform(),
                                        python_version=platform.python_version(),
                                        opencv_version=cv2.__version__,
                                        display_width_px=self.root.winfo_screenwidth(),
                                        display_height_px=self.root.winfo_screenheight(),
                                        enacted_actions=(mode in ('camera_check','behavior_check')),
                                        protocol_id='webcam_followup_20261207',
                                        intended_condition='focused_quiet' if mode=='pvt' else mode,
                                        prompted_actions_are_labels=False,
                                        preflight='quick_visual_preview' if quick_preview else 'standard_camera_practice_sequence',
                                        visual_preview_confirmed_by_start_button=quick_preview,
                                        camera_check_recording_passed=self.camera_check_pass,
                                        framing_guidance_policy=FRAMING_POLICY,
                                        framing_guidance_at_start=self.framing.snapshot(preview_now),
                                        audio_recorded=False))
            if mode == 'behavior_check':
                self.session.event('behavior_protocol', steps=BEHAVIOR_STEPS,
                                   label_scope='requested_actions_only_not_observed_behavior')
            self.camera.begin(self.session)
            self.framing.reset()
            self.framing_label.configure(text='')
            self.session.event('kss_before', value=kss, label_scope='pre_session_self_report')
            self.session.event('awaiting_first_frame')
            self.started = None
            self.markers_done = set()
            self.engine = None
            self.held = False
            self.behavior_prompt = None
            self.behavior_countdown = None
            self.start_btn.configure(state='disabled')
            self.mode_box.configure(state='disabled')
            self.root.focus_set()
            self.status.set('Đang ghi. Giữ cửa sổ này ở trước; chuyển ứng dụng sẽ dừng phiên để giữ dấu vết gián đoạn.')
        except Exception as exc:
            if self.session is not None:
                self.camera.end()
                self.session.event('application_error', detail=str(exc))
                self.session.finish('failed_to_start')
                self.session = None
            messagebox.showerror('Chưa ghi được', str(exc), parent=self.root)

    def press(self, event=None):
        if self.engine is None:
            return None
        if self.held:
            return 'break'
        self.held = True
        if self.engine is not None:
            result = self.engine.press(now_ns())
            if result == 'end':
                self.stop('completed')
            elif result:
                self.stimulus.configure(text='+', fg='#aebed1')
        return 'break'

    def release(self, event=None):
        self.held = False
        return 'break' if self.engine is not None else None

    def focus_event(self, event):
        if self.session is not None:
            self.session.event('focus_change', widget=str(event.widget))
            self.root.after_idle(self.check_focus)

    def check_focus(self):
        if self.session is not None and self.root.focus_displayof() is None:
            self.held = False
            self.session.event('focus_lost')
            self.stop('interrupted_focus_loss')

    def tick(self):
        try:
            qc = self.qc_messages.get_nowait()
        except queue.Empty:
            qc = None
        if qc is not None:
            if qc['mode'] == 'camera_check':
                self.camera_check_pass = qc['passed']
            if qc['mode'] == 'practice':
                self.practice_pass = qc['passed']
            if self.session is None:
                self.status.set(('Kiểm tệp đạt. Xem lại mặt/mắt rõ trước khi sang lượt tiếp. ' if qc['passed'] else
                                 'Tệp hoặc thời gian chưa đạt. Giữ phiên để kiểm; cần thử lại lượt ngắn. ') + qc['path'])
        try:
            error = self.camera.messages.get_nowait()
        except queue.Empty:
            error = None
        if error:
            if self.session:
                self.session.event('camera_failure', detail=error)
                self.stop('interrupted_camera')
            self.status.set(error)
            self.camera.stop_flag.set()
            self.open_btn.configure(state='normal')
        stamp = now_ns()
        if self.camera.open_started_ns is not None and not self.camera.stop_flag.is_set():
            last = self.camera.last_frame_ns or self.camera.open_started_ns
            limit_s = 3 if self.camera.last_frame_ns is not None else 10
            if stamp-last > limit_s*1e9:
                self.camera.stop_flag.set()
                if self.session is not None:
                    self.session.event('camera_failure', detail='no_camera_frame_within_watchdog_limit')
                    self.stop('interrupted_camera_timeout')
                self.status.set('Webcam không trả hình đúng hạn. Phiên đã được giữ lại; đóng bộ ghi rồi kiểm lại webcam.')
        if self.session is not None:
            mode = self.session.meta['mode']
            if self.started is None and self.camera.index > 0:
                self.started = stamp
                self.session.event('task_started', stamp=stamp, mode=mode)
                if mode in ('pvt', 'practice'):
                    self.engine = PVT(self.session.event, duration_s=MODES[mode])
                    self.engine.start(stamp)
                    self.stimulus.configure(text='+', fg='#aebed1')
                    self.preview.configure(image='', text='Hình xem trước tạm ẩn để bạn tập trung bấm phím. Camera vẫn đang ghi.')
                    self.hint.configure(text='Tập trung nhìn tín hiệu và bấm SPACE; hạn chế nói/hát. Chớp mắt, ngáp tự nhiên thì cứ để xảy ra. Không cần cố tạo buồn ngủ.')
                else:
                    self.stimulus.configure(text='Kiểm hình', fg='#f4f6f8')
            if self.started is not None:
                elapsed = (stamp-self.started)/1e9
                if mode == 'camera_check':
                    for marker_s in (10, 60, 110):
                        if elapsed >= marker_s and marker_s not in self.markers_done:
                            self.markers_done.add(marker_s)
                            before = now_ns()
                            self.stimulus.configure(bg='white', fg='#111b2e', text=f'Mốc {marker_s}')
                            self.root.update_idletasks()
                            self.session.event('sync_marker_draw', stamp=now_ns(),
                                               marker_id=marker_s, draw_begin_ns=before,
                                               visibility_in_camera='unverified')
                            self.root.after(500, self.restore_marker)
                    steps = [(30, '0–30 giây: nhìn thẳng, chớp mắt tự nhiên.'),
                             (50, '30–50 giây: nhắm mắt nhẹ 1–2 giây, mở lại; thử 3 lần.'),
                             (70, '50–70 giây: há miệng rồi khép, nói một câu ngắn.'),
                             (90, '70–90 giây: nhìn lệch trái/phải nhẹ rồi trở về giữa.'),
                             (120, '90–120 giây: nhìn thẳng; kiểm cả hai mắt, lông mày và miệng.')]
                    self.hint.configure(text=next((text for end,text in steps if elapsed<end),'Đã xong.'))
                    if elapsed >= MODES[mode]:
                        self.stop('completed')
                elif mode == 'behavior_check':
                    step = behavior_step(elapsed)
                    remaining = max(0, math.ceil(MODES[mode]-elapsed))
                    countdown = (step[2] if step else 'finished', remaining)
                    if countdown != self.behavior_countdown:
                        self.behavior_countdown = countdown
                        self.stimulus.configure(
                            text=f'Đoạn {int(step[0]/30)+1}/8 · Còn {remaining//60:02d}:{remaining%60:02d}' if step else 'Đang lưu',
                            fg='#f4f6f8')
                    if step is not None and step[2] != self.behavior_prompt:
                        self.behavior_prompt = step[2]
                        self.hint.configure(text=step[3])
                        self.root.update_idletasks()
                        self.session.event('behavior_prompt_draw', stamp=now_ns(),
                            prompt_id=step[2], scheduled_start_s=step[0], scheduled_end_s=step[1],
                            instruction_vi=step[3], label_scope='prompt_not_verified_action')
                    if elapsed >= MODES[mode]:
                        self.stop('completed')
                elif self.engine is not None:
                    action = self.engine.due(stamp)
                    if action == 'stimulus':
                        before = now_ns()
                        self.stimulus.configure(text='●', fg='#ff5050')
                        self.root.update_idletasks()
                        self.engine.present(before, now_ns())
                    elif action == 'timeout':
                        self.stimulus.configure(text='+', fg='#aebed1')
                    elif action == 'end':
                        self.stop('completed')
        show_preview = self.session is None or self.session.meta['mode'] in ('camera_check','behavior_check')
        if show_preview and self.camera.preview is not None and stamp-self.last_preview_ns>180_000_000:
            if self.camera.lock.acquire(blocking=False):
                try:
                    frame = self.camera.preview.copy()
                finally:
                    self.camera.lock.release()
                if self.session is None:
                    camera_stamp = self.camera.last_frame_ns
                    if camera_stamp is None or stamp-camera_stamp > 500_000_000 or not self.camera.ready:
                        guidance = dict(code='stale', text='Chờ hình camera mới — chưa đánh giá được khung mặt.', box=None)
                    else:
                        if stamp-self.last_framing_submit_ns >= 400_000_000:
                            self.framing.submit(frame, camera_stamp)
                            self.last_framing_submit_ns = stamp
                        guidance = self.framing.snapshot(stamp)
                    self.framing_label.configure(text=guidance['text'],
                        foreground='#167037' if guidance['code']=='ready' else '#8a5300')
                    frame = paint_guide(frame, guidance)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame)
                image.thumbnail((680, 300) if self.quick_behavior else (510, 240))
                self.photo = ImageTk.PhotoImage(image)
                self.preview.configure(image=self.photo, text='')
                self.last_preview_ns = stamp
        self.root.after(10, self.tick)

    def restore_marker(self):
        self.stimulus.configure(bg='#111b2e')
        if self.session is not None and self.session.meta['mode']=='camera_check':
            self.stimulus.configure(text='Kiểm hình', fg='#f4f6f8')

    def stop(self, status):
        session = self.session
        if session is None:
            return
        self.session = None
        if self.engine is not None:
            self.engine.stop(now_ns(), status)
        self.engine = None
        writer_finalized = True
        try:
            frames = self.camera.end()
        except RuntimeError as exc:
            self.camera.stop_flag.set()
            frames = self.camera.index
            writer_finalized = False
            status = 'interrupted_video_writer'
            session.event('camera_failure', detail=str(exc))
        session.event('video_finalize_result', frames=frames, succeeded=writer_finalized)
        write_json(session.path/'capture_complete.json', dict(status=status, frames_logged=frames,
                           video_file='face.mp4', t_s=session.seconds(), writer_finalized=writer_finalized))
        after = None
        if status == 'completed' and session.meta['mode']=='pvt':
            after = simpledialog.askinteger('Mức buồn ngủ sau phiên', 'KSS sau phiên: chọn 1–9 như trong hướng dẫn.\nCó thể Hủy nếu chưa muốn trả lời.', minvalue=1, maxvalue=9, parent=self.root)
            session.event('kss_after', value=after, label_scope='post_session_self_report')
        if writer_finalized and session.meta['mode'] in ('pvt','behavior_check'):
            note = simpledialog.askstring('Ghi chú sau lượt quay',
                'Có gián đoạn, ngáp tự nhiên hoặc đoạn nào làm khác hướng dẫn không?\nGhi điều bạn nhớ; không cần đoán mốc. Để trống hoặc Hủy nếu không có.', parent=self.root)
            session.event('participant_note', text=note, label_scope='retrospective_self_report_not_frame_label')
        session.finish(status, frames_logged=frames, video_file='face.mp4', kss_after=after,
                       writer_finalized=writer_finalized)
        self.stimulus.configure(text='Đã lưu', fg='#7cdaa3')
        self.stimulus.configure(bg='#111b2e')
        self.start_btn.configure(state='normal')
        self.mode_box.configure(state='readonly')
        self.hint.configure(text='Đã giữ video và thời gian từng khung. Phiên dừng sớm vẫn được lưu và đánh dấu đúng trạng thái.')
        self.status.set(f'{status} · {frames} khung · {session.path}')
        try:
            write_json(session.path/'quick_check.json', audit_session(session.path, check_video=False))
        except Exception as exc:
            self.status.set(f'Đã lưu ở {session.path}; kiểm dữ liệu cần xem lại: {exc}')
        if writer_finalized:
            self.status.set(f'Đã lưu. Đang kiểm toàn video; đợi thông báo trước lượt tiếp. {session.path}')
            def check_saved():
                try:
                    result = audit_session(session.path, check_video=True)
                    write_json(session.path/'full_check.json', result)
                    passed = result['technical_status']=='pass'
                except Exception:
                    passed = False
                self.qc_messages.put(dict(mode=session.meta['mode'], passed=passed, path=str(session.path)))
            threading.Thread(target=check_saved, daemon=True).start()

    def close(self):
        if self.session:
            self.stop('stopped_by_user')
        self.camera.stop_flag.set()
        self.framing.close()
        try:
            self.camera.end()
        except RuntimeError:
            pass
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--quick-behavior', action='store_true',
                        help='Start directly in the 4-minute behavior mode after visual preview; PVT prerequisites stay unchanged.')
    args = parser.parse_args()
    root = tk.Tk()
    App(root, args.output, quick_behavior=args.quick_behavior)
    root.mainloop()


if __name__ == '__main__':
    main()
