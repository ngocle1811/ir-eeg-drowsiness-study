"""Local, advisory framing only; never a visibility or drowsiness label."""
from __future__ import annotations

from pathlib import Path
import queue
import threading

import cv2

POLICY = dict(version='framing_v1', detector='opencv_haar_frontalface_default',
              face_height_fraction=[0.45, 0.65], center_x=[0.38, 0.62],
              center_y=[0.30, 0.60], max_result_age_s=1.2,
              scope='advisory_pre_recording_geometry_only',
              distance_cm_measured=False, eye_mouth_visibility_verified=False,
              accuracy_optimized_thresholds=False)


def assess_boxes(width, height, boxes):
    result = dict(code='unknown', text='', box=None, face_height_fraction=None)
    if len(boxes) == 0:
        return {**result, 'code': 'no_face',
                'text': 'Chưa tìm thấy mặt — nhìn thẳng vào camera, đưa mặt vào giữa và kiểm tra ánh sáng.'}
    if len(boxes) > 1:
        return {**result, 'code': 'multiple',
                'text': 'Có nhiều vùng giống khuôn mặt — giữ một người trong khung, tránh ảnh mặt ở nền.'}
    x, y, w, h = (float(v) for v in boxes[0])
    ratio = h / height
    cx, cy = (x + w / 2) / width, (y + h / 2) / height
    result.update(box=[x / width, y / height, w / width, h / height],
                  face_height_fraction=round(ratio, 4))
    if ratio > POLICY['face_height_fraction'][1]:
        code, text = 'too_close', 'Mặt hơi lớn — lùi ra một chút rồi giữ yên.'
    elif min(x / width, y / height, 1 - (x + w) / width, 1 - (y + h) / height) < 0.02:
        code, text = 'edge', 'Mặt sát mép hình — chỉnh camera để thấy trọn mặt, có khoảng trống quanh đầu.'
    elif ratio < POLICY['face_height_fraction'][0]:
        code, text = 'too_far', 'Mặt hơi nhỏ — ngồi gần camera hơn một chút rồi giữ yên.'
    elif not (POLICY['center_x'][0] <= cx <= POLICY['center_x'][1] and
              POLICY['center_y'][0] <= cy <= POLICY['center_y'][1]):
        code, text = 'off_center', 'Mặt lệch khung — đưa mặt về giữa khung xám hoặc chỉnh hướng camera.'
    else:
        code, text = 'ready', 'Khung mặt phù hợp — tự kiểm mắt/miệng rõ, kính không lóa rồi bấm ghi.'
    result.update(code=code, text=text)
    return result


class FaceFramingDetector:
    def __init__(self):
        path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
        self.detector = cv2.CascadeClassifier(str(path))
        if self.detector.empty():
            raise RuntimeError('Missing local face detector')

    def analyze(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 512 / width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        boxes = self.detector.detectMultiScale(cv2.equalizeHist(gray), scaleFactor=1.1,
                                               minNeighbors=6, minSize=(32, 32))
        return assess_boxes(small.shape[1], small.shape[0], boxes)


def paint_guide(frame, result):
    """Always draw on a separate preview buffer, never on recorded pixels."""
    out = frame.copy()
    height, width = out.shape[:2]
    side = height * 0.55
    left, top = int(width / 2 - side / 2), int(height * 0.45 - side / 2)
    cv2.rectangle(out, (left, top), (int(left + side), int(top + side)), (180, 180, 180), 2)
    box = result.get('box')
    if box:
        x, y, w, h = box
        color = (70, 190, 80) if result['code'] == 'ready' else (20, 180, 240)
        cv2.rectangle(out, (int(x * width), int(y * height)),
                      (int((x + w) * width), int((y + h) * height)), color, 2)
    return out


class FramingGuide:
    """Bounded background work; no camera lock or Tk calls in the worker."""
    def __init__(self, detector_factory=FaceFramingDetector):
        self.detector_factory = detector_factory
        self.jobs = queue.Queue(maxsize=1)
        self.stop_flag = threading.Event()
        self.thread = None
        self.generation = 0
        self.latest = None

    def reset(self):
        self.generation += 1
        self.latest = None
        try:
            self.jobs.get_nowait()
        except queue.Empty:
            pass

    def submit(self, frame, frame_ns):
        if self.stop_flag.is_set():
            return
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name='preview-framing', daemon=True)
            self.thread.start()
        try:
            self.jobs.put_nowait((self.generation, frame, frame_ns))
        except queue.Full:
            pass

    def snapshot(self, now_ns):
        latest = self.latest
        if latest is None or latest.get('_generation') != self.generation:
            return dict(code='waiting', text='Đang tìm khuôn mặt — nhìn thẳng và giữ yên một chút.', box=None)
        if now_ns - latest['frame_ns'] > int(POLICY['max_result_age_s'] * 1e9):
            return dict(code='stale', text='Chưa có đánh giá mới — chờ hình cập nhật, tự kiểm mắt và miệng rõ.', box=None)
        return {key: value for key, value in latest.items() if key != '_generation'}

    def _run(self):
        detector = None
        confirmed = 0
        prior_generation = -1
        while not self.stop_flag.is_set():
            try:
                generation, frame, frame_ns = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if detector is None:
                    detector = self.detector_factory()
                result = detector.analyze(frame)
                if generation != prior_generation:
                    confirmed = 0
                    prior_generation = generation
                confirmed = confirmed + 1 if result['code'] == 'ready' else 0
                if result['code'] == 'ready' and confirmed < 2:
                    result.update(code='settling', text='Khung mặt gần phù hợp — giữ tư thế khoảng 1 giây để kiểm tra.')
            except Exception:
                confirmed = 0
                result = dict(code='unavailable', box=None,
                              text='Chưa đánh giá tự động được — tự chỉnh mặt khoảng nửa chiều cao hình, mắt/miệng rõ.')
            if generation == self.generation and not self.stop_flag.is_set():
                self.latest = {**result, 'frame_ns': frame_ns, '_generation': generation}

    def close(self):
        self.stop_flag.set()

