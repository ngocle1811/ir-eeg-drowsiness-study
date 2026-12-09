"""Advisory framing checks, independent of yawn/drowsiness accuracy."""
from pathlib import Path
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'webcam_pvt_capture'))
import capture_app
from capture_core import Session
from framing_guide import FaceFramingDetector, FramingGuide, assess_boxes, paint_guide


class FramingTests(unittest.TestCase):
    def test_geometric_advice_and_unknown_cases(self):
        cases = [([], 'no_face'),
                 ([(460, 144, 360, 360), (10, 20, 100, 100)], 'multiple'),
                 ([(460, 144, 360, 360)], 'ready'),
                 ([(520, 204, 240, 240)], 'too_far'),
                 ([(390, 74, 500, 500)], 'too_close'),
                 ([(100, 144, 360, 360)], 'off_center'),
                 ([(0, 144, 360, 360)], 'edge')]
        for boxes, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(assess_boxes(1280, 720, boxes)['code'], expected)

    def test_local_detector_blank_image_is_unknown_and_overlay_preserves_source(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(FaceFramingDetector().analyze(frame)['code'], 'no_face')
        result = assess_boxes(1280, 720, [(460, 144, 360, 360)])
        shown = paint_guide(frame, result)
        self.assertFalse(np.any(frame))
        self.assertTrue(np.any(shown))
        self.assertFalse(np.shares_memory(shown, frame))

    def test_worker_confirms_then_expires_and_does_not_reuse_reset_result(self):
        class Detector:
            def analyze(self, frame):
                return assess_boxes(1280, 720, [(460, 144, 360, 360)])
        guide = FramingGuide(Detector)
        try:
            for number, expected in ((1, 'settling'), (2, 'ready')):
                stamp = time.perf_counter_ns()
                guide.submit(np.zeros((4, 4, 3), np.uint8), stamp)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline and (guide.latest is None or guide.latest['frame_ns'] != stamp):
                    time.sleep(0.005)
                self.assertEqual(guide.snapshot(stamp)['code'], expected)
            self.assertEqual(guide.snapshot(stamp + 1_200_000_001)['code'], 'stale')
            previous = guide.latest
            guide.reset()
            guide.latest = previous  # A late result racing with reset must not be reused.
            self.assertEqual(guide.snapshot(stamp)['code'], 'waiting')
        finally:
            guide.close()
            guide.thread.join(timeout=1)

    def test_slow_or_failed_detector_cannot_block_camera_caller(self):
        entered, release = threading.Event(), threading.Event()
        class Detector:
            def analyze(self, frame):
                entered.set()
                release.wait(2)
                raise RuntimeError('synthetic detector failure')
        guide = FramingGuide(Detector)
        try:
            frame = np.zeros((4, 4, 3), np.uint8)
            stamp = time.perf_counter_ns()
            guide.submit(frame, stamp)
            self.assertTrue(entered.wait(1))
            start = time.monotonic()
            for _ in range(20):
                guide.submit(frame, stamp)
            self.assertLess(time.monotonic() - start, 0.2)
            self.assertLessEqual(guide.jobs.qsize(), 1)
            release.set()
            deadline = time.monotonic() + 2
            while guide.latest is None and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(guide.snapshot(stamp)['code'], 'unavailable')
        finally:
            release.set()
            guide.close()
            guide.thread.join(timeout=1)

    def test_gui_uses_guide_before_recording_only_and_keeps_camera_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = tk.Tk()
            root.withdraw()
            app = capture_app.App(root, Path(tmp), quick_behavior=True)
            frame = np.full((720, 1280, 3), 100, np.uint8)
            app.camera.preview = frame
            app.camera.ready = True
            app.camera.last_frame_ns = 10_000_000_000
            app.consent.set(True)
            try:
                with patch.object(capture_app, 'now_ns', return_value=10_000_000_000), \
                     patch.object(capture_app, 'Session', side_effect=lambda base, participant, mode, metadata:
                                  Session(base, 'SYNTHETIC', mode, {**metadata, 'synthetic': True})), \
                     patch.object(app.framing, 'submit') as submit, \
                     patch.object(app.framing, 'snapshot', return_value=assess_boxes(1280, 720, [(520, 204, 240, 240)])), \
                     patch.object(app.camera, 'begin'):
                    app.tick()
                    submit.assert_called_once()
                    self.assertIn('ngồi gần', app.framing_label['text'])
                    np.testing.assert_array_equal(app.camera.preview, frame)
                    app.start()
                    self.assertEqual(app.session.meta['framing_guidance_at_start']['code'], 'too_far')
                    self.assertFalse(app.session.meta['framing_guidance_policy']['distance_cm_measured'])
                    self.assertEqual(app.framing_label['text'], '')
                    submit.reset_mock()
                    app.last_preview_ns = 0
                    app.tick()
                    submit.assert_not_called()
                    np.testing.assert_array_equal(app.camera.preview, np.full_like(frame, 100))
                    app.session.finish('synthetic_fixture')
                    app.session = None
            finally:
                app.framing.close()
                for callback in root.tk.splitlist(root.tk.call('after', 'info')):
                    root.after_cancel(callback)
                root.destroy()


if __name__ == '__main__':
    unittest.main()
