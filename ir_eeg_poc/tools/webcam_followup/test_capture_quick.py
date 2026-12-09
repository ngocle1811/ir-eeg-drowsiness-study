"""Synthetic GUI checks; no human recording or accuracy claims."""
import json
from pathlib import Path
import sys
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'webcam_pvt_capture'))
import capture_app
from capture_core import Session, read_jsonl


class QuickCaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='quick_capture_fixture_')
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = capture_app.App(self.root, Path(self.tmp.name) / 'sessions', quick_behavior=True)
        self.ticks = [10_000_000_000]
        self.app.consent.set(True)
        self.app.camera.ready = True
        self.app.camera.preview = np.full((120, 160, 3), 100, np.uint8)
        self.app.camera.last_frame_ns = self.ticks[0]
        self.app.last_preview_ns = self.ticks[0]

    def tearDown(self):
        if self.app.session is not None:
            self.app.session.finish('synthetic_cleanup')
            self.app.session = None
        for callback in self.root.tk.splitlist(self.root.tk.call('after', 'info')):
            self.root.after_cancel(callback)
        self.root.destroy()
        self.tmp.cleanup()

    def synthetic_session(self, base, participant, mode, metadata):
        return Session(base, 'SYNTHETIC', mode, {**metadata, 'synthetic': True}, clock=lambda: self.ticks[0])

    def test_quick_start_runs_all_prompts_without_pvt_prerequisites(self):
        app = self.app
        self.assertFalse(app.camera_check_pass)
        self.assertFalse(app.practice_pass)
        self.assertEqual(tuple(app.mode_box['values']), ('Kiểm nói/hát/tay · 4 phút',))
        with patch.object(capture_app, 'now_ns', side_effect=lambda: self.ticks[0]), \
             patch.object(capture_app, 'Session', side_effect=self.synthetic_session), \
             patch.object(app.camera, 'begin'):
            app.start()
            session = app.session
            self.assertIsNotNone(session)
            self.assertEqual(session.meta['preflight'], 'quick_visual_preview')
            self.assertTrue(session.meta['visual_preview_confirmed_by_start_button'])
            self.assertFalse(session.meta['camera_check_recording_passed'])
            self.assertFalse(session.meta['prompted_actions_are_labels'])
            app.camera.index = 1
            with patch.object(app, 'stop') as stop:
                for seconds in (0, 1, 29.999, 30, 60, 90, 120, 150, 180, 210, 239.99, 240):
                    self.ticks[0] = 10_000_000_000 + int(seconds * 1e9)
                    app.tick()
                    self.assertIsNone(app.engine)
                    self.assertIsNone(app.press())
                    if seconds == 0:
                        self.assertEqual(app.stimulus['text'], 'Đoạn 1/8 · Còn 04:00')
                    elif seconds == 30:
                        self.assertEqual(app.stimulus['text'], 'Đoạn 2/8 · Còn 03:30')
                    elif seconds == 239.99:
                        self.assertEqual(app.stimulus['text'], 'Đoạn 8/8 · Còn 00:01')
                stop.assert_called_once_with('completed')
            session.finish('synthetic_test')
            app.session = None
        rows = read_jsonl(session.path / 'events.jsonl')
        prompts = [row for row in rows if row['kind'] == 'behavior_prompt_draw']
        self.assertEqual([row['scheduled_start_s'] for row in prompts], list(range(0, 240, 30)))
        self.assertTrue(all(row['label_scope'] == 'prompt_not_verified_action' for row in prompts))
        self.assertFalse(any(row['kind'] in ('pvt_started', 'stimulus', 'response') for row in rows))

    def test_missing_consent_or_preview_never_creates_session(self):
        app = self.app
        cases = [
            ('consent', app.consent, False),
            ('ready', app.camera, False),
            ('preview', app.camera, None),
            ('last_frame_ns', app.camera, None),
            ('last_frame_ns', app.camera, self.ticks[0] - 500_000_001),
            ('last_preview_ns', app, 0),
            ('last_preview_ns', app, self.ticks[0] - 500_000_001),
        ]
        with patch.object(capture_app, 'now_ns', return_value=self.ticks[0]), \
             patch.object(capture_app.messagebox, 'showinfo') as info, \
             patch.object(capture_app, 'Session') as make_session:
            for field, owner, value in cases:
                with self.subTest(field=field, value=str(value)):
                    old = owner.get() if field == 'consent' else getattr(owner, field)
                    if field == 'consent':
                        owner.set(value)
                    else:
                        setattr(owner, field, value)
                    info.reset_mock()
                    app.start()
                    self.assertIsNone(app.session)
                    info.assert_called_once()
                    make_session.assert_not_called()
                    if field == 'consent':
                        owner.set(old)
                    else:
                        setattr(owner, field, old)

    def test_pvt_still_requires_camera_check_and_practice(self):
        app = self.app
        app.mode.set('PVT tự nhiên · 10 phút')
        with patch.object(capture_app.messagebox, 'showinfo') as info, \
             patch.object(capture_app, 'Session') as make_session:
            for quick in (False, True):
                app.quick_behavior = quick
                app.camera_check_pass = False
                app.start()
                self.assertEqual(info.call_args.args[0], 'Kiểm lượt camera trước')
                app.camera_check_pass = True
                app.start()
                self.assertEqual(info.call_args.args[0], 'Làm quen trước')
                make_session.assert_not_called()


if __name__ == '__main__':
    unittest.main()
