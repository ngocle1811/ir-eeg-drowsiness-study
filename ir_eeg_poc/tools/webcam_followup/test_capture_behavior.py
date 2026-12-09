"""Exercise the new GUI path with a fake camera and an injected clock."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import tkinter as tk
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'webcam_pvt_capture'))
import capture_app
from capture_core import Session,read_jsonl


class BehaviorGuiTest(unittest.TestCase):
    def test_prompted_recording_is_not_pvt_and_emits_no_behavior_answers(self):
        with tempfile.TemporaryDirectory(prefix='behavior_fixture_') as tmp:
            root=tk.Tk();root.withdraw()
            app=capture_app.App(root,Path(tmp)/'sessions')
            ticks=[10_000_000_000]
            def synthetic_session(base,participant,mode,metadata):
                return Session(base,'SYNTHETIC',mode,{**metadata,'synthetic':True},clock=lambda:ticks[0])
            app.consent.set(True);app.camera.ready=True;app.camera_check_pass=True
            app.camera.preview=np.full((120,160,3),100,np.uint8)
            app.mode.set('Kiểm nói/hát/tay · 4 phút')
            with patch.object(capture_app,'Session',side_effect=synthetic_session),patch.object(app.camera,'begin'):
                app.start()
            session=app.session
            self.assertIsNotNone(session)
            self.assertTrue(session.meta['synthetic'])
            app.camera.index=1
            with patch.object(capture_app,'now_ns',side_effect=lambda:ticks[0]),patch.object(app,'stop') as stop:
                for seconds in (0,.1,29.999,30,60,90,120,150,180,210,239.99,240):
                    ticks[0]=10_000_000_000+int(seconds*1e9)
                    app.tick()
                    self.assertIsNone(app.engine)
                stop.assert_called_once_with('completed')
            session.finish('synthetic_test')
            rows=read_jsonl(session.path/'events.jsonl')
            prompts=[r for r in rows if r['kind']=='behavior_prompt_draw']
            self.assertEqual(len(prompts),8)
            self.assertEqual([r['scheduled_start_s'] for r in prompts],list(range(0,240,30)))
            self.assertTrue(all(r['label_scope']=='prompt_not_verified_action' for r in prompts))
            self.assertFalse(any(r['kind'] in ('pvt_started','stimulus','response') for r in rows))
            self.assertEqual(sum(r['kind']=='task_started' for r in rows),1)
            app.session=None
            root.destroy()


if __name__=='__main__':unittest.main()
