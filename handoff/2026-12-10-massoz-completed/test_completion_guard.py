"""An incomplete or mismatched run must never produce a completed report."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from completion_guard import require_complete


class CompletionGuardTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.write('protocol.json',{'fixture':True})
        self.completion=dict(state='completed',people=list(range(2,15)),arms=['CAM36','GEOMETRIC','AUTHORSEQ'])
        self.write('training_completion.json',self.completion)
        self.write('final_verification.json',dict(passed=True,completed_people=13,arms=3,neural_checkpoint_replays=26))
        h=hashlib.sha256((self.root/'protocol.json').read_bytes()).hexdigest()
        for person in self.completion['people']:
            for arm in self.completion['arms']:
                self.write(f'folds/{arm}_{person}.json',dict(person=person,arm=arm,protocol_sha256=h))
        self.write('analysis.json',{'results':[dict(method=a,n=215,people=13) for a in self.completion['arms']]})
    def write(self,name,value):
        p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value),encoding='utf-8')
    def test_completed(self):
        self.assertEqual(require_complete(self.root)['state'],'completed')
    def test_missing_completion(self):
        (self.root/'training_completion.json').unlink()
        with self.assertRaises(FileNotFoundError):require_complete(self.root)
    def test_partial_people(self):
        self.completion['people'].pop();self.write('training_completion.json',self.completion)
        with self.assertRaises(RuntimeError):require_complete(self.root)
    def test_stale_protocol(self):
        self.write('protocol.json',{'fixture':'changed'})
        with self.assertRaises(RuntimeError):require_complete(self.root)
    def test_failed_verification(self):
        self.write('final_verification.json',{'passed':False})
        with self.assertRaises(RuntimeError):require_complete(self.root)


if __name__=='__main__':unittest.main()
