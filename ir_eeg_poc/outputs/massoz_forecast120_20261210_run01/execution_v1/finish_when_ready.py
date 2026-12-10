"""Finish local analysis after the already-running training job completes."""
from pathlib import Path
import subprocess
import sys
import time
import json

root=Path(__file__).resolve().parent
started=time.monotonic()
last=-1
while not (root/"training_completion.json").exists():
    done=len(list((root/"folds").glob("CAM36_*.npz")))+len(list((root/"folds").glob("GEOMETRIC_*.npz")))+len(list((root/"folds").glob("AUTHORSEQ_*.npz")))
    if done!=last:
        print(json.dumps(dict(completed_person_arms=done,total=39)),flush=True)
        last=done
    if time.monotonic()-started>8*3600:
        raise TimeoutError("No training completion after 8 hours")
    time.sleep(15)
for name in ("analyze.py","verify_results.py","report.py"):
    print("Running "+name,flush=True)
    subprocess.run([sys.executable,str(root/name)],check=True)
print("COMPARISON_REPORT_READY",flush=True)
