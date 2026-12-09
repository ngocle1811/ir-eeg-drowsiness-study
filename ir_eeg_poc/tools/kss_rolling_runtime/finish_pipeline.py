"""Run only after the existing extraction completes; never start another extraction."""
import subprocess,sys,time,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'outputs/kss_rolling_runtime_20261209_run01'
deadline=time.monotonic()+3600
while not (OUT/'extraction_manifest.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('Extraction completion was not observed; inspect original session')
    time.sleep(5)
assert json.loads((OUT/'extraction_manifest.json').read_text(encoding='utf-8'))['status']=='complete'
for script,product in [('build_rolling.py','rolling_dataset.npz'),('evaluate.py','results.json'),
                       ('export_replay.py','replay/index.json'),('verify.py','verification.json')]:
    if (OUT/product).exists():raise RuntimeError('Existing product; inspect before resume: '+product)
    print('START',script,flush=True)
    subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/script)],check=True)
print('READY_FOR_UI_REVIEW',flush=True)
