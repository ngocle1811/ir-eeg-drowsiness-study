"""Build a small GPU notebook using the same attached private ONNX input."""
import base64,io,json,zipfile
from pathlib import Path

P=Path(__file__).resolve().parent
nb=json.loads((P/'UTA_FROZEN_EVALUATION.ipynb').read_text())
s=''.join(nb['cells'][1]['source']);start=s.index("BUNDLE='")+8;end=s.index("'",start)
old=zipfile.ZipFile(io.BytesIO(base64.b64decode(s[start:end])));buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
    for name in old.namelist():
        local=P/Path(name).name
        z.writestr(name,local.read_bytes() if name.startswith('plans/20261205_new_people_validation/') else old.read(name))
    for name in ['uta_gpu_runtime.py','validate_uta_gpu.py']:
        z.writestr('plans/20261205_new_people_validation/'+name,(P/name).read_bytes())
s=s[:start]+base64.b64encode(buffer.getvalue()).decode()+s[end:]
s=s.replace("'onnxruntime==1.23.2'","'onnxruntime-gpu[cuda,cudnn]==1.23.2','onnx==1.17.0'")
s=s.replace('/kaggle/working/uta_py311','/tmp/uta_py311')
s=s.replace('import sys,subprocess,base64,zipfile,io',
    "import sys,subprocess,base64,zipfile,io\nsubprocess.check_call(['nvidia-smi','--query-gpu=name,driver_version','--format=csv'])")
nb['cells'][1]['source']=s.splitlines(True)
nb['cells'][0]['source']=[
    '# UTA: GPU batches, frozen models trained on DROZY\n',
    'Select an NVIDIA GPU in Kaggle. Keep both existing Inputs (UTA videos and UTA Landmark Models Frozen V2).\n',
    'FP32 PFLD batches32 on GPU0; CPU decoding and YuNet. No classifier retraining or target tuning.\n',
    'First: CPU/GPU parity and timing on120seconds of alert videos from technical people17,31,45. Stop on drift or unavailable CUDA.\n',
    'Then: people1..21 excluding17 (20people), first600seconds per video, UTA0 versus5+10.\n',
    'Known-alert reference from first3 windows of video0; chronology not assumed. Exploratory transfer; UTA labels are not numeric measured KSS.\n']
nb['cells'][2]['source']=[
    "CHECK=Path('/kaggle/working/uta_gpu_check')\n",
    "subprocess.check_call([PY,'-u',str(ROOT/'plans/20261205_new_people_validation/validate_uta_gpu.py'),'--videos',str(VIDEOS),'--models',str(ROOT/'models'),'--out',str(CHECK),'--batch-size','32'])\n",
    "import json\n",
    "report=json.loads((CHECK/'gpu_validation.json').read_text());assert report['passed'] and report['gpu_tested']\n",
    "print('CPU/GPU parity passed. Measured speedup on3technical clips:',round(report['measured_speedup'],3))\n"]
nb['cells'][3]['source']=[
    "subprocess.check_call([PY,'-u',str(ROOT/'plans/20261205_new_people_validation/run_uta_evaluation.py'),'--videos',str(VIDEOS),'--models',str(ROOT/'models'),'--out','/kaggle/working/uta_evaluation_gpu','--role','evaluation','--jobs','2','--device','cuda','--batch-size','32','--gpu-check',str(CHECK/'gpu_validation.json')])\n"]
nb['cells'][4]['source']="""import json,zipfile
result=Path('/kaggle/working/uta_evaluation_gpu')
print((result/'coverage.json').read_text())
print((result/'metrics.json').read_text())
with zipfile.ZipFile('/kaggle/working/UTA_GPU_RESULTS_SMALL.zip','w',zipfile.ZIP_DEFLATED) as z:
    for folder,prefix in [(result,'evaluation'),(CHECK,'gpu_check'),(ROOT/'models','models')]:
        for f in folder.rglob('*'):
            if f.is_file() and not f.name.endswith('.landmarks.npz') and not f.name.endswith('.onnx') and 'profile' not in f.name:
                z.write(f,prefix+'/'+str(f.relative_to(folder)))
print('Download UTA_GPU_RESULTS_SMALL.zip')
""".splitlines(True)
for cell in nb['cells']:
    if cell['cell_type']=='code':
        cell['outputs']=[];cell['execution_count']=None
        compile(''.join(cell['source']),'<cell>','exec')
target=P/'UTA_FROZEN_EVALUATION_GPU.ipynb'
target.write_text(json.dumps(nb),encoding='utf-8')
assert target.stat().st_size<900000
print('GPU notebook bytes:',target.stat().st_size)
