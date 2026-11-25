"""One EMPTY draft with explicit synthetic notes; only verification work directories."""
import json
import os
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from core import atomic_json
from verify_delivery import OUT,get,post

def start(root,work):
    env=os.environ.copy();env['PATH']='';env['PYTHONHOME']='unused';env['PYTHONPATH']='unused'
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    proc=subprocess.Popen([str(root/'runtime/python.exe'),str(root/'app/launcher.py'),'--bundle',str(root),'--work',str(work),'--no-browser'],
                          cwd=root,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=flags)
    for _ in range(100):
        try:
            state=json.loads((work/'running.json').read_text('utf-8'));url=state['url'];get(url+'/api/health');return proc,url
        except (OSError,ValueError):
            if proc.poll() is not None:raise RuntimeError('Runtime failed to restart')
            time.sleep(.1)
    raise RuntimeError('Runtime startup timeout')

def main():
    info=json.loads((OUT/'verification/portable_checks.json').read_text('utf-8'));root=Path(info['relocated_to'])
    work=OUT/'verification'/('HTTP_GIA_LAP_KHONG_PHAI_NHAN_THAT_'+str(time.time_ns()))
    proc,url=start(root,work)
    r=dict(session_id='S01',task_id='S01:w000',value=None,status='draft',scale_type='observation',unknown_reason='',notes='DỮ LIỆU GIẢ KIỂM PHẦN MỀM — chỉ bản nháp trống, không phải nhãn người thật.')
    saved=post(url,'/api/save',dict(kind='rating',record=r,expected_revision=0))['record']
    assert saved['value'] is None and saved['status']=='draft'
    sub=post(url,'/api/export',{'phase':'progress'})
    exported=json.loads(Path(sub['path']).read_text('utf-8'))
    assert exported['records']==[saved]
    conflict=False
    try:post(url,'/api/save',dict(kind='rating',record=saved,expected_revision=0))
    except urllib.error.HTTPError as e:conflict=e.code==409
    assert conflict
    post(url,'/api/shutdown',{});proc.wait(timeout=15)
    proc,url=start(root,work)
    restored=get(url+'/api/bootstrap')['records'];assert restored==[saved]
    post(url,'/api/shutdown',{});proc.wait(timeout=15)
    empty=OUT/'verification'/('HTTP_KHO_KHOI_PHUC_GIA_LAP_'+str(time.time_ns()))
    proc,url=start(root,empty)
    preview=post(url,'/api/import-preview',{'submission':exported});assert not preview['duplicate']
    post(url,'/api/import',{'submission':exported});assert get(url+'/api/bootstrap')['records']==[saved]
    assert post(url,'/api/import',{'submission':exported})['duplicate']
    post(url,'/api/shutdown',{});proc.wait(timeout=15)
    result=dict(explicit_synthetic_empty_draft=True,normal_delivery_work_untouched=True,
                save_export_restart_restore_exact=True,restore_into_empty_workspace_exact=True,
                duplicate_import_no_new_rows=True,stale_revision_http_409=True,
                work=str(work),restored_work=str(empty),notes='API integration with actual bundled runtime and actual public manifest. NOT a real-browser UI test or human annotation.')
    atomic_json(OUT/'verification/http_roundtrip.json',result)
    print('PASS portable API save/export/shutdown/restart/empty restore/duplicate/conflict',flush=True)

if __name__=='__main__':main()
