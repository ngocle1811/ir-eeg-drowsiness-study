"""Actual source-media/portable checks. Labels, if any, stay in verification only."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import av
from core import atomic_json, file_hash

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'outputs/temporal_annotation_20261104'

def get(url):
    with urllib.request.urlopen(url,timeout=30) as f:return json.load(f)

def post(url,path,body):
    token=get(url+'/api/bootstrap')['token']
    req=urllib.request.Request(url+path,data=json.dumps(body).encode('utf-8'),headers={'Content-Type':'application/json','X-App-Token':token})
    return get_request(req)

def get_request(req):
    with urllib.request.urlopen(req,timeout=30) as f:return json.load(f)

def source_frame(path,pts):
    c=av.open(str(path));stream=c.streams.video[0];c.seek(pts,stream=stream,backward=True)
    try:
        for f in c.decode(video=0):
            if f.pts==pts:return f
    finally:c.close()
    raise AssertionError('Cannot retrieve exact PTS')

def media_checks():
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
    common=OUT/'prepared';manifest=json.loads((common/'dataset/manifest.json').read_text('utf-8'))
    audits=[];image_dir=OUT/'verification/source_frames';image_dir.mkdir(parents=True,exist_ok=True)
    for s in manifest['sessions']:
        mapping=json.loads((common/'dataset'/(s['id']+'.json')).read_text('utf-8'));fs=mapping['frames'];indices={0,len(fs)//2,len(fs)-1}
        if mapping['missing_ranges']:
            gap=max(mapping['missing_ranges'],key=lambda g:g['duration']);indices.update([gap['before_frame'],gap['after_frame']])
        panels=[];metrics=[]
        for index in sorted(indices):
            f=fs[index];original=source_frame(common/s['source_file'],f['original_pts_ticks'])
            with av.open(str(common/s['player_file'])) as c:
                stream=c.streams.video[0];pts=round(f['player_pts']/float(stream.time_base));c.seek(pts,stream=stream,backward=True)
                displayed=None
                for vf in c.decode(video=0):
                    if abs(float(vf.pts*vf.time_base)-f['player_pts'])<.001:displayed=vf;break
                if displayed is None:raise AssertionError('Player sample missing')
            # Compare corresponding luma pixels; a lossy viewing copy is declared, originals unchanged.
            a=original.reformat(format='gray').planes[0];b=displayed.reformat(format='gray').planes[0]
            ba,bb=bytes(a),bytes(b);errors=[]
            for row in range(original.height):
                errors.extend(abs(x-y) for x,y in zip(ba[row*a.line_size:row*a.line_size+original.width],bb[row*b.line_size:row*b.line_size+original.width]))
            mae=sum(errors)/len(errors)
            if mae>8:raise AssertionError(f'Unexpected visual difference {s["id"]}:{index} MAE={mae}')
            metrics.append(dict(decoded_id=index,source_seconds=f['source_seconds'],original_pts=f['original_pts'],player_pts=f['player_pts'],luma_mae_0_to_255=mae))
            # Contact sheet is diagnostic only; never labels an eye state.
            im=original.to_image().convert('RGB');im.thumbnail((350,290));panel=Image.new('RGB',(370,340),'white');panel.paste(im,((370-im.width)//2,30));draw=ImageDraw.Draw(panel)
            draw.text((8,5),f'{s["id"]} frame {index} | source {f["source_seconds"]:.3f}s',fill='black')
            draw.text((8,315),'Minh họa cần duyệt — không phải đáp án chuẩn',fill='black',font=font);panels.append(panel)
        sheet=Image.new('RGB',(370*len(panels),340),'#e9eef4')
        for i,p in enumerate(panels):sheet.paste(p,(i*370,0))
        sheet.save(image_dir/(s['id']+'.png'))
        audits.append(dict(session_id=s['id'],samples=metrics,source_hash_verified=file_hash(common/s['source_file'])==s['source_hashes']['video'],
                           index_base=mapping['index_verification']['index_base'],missing_gaps=len(mapping['missing_ranges'])))
    atomic_json(OUT/'verification/media_checks.json',dict(samples=audits,method='Actual decoded beginning/middle/end and widest timestamp gap before/after; lossless original preserved, declared CRF18 copy luma compared.',human_review='Contact sheets are minh họa cần duyệt, no human annotation asserted.'))
    return audits

def portable_checks(keep=False):
    dataset_hash=json.loads((OUT/'prepared/dataset/manifest.json').read_text('utf-8'))['dataset_hash']
    target=OUT/'verification'/('Chấm nhãn A có dấu và khoảng trắng '+dataset_hash[:8])
    shutil.copytree(OUT/'bundles/review_A',target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('work','__pycache__'))
    env=os.environ.copy();env['PATH']='';env['PYTHONHOME']='invalid_should_be_ignored_by_embedded';env['PYTHONPATH']='invalid_should_be_ignored_by_embedded'
    exe=target/'runtime/python.exe';flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    probe=subprocess.run([str(exe),'-c','import sys,av,sqlite3;sys.stdout.reconfigure(encoding="utf-8");print(sys.executable);print(av.__version__);print(sqlite3.sqlite_version)'],cwd=target,env=env,capture_output=True,text=True,encoding='utf-8',check=True,creationflags=flags)
    logfile=open(OUT/'verification/portable_server.log','w',encoding='utf-8')
    cmd=[str(exe),str(target/'app/launcher.py'),'--bundle',str(target),'--no-browser']
    proc=subprocess.Popen(cmd,cwd=target,env=env,stdout=logfile,stderr=subprocess.STDOUT,creationflags=flags)
    ready=target/'work/running.json'
    for _ in range(100):
        if ready.exists():
            try:
                info=json.loads(ready.read_text('utf-8'));url=info['url'];boot=get(url+'/api/bootstrap');break
            except (OSError,ValueError):pass
        if proc.poll() is not None:raise RuntimeError('Portable server failed: '+str(proc.returncode))
        time.sleep(.2)
    else:raise RuntimeError('Portable server timeout')
    second=subprocess.run(cmd,cwd=target,env=env,capture_output=True,timeout=15,creationflags=flags)
    assert second.returncode==0 and get(url+'/api/health')['workspace_id']==boot['reviewer']['workspace_id']
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1',0));occupied.listen();port=occupied.getsockname()[1]
        busy=subprocess.run(cmd+['--work',str(OUT/'verification/occupied_port_work'),'--port',str(port)],cwd=target,env=env,capture_output=True,timeout=15,creationflags=flags)
        assert busy.returncode!=0
    # Confirm source-frame decoder works with bundled runtime, not system Python.
    with urllib.request.urlopen(url+'/api/frame?session=S01&index=100',timeout=30) as f:
        data=f.read();assert data[:2]==b'\xff\xd8';assert f.headers['X-Decoded-Frame']=='100'
    report=dict(relocated_to=str(target),path_and_python_variables_isolated=True,probe_stdout=probe.stdout,
                external_requests_required=False,server_url=url,pid=proc.pid,duplicate_launcher_returncode=second.returncode,
                busy_explicit_port_rejected=True,embedded_exact_frame_decode=True,
                limitation='Same Windows host, PATH/PYTHONHOME/PYTHONPATH isolated. Not a clean second physical machine or browser version matrix.')
    atomic_json(OUT/'verification/portable_checks.json',report)
    if not keep:
        post(url,'/api/shutdown',{});proc.wait(timeout=15)
    logfile.close()
    return report

if __name__=='__main__':
    if sys.stdout and hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser();p.add_argument('--keep-server',action='store_true');p.add_argument('--portable-only',action='store_true');a=p.parse_args()
    if not a.portable_only:media_checks()
    report=portable_checks(a.keep_server);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
