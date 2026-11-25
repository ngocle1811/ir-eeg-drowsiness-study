"""Build three offline Windows bundles; no external data upload."""
import argparse
import json
import shutil
import sys
import urllib.request
import uuid
import zipfile
from pathlib import Path
import av
from core import atomic_json, file_hash

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'outputs/temporal_annotation_20261104'

def runtime(dest):
    rt=dest/'runtime'
    if (rt/'python.exe').exists() and (rt/'av').exists():return rt
    cache=dest.parent/'build_cache';cache.mkdir(parents=True,exist_ok=True)
    archive=cache/'python-3.12.10-embed-amd64.zip'
    url='https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
    if not archive.exists():
        print('Downloading official CPython embedded runtime (no dataset transmission)',flush=True)
        urllib.request.urlretrieve(url,archive)
    rt.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:z.extractall(rt)
    (rt/'python312._pth').write_text('python312.zip\n.\n../app\nimport site\n',encoding='ascii')
    site=Path(av.__file__).parent.parent
    for name in ['av','av.libs','av-18.1.0.dist-info']:
        shutil.copytree(site/name,rt/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    atomic_json(rt/'runtime_origin.json',dict(python_version='3.12.10',python_url=url,archive_sha256=file_hash(archive),
        pyav_version=av.__version__,architecture='Windows x86-64',runtime='Official embeddable CPython; local installed PyAV wheel and bundled FFmpeg libraries',
        source='https://github.com/PyAV-Org/PyAV',licenses='LICENSE.txt and av-18.1.0.dist-info/licenses; FFmpeg shared libraries from PyAV wheel'))
    return rt

def build_packages(dest=OUT,zip_packages=True):
    dest=Path(dest).resolve();common=dest/'prepared'
    manifest=json.loads((common/'dataset/manifest.json').read_text('utf-8'))
    master=dest/'build';master.mkdir(exist_ok=True);rt=runtime(master)
    bundle_root=dest/'bundles';bundle_root.mkdir(exist_ok=True)
    sizes=[]
    for who in ['A','B','COORD']:
        name='review_'+who if who!='COORD' else 'coordinator'
        root=bundle_root/name;root.mkdir(exist_ok=True)
        for folder in ['app','dataset','media','work']:(root/folder).mkdir(exist_ok=True)
        for file in ['core.py','server.py','launcher.py','stop.py']:
            shutil.copy2(HERE/file,root/'app'/file)
        shutil.copytree(HERE/'web',root/'app/web',dirs_exist_ok=True)
        for p in [common/'dataset/manifest.json',common/'dataset/protocol_v0.md']+[common/'dataset'/(s['id']+'.json') for s in manifest['sessions']]:shutil.copy2(p,root/'dataset'/p.name)
        for s in manifest['sessions']:
            for field in ['source_file','player_file']:
                src=common/s[field];target=root/s[field]
                if not target.exists() or target.stat().st_size!=src.stat().st_size:shutil.copy2(src,target)
        if not (root/'runtime').exists():shutil.copytree(rt,root/'runtime')
        conf=root/'reviewer.json'
        if not conf.exists():atomic_json(conf,dict(reviewer_id=who,workspace_id=str(uuid.uuid4())))
        if who=='COORD':shutil.copytree(dest/'coordinator_private',root/'private',dirs_exist_ok=True)
        launcher='''Option Explicit\nDim fso, shell, root, cmd\nSet fso = CreateObject("Scripting.FileSystemObject")\nSet shell = CreateObject("WScript.Shell")\nroot = fso.GetParentFolderName(WScript.ScriptFullName)\ncmd = Chr(34) & root & "\\runtime\\pythonw.exe" & Chr(34) & " " & Chr(34) & root & "\\app\\launcher.py" & Chr(34) & " --bundle " & Chr(34) & root & Chr(34)\nshell.Run cmd, 0, False\n'''
        (root/'BAT_DAU.vbs').write_text(launcher,encoding='utf-16')
        (root/'BAT_DAU.cmd').write_text('@echo off\r\nstart "" "%~dp0runtime\\pythonw.exe" "%~dp0app\\launcher.py" --bundle "%~dp0."\r\n',encoding='ascii')
        (root/'TAT_UNG_DUNG.vbs').write_text(launcher.replace('launcher.py','stop.py'),encoding='utf-16')
        for filename in ['HUONG_DAN.md','TU_DIEN_DU_LIEU.md','KIEM_TRA_GIAO_DIEN_THU_CONG.md']:
            shutil.copy2(HERE/filename,root/filename)
        content=(HERE/'HUONG_DAN.md').read_text('utf-8')
        import html
        (root/'HUONG_DAN.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Hướng dẫn chấm video</title><style>body{max-width:850px;margin:35px auto;padding:20px;font:18px/1.6 Segoe UI,Arial;color:#183451}pre{white-space:pre-wrap;font:inherit}</style><pre>'+html.escape(content)+'</pre></html>',encoding='utf-8')
        byte_count=sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and 'work' not in p.relative_to(root).parts and '__pycache__' not in p.parts)
        archive_path=bundle_root/(name+'.zip')
        if zip_packages:
            print('Packing',name,flush=True)
            with zipfile.ZipFile(archive_path,'w',allowZip64=True) as z:
                for p in sorted(root.rglob('*')):
                    if not p.is_file() or 'work' in p.relative_to(root).parts or '__pycache__' in p.parts:continue
                    z.write(p,arcname=(Path(name)/p.relative_to(root)).as_posix(),compress_type=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED,compresslevel=6)
        sizes.append(dict(bundle=name,bytes_unpacked=byte_count,zip_bytes=archive_path.stat().st_size if archive_path.exists() else None,
                          reviewer_id=who,dataset_hash=manifest['dataset_hash'],zip_sha256=file_hash(archive_path) if zip_packages else None))
    atomic_json(dest/'package_inventory.json',sizes)
    print(json.dumps(sizes,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--no-zip',action='store_true');a=ap.parse_args();build_packages(a.output,not a.no_zip)
