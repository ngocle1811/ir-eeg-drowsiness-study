"""Discover complete DROZY input, including ZIPs and split Kaggle mounts."""
import json,zipfile,shutil,os
from pathlib import Path,PurePosixPath
MISSING={'9-1','10-2','12-2','12-3','13-3','7-1'}
KEYS=[f'{s}-{t}' for s in range(1,15) for t in range(1,4) if f'{s}-{t}' not in MISSING]
REQUIRED=['KSS.txt']+[f'{folder}/{key}{suffix}' for key in KEYS for folder,suffix in [('videos_i8','.mp4'),('timestamps','.txt'),('annotations-auto','-s2.txt'),('psg','.edf'),('pvt-rt','.csv')]]

def canonical(parts):
    if not parts:return None
    if parts[-1].lower()=='kss.txt':return 'KSS.txt'
    if len(parts)>1:
        folder=parts[-2].lower().replace('_','-')
        if folder=='videos-i8':folder='videos_i8'
        name=parts[-1]
        if folder in ['videos_i8','timestamps','annotations-auto','psg','pvt-rt']:
            return folder+'/'+name
    return None

def resolve_data(roots,work,explicit=''):
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    roots=[Path(p) for p in roots if Path(p).exists()]
    report={'searched_roots':[str(p) for p in roots],'mounts':{},'archives':[],'kss_files':[]}
    if explicit:
        p=Path(explicit);missing=[n for n in REQUIRED if not (p/n).is_file()]
        if not missing:return str(p)
        raise RuntimeError(f'DATA_ROOT chưa đầy đủ: thiếu {len(missing)} tệp, ví dụ {missing[:8]}')
    paths=[]
    for root in roots:
        report['mounts'][str(root)]=[p.name for p in list(root.iterdir())[:40]]
        paths.extend(p for p in root.rglob('*') if p.is_file())
    sources={}
    for p in paths:
        name=canonical(p.parts)
        if name in REQUIRED:
            sources.setdefault(name,[]).append(('file',str(p),None,p.stat().st_size))
            if name=='KSS.txt':report['kss_files'].append(str(p))
    # Prefer a complete original root; no copy needed.
    complete=[Path(p).parent for p in report['kss_files'] if all((Path(p).parent/n).is_file() for n in REQUIRED)]
    if len(complete)==1:return str(complete[0])
    if len(complete)>1:raise RuntimeError('Có nhiều bộ DROZY đầy đủ; điền DATA_ROOT: '+str(complete))
    for p in paths:
        if p.suffix.lower()!='.zip':continue
        try:
            with zipfile.ZipFile(p) as z:
                found=[]
                for entry in z.infolist():
                    if entry.is_dir():continue
                    name=canonical(PurePosixPath(entry.filename.replace('\\','/')).parts)
                    if name in REQUIRED:
                        sources.setdefault(name,[]).append(('zip',str(p),entry.filename,entry.file_size));found.append(name)
                report['archives'].append(dict(path=str(p),drozy_files=len(found)))
        except zipfile.BadZipFile:report['archives'].append(dict(path=str(p),error='invalid ZIP'))
    absent=[n for n in REQUIRED if n not in sources]
    report['missing_count']=len(absent);report['missing_examples']=absent[:25]
    (work/'DROZY_INPUT_CHECK.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if absent:
        raise RuntimeError('Chưa có đủ dữ liệu DROZY trong Input: thiếu '+str(len(absent))+'/181 tệp. Upload DROZY_KSS_INPUT.zip (gói dữ liệu ~GB), ngoài PHONG_FULL_V2.zip (gói mã ~MB). Chi tiết các dataset/ZIP đã thấy: '+str(work/'DROZY_INPUT_CHECK.json'))
    # Reject ambiguous copies rather than silently mix different datasets.
    ambiguous=[n for n,v in sources.items() if len(v)>1]
    if ambiguous:raise RuntimeError('Có bản dữ liệu trùng ở nhiều Input; bỏ dataset/ZIP trùng hoặc chọn DATA_ROOT đầy đủ. Ví dụ: '+str(ambiguous[:5]))
    target=work/'DROZY_KSS_READY';target.mkdir(exist_ok=True)
    needed=sum(v[0][3] for v in sources.values() if v[0][0]=='zip')
    if shutil.disk_usage(work).free<needed*1.05:raise RuntimeError('Không đủ dung lượng giải nén DROZY: cần khoảng '+str(round(needed/1e9,2))+' GB')
    provenance=[]
    for index,name in enumerate(REQUIRED,1):
        kind,path,member,size=sources[name][0];dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if kind=='file':
            if dest.exists() and dest.resolve()!=Path(path).resolve():raise RuntimeError('Đường dẫn dữ liệu đích đã có nguồn khác: '+str(dest))
            if not dest.exists():dest.symlink_to(Path(path).resolve())
        else:
            marker=dest.with_suffix(dest.suffix+'.source.json');identity=dict(archive=path,member=member,size=size,mtime=Path(path).stat().st_mtime_ns)
            cached=dest.exists() and dest.stat().st_size==size and marker.exists() and json.loads(marker.read_text())==identity
            if not cached:
                temp=dest.with_suffix(dest.suffix+'.part')
                with zipfile.ZipFile(path) as z,z.open(member) as src,temp.open('wb') as dst:shutil.copyfileobj(src,dst,4*1024*1024)
                assert temp.stat().st_size==size;temp.replace(dest);marker.write_text(json.dumps(identity))
        provenance.append(dict(relative_path=name,source=path,member=member))
        if index%20==0:print('DROZY_PREPARE',index,'/181',flush=True)
    (work/'DROZY_INPUT_SOURCES.json').write_text(json.dumps(provenance,indent=2))
    return str(target)
