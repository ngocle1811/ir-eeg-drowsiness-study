"""Download individual original-format videos from a public UTA mirror.

Mirror identity is recorded; byte equality to the author's ZIP is checked by
size and ZIP CRC where an official directory listing is available.
"""
import argparse, hashlib, json, time, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import requests

REF='thuannn18022005/uta-rldd-full'


def download(task):
    entry,root,official=task
    name=entry['name'];parts=name.split('/');subject=parts[-2]
    dest=root/'videos'/subject/parts[-1];dest.parent.mkdir(parents=True,exist_ok=True)
    meta=dest.with_suffix(dest.suffix+'.provenance.json')
    if dest.exists() and meta.exists():
        if dest.stat().st_size!=entry['totalBytes']:raise ValueError('Changed completed video')
        return json.loads(meta.read_text())
    url='https://www.kaggle.com/api/v1/datasets/download/'+REF+'/'+quote(name,safe='')
    partial=dest.with_suffix(dest.suffix+'.partial')
    for attempt in range(3):
        try:
            r=requests.get(url,stream=True,timeout=(20,60));r.raise_for_status()
            if 'text/html' in r.headers.get('Content-Type',''):raise ValueError('HTML returned instead of video')
            h=hashlib.sha256();crc=0;size=0
            with partial.open('wb') as out:
                for block in r.iter_content(1024*1024):
                    out.write(block);size+=len(block);h.update(block);crc=zlib.crc32(block,crc)
            if size!=entry['totalBytes']:raise ValueError('Wrong size')
            key=f'{subject}/{parts[-1]}';reference=official.get(key)
            if reference and (reference['bytes']!=size or reference['crc32']!=crc):
                raise ValueError('Does not match author ZIP')
            partial.replace(dest)
            result=dict(subject=subject,file=str(dest),kaggle_ref=REF,kaggle_member=name,bytes=size,
                        sha256=h.hexdigest(),crc32=crc,author_zip_crc_verified=bool(reference),
                        role='technical_only_not_final_evaluation')
            meta.write_text(json.dumps(result,indent=2),encoding='utf-8')
            print('DOWNLOADED',subject,parts[-1],size,'official CRC',bool(reference),flush=True)
            return result
        except Exception:
            if attempt==2:raise
            time.sleep(2)


def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True)
    p.add_argument('--official-index',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--subjects',default='17,31,45');p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args();subjects=set(map(int,a.subjects.split(',')))
    entries=[f for f in json.loads(a.index.read_text())['datasetFiles'] if int(f['name'].split('/')[-2]) in subjects]
    official={'/'.join(f['name'].split('/')[-2:]):f for f in json.loads(a.official_index.read_text())['members'] if f['bytes']}
    print('START',len(entries),'videos',sum(f['totalBytes'] for f in entries),'bytes',flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:results=list(pool.map(download,[(f,a.out,official) for f in entries]))
    (a.out/'download_manifest.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('COMPLETE',len(results),flush=True)


if __name__=='__main__':main()
