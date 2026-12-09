"""Extract review frames using host timestamps; never assign behavior labels."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import av
import cv2
import numpy as np


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def timing(session):
    events = [json.loads(x) for x in (session/'events.jsonl').read_text(encoding='utf-8').splitlines()]
    starts = [x for x in events if x['kind'] == 'task_started']
    if len(starts) != 1:
        raise ValueError('Exactly one task start required')
    rows = [json.loads(x) for x in (session/'frame_times.jsonl').read_text(encoding='utf-8').splitlines()]
    if [r['frame_index'] for r in rows] != list(range(len(rows))):
        raise ValueError('Frame log index mismatch')
    times = np.array([(r['read_end_ns']-starts[0]['monotonic_ns'])/1e9 for r in rows])
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError('Strictly increasing host times required')
    return times, starts[0]['monotonic_ns']


def past_indices(times, targets, max_age=.1):
    indices = np.searchsorted(times, targets, side='right')-1
    good = indices >= 0
    ages = targets-times[np.maximum(indices, 0)]
    good &= (ages >= 0) & (ages <= max_age)
    return indices, good


def extract(session, output, targets, name):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output/(name+'_manifest.json')
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    times, origin = timing(session)
    ids, valid = past_indices(times, np.array(targets, dtype=float))
    requested = {int(i):float(t) for t,i,ok in zip(targets,ids,valid) if ok}
    frames=[]; manifest=[]
    with av.open(str(session/'face.mp4')) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i not in requested:
                continue
            bgr=frame.to_ndarray(format='bgr24')
            path=output/f'{name}_f{i:05d}.png'
            if path.exists():
                raise FileExistsError(path)
            cv2.imwrite(str(path),bgr)
            small=cv2.resize(bgr,(480,270))
            tile=np.zeros((300,480,3),np.uint8);tile[:270]=small
            cv2.putText(tile,f't={times[i]:.3f}s   frame={i}',(8,291),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            frames.append(tile)
            manifest.append(dict(frame_index=i,host_time_s=float(times[i]),target_s=requested[i],path=str(path),assistant_proposal=None,human_label=None))
    sheets=[]
    for offset in range(0,len(frames),12):
        page=frames[offset:offset+12]
        while len(page)<12:
            page.append(np.zeros((300,480,3),np.uint8))
        canvas=np.vstack([np.hstack(page[j:j+3]) for j in range(0,12,3)])
        path=output/f'{name}_sheet_{offset//12+1:02d}.jpg'
        cv2.imwrite(str(path),canvas,[cv2.IMWRITE_JPEG_QUALITY,94]);sheets.append(str(path))
    result=dict(source=str(session),clock='host_read_end minus task_started.monotonic_ns',task_origin_ns=origin,video_sha256=sha(session/'face.mp4'),frame_log_sha256=sha(session/'frame_times.jsonl'),rows=manifest,sheets=sheets,missing_targets=[float(t) for t,ok in zip(targets,valid) if not ok],audio_used=False,labels_created=False)
    manifest_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(frames=len(frames),sheets=sheets,manifest=str(manifest_path))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--name',default='overview');p.add_argument('--times',nargs='+',type=float)
    p.add_argument('--range',nargs=3,type=float,metavar=('START','END','STEP'))
    p.add_argument('--frames',nargs=2,type=int,metavar=('FIRST','STOP'))
    a=p.parse_args()
    targets=timing(a.session)[0][slice(*a.frames)] if a.frames else a.times if a.times else np.arange(*a.range) if a.range else np.arange(5,240,10)
    extract(a.session,a.output,targets,a.name)
