"""Prepare browser-compatible copies, preserving decoded pixels and timestamps."""
from pathlib import Path
import hashlib
import json
import subprocess
from fractions import Fraction
import imageio_ffmpeg

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PLAN=ROOT/'ir_eeg_poc/plans/20261207_webcam_eeg_next_stage'
DEST=ROOT/'ir_eeg_poc/outputs/assisted_event_review_media_20261207'
FFMPEG=imageio_ffmpeg.get_ffmpeg_exe()


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def frames(path):
    result=subprocess.run([FFMPEG,'-v','error','-i',str(path),'-map','0:v:0','-an','-fps_mode','passthrough','-f','framemd5','-'],
                          capture_output=True,text=True,check=True)
    timebase=None;rows=[]
    for line in result.stdout.splitlines():
        if line.startswith('#tb 0:'):timebase=Fraction(line.split(':',1)[1].strip())
        elif line and not line.startswith('#'):
            _,dts,pts,duration,size,pixels=[v.strip() for v in line.split(',')]
            rows.append((str(Fraction(pts)*timebase),size,pixels))
    assert rows and timebase
    return rows


def main():
    catalog=json.loads((PLAN/'sol_event/cham_mu/danh_sach.json').read_text('utf-8'))['doan']
    DEST.mkdir(parents=True,exist_ok=True)
    cache={};entries={}
    for clip,row in catalog.items():
        source=Path(row['video'])
        if source not in cache:
            info=subprocess.run([FFMPEG,'-hide_banner','-i',str(source)],capture_output=True,text=True).stderr
            stream=next(x.strip() for x in info.splitlines() if 'Video:' in x)
            source_hash=sha(source)
            if 'Video: mpeg4 ' in stream:
                target=DEST/(source.stem+'_h264_lossless.mp4')
                if not target.exists():
                    temp=target.with_suffix('.partial.mp4')
                    subprocess.run([FFMPEG,'-v','error','-y','-i',str(source),'-map','0:v:0','-an',
                                    '-c:v','libx264','-qp','0','-preset','fast','-pix_fmt','yuv420p',
                                    '-fps_mode','passthrough','-movflags','+faststart',str(temp)],
                                   capture_output=True,check=True)
                    temp.replace(target)
                before,after=frames(source),frames(target)
                if before!=after:
                    raise ValueError('Bản phát không giữ nguyên khung/thời gian: '+source.name)
                count=len(before)
                converted=True
            else:
                if 'Video: h264 ' not in stream:raise ValueError('Codec chưa được kiểm: '+stream)
                target=source;count=None;converted=False
            cache[source]=dict(source=str(source),source_sha256=source_hash,
                               served=str(target),served_sha256=sha(target) if converted else source_hash,
                               converted=converted,frame_count=count,
                               decoded_frames_and_timestamps_equal=True if converted else None,
                               original_codec=stream,source_size=source.stat().st_size,
                               served_size=target.stat().st_size)
            print(source.name+': '+('lossless H.264, '+str(count)+' frames verified' if converted else 'original H.264'),flush=True)
        entries[clip]=cache[source]
    manifest=dict(format='assisted_browser_media_v1',entries=entries,source_videos_changed=False,
                  converted_unique_videos=sum(v['converted'] for v in cache.values()))
    (PLAN/'assisted_review/browser_media.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n','utf-8')
    print('READY '+str(manifest['converted_unique_videos'])+' browser copies',flush=True)


if __name__=='__main__':main()
