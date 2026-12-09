"""Local browser-compatible H.264 derivatives; original pixels feed all model scores."""
from common_runtime import *
import av,subprocess,threading,uuid
import imageio_ffmpeg
from concurrent.futures import ThreadPoolExecutor

LOCKS={};LOCK=threading.Lock()


def media_times(path):
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        pts=np.array(sorted(float(p.pts*p.time_base) for p in container.demux(stream) if p.pts is not None))
        return pts,int(stream.frames),stream.codec_context.name,stream.codec_context.pix_fmt


def ensure_preview(key):
    if key not in read(OUT/'protocol.json')['sessions']:raise ValueError('Unknown video')
    with LOCK:lock=LOCKS.setdefault(key,threading.Lock())
    with lock:
        directory=OUT/'replay_video';directory.mkdir(exist_ok=True)
        dest=directory/f'{key}.mp4';audit=directory/f'{key}.json'
        if dest.exists() and audit.exists():return dest
        source=E.DROZY/'videos_i8'/f'{key}.mp4'
        temporary=directory/f'{key}_{uuid.uuid4().hex}.mp4'
        begin=time.perf_counter()
        command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
            '-i',str(source),'-map','0:v:0','-an','-c:v','libx264','-preset','ultrafast',
            '-crf','18','-profile:v','baseline','-pix_fmt','yuv420p','-threads','2',
            '-fps_mode','passthrough','-movflags','+faststart',str(temporary)]
        result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if result.returncode:raise RuntimeError(result.stderr.decode('utf-8',errors='replace')[-2000:])
        before,n,oldcodec,_=media_times(source);after,m,codec,pixfmt=media_times(temporary)
        assert len(before)==len(after)==n==m and codec=='h264' and pixfmt=='yuv420p'
        np.testing.assert_allclose(before,after,atol=1e-4,rtol=0)
        temporary.replace(dest)
        dump(audit,dict(key=key,source_sha=sha(source),preview_sha=sha(dest),frames=n,
            max_media_time_difference_s=float(np.max(np.abs(before-after))),
            source_codec=oldcodec,preview_codec=codec,pixel_format=pixfmt,
            elapsed_s=time.perf_counter()-begin,
            note='Browser preview only. Model inputs remain original files; compression is not pixel-identical.'))
        print('PREVIEW',key,round(time.perf_counter()-begin,1),'s',flush=True)
        return dest


if __name__=='__main__':
    keys=read(OUT/'protocol.json')['sessions'] if '--all' in sys.argv else (sys.argv[1:] or ['2-1','4-1'])
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(ensure_preview,keys))
    if '--all' in sys.argv:
        rows=[read(OUT/'replay_video'/f'{k}.json') for k in keys]
        for row in rows:assert row['preview_sha']==sha(OUT/'replay_video'/f"{row['key']}.mp4")
        dump(OUT/'preview_verification.json',dict(status='passed',sessions=len(rows),
            all_frame_counts_match=True,max_time_error_s=max(r['max_media_time_difference_s'] for r in rows),
            previews_only=True,originals_unchanged=True,
            preview_hashes={r['key']:r['preview_sha'] for r in rows}))
        print('ALL_PREVIEWS_VERIFIED',len(rows),flush=True)
