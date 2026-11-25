"""Biến đổi lỗi có tham số, không giả làm mô phỏng vật lý NIR."""
import av
import cv2
import numpy as np
from fractions import Fraction
from .storage import ident,require,sha,now


def transform_clip(w,x):
    parent=w.store.get('clip',x['clip_id'])
    require(parent['technical']['passed'],'Nguồn chưa giải mã hợp lệ.')
    scenario=x['scenario_id']
    require(scenario in {'Q08','Q10','I04'},'Chỉ Q08 rung, Q10 giảm chi tiết, I04 lỗi luồng có biến đổi cục bộ.')
    params=x.get('parameters',{})
    seed=int(params.get('seed',0));rng=np.random.default_rng(seed)
    out=w.root/'transforms'/(ident('corruption')+'.mp4');out.parent.mkdir(exist_ok=True)
    dropped=[]
    with av.open(parent['path']) as src, av.open(str(out),'w') as dst:
        ins=src.streams.video[0]
        stream=dst.add_stream('libx264',rate=ins.average_rate or 30)
        stream.width=ins.width;stream.height=ins.height;stream.pix_fmt='yuv420p'
        stream.time_base=Fraction(1,90000)
        for i,f in enumerate(src.decode(video=0)):
            image=f.to_ndarray(format='rgb24');h,bw=image.shape[:2]
            if scenario=='Q08':
                radius=int(params.get('max_translation_px',3));require(0<=radius<=32,'Biên rung 0–32 pixel.')
                dx,dy=map(int,rng.integers(-radius,radius+1,2))
                image=cv2.warpAffine(image,np.float32([[1,0,dx],[0,1,dy]]),(bw,h),borderMode=cv2.BORDER_CONSTANT)
            elif scenario=='Q10':
                factor=float(params.get('scale',.5));require(.05<=factor<=1,'Tỷ lệ giảm chi tiết từ 0,05 đến 1.')
                small=cv2.resize(image,(max(1,round(bw*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_AREA)
                image=cv2.resize(small,(bw,h),interpolation=cv2.INTER_LINEAR)
            elif scenario=='I04':
                every=int(params.get('drop_every',10));require(every>=2,'Bỏ mỗi ít nhất 2 khung.')
                if i>0 and i%every==0:
                    dropped.append(dict(frame_index=i,pts_ticks=f.pts,time_base=str(f.time_base)));continue
            vf=av.VideoFrame.from_ndarray(image,format='rgb24')
            vf.pts=round(float(f.pts*f.time_base)*90000);vf.time_base=Fraction(1,90000)
            for packet in stream.encode(vf): dst.mux(packet)
        for packet in stream.encode(): dst.mux(packet)
    result=w.import_clip(dict(path=str(out),origin='mock_fixture' if parent['fixture'] else 'local_import_unverified'))
    result.update(origin='synthetic_corruption',synthetic=parent['synthetic'],fixture=parent['fixture'],
                  parent_clip_id=parent['id'],parent_sha256=parent['sha256'],source_ids=parent['source_ids'],source_groups=parent['source_groups'],
                  subject_ids=parent['subject_ids'],source_splits=parent['source_splits'],label_origin='synthetic_machine_proposal',
                  original_review_link=parent['id'],parameters=dict(params,seed=seed),scenario_id=scenario,dropped_source_frames=dropped,
                  observability_must_be_reviewed_again=True,physical_nir_simulation=False)
    return w.store.put('clip',result,result['version'])
