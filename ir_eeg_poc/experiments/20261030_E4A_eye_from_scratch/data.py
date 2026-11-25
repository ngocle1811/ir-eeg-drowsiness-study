import csv
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from utils import ROOT,SOURCE,CFG,read,save,csvsave,sha,longest,now

EYES=[('left',42,45),('right',36,39)]

def eye_box(p,a,b):
    points=p[a:a+6];w=float(np.linalg.norm(p[a]-p[b]));c=(p[a]+p[b])/2
    if not np.isfinite(points).all() or not np.isfinite(w): return None,'nonfinite_points'
    if w<2: return None,'eye_span_below_2px'
    h=max(4,int(np.ceil(w)));x0=int(np.floor(c[0]-h));y0=int(np.floor(c[1]-h/2))
    box=[x0,y0,x0+2*h,y0+h]
    if x0<0 or y0<0 or box[2]>512 or box[3]>424: return None,'box_outside_frame'
    if not ((points[:,0]>=x0)&(points[:,0]<box[2])&(points[:,1]>=y0)&(points[:,1]<box[3])).all():
        return None,'eye_points_outside_box'
    return box,'ok'

def crop(gray,box):
    x0,y0,x1,y1=box
    return cv2.resize(gray[y0:y1,x0:x1],(32,16),interpolation=cv2.INTER_LINEAR)

def tile(gray,p,rec):
    canvas=Image.new('RGB',(750,254),'#f5f5f5');draw=ImageDraw.Draw(canvas)
    context=Image.fromarray(gray).convert('RGB');d=ImageDraw.Draw(context)
    for name,a,b in EYES:
        box,_=eye_box(p,a,b)
        if box:d.rectangle(box,outline='#00df70',width=1)
    canvas.paste(context.resize((256,212)),(0,38))
    draw.text((4,3),f"{rec['sample_id']}  frame0={rec['frame_index']}  t={rec['actual_time_s']:.3f}s",fill='black')
    draw.text((265,32),'Native pixels at 8x NEAREST. No extra detail.',fill='black')
    for j,(name,a,b) in enumerate(EYES):
        box,reason=eye_box(p,a,b);w=float(np.linalg.norm(p[a]-p[b]));height=float(np.ptp(p[a:a+6,1]))
        y=65+j*90;draw.text((265,y),f'{name}: span={w:.2f}px; landmark height={height:.2f}px; {reason}',fill='black')
        if box:
            x0,y0,x1,y1=box;im=Image.fromarray(gray[y0:y1,x0:x1]).resize(((x1-x0)*8,(y1-y0)*8),Image.Resampling.NEAREST)
            canvas.paste(im,(270,y+18))
            inp=Image.fromarray(crop(gray,box)).resize((128,64),Image.Resampling.NEAREST);canvas.paste(inp,(605,y+18))
    return canvas

def sheets(out,records,prefix):
    folder=out/'review';folder.mkdir(exist_ok=True)
    pages=[]
    for start in range(0,len(records),12):
        chunk=records[start:start+12];page=Image.new('RGB',(2250,254*int(np.ceil(len(chunk)/3))),'white')
        for i,r in enumerate(chunk):page.paste(Image.open(out/r['image']),((i%3)*750,(i//3)*254))
        path=folder/f'{prefix}_{len(pages)+1:02d}.jpg';page.save(path,quality=93);pages.append(path.relative_to(out).as_posix())
    save(out/f'{prefix}_sheets.json',pages)

def development_preview(out):
    assert not (out/'crop_rule_locked.json').exists()
    cv2.setNumThreads(1)
    master=read(SOURCE/'master_windows.json');splits=read(SOURCE/'splits.json')
    train=splits[0]['inner'][0]['train_subjects'];records=[]
    for key in sorted({r['key'] for r in master if r['subject'] in train and r['common_valid']}):
        rr=[r for r in master if r['key']==key and r['common_valid']];r=rr[len(rr)//2];j=75;i=r['frame_indices_30'][j]
        p=np.loadtxt(ROOT/r['source_landmarks']).reshape(-1,68,2)[i]
        cap=cv2.VideoCapture(str(ROOT/r['source_video']));cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,img=cap.read();cap.release();assert ok
        rec=dict(sample_id=f"dev_{key}",window_id=r['window_id'],subject=r['subject'],key=key,frame_index=i,
                 actual_time_s=r['actual_frame_times_30_s'][j],image=f'review/dev_{key}.png',split_role='fold0_inner0_train')
        (out/'review').mkdir(exist_ok=True);tile(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),p,rec).save(out/rec['image']);records.append(rec)
    save(out/'development_preview.json',dict(subjects=train,samples=records,no_predictions_used=True))
    sheets(out,records,'development')
    print('development_preview',len(records),'samples',flush=True)

def lock(out):
    assert (out/'development_visual_review.json').exists(),'Inspect development sheets and record actual observations first'
    assert not (out/'crop_rule_locked.json').exists()
    save(out/'crop_rule_locked.json',dict(time_utc=now(),protocol_sha256=sha(__import__('utils').HERE/'protocol.json'),
          development_review_sha256=sha(out/'development_visual_review.json'),no_external_scores_used=True,
          code_sha256=sha(__import__('pathlib').Path(__file__))))

def prepare(out):
    assert (out/'crop_rule_locked.json').exists()
    assert not (out/'prepare_summary.json').exists(),'Refuse overwrite completed cache'
    start=time.perf_counter();cv2.setNumThreads(1)
    master=read(SOURCE/'master_windows.json');eligible=[r for r in master if r['label']>=0]
    old=np.load(SOURCE/'camera_arrays.npz');oldvalid=old['image_valid'];geometry=old['geometry']
    n=len(eligible);assert n==591
    images=np.lib.format.open_memmap(out/'eyes_uint8.npy',mode='w+',dtype=np.uint8,shape=(n,150,2,16,32));images[:]=0
    masks=np.zeros((n,150,2),bool);records=[];review=[];tracepath=out/'eye_frame_trace.csv'
    fields=['window_id','cache_index','subject','session','key','sample_index','eye','frame_index','landmark_line_1based','timestamp_line_1based',
            'target_time_s','actual_time_s','source_video','source_landmarks','source_timestamp','source_width','source_height',
            'box_xyxy','native_crop_width_px','native_crop_height_px','eye_span_px','landmark_height_px','laplacian_variance',
            'eye_points_contained','technical_valid','quality_status','missing_reason']
    widthvalues=[[],[]];heightvalues=[[],[]];reasoncount=Counter();decoded=0
    with tracepath.open('w',newline='',encoding='utf-8-sig') as tf:
        writer=csv.DictWriter(tf,fields);writer.writeheader()
        for key in dict.fromkeys(r['key'] for r in eligible):
            local=[r for r in eligible if r['key']==key];source=local[0]
            ts=np.loadtxt(ROOT/source['source_timestamp'])[:,-1]/1000
            pts=np.loadtxt(ROOT/source['source_landmarks']).reshape(-1,68,2)
            needed={int(i) for r in local for i in r['frame_indices_30'] if i>=0};selected={}
            cap=cv2.VideoCapture(str(ROOT/source['source_video']));current=-1
            # Only current-frame points; sequential decoding does not use future content for crops.
            reviewmap={}
            for k,r in enumerate([local[0],local[len(local)//2],local[-1]]):
                j=[0,75,149][k];reviewmap[r['frame_indices_30'][j]]=(r,j)
            for i in sorted(needed):
                while current<i:assert cap.grab();current+=1
                ok,img=cap.retrieve();assert ok and img.shape[:2]==(424,512)
                gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY);pair=[]
                for e,(name,a,b) in enumerate(EYES):
                    box,reason=eye_box(pts[i],a,b);w=float(np.linalg.norm(pts[i,a]-pts[i,b]));h=float(np.ptp(pts[i,a:a+6,1]))
                    native=gray[box[1]:box[3],box[0]:box[2]] if box else None
                    lap=float(cv2.Laplacian(native,cv2.CV_64F).var()) if box else None
                    pair.append((crop(gray,box) if box else None,box,reason,w,h,lap))
                selected[i]=pair
                if i in reviewmap:
                    r,j=reviewmap[i];sid=f"{key}_{i:06d}"
                    rec=dict(sample_id=sid,window_id=r['window_id'],subject=r['subject'],session=r['session'],key=key,sample_index=j,
                        frame_index=i,actual_time_s=float(ts[i]),source_video=r['source_video'],image=f'review/{sid}.png',
                        left_box=pair[0][1],right_box=pair[1][1],left_state='',right_state='',
                        left_blur='',right_blur='',left_occluded='',right_occluded='',glasses='',difficult_pose='',
                        left_wrong_crop='',right_wrong_crop='',left_missing_image='',right_missing_image='',
                        human_review_completed=False,reviewer='',notes='')
                    tile(gray,pts[i],rec).save(out/rec['image']);review.append(rec)
            while cap.grab():current+=1
            cap.release();assert current+1==len(ts)==len(pts);decoded+=current+1
            for r in local:
                c=r['cache_index'];assert 0<=c<n
                for j,i in enumerate(r['frame_indices_30']):
                    actual=ts[i] if i>=0 else None
                    assert actual==r['actual_frame_times_30_s'][j]
                    for e,(name,a,b) in enumerate(EYES):
                        value,box,reason,w,h,lap=selected[i][e] if i>=0 else (None,None,'no_past_frame',0,0,None)
                        if not oldvalid[c,j]:reason='old_frame_or_face_invalid'
                        valid=reason=='ok';masks[c,j,e]=valid
                        if valid:images[c,j,e]=value;widthvalues[e].append(w);heightvalues[e].append(h)
                        else:reasoncount[reason]+=1
                        writer.writerow(dict(window_id=r['window_id'],cache_index=c,subject=r['subject'],session=r['session'],key=key,
                          sample_index=j,eye=name,frame_index=i,landmark_line_1based=i+1,timestamp_line_1based=i+1,
                          target_time_s=r['targets_30_s'][j],actual_time_s=actual,source_video=r['source_video'],
                          source_landmarks=r['source_landmarks'],source_timestamp=r['source_timestamp'],source_width=512,source_height=424,
                          box_xyxy=__import__('json').dumps(box),native_crop_width_px=box[2]-box[0] if box else None,
                          native_crop_height_px=box[3]-box[1] if box else None,eye_span_px=w,landmark_height_px=h,
                          laplacian_variance=lap,eye_points_contained=box is not None,technical_valid=valid,
                          quality_status='technical_ok_visual_unconfirmed' if valid else 'missing',missing_reason='' if valid else reason))
                reasons=[]
                for e,(name,*_) in enumerate(EYES):
                    if masks[c,:,e].mean()<.9-1e-12:reasons.append(name+':valid_below90pct')
                    if longest(~masks[c,:,e])/5>1+1e-12:reasons.append(name+':missing_run_over1s')
                records.append(dict(window_id=r['window_id'],cache_index=c,subject=r['subject'],session=r['session'],key=key,
                    label=r['label'],kss=r['kss'],old_common_valid=r['common_valid'],eye_valid=not reasons,
                    common_valid=r['common_valid'] and not reasons,valid_fraction=masks[c].mean(0).tolist(),eye_exclusion_reasons=reasons,
                    old_exclusion_reasons=r['exclusion_reasons']))
            print('prepared_eyes',key,'elapsed_s',round(time.perf_counter()-start,1),flush=True)
    images.flush();np.save(out/'eye_valid.npy',masks)
    records.sort(key=lambda r:r['cache_index']);save(out/'windows.json',records);csvsave(out/'windows.csv',records)
    save(out/'splits.json',read(SOURCE/'splits.json'));save(out/'master_windows.json',master)
    csvsave(out/'human_eye_review_queue.csv',review);save(out/'review_samples.json',review);sheets(out,review,'coverage')
    stats=lambda a:{k:float(v) for k,v in zip(['min','q10','median','q90','max'],np.quantile(a,[0,.1,.5,.9,1]))}
    common=[r for r in records if r['common_valid']]
    summary=dict(eligible_windows=n,old_common_windows=558,common_windows=len(common),
      additional_old_common_lost=[r['window_id'] for r in records if r['old_common_valid'] and not r['common_valid']],
      eye_individually_valid_windows=sum(r['eye_valid'] for r in records),coverage_on_558=len(common)/558,coverage_on_591=len(common)/591,
      subjects=len({r['subject'] for r in common}),sessions=len({r['key'] for r in common}),
      low_windows=sum(r['label']==0 for r in common),high_windows=sum(r['label']==1 for r in common),
      eye_span_px={EYES[e][0]:stats(widthvalues[e]) for e in range(2)},
      eye_landmark_height_px={EYES[e][0]:stats(heightvalues[e]) for e in range(2)},
      missing_eye_sample_reasons=dict(reasoncount),decoded_frames=decoded,trace_rows=n*150*2,
      seconds=time.perf_counter()-start,review_samples=len(review),review_is_human_confirmed=False)
    save(out/'prepare_summary.json',summary);print('prepare_complete',summary,flush=True)
    assert len(common)==558,'Changed intersection: stop, revise splits and refit controls in NEW output before learning'

class Dataset:
    def __init__(self,out):
        self.out=out;self.master=read(out/'master_windows.json');self.rows=[r for r in self.master if r['common_valid']]
        windows=read(out/'windows.json');assert [r['window_id'] for r in windows if r['common_valid']]==[r['window_id'] for r in self.rows]
        self.cache=np.array([r['cache_index'] for r in self.rows]);self.images=np.load(out/'eyes_uint8.npy',mmap_mode='r')
        self.eye_valid=np.load(out/'eye_valid.npy')[self.cache];self.y=np.array([r['label'] for r in self.rows]);self.groups=np.array([r['subject'] for r in self.rows])

    def fit_normalizer(self,train,mode='E30'):
        total=total2=cnt=0.
        for ix in np.array_split(np.asarray(train),max(1,int(np.ceil(len(train)/16)))):
            z=self.images[self.cache[ix]].astype(np.float64)/255;z=z[self.eye_valid[ix]]
            total+=z.sum();total2+=np.square(z).sum();cnt+=z.size
        mean=total/cnt;std=max(np.sqrt(max(total2/cnt-mean*mean,0)),1e-6)
        return dict(mean=float(mean),std=float(std),valid_pixel_count=int(cnt),fit_subjects=sorted(set(self.groups[train].tolist())))

    def batch(self,ix,mode,norm):
        import torch
        x=self.images[self.cache[ix]].astype(np.float32)/255;valid=self.eye_valid[ix]
        x=(x-norm['mean'])/norm['std'];x[~valid]=0
        return torch.from_numpy(x),torch.from_numpy((~valid).astype(np.float32))
