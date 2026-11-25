"""Timestamp-correct H.264 clips and fixed-model sensitivity for reviewed events."""
import csv
import json
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from ablate_mouth_pose import CameraSequence, FEATURE_SETS
from review_mouth_pose import ROOT, BASE, OUT, data, load, fmt
from common import save_json

CLIPS = [
    ('14-3',548,563,'14-3_0548_0563_yawn'),
    ('4-3',450,480,'4-3_0450_0480_mouth_prediction'),
    ('7-3',338,355,'7-3_0338_0355_head_drop'),
    ('8-3',537,551,'8-3_0537_0551_head_motion'),
    ('6-2',509,523,'6-2_0509_0523_yawn_low_session_kss'),
    ('11-2',326,338,'11-2_0326_0338_pose_missing'),
    ('14-3',585,599,'14-3_0585_0599_yawn_outside_scored_windows'),
]


def clips():
    target = OUT/'clips'
    target.mkdir(exist_ok=True)
    sessions = load()
    records = []
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for key, lo, hi, name in CLIPS:
        session = sessions[key]
        ts = np.loadtxt(ROOT/session['timestamp'])[:,-1]/1000
        cap = cv2.VideoCapture(str(ROOT/session['video']))
        rr = data(key)
        times = np.arange(int((hi-lo)*25))/25+lo
        indices = np.searchsorted(ts,times,side='right')-1
        outpath = target/(name+'.mp4')
        cmd = [ffmpeg,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','512x480',
               '-r','25','-i','-','-an','-c:v','libx264','-preset','fast','-crf','20',
               '-pix_fmt','yuv420p','-movflags','+faststart',str(outpath)]
        p = subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
        previous = None
        bgr = None
        mapping = []
        for t, index in zip(times, indices):
            if index != previous:
                if previous is None or index != previous+1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
                ok,bgr = cap.read()
                if not ok:
                    raise RuntimeError((key,index))
                previous = index
            canvas = np.zeros((480,512,3),dtype='uint8')
            canvas[:424] = bgr
            r = rr[max(0,int(np.floor(t*5))-1)]
            line1 = f"{key} | source={t:.2f}s | frame={index} @ {ts[index]:.3f}s | session KSS={session['kss']}"
            line2 = f"EAR L/R={fmt(r['ear_left'])}/{fmt(r['ear_right'])} MAR={fmt(r['mar'])} (5Hz)"
            for j,line in enumerate([line1,line2]):
                cv2.putText(canvas,line,(7,442+23*j),cv2.FONT_HERSHEY_SIMPLEX,.40,(245,245,245),1,cv2.LINE_AA)
            p.stdin.write(canvas.tobytes())
            mapping.append(dict(clip_s=round(float(t-lo),3),source_s=round(float(t),3),
                                frame_index=int(index),measured_s=float(ts[index])))
        p.stdin.close()
        err=p.stderr.read().decode(errors='replace')
        if p.wait()!=0:
            raise RuntimeError(err)
        cap.release()
        # Full decode confirms valid output, expected frame count and dimensions.
        check=cv2.VideoCapture(str(outpath)); count=0
        while True:
            ok,frame=check.read()
            if not ok:break
            assert frame.shape[:2]==(480,512)
            count+=1
        fps=check.get(cv2.CAP_PROP_FPS); check.release()
        assert count==len(times) and fps==25
        save_json(target/(name+'_mapping.json'),mapping)
        records.append(dict(key=key,start_s=lo,end_s=hi,path=str(outpath.relative_to(OUT)),
            frames=count,fps=fps,session_kss=session['kss'],source_video=session['video'],
            timing='25Hz playback, last source frame at or before each original timestamp',
            interpretation='visual review only; no official event ground truth'))
        print(name,count,flush=True)
    save_json(OUT/'clips.json',records)


def sensitivity():
    """Artificially replace selected measurements; this is not a quality metric."""
    windows=json.loads((BASE/'windows.json').read_text())
    specs=[('14-3',540,0,'eyes_mouth',['mar'],553.6,557.6,548.,553.),
           ('4-3',450,2,'eyes_mouth',['mar'],450.2,480.,435.,450.),
           ('7-3',330,2,'eyes_pose',['pitch','yaw','roll'],343.2,349.,335.,342.),
           ('8-3',540,0,'eyes_pose',['pitch','yaw','roll'],543.2,548.,540.2,543.)]
    records=[]
    for key,start,fold,name,selected,lo,hi,blo,bhi in specs:
        w=next(w for w in windows if w['key']==key and w['start_s']==start)
        rr=data(key); part=rr[int(start*5):int((start+30)*5)]
        features=FEATURE_SETS[name]
        raw=np.array([[r[f] if r[f] is not None else np.nan for f in features] for r in part],dtype='float32')
        for seed in (11,29):
            ck=torch.load(OUT/'ablation'/f'{name}_fold{fold}_seed{seed}.pt',weights_only=False)
            mean,std=ck['normalizer_mean'],ck['normalizer_std']
            model=CameraSequence(len(features));model.load_state_dict(ck['state_dict']);model.eval()
            baseline=raw.copy();replacements={}
            for f in selected:
                vals=[r[f] for r in rr if blo<=r['t']<=bhi and r[f] is not None]
                value=float(np.median(vals)) if vals else float(mean[features.index(f)])
                replacements[f]=value
                # Keep originally missing measurements missing, so masks do not change.
                for j,r in enumerate(part):
                    if lo<=r['t']<=hi and np.isfinite(baseline[j,features.index(f)]):
                        baseline[j,features.index(f)]=value
            def predict(a):
                mask=~np.isfinite(a)
                z=(np.where(mask,mean,a)-mean)/std
                x=torch.from_numpy(np.concatenate([z,mask.astype('float32')],axis=-1).T[None].copy())
                with torch.no_grad():return float(model(x).softmax(-1)[0,1])
            real,changed=predict(raw),predict(baseline)
            records.append(dict(key=key,window_start_s=start,window_end_s=start+30,fold=fold,seed=seed,
                feature_set=name,features_replaced=selected,event_interval_s=[lo,hi],baseline_interval_s=[blo,bhi],
                replacement_values=replacements,real_probability=real,suppressed_probability=changed,
                threshold=ck['threshold'],real_prediction=int(real>=ck['threshold']),
                suppressed_prediction=int(changed>=ck['threshold']),label=w['label'],
                caveat='Artificial feature edit, fixed model and masks; sensitivity only, not proof of event causality or improved real-world accuracy'))
    save_json(OUT/'sensitivity.json',records)
    print(json.dumps(records,indent=2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    sensitivity()
    clips()
