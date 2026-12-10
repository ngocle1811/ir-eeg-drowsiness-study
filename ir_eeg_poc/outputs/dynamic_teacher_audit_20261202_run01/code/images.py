import json,time,os
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
from image_model import MrlEyeCNN64v3
torch.set_num_threads(2)
R=Path('D:/test_cam/ir_eeg_poc');O=R/'outputs/dynamic_teacher_audit_20261202_run01';(O/'image_cache').mkdir(exist_ok=True)
p=R/'outputs/comparison_audit_20261130/downloaded_results/mrl96_outputs/cnn64_v3_seed11/best.pt'
ck=torch.load(p,map_location='cpu',weights_only=False);m=MrlEyeCNN64v3();m.load_state_dict(ck['state_dict']);m.eval()
sync=pd.read_csv(R/'outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv')
keys=['1-1','1-2','1-3'] if os.environ.get('AUDIT_HOLDOUT')=='1' else sync.loc[sync.joint_sync_ok.astype(str).str.lower()=='true','key']
for key in keys:
 if int(key.split('-')[0])==1 and os.environ.get('AUDIT_HOLDOUT')!='1':continue
 out=O/'image_cache'/f'{key}.npz'
 if out.exists():continue
 z=np.load(R/f'outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces/{key}.npz')
 ts=z['source_s']; wanted=np.arange(0,600,1.);ii=np.searchsorted(ts,wanted,side='right')-1
 sel={int(z['frame_index'][i]):(float(t),i) for t,i in zip(wanted,ii) if i>=0 and t-ts[i]<.15 and z['status_code'][i]==0}
 cap=cv2.VideoCapture(str(R/f'data/DROZY/videos_i8/{key}.mp4'));imgs=[];times=[];frame=-1;chunks=[];tt=[]
 def flush():
  if not imgs:return
  with torch.no_grad():_,e=m(torch.from_numpy(np.stack(imgs)[:,None].astype('float32')/255),True)
  chunks.append(e.numpy());tt.extend(times);imgs.clear();times.clear()
 while cap.grab():
  frame+=1
  if frame not in sel:continue
  t,i=sel[frame];ok,im=cap.retrieve()
  if not ok:continue
  gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);pts=z['landmarks_68'][i].astype(float)
  for start in [36,42]:
   q=pts[start:start+6];c=(q[0]+q[3])/2;side=2*np.linalg.norm(q[0]-q[3]);x0,y0=np.floor(c-side/2).astype(int);x1,y1=np.ceil(c+side/2).astype(int)
   if x0<0 or y0<0 or x1>gray.shape[1] or y1>gray.shape[0] or side<4:continue
   imgs.append(cv2.resize(gray[y0:y1,x0:x1],(64,64),interpolation=cv2.INTER_AREA));times.append(t)
  if len(imgs)>=256:flush()
 flush();cap.release();np.savez_compressed(out,t=np.array(tt),E=np.concatenate(chunks));print('image',key,len(tt),flush=True)
