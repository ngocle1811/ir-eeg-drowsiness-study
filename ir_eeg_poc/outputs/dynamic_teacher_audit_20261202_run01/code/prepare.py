import os,sys,json,pickle,time,warnings
from pathlib import Path
import numpy as np,pandas as pd
warnings.filterwarnings('ignore',category=RuntimeWarning)
ROOT=Path('D:/test_cam/ir_eeg_poc'); OUT=ROOT/'outputs/dynamic_teacher_audit_20261202_run01'
os.environ['DROZY']=str(ROOT/'data/DROZY')
sys.path.insert(0,'D:/test_cam/tmp_kss_audit_20261202/training/kss')
import features as f,privileged as priv
f.FEAT_DIR=str(OUT/'priv');priv.FEAT_DIR=f.FEAT_DIR;Path(f.FEAT_DIR).mkdir(exist_ok=True)
from p2_camera_features import extract_minute_fullface_features
TRACE=ROOT/'outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces'
K=np.loadtxt(ROOT/'data/DROZY/KSS.txt',dtype=int)
sync=pd.read_csv(ROOT/'outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv')
allowed=set(sync.loc[sync.joint_sync_ok.astype(str).str.lower()=='true','key'])
hold=os.environ.get('AUDIT_HOLDOUT')=='1'
bags=[];baselines={};errors=[]
for path in sorted(TRACE.glob('*.npz')):
 key=path.stem;s,t=map(int,key.split('-'))
 if (s==1)!=hold:continue
 z=dict(np.load(path));tt=z['source_s'];pts=z['landmarks_68'].astype(float)
 eye=pts[:,36:48].mean(1);iod=np.linalg.norm(pts[:,36:42].mean(1)-pts[:,42:48].mean(1),axis=1)
 # Face boxes were not saved: reconstructed landmark extent is an explicit approximation.
 lo=np.nanmin(pts,axis=1);hi=np.nanmax(pts,axis=1);bw=np.maximum(hi[:,0]-lo[:,0],1)
 valid=(z['status_code']==0)&np.isfinite(pts[:,30,0])&(iod>0)
 p=z['p_closed_pair'];S=dict(t=tt,valid=valid,p=p,closed=f.hysteresis(f.ema(p))&valid,
  mar=f.ema(z['mar_inner'].astype(float)),pitch=f.ema((pts[:,30,1]-eye[:,1])/iod),
  yaw=f.ema((pts[:,30,0]-eye[:,0])/iod),roll=f.ema(z['roll_deg'].astype(float)),
  brow=f.ema(z['brow_eye_norm'].astype(float)),ctr=(lo+hi)/2/bw[:,None],scale=bw)
 mb=np.nanmedian(S['mar'][(tt<60)&valid]);rows=[];seq=[];edges=[]
 for a in np.arange(0,541,30):
  q=f.window_features(S,a,a+60,mb)
  v=extract_minute_fullface_features(z,a,a+60)
  if q is None or v is None:continue
  rows.append([q[n] for n in f.DEVICE_FEATURES]);seq.append(v['seq_2x15x28'][...,:24]);edges.append((a,a+60))
 if not rows:errors.append(key);continue
 rows=np.array(rows);seq=np.array(seq);edges=np.array(edges)
 if s not in baselines or t<baselines[s][0]:
  first=edges[:,0]<120;baselines[s]=(t,np.nanmedian(rows[first][:3],axis=0),np.nanmedian(seq[first].reshape(-1,24),axis=0))
 if key not in allowed and not hold:continue
 pe,pf=priv.session_priv(key);ids=[np.argmin(abs(pe[:,0]-e[0])) for e in edges];pf=pf[ids]
 keep=edges[:,0]>=120
 bags.append(dict(key=key,subject=s,test=t,kss=int(K[s-1,t-1]),y=int(K[s-1,t-1]>=6),
  Xraw=rows[keep],Praw=pf[keep],seqraw=seq[keep].reshape(-1,30,24),edges=edges[keep]))
 print('prepared',key,len(rows[keep]),flush=True)
for b in bags:
 _,base,bs=baselines[b['subject']];b['X']=np.nan_to_num(b['Xraw']-base)
 b['seq']=b['seqraw']-bs
 # Privileged signals receive their earliest synchronized-session baseline, declared separately.
for s in sorted({b['subject'] for b in bags}):
 first=min((b for b in bags if b['subject']==s),key=lambda b:b['test'])
 pe,pf=priv.session_priv(first['key']);pb=np.nanmedian(pf[:3],axis=0)
 for b in bags:
  if b['subject']==s:b['P']=np.nan_to_num(b['Praw']-pb)
with (OUT/('holdout_bags.pkl' if hold else 'bags.pkl')).open('wb') as h:pickle.dump(bags,h)
manifest=dict(status='adapted_common_input_not_exact_friend_replication',n_sessions=len(bags),subjects=sorted({b['subject'] for b in bags}),
 keys=[b['key'] for b in bags],class_counts=np.bincount([b['y'] for b in bags]).tolist(),
 exact_replication_missing=['pfld_pruned16.onnx','face_detection_yunet_2023mar.onnx','original extracted feature cache'],
 deviations=['Existing 15Hz fullface traces instead of original 12Hz extraction','Face box approximated from landmark extent for motion/scale','Existing PFLD mar_inner and brow signals reused','Privileged baseline earliest synchronized session','Neural/image adapted to KSS, not historical PVT reproduction'],
 evaluation='subjects2-14, synchronized common sessions, [120,600), 60s windows stride30',excluded_no_features=errors)
(OUT/('holdout_manifest.json' if hold else 'run_manifest.json')).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(manifest,flush=True)
