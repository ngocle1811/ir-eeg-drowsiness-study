import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import run as r
R=Path('D:/test_cam/ir_eeg_poc');O=r.O
d=json.loads((R/'outputs/assisted_review_20261108/review_data.json').read_text(encoding='utf-8'))
receipt=json.loads((R/'outputs/assisted_review_20261108/user_review_20261109/receipt.json').read_text(encoding='utf-8'))
needed={s['source_hashes']['video']:s['id'] for s in d['sessions']}
mapping={}
for p in (R/'data/DROZY/videos_i8').glob('*.mp4'):
 h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 if h in needed:mapping[needed[h]]=p.stem
r.init();keys={b['key']:b for b in r.B};pred=pd.read_csv(O/'tabular_predictions.csv');rows=[]
for e in receipt['decisions']:
 if e.get('type')!='head_nod' or e['status']!='rejected':continue
 key=mapping.get(e['session_id']);a=e.get('proposed_start');end=e.get('proposed_end');row=dict(event_id=e['id'],old_session=e['session_id'],key=key,start=a,end=end,human_label='rejected_head_nod',reason=e.get('rejection_reason_code'),source='human_assisted_review')
 if key:
  z=np.load(R/f'outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces/{key}.npz');t=z['source_s'];p=z['landmarks_68'].astype(float);eye=p[:,36:48].mean(1);iod=np.linalg.norm(p[:,36:42].mean(1)-p[:,42:48].mean(1),axis=1)
  # Same pitch formula and smoothing used in adapted preparation.
  import features as f
  pitch=f.ema((p[:,30,1]-eye[:,1])/iod);start=max(0,np.floor(a/30)*30);mask=(t>=start)&(t<start+60)&np.isfinite(pitch)
  v=pitch[mask];nod=f.hysteresis(v,np.median(v)+.10,np.median(v)+.05)
  onset=t[mask][np.flatnonzero(np.diff(nod.astype(int))==1)+1]
  row.update(window_start=start,adapted_nod_crossings=int(len(onset)),crossings_inside_rejected_interval=int(np.sum((onset>=a)&(onset<=end))),in_common_eval=key in keys and start>=120)
  for branch in ['D1','TPE','D1_no_head','TPE_no_head']:
   pp=pred[(pred.branch==branch)&(pred.key==key)]
   row[branch+'_session_p']=None if pp.empty else float(pp.p.iloc[0])
 rows.append(row)
pd.DataFrame(rows).to_csv(O/'head_review_mapping.csv',index=False)
print('head events',len(rows),'mapped',sum(bool(x['key']) for x in rows),'in eval',sum(x.get('in_common_eval',False) for x in rows),flush=True)
