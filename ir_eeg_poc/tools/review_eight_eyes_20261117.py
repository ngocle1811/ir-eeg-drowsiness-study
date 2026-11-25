"""Lock eight diagnostic windows, render exact-source eye/landmark evidence."""
import csv,json,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/eye_eight_review_20261117_run01'
DATA=ROOT/'outputs/eye_learning_20261117_run02/current_O_final'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False)
 meta=json.loads((DATA/'windows.json').read_text(encoding='utf8'))
 with np.load(DATA/'data.npz') as z:a={k:z[k] for k in ['eye_images','raw','frame_indices','actual_times','source_missing']}
 rr=list(csv.DictReader((ROOT/'outputs/eye_new_directions_20261117_run01/multicue/window_reliability.csv').open(encoding='utf-8-sig')))
 selected=[]
 for person,label,alert,name in [(6,1,0,'P6_O1_miss'),(6,0,0,'P6_O0_correct'),(4,0,1,'P4_O0_false'),(4,0,0,'P4_O0_correct')]:
  cand=[r for r in rr if (int(r['subject']),int(r['label']),int(r['binary_alert']))==(person,label,alert)]
  cand.sort(key=lambda r:(int(r['missing_eye_samples30'])>0,float(r['target_start_s']),int(r['index'])))
  picked=[]
  for r in cand:
   i=int(r['index']);m=meta[i]
   if all(m['key']!=meta[int(s['index'])]['key'] or m['history_start']>=meta[int(s['index'])]['end'] or m['end']<=meta[int(s['index'])]['history_start'] for s in selected+picked):
    picked.append(dict(r,group=name))
   if len(picked)==2:break
  # Do not silently substitute better-looking clips if histories cannot be separated.
  for r in cand:
   if len(picked)==2:break
   if r['index'] not in [s['index'] for s in picked]:picked.append(dict(r,group=name,history_overlap_fallback=True))
  assert len(picked)==2
  selected+=picked
 (OUT/'selection_before_view.json').write_text(json.dumps(dict(rule='within group: complete30 preferred, earliest; avoid history overlap across selected; fallback disclosed; binary old predictions; no visual selection',rows=selected),indent=2),encoding='utf8')
 manifest={r['key']:r for r in json.loads((DATA/'coordinate_source_manifest.json').read_text())}
 checks=[]
 for r in selected:
  i=int(r['index']);m=meta[i];src=manifest[m['key']];assert m['subject'] in (4,6)
  p=ROOT/src['coordinate_source'];t=ROOT/src['timestamp_source'];assert sha(p)==src['coordinate_sha256'] and sha(t)==src['timestamp_sha256']
  pts=np.loadtxt(p).reshape(-1,68,2);ts=np.loadtxt(t)[:,-1]/1000
  cap=cv2.VideoCapture(str(ROOT/'data/DROZY/videos_i8'/f"{m['key']}.mp4"));assert cap.isOpened()
  sheet=Image.new('RGB',(1600,660),'white');d=ImageDraw.Draw(sheet)
  d.text((5,3),f"{i} {r['group']} {m['key']} target {m['start']}-{m['end']}s; raw top / automatic points bottom; 5Hz",fill='black')
  for j,k in enumerate(range(125,150)):
   fi=int(a['frame_indices'][i,k]);assert abs(ts[fi]-a['actual_times'][i,k])<1e-7
   cap.set(cv2.CAP_PROP_POS_FRAMES,fi);ok,f=cap.read();assert ok
   ep=pts[fi,36:48];x0,y0=np.floor(ep.min(0)-[10,7]).astype(int);x1,y1=np.ceil(ep.max(0)+[10,7]).astype(int)
   x0=max(x0,0);y0=max(y0,0);crop=f[y0:y1,x0:x1].copy();assert crop.size
   overlay=crop.copy()
   for eye in [ep[:6],ep[6:]]:
    q=np.round(eye-[x0,y0]).astype(int);cv2.polylines(overlay,[q],True,(0,255,0),1)
    for v in q:cv2.circle(overlay,tuple(v),1,(0,0,255),-1)
   xx=(j%5)*320;yy=22+(j//5)*127
   for row,im in enumerate([crop,overlay]):
    v=cv2.resize(im,(316,48),interpolation=cv2.INTER_NEAREST)
    sheet.paste(Image.fromarray(cv2.cvtColor(v,cv2.COLOR_BGR2RGB)),(xx,yy+row*49))
   d.text((xx,yy+99),f"{ts[fi]:.3f}s f{fi} EAR {a['raw'][i,k,0]:.2f}/{a['raw'][i,k,1]:.2f}",fill='black')
  sheet.save(OUT/f'{i}_target.png');cap.release()
  ctx=Image.new('RGB',(1280,930),'white');cd=ImageDraw.Draw(ctx)
  for k in range(150):
   pair=np.concatenate(a['eye_images'][i,k],axis=1)
   if pair.max()<=1:pair=pair*255
   xx=k%10*128;yy=k//10*62
   ctx.paste(Image.fromarray(pair.astype('uint8')).convert('RGB').resize((126,32),Image.Resampling.NEAREST),(xx,yy))
   cd.text((xx,yy+33),f"{a['actual_times'][i,k]:.2f}",fill='black')
  ctx.save(OUT/f'{i}_context.png')
  checks.append(dict(index=i,source=m['key'],points_sha256=sha(p),timestamp_sha256=sha(t),target_samples=25,context_samples=150,source_times_verified=True))
 (OUT/'verification.json').write_text(json.dumps(dict(status='passed',windows=8,checks=checks,source_sha256=sha(DATA/'data.npz'),sampling='5Hz; not full frame-rate blink timing',human_labels_created=False),indent=2),encoding='utf8')
 print(json.dumps([dict(index=r['index'],group=r['group'],source=r['source_key'],start=r['target_start_s'],end=r['target_end_s'],overlap=r.get('history_overlap_fallback',False)) for r in selected]))
if __name__=='__main__':main()
