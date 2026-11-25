"""Prepare sampled evidence, without creating human labels or changing O."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/eye_fast_review_20261117_run01';out.mkdir(exist_ok=True)
with np.load(ROOT/'outputs/eye_learning_20261117_run02/current_O_final/data.npz') as z:
    a={k:z[k] for k in ['eye_images','actual_times','frame_indices','eye_valid']}
r=[x for x in csv.DictReader((ROOT/'outputs/eye_improvement_20261117_run01/remaining_errors.csv').open(encoding='utf-8-sig')) if x['priority']=='1']
for page in range(7):
    im=Image.new('RGB',(660,1360),'white');d=ImageDraw.Draw(im)
    for slot,row in enumerate(r[page*4:page*4+4]):
        i=int(row['index']);y=slot*340
        d.text((5,y),f"{i} person {row['subject']} {row['source_key']} {row['start']}-{row['end']}s",fill='black')
        for j,k in enumerate(range(125,150)):
            pair=np.concatenate(a['eye_images'][i,k],axis=1)
            if pair.max()<=1:pair=pair*255
            tile=Image.fromarray(pair.astype('uint8')).convert('RGB').resize((128,32),Image.Resampling.NEAREST)
            x=(j%5)*132;yy=y+20+(j//5)*62
            im.paste(tile,(x,yy))
            d.text((x,yy+33),f"{a['actual_times'][i,k]:.2f}s",fill='black')
            d.text((x,yy+45),f"f{a['frame_indices'][i,k]}",fill='black')
    im.save(out/f'eyes_{page+1}.jpg')
groups=[]
for row in r:
    if groups and row['source_key']==groups[-1]['source_key'] and float(row['start'])==groups[-1]['end']:
        groups[-1]['end']=float(row['end']);groups[-1]['indices'].append(int(row['index']))
    else:groups.append(dict(source_key=row['source_key'],start=float(row['start']),end=float(row['end']),indices=[int(row['index'])]))
(out/'priority_rows.json').write_text(json.dumps(r,indent=2),'utf8')
(out/'groups.json').write_text(json.dumps(groups,indent=2),'utf8')
print('windows',len(r),'groups',len(groups),'seconds',sum(g['end']-g['start'] for g in groups),flush=True)
