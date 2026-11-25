"""Local visual evidence for Codex proposals, with no label/database writes."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT=Path(__file__).resolve().parents[1]/'outputs/pfld_eye_20261113_run01'
DEST=OUT/'assisted_review'


def main():
    DEST.mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
    rows=json.loads((OUT/'frame_results.json').read_text('utf-8'))
    segments=json.loads((OUT/'selected_segments.json').read_text('utf-8'))['segments']
    manifest=[]
    for seg in segments:
        selected=[r for r in rows if seg['id'] in r['segment_ids']]
        sheet=Image.new('RGB',(12*132,((len(selected)+11)//12)*94+30),'#ffffff')
        draw=ImageDraw.Draw(sheet)
        draw.text((6,5),f"{seg['id']} | {seg['source_id']} | all {len(selected)} extracted frames | SOURCE ONLY",fill='black',font=font)
        fallback=next((r['face_box_xywh'] for r in selected if r['face_box_xywh']),None)
        for i,r in enumerate(selected):
            im=Image.open(OUT/r['source_image']).convert('RGB')
            box=r['face_box_xywh'] or fallback
            if box:
                x,y,w,h=box
                im=im.crop((max(0,x),max(0,y+h*.15),min(im.width,x+w),min(im.height,y+h*.62)))
            im.thumbnail((128,66))
            x,y=(i%12)*132,30+(i//12)*94
            sheet.paste(im,(x+(132-im.width)//2,y))
            draw.text((x+2,y+68),f"{r['frame_index']} | {r['source_seconds']:.3f}",fill='black',font=font)
        path=DEST/f"{seg['id']}_all_source_frames.jpg"
        sheet.save(path,quality=94)
        manifest.append(dict(segment=seg['id'],file=path.name,frames=[dict(frame_index=r['frame_index'],source_seconds=r['source_seconds'],pts_ticks=r['pts_ticks'],gap_before=r['gap_before']) for r in selected]))
    # Five exact-frame comparisons, without classification labels or model scores.
    targets=[r for r in rows if r['label']=='closed' and r['label_scope']=='exact_historical_pair_frame']
    diag=json.loads((OUT/'crop_sensitivity.json').read_text('utf-8'))['frames']
    sheet=Image.new('RGB',(1200,len(targets)*200),'white'); draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(targets):
        y=i*200
        draw.text((5,y+4),f"{r['source_id']} frame {r['frame_index']} | {r['source_seconds']:.3f}s | source / points / A / B / C",fill='black',font=font)
        im=Image.open(OUT/r['source_image']).convert('RGB');pts=r['points'][36:48]
        xs=[p[0] for p in pts];ys=[p[1] for p in pts];pad=18
        box=(int(min(xs)-pad),int(min(ys)-pad),int(max(xs)+pad),int(max(ys)+pad))
        for j,overlay in enumerate([False,True]):
            crop=im.crop(box).resize((300,145));d=ImageDraw.Draw(crop)
            if overlay:
                for px,py in pts:
                    cx=(px-box[0])/(box[2]-box[0])*300;cy=(py-box[1])/(box[3]-box[1])*145
                    d.ellipse((cx-2,cy-2,cx+2,cy+2),fill='yellow')
            sheet.paste(crop,(j*305,y+30))
        d=next(a for a in diag if a['source_id']==r['source_id'] and a['frame_index']==r['frame_index'])
        groups=[[v['path'] for v in r['input_images']],d['cached_E4A_images'],d['PFLD_E4A_rule_images']]
        for j,paths in enumerate(groups):
            for k,path in enumerate(paths):
                path=Path(path);path=path if path.is_absolute() else OUT/path
                eye=Image.open(path).convert('RGB').resize((90,65))
                sheet.paste(eye,(610+j*195+k*93,y+65))
    sheet.save(DEST/'five_frame_comparisons.jpg',quality=96)
    (DEST/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2),'utf-8')
    print(json.dumps({'segments':len(manifest),'frames':sum(len(m['frames']) for m in manifest),'exact_frames':len(targets)}))


if __name__=='__main__':main()
