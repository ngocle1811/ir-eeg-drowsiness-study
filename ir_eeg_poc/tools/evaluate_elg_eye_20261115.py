"""Fixed historical eye classifier and descriptive geometry; no new threshold."""
import csv
from collections import Counter

import cv2
import numpy as np

from .run_elg_eye_20261115 import BASE,OUT,FOCUS,read,write
from .elg_eye_reference import patches_for_classifier


def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows:w.writerow({k:jsoncell(v) for k,v in r.items()})


def jsoncell(v):
    import json
    return json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v


def main():
    from .run_pfld_eye_20261113 import load_eye_models
    from .run_pfld_fix_20261114 import classifier
    rows=read(OUT/'predictions.json');models=load_eye_models();records=[];table=[];descriptive=[]
    for r in rows:
        im=cv2.imread(str(OUT/r['image']))
        for arm,model in r['arms'].items():
            item={k:r.get(k) for k in ['source_id','frame_index','source_seconds','capture_seconds','role','label','label_origin','label_scope','visibility','box_origin','image']}
            item.update(arm=arm,landmark_status=model['status'],image_classifier_state='unknown',image_classifier_score=None,
                        original_eyelid_usable=False,usable_image_state='unknown',new_human_label=False)
            if model['status']=='ok':
                base=model['variants']['base'];eyes=base['eyes'];pp=[e['points'] for e in eyes]
                patches,boxes,reason=patches_for_classifier(im,pp)
                score=classifier(models,patches,r.get('subject_id')) if r.get('label_record') or r['role']=='accepted_event_context' and r['label']=='closed' else None
                state='unknown' if score is None else ('closed' if score>=.5 else 'open')
                images=[]
                if patches is not None:
                    for j,patch in enumerate(patches):
                        path=OUT/f'assets/{r["source_id"]}_{r["frame_index"]}_{arm}_classifier{j}.png'
                        cv2.imwrite(str(path),patch);images.append(path.relative_to(OUT).as_posix())
                item.update(image_classifier_score=score,image_classifier_state=state,
                    original_eyelid_usable=base['pair_original_eyelid_usable'],
                    usable_image_state=state if base['pair_original_eyelid_usable'] else 'unknown',
                    crop_status=reason,crop_boxes_xyxy=boxes,classifier_images=images,
                    native_ratio=max(e['geometry']['ratio'] for e in eyes),eye_ratios=[e['geometry']['ratio'] for e in eyes],
                    predicted_lid_gaps_source_px=[e['geometry']['gap_source_px'] for e in eyes],
                    predicted_eye_widths_source_px=[e['geometry']['width_source_px'] for e in eyes],
                    min_eyelid_response=min(e['min_eyelid_response'] for e in eyes),
                    roi_sensitivity=model['sensitivity'],dlib5_ms=r['dlib5_ms'] if arm=='dlib5_primary' else None,
                    preprocess_pair_ms=base['preprocess_pair_ms'],model_pair_ms=base['model_pair_ms'])
            records.append(item)
    for arm in read(OUT/'run_config.json')['arms']:
        selected=[x for x in records if x['arm']==arm and x['role'] in ('focus','labelled_control')]
        for rule,key in [('raw_classifier','image_classifier_state'),('with_original_eyelid_gate','usable_image_state')]:
            closed=[x for x in selected if x['label']=='closed'];opened=[x for x in selected if x['label']=='open']
            table.append(dict(arm=arm,branch=rule,threshold=.5,closed_total=len(closed),closed_correct=sum(x[key]=='closed' for x in closed),
                open_total=len(opened),open_false_closed=sum(x[key]=='closed' for x in opened),
                missing=sum(x[key]=='unknown' for x in selected),closed_missing=sum(x[key]=='unknown' for x in closed),open_missing=sum(x[key]=='unknown' for x in opened),total=len(selected)))
        for label in ['closed','open']:
            group=[x for x in selected if x['label']==label and x['landmark_status']=='ok']
            ratios=[x['native_ratio'] for x in group]
            descriptive.append(dict(arm=arm,label=label,n=len(group),ratio_min=min(ratios),ratio_median=float(np.median(ratios)),ratio_max=max(ratios),
                original_usable=sum(x['original_eyelid_usable'] for x in group),ratio_is_not_probability=True))
    temporal=[]
    for sid,i in FOCUS:
        group=sorted([r for r in rows if r['source_id']==sid and abs(r['frame_index']-i)<=2],key=lambda r:r['frame_index'])
        for arm in read(OUT/'run_config.json')['arms']:
            valid=[r for r in group if r['arms'][arm]['status']=='ok']
            ps=[np.concatenate([e['points'][:8] for e in r['arms'][arm]['variants']['base']['eyes']]) for r in valid]
            steps=[float(np.linalg.norm(b-a,axis=1).mean()) for a,b in zip(ps,ps[1:])]
            ratios=[max(e['geometry']['ratio'] for e in r['arms'][arm]['variants']['base']['eyes']) for r in valid]
            temporal.append(dict(source_id=sid,focus_frame=i,arm=arm,frames=[r['frame_index'] for r in valid],
                max_adjacent_mean_point_motion_source_px=max(steps) if steps else None,ratio_range=max(ratios)-min(ratios) if ratios else None,
                interpretation='Includes real eye/head movement and upstream corner changes; no manual coordinate truth. Neighbour eye labels remain unknown.'))
    supplements=[]
    for arm in read(OUT/'run_config.json')['arms']:
        event=[x for x in records if x['arm']==arm and x['role']=='accepted_event_context' and x['label']=='closed']
        supplements.append(dict(arm=arm,scope='Two frames in one old accepted event, same person4, not independent validation',closed_total=len(event),
            closed_correct=sum(x['image_classifier_state']=='closed' for x in event),missing=sum(x['image_classifier_state']=='unknown' for x in event),frames=event))
    write(OUT/'classification_results.json',records);csvwrite(OUT/'comparison.csv',records)
    csvwrite(OUT/'crop_sensitivity.csv',read(OUT/'crop_sensitivity.json'))
    write(OUT/'metrics.json',dict(ELG=table,PFLD_baseline=read(BASE/'metrics.json')['image_classifier'],
        all_images=len(rows),labels=dict(historical48=48,unlabelled31=31,old_event_frames2=2),
        landmark_missing={arm:sum(r['arms'][arm]['status']!='ok' for r in rows) for arm in read(OUT/'run_config.json')['arms']},
        ear_binary_metrics=None,ear_reason='No independently selected threshold; only descriptive eyelid geometry. Fixed classifier outcomes are a separate branch.',
        independent_validation=False,new_human_labels=0))
    write(OUT/'descriptive_geometry.json',descriptive);write(OUT/'temporal_variation.json',temporal);write(OUT/'accepted_event_supplement.json',supplements)
    print('METRICS',table,flush=True);print('DISTRIBUTIONS',descriptive,flush=True)


if __name__=='__main__':main()
