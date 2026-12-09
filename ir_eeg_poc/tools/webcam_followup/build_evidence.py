"""Export local review evidence and candidate eye states without modifying sources."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import av
import numpy as np
from quality_sequence import OLD,SESSIONS,PREFIXES,save,supported_seconds,sha


def main(out):
    evidence=out/'evidence';evidence.mkdir(parents=True,exist_ok=True)
    selections=[];gates={}
    for mode in PREFIXES:
        path=out/'quality'/mode
        samples=json.loads((path/'samples.json').read_text())
        t=np.array([s['t'] for s in samples])
        eyes=dict(np.load(OLD/f'{mode}_eyes.npz',allow_pickle=False))
        np.testing.assert_array_equal(t,eyes['t'])
        # IR eye cache order: left=landmarks42, right=landmarks36.
        ul=np.array([s['regions']['eye42']['unknown'] for s in samples])
        ur=np.array([s['regions']['eye36']['unknown'] for s in samples])
        pair_unknown=ul|ur|~eyes['valid']
        pl=np.where(ul,np.nan,eyes['p_left']);pr=np.where(ur,np.nan,eyes['p_right'])
        pp=np.where(pair_unknown,np.nan,eyes['p_pair'])
        states=np.where(pair_unknown,'unknown_visibility',np.where(pp>=.5,'high_closed_score','low_closed_score'))
        np.savez_compressed(evidence/f'{mode}_eyes_with_visibility.npz',t=t,p_left=pl,p_right=pr,p_pair=pp,
                            state=states,original_pair=eyes['p_pair'],frame_index=eyes['frame_index'])
        duration={'camera_check':120,'practice':60,'pvt':600}[mode]
        weights=supported_seconds(t,np.ones(len(t),bool),0,duration)
        gates[mode]=dict(samples=len(t),unknown_pairs=int(pair_unknown.sum()),
            unknown_supported_s=float(weights[pair_unknown].sum()),
            formerly_high_pairs_now_unknown=int((pair_unknown&(eyes['p_pair']>=.5)).sum()),
            formerly_low_pairs_now_unknown=int((pair_unknown&(eyes['p_pair']<.5)).sum()),
            no_observation_is_not_open=True,original_unchanged=True,
            meaning='Experimental score with visibility risk; unknown is not awake and not a corrected human eye label.')
        dense=dict(np.load(path/'mouth_image_sequence.npz',allow_pickle=False))
        windows=json.loads((path/'mouth_windows.json').read_text())
        targets={'camera_check':[15,55,65,75], 'practice':[15,36,50], 'pvt':[10,164.76,165.16,165.56,314.95,345,410,440,470,500,530,560]}[mode]
        # Append highest measured hand and saturation cases for inspection, not a metric.
        for key in ('overlap','saturated_fraction'):
            value=np.array([max(s['regions'][name][key] for name in ('eye36','eye42','mouth')) for s in samples])
            if value.max()>0:targets.append(float(t[value.argmax()]))
        selected=sorted(set(int(np.argmin(abs(t-x))) for x in targets))
        by_index={int(samples[j]['frame_index']):j for j in selected}
        tiles=[]
        with av.open(str(SESSIONS/PREFIXES[mode]/'face.mp4')) as video:
            for fi,frame in enumerate(video.decode(video=0)):
                if fi not in by_index:continue
                j=by_index[fi];sample=samples[j];bgr=frame.to_ndarray(format='bgr24')
                for hull in sample['hand_hulls']:
                    cv2.polylines(bgr,[np.array(hull,np.int32)],True,(200,80,255),2)
                for name,r in sample['regions'].items():
                    x1,y1,x2,y2=r['box'];color=(30,60,240) if r['unknown'] else (70,220,100)
                    cv2.rectangle(bgr,(x1,y1),(x2,y2),color,2)
                tile=cv2.resize(bgr,(384,216),interpolation=cv2.INTER_AREA)
                tile=cv2.copyMakeBorder(tile,0,66,0,0,cv2.BORDER_CONSTANT,value=(20,24,32))
                cv2.putText(tile,f"{mode} {sample['t']:.3f}s  frame {fi}",(8,236),cv2.FONT_HERSHEY_SIMPLEX,.47,(235,235,235),1)
                text='; '.join(name+':'+','.join(r['reasons']) for name,r in sample['regions'].items() if r['reasons']) or 'No issue detected (not verified visibility)'
                for row,part in enumerate([text[:51],text[51:102]]):
                    cv2.putText(tile,part,(8,255+17*row),cv2.FONT_HERSHEY_SIMPLEX,.35,(220,220,220),1)
                tiles.append(tile);selections.append(dict(mode=mode,t=sample['t'],frame_index=fi,regions=sample['regions'],
                    assistant_observation=None,human_label=None,selection='diagnostic_exposed_examples_not_random_accuracy_sample'))
        if tiles:
            blank=np.zeros_like(tiles[0])
            while len(tiles)%3:tiles.append(blank)
            montage=np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])
            cv2.imwrite(str(evidence/f'{mode}_regions.jpg'),montage)
        # Small image sequences retain timing and unknown status for future human labeling.
        queue=[]
        for desc in ('changing_mouth_shape','unknown_observation','little_mouth_motion','sustained_open_shape'):
            choices=[x for x in windows if x['descriptor']==desc]
            if choices:
                queue.extend(choices[i] for i in sorted(set([0,len(choices)//2,len(choices)-1])))
        strips=[]
        for window in sorted(queue,key=lambda x:x['start_s']):
            wanted=np.linspace(window['start_s'],window['end_s']-.25,8)
            ix=[int(np.flatnonzero((t>=window['start_s'])&(t<window['end_s']))[np.argmin(abs(t[(t>=window['start_s'])&(t<window['end_s'])]-v))]) for v in wanted]
            cells=[]
            for j in ix:
                cell=cv2.cvtColor(cv2.resize(dense['mouth_gray48x64'][j],(128,96)),cv2.COLOR_GRAY2BGR)
                cell=cv2.copyMakeBorder(cell,0,20,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(cell,f'{t[j]:.2f}s',(4,111),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
                cells.append(cell)
            strip=np.hstack(cells)
            strip=cv2.copyMakeBorder(strip,26,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(strip,f"{mode} [{window['start_s']:.0f},{window['end_s']:.0f}) {window['descriptor']} -- behavior unlabeled",(6,19),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            strips.append(strip)
        if strips:cv2.imwrite(str(evidence/f'{mode}_mouth_sequences.jpg'),np.vstack(strips))
    save(evidence/'eye_gate_summary.json',gates)
    save(evidence/'sampled_frame_review.json',selections)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
