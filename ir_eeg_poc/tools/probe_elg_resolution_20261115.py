"""Post-hoc resolution sensitivity; synthetic context is not accuracy truth."""
import cv2
import numpy as np

from .run_elg_eye_20261115 import OUT,read,write
from .elg_tf_runner import Runner
from .elg_eye_reference import geometry,to_source


def main():
    rows=[r for r in read(OUT/'predictions.json') if r['role']=='unlabelled_pose_context']
    protocol=dict(role='posthoc_mechanism_diagnostic_after_main_results',selection='All ten already-fixed synthetic pose-context frames; no frame eye labels inferred.',
        intervention='Native canonical eye patches60x36 versus same patches downsampled20x12 INTER_AREA then upsampled60x36 INTER_LINEAR, before equalizeHist. Approximates13.3px corner span because ELG crop is1.5 spans wide.',
        model='same selected checkpoint, batch two eyes',truth='No manually annotated lid coordinates. Measure prediction change and response change, not coordinate accuracy or independent validation.',
        source_images='same content for both variants; this manipulates detail only within the prepared eye image, not true camera optical resolution',
        do_not_infer='Cannot prove resolution is the unique cause of DROZY failures or prove a larger image/model would fix them.')
    write(OUT/'resolution_probe_contract.json',protocol)
    runner=Runner();output=[]
    for r in rows:
        arm='dlib5_primary';base=r['arms'][arm]['variants']['base'];variants={}
        for name,size in [('native60x36',None),('down20x12_then_up', (20,12))]:
            tensors=[];displays=[]
            for e in base['eyes']:
                raw=cv2.imread(str(OUT/e['input_image']),cv2.IMREAD_GRAYSCALE)
                if size is not None:raw=cv2.resize(cv2.resize(raw,size,interpolation=cv2.INTER_AREA),(60,36),interpolation=cv2.INTER_LINEAR)
                tensors.append((cv2.equalizeHist(raw).astype(np.float32)*(2./255.)-1.)[...,None]);displays.append(raw)
            points,heatmaps=runner.infer(np.stack(tensors))
            if name=='native60x36':
                delta=float(np.max(np.abs(points-np.array([e['raw_points'] for e in base['eyes']]))))
                assert delta<.05,delta
            eyes=[]
            for j,e in enumerate(base['eyes']):
                path=OUT/f'assets/{r["source_id"]}_{r["frame_index"]}_resolution_{name}_eye{j}.png';cv2.imwrite(str(path),displays[j])
                src=to_source(points[j],e['preprocessing'])
                eyes.append(dict(points=src.tolist(),raw_points=points[j].tolist(),geometry=geometry(src),
                    min_eyelid_response=float(heatmaps[j,:,:,:8].max(axis=(0,1)).min()),image=path.relative_to(OUT).as_posix()))
            variants[name]=eyes
        shift=float(np.linalg.norm(np.concatenate([e['points'][:8] for e in variants['native60x36']])-np.concatenate([e['points'][:8] for e in variants['down20x12_then_up']]),axis=1).mean())
        output.append(dict(source_id=r['source_id'],frame_index=r['frame_index'],source_seconds=r['source_seconds'],label=None,
            mean_lid_point_change_source_px=shift,variants=variants))
    write(OUT/'resolution_probe.json',dict(protocol=protocol,frames=output,
        median_prediction_change_source_px=float(np.median([r['mean_lid_point_change_source_px'] for r in output]))))
    runner.close();print('RESOLUTION PROBE',len(output),'frames; median source-point change',float(np.median([r['mean_lid_point_change_source_px'] for r in output])),flush=True)


if __name__=='__main__':main()
