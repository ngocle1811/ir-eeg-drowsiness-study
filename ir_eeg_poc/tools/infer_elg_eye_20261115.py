"""Locked ELG pair inference in the separate TensorFlow environment."""
import sys
import time

import cv2
import dlib
import numpy as np
import tensorflow as tf

from .run_elg_eye_20261115 import BASE,RESEARCH,OUT,FOCUS,read,write,sha
from .elg_eye_reference import prepare_eye,to_source,geometry,VARIANTS
from .elg_tf_runner import Runner


def main():
    assert not (OUT/'predictions.json').exists(),'Completed predictions are immutable.'
    cfg=read(OUT/'run_config.json');assert sha(OUT/'sample_manifest.json')==cfg['sample_manifest_sha256']
    assert read(OUT/'model_technical_probe.json')['all_restored_arrays_equal_to_checkpoint']
    samples=read(OUT/'sample_manifest.json')
    baseline={(r['source_id'],r['frame_index']):r for r in read(BASE/'predictions.json')}
    cv2.setNumThreads(2)
    predictor=dlib.shape_predictor(str(OUT/'models/shape_predictor_5_face_landmarks.dat'))
    runner=Runner();reference=Runner(reference=True)
    for _ in range(5):runner.infer(np.linspace(-1,1,2*36*60).reshape(2,36,60,1))
    results=[];parity=[];sensitivity=[]
    for sub in ['assets','heatmaps']:(OUT/sub).mkdir(exist_ok=True)
    for r in samples:
        key=r['source_id'],r['frame_index'];tag=f'{key[0]}_{key[1]}'
        rec=dict(r,arms={},baseline={k:v for k,v in baseline[key]['models'].items()})
        im=cv2.imread(str(OUT/r['image']));assert im is not None
        if r['face_box_xywh'] is None:
            for arm in cfg['arms']:rec['arms'][arm]=dict(status='missing_face')
            results.append(rec);continue
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        x,y,w,h=r['face_box_xywh'];rect=dlib.rectangle(int(np.floor(x)),int(np.floor(y)),int(np.ceil(x+w-1)),int(np.ceil(y+h-1)))
        t0=time.perf_counter();shape=predictor(gray,rect);dlib_ms=1000*(time.perf_counter()-t0)
        pts=np.array([[shape.part(j).x,shape.part(j).y] for j in range(shape.num_parts)],dtype=float)
        assert pts.shape==(5,2)
        oldpts=np.array(baseline[key]['models']['old68']['variants']['base']['points'])
        sources={'dlib5_primary':[(pts[[2,3]],True),(pts[[0,1]],False)],
                 'pfld68_corners_diagnostic':[(oldpts[[36,39]],True),(oldpts[[42,45]],False)]}
        rec.update(dlib5_points=pts.tolist(),dlib_rectangle=[rect.left(),rect.top(),rect.right(),rect.bottom()],dlib5_ms=dlib_ms)
        for arm,crops in sources.items():
            variants={}
            for name in VARIANTS:
                t0=time.perf_counter()
                try:prepared=[prepare_eye(gray,corners,flip,name) for corners,flip in crops]
                except ValueError as e:
                    variants[name]=dict(status='invalid_eye_crop',reason=str(e));continue
                inputs=np.stack([v[0] for v in prepared]);t1=time.perf_counter()
                pp,hh=runner.infer(inputs);t2=time.perf_counter()
                assert pp.shape==(2,18,2) and hh.shape==(2,36,60,18) and np.isfinite(pp).all() and np.isfinite(hh).all()
                eyes=[]
                for j,(points,hmap,(_,display,meta)) in enumerate(zip(pp,hh,prepared)):
                    src=to_source(points,meta);g=geometry(src);peaks=hmap.max(axis=(0,1));paths={}
                    if name=='base':
                        path=OUT/f'assets/{tag}_{arm}_eye{j}_input.png';assert cv2.imwrite(str(path),display)
                        normalized=OUT/f'assets/{tag}_{arm}_eye{j}_normalized.png'
                        assert cv2.imwrite(str(normalized),np.rint((inputs[j,:,:,0]+1)*127.5).astype(np.uint8))
                        paths=dict(input_image=path.relative_to(OUT).as_posix(),normalized_image=normalized.relative_to(OUT).as_posix())
                    eyes.append(dict(index=j,status='ok',raw_points=points.tolist(),points=src.tolist(),preprocessing=meta,geometry=g,
                        heatmap_peaks=peaks.tolist(),original_eyelid_usable=bool(np.all(peaks[:8]>.75)),
                        min_eyelid_response=float(peaks[:8].min()),input_std=float(display.std()),**paths))
                variants[name]=dict(status='ok',eyes=eyes,pair_original_eyelid_usable=all(e['original_eyelid_usable'] for e in eyes),
                    preprocess_pair_ms=1000*(t1-t0),model_pair_ms=1000*(t2-t1))
                if name=='base':
                    ref,href=reference.infer(inputs)
                    delta=float(np.max(np.abs(ref-pp)));hdelta=float(np.max(np.abs(href-hh)))
                    parity.append(dict(source_id=key[0],frame_index=key[1],arm=arm,point_max_abs_input_px=delta,heatmap_max_abs=hdelta))
                    assert delta<.05,parity[-1]
                    np.savez_compressed(OUT/f'heatmaps/{tag}_{arm}.npz',inputs=inputs,heatmaps=hh,landmarks=pp)
            base=variants['base']
            if base['status']=='ok':
                bp=np.concatenate([e['points'][:8] for e in base['eyes']])
                shifts=[];ratios=[]
                for name,v in variants.items():
                    if v['status']!='ok':continue
                    ratios.append(max(e['geometry']['ratio'] for e in v['eyes']))
                    if name!='base':
                        p=np.concatenate([e['points'][:8] for e in v['eyes']])
                        shifts.append(float(np.linalg.norm(p-bp,axis=1).mean()))
                s=dict(source_id=key[0],frame_index=key[1],arm=arm,mean_eye_point_shift_source_px=float(np.mean(shifts)),
                    max_variant_mean_shift_source_px=max(shifts),ratio_min=min(ratios),ratio_max=max(ratios),ratio_range=max(ratios)-min(ratios))
                sensitivity.append(s)
            else:s=None
            rec['arms'][arm]=dict(status=base['status'],variants=variants,sensitivity=s)
        results.append(rec)
        print('ELG',*key,flush=True)
    write(OUT/'predictions.json',results)
    write(OUT/'graph_equivalence_on_real_inputs.json',dict(records=parity,coordinate_tolerance_input_px=.05,
        max_coordinate_difference_input_px=max(r['point_max_abs_input_px'] for r in parity),max_heatmap_difference=max(r['heatmap_max_abs'] for r in parity),
        scope='Identical two-eye batch and checkpoint, original saved softargmax nodes vs pinned source method; no architecture/weight conversion.'))
    write(OUT/'crop_sensitivity.json',sensitivity)
    manifest=read(OUT/'model_manifest.json');manifest.update(inference_executed=True,
        runtime=dict(python=sys.version,tensorflow=tf.__version__,opencv=cv2.__version__,dlib=dlib.__version__,numpy=np.__version__),
        graph_sha256=sha(OUT/'models/elg_heatmaps_graph.pb'),radius_head='not executed: not needed to place eyelid points',
        checkpoint_variable_count=len(runner.restored),source_import='Saved .meta inference graph in TF2.15 compatibility mode; replace data queue with two-eye input, restore every required checkpoint variable bit-for-bit; original softargmax from source.')
    write(OUT/'model_manifest.json',manifest)
    runner.close();reference.close()
    print('DONE',len(results),'frames',len(parity),'base-arm parity checks',flush=True)


if __name__=='__main__':main()
