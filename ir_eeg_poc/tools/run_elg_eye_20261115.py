"""ELG fixed-sample experiment. Freeze in main environment; inference in isolated TF.

No training, no modified historical labels, no fitted EAR threshold.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/pfld_fix_20261114_run01'
RESEARCH=ROOT/'outputs/eye_model_research_20261115_run01'
OLD=ROOT/'outputs/pfld_eye_20261113_run01'
OUT=Path(os.environ.get('ELG_EYE_OUT',str(ROOT/'outputs/elg_eye_20261115_run01')))
FOCUS=[('11-1',8502),('2-1',2),('2-1',16997),('4-2',0),('4-2',4146)]


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,data):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze():
    assert not (OUT/'run_config.json').exists()
    samples=read(BASE/'decoded_sample_manifest.json')
    assert len(samples)==81
    original=read(RESEARCH/'model_manifest.json')
    for rel,info in original['files'].items():assert sha(RESEARCH/rel)==info['sha256'],rel
    (OUT/'source').mkdir(exist_ok=True)
    for r in samples:
        source=BASE/r['image'];assert sha(source)==r['image_sha256']
        target=OUT/r['image'];shutil.copy2(source,target)
        r.update(source_image_origin=str(source),human_confirmed_new=False)
    write(OUT/'sample_manifest.json',samples)
    config=dict(version='elg_desktop_20261115_v1',sample_manifest_sha256=sha(OUT/'sample_manifest.json'),focus=FOCUS,
        arms=['dlib5_primary','pfld68_corners_diagnostic'],selection='Same locked 81 samples as previous PFLD experiment; no new source or result-based sample choice.',
        crop='GazeML frames.py: width 1.5*corner span; 60x36; rotate corner line horizontal; original side flip; equalizeHist then float32*2/255-1.',
        dlib5='5-point shape predictor from dlib.net, same cached YuNet rectangle; no fresh face detector. Original GazeML groups (2,3,flip=True),(0,1,flip=False).',
        secondary='Old PFLD corners (36,39,flip=True),(42,45,flip=False); this arm is coupled to old errors and is descriptive, not an independent fix.',
        variants={'base':[0,0,1],'left':[-.02,0,1],'right':[.02,0,1],'up':[0,-.02,1],'down':[0,.02,1],'smaller':[0,0,.95],'larger':[0,0,1.05]},
        variant_scope='Both arms on every available sample; shifts relative to eye crop width, not old full-face crop width. No per-frame best crop selection.',
        batch='Two eyes of the same current frame, as original live demo. No future-frame pooling.',
        batch_statistics='True as original inference_generator; evaluate raw outputs, do not smooth or constrain eyelid geometry.',
        quality='Save raw heatmap maxima and original eyelid usability >0.75 separately; these are not calibrated correctness probabilities and not eye-state labels.',
        eye_classifier='Same historical A ensemble and held-out-person fold, normalization and threshold0.5. Same E4A corner crop rule, all8 ELG lid points containment.',
        ear_threshold=None,ear_threshold_trials=0,independent_test=False,new_human_labels=0,training=False,paid_calls=0,board=False,
        runtime=dict(device='CPU',tf_intra_threads=2,tf_inter_threads=1,opencv_threads=2),
        checkpoint=dict(source=str(RESEARCH/'weights/ELG_i60x36_f60x36_n32_m2/checkpoints'),archive_sha256=sha(RESEARCH/'ELG_i60x36_f60x36_n32_m2.zip')))
    write(OUT/'run_config.json',config)
    protected=[p for parent in [BASE,OLD,RESEARCH] for p in parent.iterdir() if p.is_file() and p.suffix in ['.md','.json','.csv']]
    protected+=list((RESEARCH/'weights').rglob('model-*'))
    write(OUT/'protected_hashes.json',{str(p):sha(p) for p in protected if p.is_file()})
    write(OUT/'model_manifest.json',dict(elg=original,source_checkpoint_files={str(p):sha(p) for p in (RESEARCH/'weights').rglob('*') if p.is_file()},
        dlib5=dict(url='https://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2',sha256=sha(OUT/'models/shape_predictor_5_face_landmarks.dat'),
        bytes=(OUT/'models/shape_predictor_5_face_landmarks.dat').stat().st_size),
        baseline_files={n:sha(BASE/n) for n in ['predictions.json','metrics.json','comparison.csv','sample_manifest.json']},inference_executed=False))
    print('FROZEN',len(samples),'images, two prespecified crop arms',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze']);a=p.parse_args();globals()[a.phase]()


if __name__=='__main__':main()
