"""Software-only regression fixtures for the desktop reference configuration."""
import copy

import cv2
import numpy as np
import pytest

from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_comparison import setup, output
from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w
from ir_eeg_poc.tools.synthetic_video_workbench.comparison import Comparison
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Invalid, digest, sha
from ir_eeg_poc.tools.synthetic_video_workbench.pfld_reference import prepare_face, source_points, eye_ratios, closed_runs


def reference_pipeline(w, evidence=True, **changes):
    spec=dict(branch='coordinates',pipeline_version='fixture_reference',crop_version='square_v1',model_sha256='a'*64,
              preprocessing={'divisor':256},preprocessing_sha256=digest({'divisor':256}),eye_order=['36_41','42_47'],
              configuration_status='reference',equivalence_status='unverified_esp',usage_scope=['raw_points','desktop_eye_geometry'],
              point_count=68,index_base=0,point_order='reference_68_assumption',mirrored=False,laterality='index_groups',confidence_output=None)
    if evidence:
        path=w.root/'fixture_schema.txt'
        path.write_text('Software fixture only, no scientific schema confirmation.')
        spec['landmark_schema_evidence']=dict(path=str(path),sha256=sha(path))
    spec.update(changes)
    return Comparison(w).pipeline(dict(spec=spec))


def test_manual_square_inverse_and_rgb256():
    image=np.zeros((80,100,3),np.uint8)
    image[:]=[0,0,128]
    tensor,rgb,meta=prepare_face(image,[10,20,20,10])
    # Independent arithmetic: rounded inclusive endpoints 10,20,29,29,
    # width20 height10 -> size22 -> center20,25 -> square origin9,14.
    assert meta['square_xyxy']==[9,14,31,36]
    assert meta['padding_ltrb']==[0,0,0,0]
    assert tensor.shape==(1,3,112,112) and tensor.dtype==np.float32
    assert np.array_equal(tensor[0,:,50,50],[.5,0,0])
    points=source_points(np.full((68,2),.5),meta)
    assert np.array_equal(points,np.tile([20,25],(68,1)))


def test_manual_border_padding_and_roundtrip():
    image=np.full((8,10,3),200,np.uint8)
    tensor,rgb,meta=prepare_face(image,[0,0,11,9])
    assert meta['square_xyxy']==[-1,-2,11,10]
    assert meta['padding_ltrb']==[1,2,1,2]
    points=source_points(np.tile([.25,.75],(68,1)),meta)
    assert np.array_equal(points,np.tile([2,7],(68,1)))
    assert np.all(rgb[0]==0) and np.all(tensor>=0) and np.all(tensor<1)


@pytest.mark.parametrize('shape',[(60,90),(120,180),(80,80)])
def test_different_image_sizes_and_flip_inverse(shape):
    image=np.zeros((*shape,3),np.uint8)
    _,_,meta=prepare_face(image,[10,10,20,20])
    points=source_points(np.tile([.2,.6],(68,1)),meta)
    mirrored=points.copy()
    mirrored[:,0]=shape[1]-1-points[:,0]
    assert np.allclose(shape[1]-1-mirrored[:,0],points[:,0])


def test_reference_outputs_without_phong_confirmation(w):
    c,_,comp=setup(w)
    p=reference_pipeline(w)
    extraction=comp.extraction(output(c,p,points=[[30,30]]*68,coordinate_system='source_pixels',eye_ratios=[.2,.3]))
    assert extraction['frames'][0]['status']=='ok'
    row=next(r for r in comp.manifest() if r['pipeline_id']==p['id'])
    assert row['equivalence_status']=='unverified_esp' and not row['readiness']['eye_training']
    assert 'phong_equivalence_evidence' not in p['spec']


def test_raw_unknown_schema_allowed_geometry_requires_evidence(w):
    c,_,comp=setup(w)
    p=reference_pipeline(w,evidence=False,point_order=None)
    comp.extraction(output(c,p,points=[[30,30]]*68,coordinate_system='source_pixels'))
    x=output(c,p,points=[[30,30]]*68,coordinate_system='source_pixels',eye_ratios=[.2,.3])
    x['version']=1
    with pytest.raises(Invalid,match='sơ đồ'):comp.extraction(x)


def test_reference_cannot_invent_landmark_confidence(w):
    c,_,comp=setup(w)
    p=reference_pipeline(w)
    with pytest.raises(Invalid,match='độ tin cậy'):comp.extraction(output(c,p,points=[[30,30]]*68,coordinate_system='source_pixels',landmark_confidence=.99))


def test_verified_phong_needs_real_evidence_file(w):
    with pytest.raises(Invalid,match='bằng chứng'):reference_pipeline(w,configuration_status='phong_verified',equivalence_status='verified_phong',phong_equivalence_evidence='placeholder')


def test_preprocessing_fingerprint_checked(w):
    with pytest.raises(Invalid,match='chuẩn bị ảnh'):reference_pipeline(w,preprocessing_sha256='b'*64)


def test_pts_mismatch_preserved_as_error(w):
    c,_,comp=setup(w)
    p=reference_pipeline(w)
    with pytest.raises(Invalid,match='PTS'):comp.extraction(output(c,p,points=[[30,30]]*68,coordinate_system='source_pixels',pts_ticks=999,time_base='1/100'))


def test_unknown_visibility_or_gap_never_connects_closed_duration():
    rows=[dict(capture_seconds=t,status='ok',visibility='visible',pair_state='closed') for t in (0.,.1,.2,.3,.4)]
    rows[2]['visibility']='unknown'
    assert [r['frames'] for r in closed_runs(rows)]==[2,2]
    rows[2]['visibility']='visible'
    rows[2]['gap_before']=True
    assert [r['frames'] for r in closed_runs(rows)]==[2,3]


def test_ear_zero_width_is_missing():
    assert eye_ratios(np.zeros((68,2)))==[None,None]


def test_sparse_selected_frames_do_not_form_one_continuous_event():
    rows=[dict(capture_seconds=t,status='ok',visibility='visible',pair_state='closed') for t in (0.,10.)]
    rows[1]['sample_sequence_break_before']=True
    assert [r['frames'] for r in closed_runs(rows)]==[1,1]


def test_reference_approval_still_does_not_enable_training(w):
    c,_,comp=setup(w)
    c.update(fixture=False,source_groups=['software_fixture'],source_splits=['development'])
    c=w.store.put('clip',c,c['version'])
    p=reference_pipeline(w)
    comp.extraction(output(c,p,points=[[30,30]]*68,coordinate_system='source_pixels'))
    comp.annotate(dict(clip_id=c['id'],version=0,reviewer_id='SOFTWARE_FIXTURE',reviewer_type='human',viewed=True,confirmed=True,eye_labels=[dict(start=0,end=1,state='open')]))
    comp.input_review(dict(clip_id=c['id'],pipeline_id=p['id'],scope={'frame_indices':[0]},reviewer_id='SOFTWARE_FIXTURE',reviewer_type='human',decision='usable',confirmed=True))
    assert not next(r for r in comp.manifest() if r['pipeline_id']==p['id'])['readiness']['eye_training']


def test_visibility_stays_separate_and_occluded_label_not_training(w):
    c,p,comp=setup(w)
    c.update(fixture=False,source_groups=['software_fixture'],source_splits=['development'])
    c=w.store.put('clip',c,c['version'])
    comp.extraction(output(c,p))
    r=comp.annotate(dict(clip_id=c['id'],version=0,reviewer_id='SOFTWARE_FIXTURE',reviewer_type='human',viewed=True,confirmed=True,
        eye_labels=[dict(start=0,end=1,state='unknown',visibility='occluded')]))
    assert r['eye_labels'][0]['visibility']=='occluded'
    comp.input_review(dict(clip_id=c['id'],pipeline_id=p['id'],scope={'frame_indices':[0]},reviewer_id='SOFTWARE_FIXTURE',reviewer_type='human',decision='usable',confirmed=True))
    assert not next(r for r in comp.manifest() if r['pipeline_id']==p['id'])['readiness']['eye_training']


def test_schema_evidence_location_does_not_change_pipeline_identity(w):
    p=reference_pipeline(w)
    spec=copy.deepcopy(p['spec'])
    path=w.root/'moved_schema.txt'
    path.write_bytes((w.root/'fixture_schema.txt').read_bytes())
    spec['landmark_schema_evidence']['path']=str(path)
    assert Comparison(w).pipeline(dict(spec=spec))['id']==p['id']
