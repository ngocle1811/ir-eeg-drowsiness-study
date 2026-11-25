"""Independent arithmetic and pinned-source preprocessing checks."""
import ast
import types

import cv2
import numpy as np
import pytest

from ir_eeg_poc.tools.elg_eye_reference import prepare_eye,to_source,geometry,patches_for_classifier,VARIANTS
from ir_eeg_poc.tools.run_elg_eye_20261115 import RESEARCH


def original_method(name):
    p=RESEARCH/'sources/src/datasources/frames.py';tree=ast.parse(p.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==name)
    ns={'np':np,'cv':cv2}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(p),'exec'),ns)
    return ns[name]


def test_matches_original_preprocessing_and_side_flip():
    gray=np.random.default_rng(5).integers(0,256,(150,200),dtype=np.uint8)
    landmarks=np.array([[110,65],[130,68],[45,63],[65,60],[90,100]],float)
    obj=types.SimpleNamespace(_eye_image_shape=(36,60),data_format='NHWC')
    frame=dict(grey=gray,faces=[None],landmarks=[landmarks])
    original_method('segment_eyes')(obj,frame)
    for j,(a,b,flip) in enumerate([(2,3,True),(0,1,False)]):
        x,display,meta=prepare_eye(gray,landmarks[[a,b]],flip)
        assert np.array_equal(display,frame['eyes'][j]['image'])
        assert np.allclose(meta['eye_to_source'],frame['eyes'][j]['inv_landmarks_transform_mat'])
        entry={'eye':frame['eyes'][j]['image']}
        original_method('preprocess_entry')(obj,entry)
        assert np.array_equal(x,entry['eye'])


@pytest.mark.parametrize('flip',[False,True])
def test_manual_affine_inverse_and_legacy_flip(flip):
    x,display,m=prepare_eye(np.full((100,100),255,np.uint8),[[20,30],[40,30]],flip)
    assert m['crop_width_source_px']==30
    assert np.allclose(m['source_to_eye'],[[2,0,-30],[0,2,-42],[0,0,1]])
    canonical_x=50 if flip else 10
    points=to_source(np.tile([canonical_x,18],(18,1)),m)
    assert np.allclose(points,np.tile([20,30],(18,1)))
    assert x.shape==(36,60,1) and np.all(x==1)


def test_geometry_three_pairs_scale_and_rotation_invariance():
    contour=np.array([[0,0],[3,-3],[10,-4],[17,-3],[20,0],[17,3],[10,4],[3,3]],float)
    p=np.zeros((18,2));p[:8]=contour
    g=geometry(p)
    assert g['ratio']==pytest.approx(1/3)
    theta=.4;rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    assert geometry((p@rotation.T)*3+[20,30])['ratio']==pytest.approx(g['ratio'])


def test_zero_width_and_invalid_points_do_not_become_open():
    assert geometry(np.zeros((18,2)))['ratio'] is None
    with pytest.raises(ValueError):prepare_eye(np.zeros((100,100),np.uint8),[[20,20],[20,20]],False)


def test_seven_variants_preserve_global_rule():
    gray=np.zeros((200,200),np.uint8)
    for name,(dx,dy,s) in VARIANTS.items():
        _,_,m=prepare_eye(gray,[[80,100],[120,100]],False,name)
        assert m['crop_width_source_px']==pytest.approx(60*s)
        assert np.allclose(m['center_source'],[100+60*dx,100+60*dy])


def test_classifier_eye_order_and_old_e4a_box_formula():
    p=np.zeros((18,2));p[:8]=np.array([[0,0],[3,-3],[10,-4],[17,-3],[20,0],[17,3],[10,4],[3,3]])+[100,100]
    q=p+[100,0]
    patches,boxes,reason=patches_for_classifier(np.zeros((424,512,3),np.uint8),[p,q])
    assert reason=='ok' and patches.shape==(2,16,32)
    assert boxes==[[190,90,230,110],[90,90,130,110]]
