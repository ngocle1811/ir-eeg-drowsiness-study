"""Arithmetic and schema checks for the new experimental adapter."""
import importlib.util

import numpy as np

from ir_eeg_poc.tools.run_pfld_fix_20261114 import OLD, common98, eye_patches, square_crop, tensor, VARIANTS, geometry
from ir_eeg_poc.tools.synthetic_video_workbench.pfld_reference import prepare_face


def test_new_bgr255_and_old_rgb256_are_distinct():
    face=np.zeros((112,112,3),np.uint8);face[:]=[255,128,0]
    assert np.array_equal(tensor(face,'new98')[0,:,0,0],np.array([1,128/255,0],np.float32))
    assert np.array_equal(tensor(face,'old68')[0,:,0,0],np.array([0,.5,255/256],np.float32))


def test_98_to_common_eye_points_matches_actual_reference_converter(tmp_path):
    spec=importlib.util.spec_from_file_location('actual_wflw_converter',OLD/'reference/get68psFrom98psWFLW.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    p=np.arange(196,dtype=float).reshape(98,2)/196
    a=tmp_path/'98.txt';b=tmp_path/'68.txt'
    a.write_text(' '.join(map(str,p.ravel()))+'\n')
    m.main(a,b)
    converted=np.loadtxt(b).reshape(68,2)
    assert np.array_equal(common98(p)[36:48],converted[36:48])


def test_square_variants_use_same_base_and_recover_black_border():
    image=np.full((8,10,3),128,np.uint8)
    ref,_,meta=prepare_face(image,[0,0,11,9])
    face,base=square_crop(image,meta)
    assert base['square_xyxy']==[-1,-2,11,10]
    assert np.array_equal(ref,tensor(face,'old68'))
    image=np.full((200,200,3),128,np.uint8)
    meta=dict(size=100,square_xyxy=[50,50,150,150])
    expected={'base':[50,50,150,150],'left':[48,50,148,150],'right':[52,50,152,150],
              'up':[50,48,150,148],'down':[50,52,150,152],
              'smaller':[52,52,147,147],'larger':[48,48,153,153]}
    # Odd side lengths cannot share an exact integer-pixel center: round-to-even is recorded.
    for name in VARIANTS:
        _,v=square_crop(image,meta,name)
        assert v['square_xyxy']==expected[name]


def test_corresponding_68_98_corners_produce_identical_classifier_input():
    im=np.arange(424*512*3,dtype=np.uint8).reshape(424,512,3)
    p98=np.zeros((98,2),float)
    for start,center in [(60,(180,200)),(68,(260,205))]:
        p98[start:start+8]=np.array([[-10,0],[-7,-3],[0,-4],[7,-3],[10,0],[7,3],[0,4],[-7,3]])+center
    p68=common98(p98)
    a,ba,ra=eye_patches(im,p68,'old68');b,bb,rb=eye_patches(im,p98,'new98')
    assert ra==rb=='ok' and ba==bb and np.array_equal(a,b)


def test_crop_missing_is_unknown_input_not_forced_open():
    im=np.zeros((424,512,3),np.uint8)
    patches,_,reason=eye_patches(im,np.zeros((98,2)),'new98')
    assert patches is None and reason=='eye_span_below_2px'


def test_native_98_ratio_has_three_pairs_and_is_scale_invariant():
    points=np.zeros((98,2),float)
    contour=np.array([[0,0],[3,-3],[10,-4],[17,-3],[20,0],[17,3],[10,4],[3,3]],float)
    points[60:68]=contour+[50,50];points[68:76]=contour+[100,50]
    g=geometry(points,'new98',dict(size=112))
    # Width20; gaps6,8,6 -> native ratio20/(3*20) = 1/3.
    assert np.allclose(g['native_ratio'],[1/3,1/3])
    assert np.allclose(g['gap_source_px'],[20/3,20/3])
    assert np.allclose(g['native_ratio'],geometry(points*3+[7,11],'new98',dict(size=336))['native_ratio'])
