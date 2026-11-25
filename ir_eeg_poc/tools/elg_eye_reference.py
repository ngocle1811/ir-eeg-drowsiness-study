"""Geometry from pinned GazeML frames.py, usable in both Python environments."""
import cv2
import numpy as np

WIDTH,HEIGHT=60,36
VARIANTS=dict(base=(0.,0.,1.),left=(-.02,0.,1.),right=(.02,0.,1.),up=(0.,-.02,1.),down=(0.,.02,1.),smaller=(0.,0.,.95),larger=(0.,0.,1.05))


def prepare_eye(gray,corners,flip,variant='base'):
    """Return NHWC eye, display pixels and invertible source affine.

    Same 1.5 corner-span crop, rotation, OpenCV linear warp, black border,
    equalizeHist, [-1,1] normalization, and side flip as original frames.py.
    """
    a,b=np.asarray(corners,dtype=np.float64).reshape(2,2)
    span=float(np.linalg.norm(a-b))
    if not np.isfinite(span) or span<2:raise ValueError('invalid_corner_span')
    crop_width=1.5*span
    roll=0. if a[0]==b[0] else float(np.arctan((b[1]-a[1])/(b[0]-a[0])))
    cos,sin=np.cos(-roll),np.sin(-roll)
    rotation=np.array([[cos,-sin],[sin,cos]])
    dx,dy,scale=VARIANTS[variant]
    center=(a+b)/2 + rotation.T@np.array([dx*crop_width,dy*crop_width])
    crop_width*=scale
    linear=rotation*(WIDTH/crop_width)
    affine=np.eye(3);affine[:2,:2]=linear;affine[:2,2]=np.array([WIDTH/2,HEIGHT/2])-linear@center
    raw=cv2.warpAffine(gray,affine[:2],(WIDTH,HEIGHT),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    canonical=np.fliplr(raw) if flip else raw
    normalized=cv2.equalizeHist(np.ascontiguousarray(canonical)).astype(np.float32)*(2./255.)-1.
    meta=dict(corners=np.asarray(corners).tolist(),span_source_px=span,crop_width_source_px=crop_width,
        center_source=center.tolist(),roll_radians=roll,flip=bool(flip),source_to_eye=affine.tolist(),
        eye_to_source=np.linalg.inv(affine).tolist(),variant=variant,shape=[HEIGHT,WIDTH],
        inverse_flip='x=60-x, original GazeML pixel-center convention')
    return normalized[...,None],canonical.copy(),meta


def to_source(points,meta):
    p=np.array(points,dtype=np.float64,copy=True)
    if p.shape!=(18,2) or not np.isfinite(p).all():raise ValueError('invalid_18_points')
    if meta['flip']:p[:,0]=WIDTH-p[:,0]
    return (np.c_[p,np.ones(18)]@np.asarray(meta['eye_to_source']).T)[:,:2]


def geometry(points):
    p=np.asarray(points,dtype=np.float64)[:8]
    width=float(np.linalg.norm(p[0]-p[4]))
    if width<1e-8:return dict(status='zero_width',ratio=None,gap_source_px=None)
    gaps=np.array([np.linalg.norm(p[a]-p[b]) for a,b in [(1,7),(2,6),(3,5)]])
    axis=(p[4]-p[0])/width;normal=np.array([-axis[1],axis[0]])
    projected=[abs(float((p[a]-p[b])@normal)) for a,b in [(1,7),(2,6),(3,5)]]
    return dict(status='ok',ratio=float(gaps.mean()/width),gap_source_px=float(gaps.mean()),
        perpendicular_gap_source_px=float(np.mean(projected)),width_source_px=width,
        pairs=[[1,7],[2,6],[3,5]],corners=[0,4])


def patches_for_classifier(bgr,eye_points):
    """E4A corner rule, fixed order: contour group from image-right then image-left."""
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    points=sorted([np.asarray(p) for p in eye_points],key=lambda p:float(p[:8,0].mean()),reverse=True)
    patches=[];boxes=[]
    for p in points:
        q=p[:8];width=np.linalg.norm(q[0]-q[4]);center=(q[0]+q[4])/2
        if width<2:return None,boxes,'eye_span_below_2px'
        h=max(4,int(np.ceil(width)));x0=int(np.floor(center[0]-h));y0=int(np.floor(center[1]-h/2))
        box=[x0,y0,x0+2*h,y0+h]
        if x0<0 or y0<0 or box[2]>gray.shape[1] or box[3]>gray.shape[0]:return None,boxes,'box_outside_frame'
        if not ((q[:,0]>=x0)&(q[:,0]<box[2])&(q[:,1]>=y0)&(q[:,1]<box[3])).all():return None,boxes,'eye_points_outside_box'
        patches.append(cv2.resize(gray[y0:box[3],x0:box[2]],(32,16),interpolation=cv2.INTER_LINEAR));boxes.append(box)
    return np.asarray(patches),boxes,'ok'
