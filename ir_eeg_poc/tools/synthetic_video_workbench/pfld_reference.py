"""Desktop reference from camera.py, deliberately independent of ESP equivalence."""
import math

import cv2
import numpy as np

from .storage import require

VERSION = 'yunet_xywh_to_camera_square_rgb256_v1'
CONTRACT = dict(
    version=VERSION,
    detector_box='YuNet source pixel xywh, continuous half-open extent',
    inclusive_endpoints='[x,y,x+w-1,y+h-1]; add .5 then truncate toward zero as camera.py',
    square='w=x2-x1+1; h=y2-y1+1; size=int(max(w,h)*1.1); center=x1+w//2,y1+h//2; origin=center-size//2',
    padding='black BGR (0,0,0), before resize; preserve unclipped square origin',
    resize='OpenCV INTER_LINEAR to 112x112', color='BGR2RGB', divisor=256.0,
    dtype='float32', layout='NCHW',
    inverse='source_xy = normalized_xy*size + unclipped_square_origin; no pixel-center correction, matches camera.py',
    point_groups=[[36,37,38,39,40,41],[42,43,44,45,46,47]],
    laterality='index groups only; anatomical left/right unverified',
    equivalence_status='unverified_esp', confidence_output=None,
)


def prepare_face(bgr, box):
    require(len(box) == 4 and all(math.isfinite(float(v)) for v in box), 'Hộp mặt không hợp lệ.')
    x, y, width, height = map(float, box)
    require(width > 0 and height > 0, 'Hộp mặt rỗng.')
    x1, y1, x2, y2 = (np.array([x,y,x+width-1,y+height-1])+.5).astype(np.int32).tolist()
    w, h = x2-x1+1, y2-y1+1
    size = int(max(w,h)*1.1)
    require(size > 0, 'Ảnh mặt rỗng.')
    ox, oy = x1+w//2-size//2, y1+h//2-size//2
    ih, iw = bgr.shape[:2]
    cx1, cy1, cx2, cy2 = max(0,ox), max(0,oy), min(iw,ox+size), min(ih,oy+size)
    require(cx1 < cx2 and cy1 < cy2, 'Hộp mặt ngoài ảnh.')
    padding = [max(0,-ox),max(0,-oy),max(0,ox+size-iw),max(0,oy+size-ih)]
    cropped = cv2.copyMakeBorder(bgr[cy1:cy2,cx1:cx2],padding[1],padding[3],padding[0],padding[2],cv2.BORDER_CONSTANT,value=0)
    require(cropped.shape[:2] == (size,size), 'Sai kích thước sau đệm.')
    face = cv2.resize(cropped,(112,112),interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(face,cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray((rgb.astype(np.float32)/256.0).transpose(2,0,1)[None])
    metadata = dict(square_xyxy=[ox,oy,ox+size,oy+size],clipped_xyxy=[cx1,cy1,cx2,cy2],
                    padding_ltrb=padding,size=size,to_source_affine=[[size,0,ox],[0,size,oy]])
    return tensor, rgb, metadata


def source_points(raw, metadata):
    points = np.asarray(raw,dtype=np.float64)
    require(points.size == 136 and np.isfinite(points).all(), 'PFLD cần 136 số hữu hạn.')
    points = points.reshape(68,2)
    return points*metadata['size'] + np.array(metadata['square_xyxy'][:2])


def eye_ratios(points):
    """EAR is a ratio, with no fitted threshold or probability interpretation."""
    result=[]
    for start in (36,42):
        p=np.asarray(points,dtype=np.float64)[start:start+6]
        width=float(np.linalg.norm(p[0]-p[3]))
        result.append((float(np.linalg.norm(p[1]-p[5])+np.linalg.norm(p[2]-p[4]))/(2*width)) if width>1e-8 else None)
    return result


def yunet_eye_pair(bgr, face):
    """Exact historical YuNet5_area_v1, including API eye order and rejection."""
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    points=np.asarray(face[4:14],dtype=float).reshape(5,2)
    distance=float(np.linalg.norm(points[1]-points[0]))
    patches, boxes=[],[]
    for center in (points[1],points[0]):
        box=[math.floor(center[0]-.45*distance),math.floor(center[1]-.225*distance),
             math.ceil(center[0]+.45*distance),math.ceil(center[1]+.225*distance)]
        if distance>=16 and 0<=box[0]<box[2]<=bgr.shape[1] and 0<=box[1]<box[3]<=bgr.shape[0]:
            patches.append(cv2.resize(gray[box[1]:box[3],box[0]:box[2]],(32,16),interpolation=cv2.INTER_AREA))
            boxes.append(box)
    return np.asarray(patches), boxes


def closed_runs(rows, state_key='pair_state', max_gap_seconds=None):
    """Unknown, failed observation and source gaps always break an interval."""
    result=[]
    current=[]
    for row in rows:
        gap=bool(row.get('gap_before') or row.get('sample_sequence_break_before'))
        if current and max_gap_seconds is not None:
            gap=gap or row['capture_seconds']-current[-1]['capture_seconds']>max_gap_seconds
        closed=row.get(state_key)=='closed' and row.get('visibility')=='visible' and row.get('status')=='ok'
        if gap or not closed:
            if current:
                result.append(dict(start=current[0]['capture_seconds'],end=current[-1]['capture_seconds'],frames=len(current)))
            current=[]
        if closed:
            current.append(row)
    if current:
        result.append(dict(start=current[0]['capture_seconds'],end=current[-1]['capture_seconds'],frames=len(current)))
    return result
