"""Giải mã nguyên ảnh; thời gian nguồn không được thay bằng index/fps."""
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image

from .storage import require, sha, read


def time_entry(frame, index, mapping):
    presentation = float(frame.pts * frame.time_base) if frame.pts is not None else None
    source = None
    if mapping:
        rows = mapping['frames']
        require(index < len(rows), 'Số khung vượt bản đồ thời gian.')
        m = rows[index]
        require(m['decoded_id'] == index, 'Chỉ số giải mã không khớp bản đồ.')
        require(frame.pts == m['original_pts_ticks'] and Fraction(frame.time_base) == Fraction(m['original_time_base']),
                'PTS/time_base không khớp bản đồ nguồn đã xác minh.')
        require(abs(presentation - m['original_pts']) < 1e-6, 'Thời gian trình chiếu không khớp.')
        source = m['source_seconds']
    return dict(decoded_frame_index=index, pts_ticks=frame.pts, time_base=str(frame.time_base),
                presentation_seconds=presentation, source_seconds=source,
                time_map_version=mapping['time_map_version'] if mapping else None)


def frame_at(path, index, mapping=None):
    require(type(index) is int and index >= 0, 'Chỉ số khung phải là số nguyên từ 0.')
    with av.open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i == index:
                return frame.to_image(), time_entry(frame, i, mapping)
    raise ValueError('Không có khung được yêu cầu.')


def image_metrics(image, boxes=None):
    rgb = np.asarray(image.convert('RGB'))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    def metrics(a):
        return dict(luminance_p05=float(np.percentile(a, 5)), luminance_p50=float(np.percentile(a, 50)),
                    luminance_p95=float(np.percentile(a, 95)), saturated_fraction=float((a >= 250).mean()),
                    dark_fraction=float((a <= 5).mean()), laplacian_variance=float(cv2.Laplacian(a, cv2.CV_64F).var()))
    result = dict(resolution=[w, h], aspect_ratio=w / h, full_frame=metrics(gray),
                  face='unknown', eyes='unknown', background='unknown', shadows='unknown', glasses='unknown',
                  physical_angle='unknown', illumination_wavelength_nm='unknown',
                  method='RGB to BT.601 grayscale for statistics only; pixel percentiles; Laplacian variance (not a calibrated blur score)')
    if boxes:
        mask = np.ones((h, w), dtype=bool)
        for name, box in boxes.items():
            x, y, bw, bh = map(int, box)
            require(0 <= x < x+bw <= w and 0 <= y < y+bh <= h, 'Vùng đo nằm ngoài ảnh.')
            result[name] = dict(box=[x, y, bw, bh], **metrics(gray[y:y+bh, x:x+bw]))
            if name == 'face':
                mask[y:y+bh, x:x+bw] = False
        if not mask.all() and mask.any():
            result['background'] = metrics(gray[mask])
    return result


def technical_check(path):
    pts, intervals, sizes = [], [], set()
    previous = None
    same = 0
    missing_pts = 0
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        codec = stream.codec_context.name
        for frame in video.decode(stream):
            sizes.add((frame.width, frame.height))
            if frame.pts is None:
                missing_pts += 1
            else:
                pts.append(float(frame.pts * frame.time_base))
            a = np.asarray(frame.to_image().resize((32, 32)))
            if previous is not None and np.array_equal(a, previous):
                same += 1
            previous = a
            if frame.duration:
                intervals.append(float(frame.duration * frame.time_base))
    require(len(pts) > 0 and not missing_pts, 'Không giải mã được hoặc khung thiếu PTS.')
    delta = np.diff(pts)
    median = float(np.median(delta)) if len(delta) else (intervals[-1] if intervals else 0)
    positive = bool(np.all(delta > 0))
    last_support = intervals[-1] if intervals else None
    warnings = []
    gaps = [dict(start=pts[i], end=pts[i+1]) for i, dt in enumerate(delta) if median > 0 and dt > median * 1.5]
    if gaps:
        warnings.append('Có khoảng PTS thưa; không nối nhãn qua khoảng thiếu ảnh.')
    if same:
        warnings.append('Có ảnh xem nhỏ giống nhau; người ngồi yên cũng có thể gây ra, chưa kết luận video hỏng.')
    if not positive:
        warnings.append('PTS không tăng nghiêm ngặt.')
    return dict(sha256=sha(path), decoded_frames=len(pts), dimensions=[list(s) for s in sorted(sizes)],
                codec=codec, first_pts=pts[0], last_pts=pts[-1], observed_span_s=pts[-1]-pts[0],
                duration_s=pts[-1]-pts[0]+(last_support or 0), final_frame_duration_s=last_support,
                duration_method='last_pts-first_pts+decoded_final_frame_duration; no nominal fps',
                median_frame_interval_s=median, max_gap_s=float(max(delta)) if len(delta) else None,
                temporal_resolution_s=median, pts_strictly_increasing=positive, gaps=gaps,
                repeated_small_frames=same, warnings=warnings, passed=positive and len(sizes) == 1)


def sparse_candidates(path, mapping, start=0, end=10, step=1, limit=30):
    require(0 <= start < end and step >= .5 and 1 <= limit <= 100, 'Giới hạn lấy mẫu: 0,5 giây/ảnh trở lên; tối đa 100 ảnh.')
    found, next_time, signatures = [], start, []
    with av.open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            entry = time_entry(frame, i, mapping)
            t = entry['presentation_seconds']
            if t is None or t < next_time:
                continue
            if t > end or len(found) >= limit:
                break
            image = frame.to_image()
            small = np.asarray(image.convert('L').resize((8, 8)))
            bits = small > small.mean()
            group = next((j for j, b in enumerate(signatures) if (bits != b).sum() <= 6), None)
            if group is None:
                signatures.append(bits)
                group = len(signatures) - 1
            found.append((image, dict(entry, similarity_group=group,
                                       purpose='layout_only_not_blink_annotation', sampled_step_s=step)))
            next_time = t + step
    return found


def adapt_image(image, size, mode='pad'):
    require(mode in {'pad', 'crop'}, 'Chọn pad hoặc crop; không kéo giãn ảnh.')
    w, h = image.size
    ow, oh = map(int, size)
    require(ow > 0 and oh > 0, 'Kích thước đích không hợp lệ.')
    scale = min(ow/w, oh/h) if mode == 'pad' else max(ow/w, oh/h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    resized = image.resize((nw, nh), Image.Resampling.LANCZOS)
    x, y = (ow-nw)//2, (oh-nh)//2
    result = Image.new('RGB', (ow, oh))
    result.paste(resized, (x, y))
    return result, dict(mode=mode, input_size=[w,h], output_size=[ow,oh], scale=scale,
                        offset_xy=[x,y], resized_size=[nw,nh], face_check_required=True,
                        new_observable_detail=False)
