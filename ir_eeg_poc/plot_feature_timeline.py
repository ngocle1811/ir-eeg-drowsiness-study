"""Export measured camera/EEG features for an explanatory time-series plot.

Uses DROZY's automatic 68-point annotations, not a newly executed PFLD.
Does not train models, change the original experiment, or label eye events.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pyedflib
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent


def ratio(points, vertical_pairs, horizontal_pair):
    width = np.linalg.norm(points[horizontal_pair[0]] - points[horizontal_pair[1]])
    if not np.isfinite(points).all() or width < 1e-6:
        return None
    return float(np.mean([np.linalg.norm(points[a] - points[b]) for a, b in vertical_pairs]) / width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='1-1')
    args = parser.parse_args()
    out = ROOT / 'outputs' / 'feature_timeline'
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((ROOT / 'outputs/sessions.csv').open(encoding='utf-8-sig')))
    session = next(r for r in rows if r['key'] == args.session)
    if session['status'] != 'ok':
        raise ValueError('Session has not passed the existing synchronization checks')
    data = ROOT / 'data/DROZY'
    ts = np.loadtxt(ROOT / session['timestamp'])[:, -1] / 1000
    shapes = np.loadtxt(ROOT / session['landmarks']).reshape(-1, 68, 2)
    if len(ts) != len(shapes) or not np.all(np.diff(ts) > 0):
        raise ValueError('Annotation/time axis mismatch')
    calibration = cv2.FileStorage(str(data / 'kinect-intrinsics.yaml'), cv2.FILE_STORAGE_READ)
    camera = calibration.getNode('intrinsics').mat().astype(float)
    k = calibration.getNode('k').mat().ravel()
    p = calibration.getNode('p').mat().ravel()
    distortion = np.array([k[0], k[1], p[0], p[1], k[2]])
    calibration.release()
    # Generic face geometry, x right / y down / z away from camera.
    # Absolute angles are approximate; reprojection error alone does not validate them.
    model = np.array([[0, 0, 0], [0, 330, 65], [-225, -170, 135],
                      [225, -170, 135], [-150, 150, 125], [150, 150, 125]], dtype=float)
    anchors = [30, 8, 36, 45, 48, 54]
    camera_rows = []
    for target in np.arange(0, min(float(ts[-1]), 600), .2):
        j = int(np.searchsorted(ts, target))
        choices = [v for v in (j - 1, j) if 0 <= v < len(ts)]
        index = min(choices, key=lambda v: abs(ts[v] - target))
        row = dict(t=round(float(target), 3), measured_t=round(float(ts[index]), 3),
                   frame_index=index, valid=bool(abs(ts[index] - target) <= .1),
                   ear_left=None, ear_right=None, mar=None, pitch=None, yaw=None, roll=None,
                   pose_reprojection_px=None)
        if row['valid']:
            points = shapes[index]
            # Subject's left eye is the eye on the image's right in a frontal view.
            row['ear_left'] = ratio(points, [(43, 47), (44, 46)], (42, 45))
            row['ear_right'] = ratio(points, [(37, 41), (38, 40)], (36, 39))
            row['mar'] = ratio(points, [(61, 67), (62, 66), (63, 65)], (60, 64))
            if np.isfinite(points).all():
                ok, rotation, translation = cv2.solvePnP(model, points[anchors], camera, distortion,
                                                        flags=cv2.SOLVEPNP_ITERATIVE)
                if ok and translation[2, 0] > 0:
                    matrix = cv2.Rodrigues(rotation)[0]
                    angles = cv2.RQDecomp3x3(matrix)[0]
                    projected = cv2.projectPoints(model, rotation, translation, camera, distortion)[0].reshape(-1, 2)
                    error = float(np.sqrt(np.mean(np.sum((projected - points[anchors]) ** 2, axis=1))))
                    row['pose_reprojection_px'] = error
                    # Conservative display guard; this is not a validated quality threshold.
                    if error <= 5 and max(abs(float(a)) for a in angles) <= 85:
                        row.update(zip(('pitch', 'yaw', 'roll'), map(float, angles)))
        camera_rows.append({key: round(value, 6) if isinstance(value, float) else value for key, value in row.items()})

    offset = float(session['sync_offset_ms']) / 1000
    eeg_rows = []
    with pyedflib.EdfReader(str(ROOT / session['eeg'])) as reader:
        channel_index = reader.getSignalLabels().index('Fz')
        fs = reader.getSampleFrequency(channel_index)
        signal = reader.readSignal(channel_index)
        unit = reader.getPhysicalDimension(channel_index)
    for start in np.arange(0, min(ts[-1], len(signal) / fs - offset) - 5 + 1e-9, 5):
        lo = int(round((start + offset) * fs))
        hi = lo + int(round(5 * fs))
        if lo < 0 or hi > len(signal):
            continue
        segment = signal[lo:hi]
        if not np.isfinite(segment).all() or np.std(segment) < 1e-9:
            continue
        freq, power = welch(segment, fs=fs, nperseg=int(fs * 2), detrend='constant')
        mask = (freq >= .5) & (freq < 30)
        total = np.trapezoid(power[mask], freq[mask])
        if total <= 0:
            continue
        row = dict(start=float(start), end=float(start + 5))
        for name, low, high in [('theta', 4, 8), ('alpha', 8, 13)]:
            band = (freq >= low) & (freq < high)
            row[name] = round(float(100 * np.trapezoid(power[band], freq[band]) / total), 5)
        eeg_rows.append(row)
    metadata = dict(session=args.session, kss=int(session['kss']),
                    label='thấp' if session['label'] == '0' else 'cao' if session['label'] == '1' else 'không phân nhóm',
                    camera_source=session['landmarks'], eeg_source=session['eeg'],
                    camera_features='Automatic dataset landmarks; PFLD has not been executed',
                    camera_sampling_hz=5, max_frame_distance_s=.1,
                    pose_method='solvePnP, generic six-point 3D face and supplied Kinect calibration; approximate angles',
                    pose_display_guard='reprojection RMSE <= 5 px, absolute Euler angles <= 85 degrees; not a validated QC threshold',
                    mar_method='mean inner-mouth distances (61,67),(62,66),(63,65) / distance (60,64), zero-based indices',
                    eeg_channel='Fz', eeg_sample_hz=fs, eeg_physical_unit=unit,
                    eeg_features='Welch 2 s subsegments, 5 s non-overlapping windows; relative power, not log power',
                    eeg_bands_hz={'theta': [4, 8], 'alpha': [8, 13], 'denominator': [.5, 30]},
                    eeg_offset_s=offset, duration_s=float(ts[-1]),
                    warning='No event labels, drowsiness predictions, artifact cleaning, or P4 benchmarks are produced')
    payload = dict(meta=metadata, camera=camera_rows, eeg=eeg_rows)
    (out / 'features.json').write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for name, values in [('camera_features', camera_rows), ('eeg_features', eeg_rows)]:
        with (out / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print(json.dumps(dict(session=args.session, camera_rows=len(camera_rows), eeg_rows=len(eeg_rows),
                          missing_camera=sum(not r['valid'] for r in camera_rows),
                          missing_pose=sum(r['pitch'] is None for r in camera_rows),
                          ranges={key: [min(v[key] for v in camera_rows if v[key] is not None),
                                        max(v[key] for v in camera_rows if v[key] is not None)]
                                  for key in ['ear_left', 'ear_right', 'mar', 'pitch', 'yaw', 'roll']}), ensure_ascii=False))


if __name__ == '__main__':
    main()
