"""Build display-only exports, including sessions excluded from training.

Raw EDF samples are losslessly compressed. This module never writes the
training session exports, labels, splits, windows, or model files.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pyedflib

from common import ROOT, OUT, save_json
from prepare import eeg_features
from sequence_features import DEST, extract_camera


DISPLAY = DEST / 'viewer_data'
VERSION = 2
EEG_NAMES = ['Fz', 'Cz', 'C3', 'C4', 'Pz', 'Oz']
BANDS = ['delta', 'theta', 'alpha', 'beta']


def fingerprint(session):
    files = [ROOT / session[k] for k in ('eeg', 'timestamp', 'landmarks')]
    files += [Path(__file__), ROOT/'sequence_features.py', ROOT/'prepare.py',
              ROOT/'sequence_config.json', ROOT/'config.json']
    signature = [(str(p.relative_to(ROOT)), p.stat().st_size, p.stat().st_mtime_ns)
                 for p in files]
    signature += [('session', session['status'], session['sync_offset_ms'],
                   session['kss'], session['label'], session['usable'])]
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def build_session(session):
    key = session['key']
    old = DEST/'sessions'/key/'features.json'
    if old.exists():
        camera_payload = json.loads(old.read_text(encoding='utf-8'))
        camera = camera_payload['camera']
        duration = camera_payload['meta']['duration_s']
        camera_source = 'existing_training_export'
    else:
        camera, ts, _ = extract_camera(session)
        duration = float(ts[-1])
        camera_source = 'display_only_same_camera_formula'

    # Apply the audited camera offset only for sessions that passed sync checks.
    # In uncertain sessions the EEG remains on its own EDF clock.
    aligned = session['status'] == 'ok'
    offset = float(session['sync_offset_ms'])/1000 if aligned else 0.0
    channels = []
    signals = {}
    with pyedflib.EdfReader(str(ROOT/session['eeg'])) as reader:
        for i, name in enumerate(reader.getSignalLabels()):
            digital = reader.readSignal(i, digital=True)
            if digital.min() < -32768 or digital.max() > 32767:
                raise ValueError(f'{key}/{name}: samples do not fit int16')
            raw = digital.astype('<i2').tobytes()
            dmin, dmax = reader.getDigitalMinimum(i), reader.getDigitalMaximum(i)
            pmin, pmax = reader.getPhysicalMinimum(i), reader.getPhysicalMaximum(i)
            scale = (pmax-pmin)/(dmax-dmin)
            bias = pmin-dmin*scale
            physical = digital.astype('float64')*scale+bias
            if not np.allclose(physical, reader.readSignal(i), rtol=0, atol=1e-9):
                raise ValueError(f'{key}/{name}: digital-to-physical conversion mismatch')
            fs = float(reader.getSampleFrequency(i))
            meta = dict(name=name, kind='eeg' if name in EEG_NAMES else 'auxiliary',
                        fs=fs, unit=reader.getPhysicalDimension(i), samples=len(digital),
                        duration_s=len(digital)/fs, scale=scale, bias=bias,
                        encoding='zlib-int16-le', sha256=hashlib.sha256(raw).hexdigest(),
                        packed=base64.b64encode(zlib.compress(raw, 6)).decode('ascii'))
            channels.append(meta)
            if name in EEG_NAMES:
                signals[name] = physical

    eeg_channels = [c for c in channels if c['kind'] == 'eeg']
    if len({c['fs'] for c in eeg_channels}) != 1:
        raise ValueError(f'{key}: different EEG sample rates')
    fs = eeg_channels[0]['fs']
    matrix = np.stack([signals[c['name']] for c in eeg_channels])
    windows = []
    for a in np.arange(0, duration-5+1e-8, 5):
        first = round((a+offset)*fs)
        last = first+round(5*fs)
        in_bounds = first >= 0 and last <= matrix.shape[-1]
        values = {}
        # Compute each channel independently so a bad auxiliary/EEG channel
        # cannot silently remove all other measured channels.
        for i, c in enumerate(eeg_channels):
            valid = in_bounds
            reason = 'ok' if valid else 'eeg_boundary'
            if valid:
                segment = matrix[i:i+1, first:last]
                valid = bool(np.isfinite(segment).all() and np.std(segment) > 1e-9)
                reason = 'ok' if valid else 'nonfinite_or_flat_eeg'
            feature = eeg_features(segment, fs).reshape(1, 5)[0] if valid else None
            values[c['name']] = dict(valid=valid, reason=reason,
                **{name:float(100*np.exp(feature[j])) if valid else None
                   for j, name in enumerate(BANDS)},
                total=float(np.exp(feature[4])) if valid else None)
        windows.append(dict(start=float(a), end=float(a+5), sample_start=first,
                            sample_end=last, channels=values))

    # Check the existing Fz display values remain exactly the same.
    differences = []
    if old.exists() and aligned:
        previous = {r['start']:r for r in camera_payload['eeg']}
        for block in windows:
            prior = previous.get(block['start'])
            if not prior:
                continue
            now = block['channels']['Fz']
            for band in ('theta', 'alpha'):
                if prior[band] is not None and now[band] is not None:
                    differences.append(abs(prior[band]-now[band]))
        if differences and max(differences) > 1e-5:
            raise ValueError(f'{key}: old Fz percentage changed by {max(differences)}')

    sync = dict(aligned=aligned, applied_offset_s=offset,
                audited_offset_s=float(session['sync_offset_ms'])/1000,
                p95_abs_residual_s=float(session['sync_p95_abs_ms'])/1000,
                unique_fraction=float(session['sync_unique_fraction']))
    meta = dict(session=key, subject=session['subject'], kss=session['kss'],
                label=session['label'], training_included=session['usable'],
                status=session['status'], duration_s=duration, sampling_hz=5,
                eeg_source=session['eeg'], camera_source=session['landmarks'],
                camera_export=camera_source, sync=sync,
                eeg_names=[c['name'] for c in eeg_channels],
                auxiliary_names=[c['name'] for c in channels if c['kind']!='eeg'])
    payload = dict(meta=meta, camera=camera, channels=channels, bands=windows)
    info = dict(meta=meta, camera_points=len(camera),
                raw_samples=sum(c['samples'] for c in channels),
                fz_legacy_max_abs_difference=max(differences, default=0.0),
                raw_hashes={c['name']:c['sha256'] for c in channels})
    return payload, info


def export_display_data(force=False):
    DISPLAY.mkdir(parents=True, exist_ok=True)
    sessions = json.loads((OUT/'sessions.json').read_text(encoding='utf-8'))
    manifest = []
    for s in sessions:
        if not s['eeg'] or not s['video']:
            continue
        signature = fingerprint(s)
        path = DISPLAY/f"{s['key']}.js"
        audit_path = DISPLAY/f"{s['key']}.audit.json"
        cached = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.exists() else {}
        if force or not path.exists() or cached.get('fingerprint') != signature:
            payload, info = build_session(s)
            text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            path.write_text('window.receiveTimelineSession('+text.replace('</', '<\\/')+');\n', encoding='utf-8')
            save_json(audit_path, dict(version=VERSION, fingerprint=signature, **info))
            print(f"exported {s['key']} KSS={s['kss']} EEG={','.join(payload['meta']['eeg_names'])}", flush=True)
        info = json.loads(audit_path.read_text(encoding='utf-8'))
        manifest.append(dict(**info['meta'], file=f"viewer_data/{s['key']}.js",
                             bytes=path.stat().st_size))
    save_json(DISPLAY/'index.json', dict(version=VERSION, sessions=manifest,
        missing=[s['key'] for s in sessions if not s['eeg'] or not s['video']],
        raw_encoding='lossless zlib of the original EDF int16 digital samples',
        feature_formula='same 5s Welch/log-relative-power formula as prepare.eeg_features',
        training_outputs_modified=False))
    print(f'viewer display sessions: {len(manifest)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    export_display_data(force=args.force)


if __name__ == '__main__':
    main()
