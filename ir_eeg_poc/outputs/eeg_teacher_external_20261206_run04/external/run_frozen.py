"""Predict without labels, then attach a separately measured external PVT answer."""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from inference_runtime import predict_part, metrics

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_once(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def check_contract(meta, data, model):
    if meta.get('dataset_id', '').strip().lower() in ('', 'drozy'):
        raise ValueError('A separate named dataset is required; DROZY is already exposed development data.')
    if meta.get('endpoint') != 'mean_completed_future_pvt_rt_ms_ge450':
        raise ValueError('Need timed PVT endpoint; whole-video UTA/KSS labels are not compatible.')
    if meta.get('reference') != 'observed_first60s_not_assumed_alert':
        raise ValueError('Reference must follow the frozen first-minute rule.')
    if meta.get('history_seconds') != 60:
        raise ValueError('Exactly 60s camera history required.')
    if meta.get('feature_contract') != 'run02_context40_v1':
        raise ValueError('Feature names alone do not establish matching extraction; use run02_context40_v1.')
    n = len(data['sample_ids'])
    if len(np.unique(data['sample_ids'])) != n:
        raise ValueError('Duplicate sample identifiers')
    for k in ('subjects', 'history_end_s', 'label_start_s', 'label_end_s', 'reference_end_s', 'valid'):
        if data[k].shape != (n,):
            raise ValueError('Wrong row alignment: ' + k)
    for k in ('history_end_s', 'label_start_s', 'label_end_s', 'reference_end_s'):
        if not np.isfinite(data[k]).all():
            raise ValueError('Missing timing: ' + k)
    if not np.allclose(data['label_start_s'] - data['history_end_s'], model['horizon_s'], atol=1e-8, rtol=0):
        raise ValueError('Camera cutoff crosses the frozen horizon.')
    if not np.allclose(data['label_end_s'] - data['label_start_s'], 30, atol=1e-8, rtol=0):
        raise ValueError('Future answer interval must last30s.')
    if np.any(data['reference_end_s'] > data['history_end_s']):
        raise ValueError('First-minute reference contains unavailable future camera.')
    if not np.allclose(data['reference_end_s'], 60, atol=1e-8, rtol=0):
        raise ValueError('Reference must cover the first60s from the same session origin.')
    if data['valid'].dtype.kind != 'b':
        raise ValueError('valid must be an explicit boolean coverage mask.')
    if not meta.get('participant_exposure_audit'):
        raise ValueError('Must state participant exposure history; do not assume pristine independence.')


def predict(args):
    audit = json.loads((HERE / 'export_audit.json').read_text(encoding='utf-8'))
    model_path = HERE / (args.model + '.json')
    if sha(model_path) != audit['models'][args.model]['sha256']:
        raise ValueError('Frozen model hash differs')
    model = json.loads(model_path.read_text(encoding='utf-8'))
    meta = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    with np.load(args.features, allow_pickle=False) as f:
        data = dict(f)
    if any(k in data for k in ('y', 'label', 'labels', 'mean_future_rt_ms', 'n_future_responses')):
        raise ValueError('Prediction input must exclude future answers; attach them in the score step.')
    check_contract(meta, data, model)
    matrices = []
    for key, nameskey in (('Xbase', 'feature_names_base'), ('Xcontext40', 'feature_names_context')):
        expected, received = model[nameskey], data[nameskey].astype(str).tolist()
        if len(received) != len(set(received)) or set(expected) != set(received):
            raise ValueError('Feature schema mismatch: ' + nameskey)
        arr = data[key]
        if arr.shape != (len(data['sample_ids']), len(expected)):
            raise ValueError('Feature shape mismatch')
        matrices.append(arr[:, [received.index(name) for name in expected]])
    valid = data['valid']
    idx = np.flatnonzero(valid)
    score = .5 * predict_part(model['logistic'], matrices[0][idx]) + .5 * predict_part(model['tree'], matrices[1][idx])
    lookup = dict(zip(idx.tolist(), score.tolist()))
    rows = []
    for i, sid in enumerate(data['sample_ids']):
        value = lookup.get(i)
        rows.append(dict(sample_id=str(sid), subject=str(data['subjects'][i]), eligible=bool(valid[i]),
                         score=value, prediction=int(value >= model['threshold']) if value is not None else None,
                         history_end_s=float(data['history_end_s'][i]), label_start_s=float(data['label_start_s'][i]),
                         label_end_s=float(data['label_end_s'][i])))
    write_once(args.output, dict(status='frozen_predictions_before_label_join', at_utc=datetime.now(timezone.utc).isoformat(),
               dataset_id=meta['dataset_id'], participant_exposure_audit=meta['participant_exposure_audit'],
               endpoint=meta['endpoint'], model=args.model, horizon_s=model['horizon_s'], threshold=model['threshold'],
               model_sha256=sha(model_path), features_sha256=sha(args.features), manifest_sha256=sha(args.manifest), rows=rows))


def score(args):
    pred = json.loads(Path(args.predictions).read_text(encoding='utf-8'))
    with np.load(args.labels, allow_pickle=False) as f:
        labels = dict(f)
    ids = labels['sample_ids'].astype(str).tolist()
    rows = pred['rows']
    for key in ('sample_ids', 'subjects', 'label_start_s', 'label_end_s', 'n_completed_responses', 'mean_future_rt_ms'):
        if labels[key].shape != (len(rows),):
            raise ValueError('Wrong answer row alignment: ' + key)
    if len(ids) != len(set(ids)) or set(ids) != {r['sample_id'] for r in rows}:
        raise ValueError('Future answers must match every predicted and excluded row exactly.')
    order = [ids.index(r['sample_id']) for r in rows]
    count = labels['n_completed_responses'][order]
    mean = labels['mean_future_rt_ms'][order]
    if not np.isfinite(count).all() or np.any(count < 3) or np.any(count != np.floor(count)) or not np.isfinite(mean).all() or np.any(mean < 100):
        raise ValueError('At least3 completed valid responses and finite measured RT required per interval.')
    for key in ('label_start_s', 'label_end_s'):
        if not np.allclose(labels[key][order], [r[key] for r in rows], atol=1e-8, rtol=0):
            raise ValueError('Answer interval mismatch: ' + key)
    for key in ('subjects',):
        if labels[key][order].astype(str).tolist() != [r['subject'] for r in rows]:
            raise ValueError('Participant mismatch')
    mask = np.array([r['eligible'] for r in rows])
    if not mask.any():
        raise ValueError('No eligible camera rows; missing input is not a negative prediction')
    participants = [r['subject'] for r in rows]
    decisions = np.array([r['prediction'] if r['eligible'] else -1 for r in rows])
    y = (mean >= 450).astype(int)
    m = metrics(y[mask], decisions[mask], np.array(participants)[mask])
    write_once(args.output, dict(status='external_labels_joined_once', model=pred['model'], dataset_id=pred['dataset_id'],
               participant_exposure_audit=pred['participant_exposure_audit'], n_requested=len(rows), n_eligible=int(mask.sum()),
               n_excluded=int((~mask).sum()), excluded_positive=int(y[~mask].sum()), metrics=m,
               predictions_sha256=sha(args.predictions), labels_sha256=sha(args.labels),
               caution='Inference and selection were frozen on DROZY. Independence still depends on the documented participant history. This is PVT forecasting, not sleep-onset evaluation.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('predict')
    p.add_argument('--model', choices=['H30_reference_full248', 'H30_paired219', 'H10_paired219'], required=True)
    p.add_argument('--features', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('score')
    p.add_argument('--predictions', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--output', required=True)
    args = parser.parse_args()
    (predict if args.command == 'predict' else score)(args)
