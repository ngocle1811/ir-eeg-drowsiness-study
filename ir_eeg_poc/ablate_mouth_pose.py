"""Predeclared four-input exploratory comparison; no prior artifacts overwritten."""
import csv
import functools
import json
import time

import numpy as np
import torch
from torch import nn

import sequence_train as training
from common import metrics, save_csv, save_json
from review_mouth_pose import ROOT, BASE, OUT, data

FEATURE_SETS = {
    'eyes': ['ear_left', 'ear_right'],
    'eyes_mouth': ['ear_left', 'ear_right', 'mar'],
    'eyes_pose': ['ear_left', 'ear_right', 'pitch', 'yaw', 'roll'],
    'eyes_mouth_pose': ['ear_left', 'ear_right', 'mar', 'pitch', 'yaw', 'roll'],
}


class CameraSequence(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(2*count, 8, 5, stride=2, padding=2), nn.ReLU(),
                                  nn.Conv1d(8, 16, 5, stride=2, padding=2), nn.ReLU())
        self.head = nn.Linear(16, 2)

    def forward(self, camera):
        return self.head(self.conv(camera).mean(dim=-1))


def main():
    begin = time.perf_counter()
    target = OUT/'ablation'
    target.mkdir(parents=True, exist_ok=True)
    # This protocol is written before any new fits/predictions.
    protocol = dict(feature_sets=FEATURE_SETS, seeds=[11, 29], epochs=12,
        base_windows='all original 486 windows; no filtering by new mouth/pose quality',
        splits='reuse original subject-disjoint train/validation/test lists',
        normalization='training finite values only; missing imputed to train mean with per-feature mask',
        model='A_seq camera only; original optimizer, class weights, validation selection and thresholds',
        architectural_change='only Conv1d input count increases; width/depth fixed, parameter count increases',
        limitation='exploratory reuse of previously inspected dataset/test subjects; not independent confirmation',
        missingness='new pose features may be absent even where eyes are present; retained with masks',
        feature_selection='four predefined sets only; no tuning after scores')
    save_json(target/'protocol.json', protocol)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    windows = json.loads((BASE/'windows.json').read_text())
    cache = np.load(BASE/'sequences.npz')
    y, subjects = cache['labels'], cache['subjects']
    splits = json.loads((BASE/'training/splits.json').read_text())
    rows = {key: data(key) for key in {w['key'] for w in windows}}
    old = list(csv.DictReader((BASE/'training/predictions.csv').open(encoding='utf-8-sig')))
    reference = {(int(r['fold']), int(r['seed']), int(r['index'])): r
                 for r in old if r['model'] == 'A_seq'}
    scores, predictions, paired, normalization = [], [], [], []
    baseline_max_error = 0.
    for name, features in FEATURE_SETS.items():
        raw = np.array([[[r[f] if r[f] is not None else np.nan for f in features]
                         for r in rows[w['key']][int(w['start_s']*5):int(w['end_s']*5)]]
                        for w in windows], dtype='float32')
        if name == 'eyes':
            assert np.array_equal(raw, cache['camera'], equal_nan=True)
        for split in splits:
            fold = split['fold']
            tr, va, te = [np.array(split[f'{role}_indices'], dtype=int)
                          for role in ['train', 'validation', 'test']]
            assert not (set(subjects[tr]) & set(subjects[te]) or set(subjects[va]) & set(subjects[te])
                        or set(subjects[tr]) & set(subjects[va]))
            a = raw[tr].reshape(-1, len(features))
            mean = np.nanmean(a, axis=0)
            std = np.maximum(np.nanstd(a, axis=0), 1e-6)
            assert np.isfinite(mean).all()
            missing = ~np.isfinite(raw)
            z = (np.where(missing, mean, raw)-mean)/std
            x = torch.from_numpy(np.concatenate([z, missing.astype('float32')], axis=-1)
                                 .transpose(0, 2, 1).copy())
            normalization.append(dict(feature_set=name, fold=fold, features=features,
                mean=mean.tolist(), std=std.tolist(), missing_fraction=missing.mean((0,1)).tolist(),
                fit_subjects=split['train_subjects']))
            training.TinySequence = functools.partial(CameraSequence, len(features))
            for seed in (11, 29):
                model, saved, history = training.fit_camera(x, y, tr, va, y.astype('float32'), seed)
                p = training.probabilities(model, x[te])
                pred = (p >= saved['threshold']).astype(int)
                result = dict(feature_set=name, fold=fold, seed=seed, threshold=saved['threshold'],
                    best_epoch=saved['epoch'], parameters=sum(v.numel() for v in model.parameters()),
                    **metrics(y[te], pred))
                scores.append(result)
                for i, probability, label in zip(te, p, pred):
                    predictions.append(dict(feature_set=name, fold=fold, seed=seed, **windows[i],
                        threshold=saved['threshold'], probability=float(probability), prediction=int(label)))
                    if name == 'eyes':
                        ref = reference[(fold, seed, int(i))]
                        baseline_max_error = max(baseline_max_error, abs(float(probability)-float(ref['probability'])))
                        assert int(label) == int(ref['prediction'])
                saved.update(features=features, normalizer_mean=mean, normalizer_std=std,
                             input_channels=2*len(features))
                torch.save(saved, target/f'{name}_fold{fold}_seed{seed}.pt')
                save_json(target/f'{name}_fold{fold}_seed{seed}_history.json', history)
                print(json.dumps(result), flush=True)
        save_csv(target/'predictions.csv', predictions)
        save_json(target/'results.json', scores)
    assert baseline_max_error < 1e-6, baseline_max_error
    summary = {}
    for name in FEATURE_SETS:
        rr = [r for r in scores if r['feature_set'] == name]
        summary[name] = {k: dict(mean=float(np.mean([r[k] for r in rr])),
                                std=float(np.std([r[k] for r in rr])))
                         for k in ['macro_f1', 'balanced_accuracy', 'high_recall', 'false_alarm_rate']}
        for r in rr:
            b = next(b for b in scores if b['feature_set']=='eyes' and b['fold']==r['fold'] and b['seed']==r['seed'])
            paired.append(dict(feature_set=name, fold=r['fold'], seed=r['seed'],
                **{'delta_'+k:r[k]-b[k] for k in ['macro_f1','balanced_accuracy','high_recall','false_alarm_rate']}))
    save_json(target/'normalization.json', normalization)
    save_json(target/'summary.json', dict(models=summary, paired_vs_eyes=paired,
        baseline_probability_max_error=baseline_max_error, elapsed_seconds=time.perf_counter()-begin,
        note='6 runs per set = 3 reused subject splits x 2 seeds; correlated, descriptive only'))
    print('DONE', time.perf_counter()-begin, flush=True)


if __name__ == '__main__':
    main()
