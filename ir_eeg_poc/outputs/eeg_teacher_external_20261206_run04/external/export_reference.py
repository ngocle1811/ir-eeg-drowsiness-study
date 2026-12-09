"""Freeze camera references for a future external evaluation; not an external score."""
from __future__ import annotations
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT.parent
PREV = OUT / 'recall_ba_20261206_run02'
OLD = OUT / 'brow_mouth_eye_forecast_20261206_run01'
TIME = OUT / 'early_warning_recall_20261206_run03/timing'
sys.path.insert(0, str(PREV / 'code'))
from threshold_rules import choose_threshold
from run_new_candidates import group_class_weights


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def predict_part(part, x):
    dtype = np.dtype(part['dtype'])
    z = np.asarray(np.where(np.isfinite(x), x, np.array(part['median'])), dtype=dtype).copy()
    z -= np.array(part['mean'])
    z /= np.array(part['scale'])
    if part['kind'] == 'logistic':
        return 1 / (1 + np.exp(-np.clip(z @ np.array(part['coef'], dtype=dtype) + dtype.type(part['intercept']), -80, 80)))
    answer = np.zeros(len(z))
    for tree in part['trees']:
        left, right = np.array(tree['left']), np.array(tree['right'])
        feature, threshold = np.array(tree['feature']), np.array(tree['threshold'])
        value = np.array(tree['probability'])
        node = np.zeros(len(z), int)
        active = left[node] >= 0
        while np.any(active):
            idx = np.flatnonzero(active)
            nodes = node[idx]
            node[idx] = np.where(z[idx, feature[nodes]] <= threshold[nodes], left[nodes], right[nodes])
            active = left[node] >= 0
        answer += value[node]
    return answer / len(part['trees'])


def train_part(x, y, subjects, kind):
    w = group_class_weights(y, subjects)
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T])
    x = np.where(np.isfinite(x), x, med)
    scaler = StandardScaler().fit(x, sample_weight=w)
    z = scaler.transform(x)
    part = dict(kind=kind, dtype=str(z.dtype), median=med.tolist(), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    if kind == 'logistic':
        estimator = LogisticRegression(C=.3, solver='lbfgs', max_iter=2000, tol=1e-10)
        estimator.fit(z, y, sample_weight=w)
        part.update(coef=estimator.coef_[0].tolist(), intercept=float(estimator.intercept_[0]))
    else:
        estimator = ExtraTreesClassifier(n_estimators=256, max_depth=4, min_samples_leaf=6,
                                        max_features=1., random_state=2026, n_jobs=4, bootstrap=False)
        estimator.fit(z, y, sample_weight=w)
        part['trees'] = []
        for est in estimator.estimators_:
            t = est.tree_
            part['trees'].append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(),
                                      feature=t.feature.tolist(), threshold=t.threshold.tolist(),
                                      probability=(t.value[:, 0, 1] / t.value[:, 0, :].sum(axis=1)).tolist()))
    expected = estimator.predict_proba(z)[:, 1]
    actual = predict_part(part, x)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
    return part, float(np.max(np.abs(actual - expected)))


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    protocol = dict(status='locked_before_final_fits', created_utc=datetime.now(timezone.utc).isoformat(),
                    final_fit='Original fixed F_MEAN recipe; no architecture/parameter search.',
                    packages=['H30_reference_full248', 'H30_paired219', 'H10_paired219'],
                    threshold='Select BA-person threshold once from each package existing development LOPO scores; fit components on all its development people. Threshold finalization is not a new unbiased validation score.',
                    outer_training_dataset='DROZY', subjects=list(range(2, 15)),
                    endpoint='mean completed future PVT RT >=450ms in [target_start,target_start+30s)',
                    early_rule='For the same future interval, paired H30 OR paired H10; first warning never retimed.',
                    new_people_status='No compatible independent external samples currently available.',
                    no_external_labels_used=True)
    if (HERE / 'export_audit.json').exists():
        raise RuntimeError('Successful frozen export already exists; do not silently overwrite')
    if not (HERE / 'freeze_protocol.json').exists():
        dump(HERE / 'freeze_protocol.json', protocol)
    d = dict(np.load(PREV / 'context_dataset.npz', allow_pickle=False))
    scores = dict(np.load(PREV / 'followup_scores.npz', allow_pickle=False))
    td = dict(np.load(TIME / 'features.npz', allow_pickle=False))
    ts = dict(np.load(TIME / 'scores.npz', allow_pickle=False))
    for k in ('sample_ids', 'y', 'subjects'):
        np.testing.assert_array_equal(d[k], scores[k])
        np.testing.assert_array_equal(td[k][td['common_mask']], ts[k])
    features = np.load(OLD / 'dataset.npz', allow_pickle=False)['feature_names']
    packages = [('H30_reference_full248', 30, d['Xbase'], d['Xcontext40'], d['y'], d['subjects'], scores['F_MEAN_probability'])]
    for h in (30, 10):
        j = list(td['horizons_s']).index(h)
        m = td['common_mask']
        packages.append((f'H{h}_paired219', h, td['Xbase'][j, m], td['Xcontext40'][j, m], ts['y'], ts['subjects'], ts[f'H{h}_F_MEAN_probability']))
    models, audit = {}, {}
    for name, horizon, xb, xc, y, subject, score in packages:
        threshold = choose_threshold(y, score, subject, 'ba')['threshold']
        a, error_a = train_part(xb, y, subject, 'logistic')
        b, error_b = train_part(xc, y, subject, 'tree')
        model = dict(name=name, horizon_s=horizon, training_n=len(y), training_dataset='DROZY',
                     training_subjects=np.unique(subject).tolist(), feature_names_base=features.tolist(),
                     feature_names_context=d['context_feature_names'].tolist(), threshold=threshold,
                     logistic=a, tree=b, blending=[.5, .5], schema_version=1)
        models[name] = model
        path = HERE / (name + '.json')
        dump(path, model)
        # CPU head only: extraction, camera and EEG collection excluded.
        samples = []
        for _ in range(25):
            start = perf_counter()
            _ = .5 * predict_part(a, xb[:1]) + .5 * predict_part(b, xc[:1])
            samples.append((perf_counter() - start) * 1000)
        audit[name] = dict(n=len(y), threshold=threshold, max_export_error=max(error_a, error_b),
                           json_bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           numpy_cpu_one_vector_median_ms=float(np.median(samples)),
                           numpy_cpu_one_vector_p95_ms=float(np.quantile(samples, .95)))
    source_files = [PREV/'context_dataset.npz', PREV/'followup_scores.npz', TIME/'features.npz', TIME/'scores.npz', Path(__file__), HERE/'freeze_protocol.json']
    dump(HERE / 'export_audit.json', dict(status='passed', new_component_fits=6, model_variants_added=0,
         parity_rows_total=sum(2 * len(x[4]) for x in packages), models=audit, platform=platform.platform(),
         benchmark_scope='Pure NumPy inference of final tabular camera head on current Windows CPU; not raw-video pipeline or embedded board benchmark.',
         source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}))
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
