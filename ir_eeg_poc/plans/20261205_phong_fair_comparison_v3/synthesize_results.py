"""Independent Astra audit: align sessions, recalculate scores, paired comparisons.

Run with the pinned environment after both routes finish. No fitting or selection.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, log_loss


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return list(csv.DictReader(path.open(encoding='utf-8', newline='')))


def audit(root, route_a, route_b):
    assert read_json(route_a/'completion.json')['complete']
    assert read_json(route_b/'completion.json')['complete']
    saved = {'A': read_json(route_a/'metrics.json'), 'B': read_json(route_b/'metrics.json')}
    legacy = {r['branch']: r for r in read_json(root/'legacy_bridge/metrics.json')}
    assert set(legacy) == {'original', 'remove_pvt', 'remove_eeg', 'remove_both'}
    assert set(saved['B']) == set(read_json(route_b/'completion.json')['eligible_branches'])
    grouped, metadata = {}, {}
    for tag, folder, field in [('A', route_a, 'analysis'), ('B', route_b, 'branch'),
                               ('Phong', root/'legacy_bridge', 'branch')]:
        for row in rows(folder/'predictions.csv'):
            name = row[field]
            if tag != 'Phong' and name not in saved[tag]:
                continue
            key = row['key']
            meta = (int(row['subject']), int(row['y']))
            assert metadata.get(key, meta) == meta
            metadata[key] = meta
            branch = grouped.setdefault(f'{tag}:{name}', {})
            assert key not in branch
            branch[key] = float(row['p_high'])
    expected = {f'{tag}:{name}' for tag in saved for name in saved[tag]} | {f'Phong:{name}' for name in legacy}
    assert set(grouped) == expected
    session_source = read_json(root/'input/session_manifest.json')
    expected_meta = {f"{r['subject']}-{r['session']}": (r['subject'], r['y']) for r in session_source}
    assert metadata == expected_meta
    keys = sorted(metadata, key=lambda x: tuple(map(int, x.split('-'))))
    assert len(keys) == 36
    people = np.array([metadata[k][0] for k in keys])
    y = np.array([metadata[k][1] for k in keys])
    assert len(set(people)) == 14 and np.bincount(y).tolist() == [16, 20]
    predictions, metrics = {}, {}
    for name, by_key in grouped.items():
        assert set(by_key) == set(keys), name
        p = np.array([by_key[k] for k in keys])
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        pred = (p > .5).astype(int)  # original two-class argmax assigns ties to low
        predictions[name] = p
        m = dict(balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                 auc=float(roc_auc_score(y, p)), log_loss=float(log_loss(y, p)),
                 brier=float(np.mean((p-y)**2)), wrong_sessions=int(sum(pred != y)),
                 false_high=int(sum((y == 0) & (pred == 1))),
                 missed_high=int(sum((y == 1) & (pred == 0))))
        metrics[name] = m
        tag, branch = name.split(':', 1)
        if tag in saved:
            for metric, value in m.items():
                assert abs(value-saved[tag][branch][metric]) < 1e-10, (name, metric)
        else:
            for metric, old_key in [('balanced_accuracy', 'bacc'), ('auc', 'auc'), ('log_loss', 'log_loss'), ('brier', 'brier')]:
                assert abs(m[metric]-legacy[branch][old_key]) < 1e-10

    overlap = []
    for signal in ['none', 'smooth', 'camera', 'pvt', 'eeg', 'both']:
        beta = '0' if signal in ['none', 'smooth'] else '0.5'
        a, b = f'A:fixed__K4__{signal}__b{beta}', f'B:dynamic__{signal}'
        if b in predictions:
            diff = float(np.max(abs(predictions[a]-predictions[b])))
            assert diff < 1e-10, (a, b, diff)
            overlap.append(dict(a=a, b=b, maximum_absolute_probability_difference=diff))

    rng = np.random.default_rng(0)
    us = np.unique(people)
    draws = rng.choice(us, (2000, len(us)))
    weights = (draws[:, :, None] == people[None, None, :]).sum(1)
    den0, den1 = weights[:, y == 0].sum(1), weights[:, y == 1].sum(1)
    valid = (den0 > 0) & (den1 > 0)
    weights, den0, den1 = weights[valid], den0[valid], den1[valid]
    boot = {name: ((weights[:, y == 0] @ (p[y == 0] <= .5))/den0 +
                   (weights[:, y == 1] @ (p[y == 1] > .5))/den1)/2
            for name, p in predictions.items()}
    comparisons = []

    def compare(a, b, kind, other=None):
        if a not in predictions or b not in predictions:
            return
        delta = metrics[a]['balanced_accuracy']-metrics[b]['balanced_accuracy']
        samples = boot[a]-boot[b]
        if other:
            if any(n not in predictions for n in other):
                return
            delta -= metrics[other[0]]['balanced_accuracy']-metrics[other[1]]['balanced_accuracy']
            samples -= boot[other[0]]-boot[other[1]]
        pa, pb = predictions[a], predictions[b]
        changes = [dict(key=k, y=int(y[i]), p_a=float(pa[i]), p_b=float(pb[i]),
                        corrected=bool((pa[i] > .5) == y[i]),
                        near_threshold_a=bool(abs(pa[i]-.5) <= .05),
                        near_threshold_b=bool(abs(pb[i]-.5) <= .05))
                   for i, k in enumerate(keys) if (pa[i] > .5) != (pb[i] > .5)]
        other_changes = []
        if other:
            pc, pd = predictions[other[0]], predictions[other[1]]
            other_changes = [dict(key=k, y=int(y[i]), p_a=float(pc[i]), p_b=float(pd[i]),
                                  corrected=bool((pc[i] > .5) == y[i]))
                             for i, k in enumerate(keys) if (pc[i] > .5) != (pd[i] > .5)]
        comparisons.append(dict(a=a, b=b, other=other, kind=kind,
                                delta_percentage_points=100*delta,
                                ci95_percentage_points=(100*np.percentile(samples, [2.5, 97.5])).tolist(),
                                corrected=sum(r['corrected'] for r in changes),
                                broken=sum(not r['corrected'] for r in changes), changes=changes,
                                other_pair_changes=other_changes))

    for signal in ['pvt', 'eeg', 'both']:
        compare(f'Phong:remove_{signal}', 'Phong:original', 'original_grid_source_removal')
    for name in predictions:
        if name.startswith('A:fixed__') and '__none__' not in name and '__smooth__' not in name:
            K = name.split('__')[1]
            compare(name, f'A:fixed__{K}__none__b0', 'A_sensitivity')
        if name.startswith('A:optimized__') and not name.endswith('none'):
            compare(name, 'A:optimized__none', 'A_inner_selected_policy')
        if name.startswith('B:') and not name.endswith('__none'):
            family = name.split(':')[1].split('__')[0]
            compare(name, f'B:{family}__none', 'B_smoothing_control' if name.endswith('__smooth') else 'B_teacher_gain')
    for family in ['nn4', 'nn16', 'no_head', 'no_mouth', 'no_brow', 'all', 'with_eye']:
        for signal in ['none', 'eeg', 'both']:
            compare(f'B:{family}__{signal}', f'B:dynamic__{signal}', 'B_student_or_feature_change')
        for signal in ['camera', 'pvt', 'eeg', 'both']:
            compare(f'B:dynamic__{signal}', 'B:dynamic__none', 'B_difference_in_teacher_gains',
                    (f'B:{family}__{signal}', f'B:{family}__none'))

    manifest = {}
    for folder in [route_a, route_b, root/'legacy_bridge']:
        for name in ['metrics.json', 'predictions.csv', 'selected_configs.csv', 'completion.json',
                     'run_identity.json', 'signature.json', 'splits.json']:
            path = folder/name
            if path.is_file():
                manifest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(status='passed', source_sha256=manifest, sessions=keys, people=us.tolist(),
                  metrics=metrics, overlap_checks=overlap, comparisons=comparisons,
                  bootstrap=dict(draws=int(sum(valid)), seed=0, paired_same_draws_for_all=True,
                                 refits=False, multiplicity_correction=False,
                                 scope='exploratory fixed outer predictions, not population proof'))
    (root/'astra_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('PASS', len(metrics), 'complete branches;', len(overlap), 'shared A/B protocols;',
          len(comparisons), 'paired contrasts')
    for name, m in metrics.items():
        if name.startswith('B:') or name.startswith('A:optimized'):
            print(name, f"{100*m['balanced_accuracy']:.3f}%", m['wrong_sessions'], 'wrong')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--route-a', default='route_a_final')
    p.add_argument('--route-b', default='route_b')
    args = p.parse_args()
    audit(args.out, args.out/args.route_a, args.out/args.route_b)
