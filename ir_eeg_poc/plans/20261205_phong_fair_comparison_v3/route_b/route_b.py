"""Route B: matched model capacity and feature-group ablations on held-out people."""
from __future__ import annotations

import os
import sys

# Keep numeric libraries single-threaded per process and avoid writing to Route A.
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
sys.dont_write_bytecode = True

import argparse
import importlib.util
import json
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_info

SHARED_PATH = Path(__file__).resolve().parents[1] / 'route_a' / 'route_a.py'
_spec = importlib.util.spec_from_file_location('route_a_contract', SHARED_PATH)
shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared)
from sklearn.exceptions import ConvergenceWarning

K = 4
BETA = .5
C_GRID = (.1, .3, 1.)
SEEDS = (11, 29, 47)
BUDGETS = (500, 2000, 8000)
NN_OPTIONS = dict(ftol=1e-9, gtol=1e-6)
SIGNALS = dict(camera=['face', 'face'], pvt=['pvt+face', 'face'],
               eeg=['face', 'eeg+face'], both=['pvt+face', 'eeg+face'])
FAMILIES = ('dynamic', 'nn4', 'nn16', 'no_head', 'no_mouth', 'no_brow', 'all', 'with_eye')
HIDDEN = {'nn4': 4, 'nn16': 16}
BRANCHES = {
    f'{family}__{signal}': (family, signal)
    for family in FAMILIES
    for signal in (('none', 'smooth', *SIGNALS) if family in FAMILIES[:3]
                   else ('none', 'eeg', 'both'))
}
SMOKE_BRANCHES = tuple(name for name, (family, signal) in BRANCHES.items()
                       if (family in FAMILIES[:3] and signal in ('none', 'both')) or name == 'no_head__both')
REFERENCE_LR_BACC = dict(zip(('none', 'smooth', *SIGNALS),
                             (.86875, .86875, .8125, .86875, .89375, .8375)))


def feature_names(api, family):
    features = api.features
    sets = features['FEATURE_SETS']
    if family in ('all', 'with_eye'):
        return sets[family]
    ablated = {'no_head': 'HEAD_FEATURES', 'no_mouth': 'MOUTH_FEATURES', 'no_brow': 'BROW_FEATURES'}
    removed = features[ablated[family]] if family in ablated else []
    return [name for name in sets['dynamic'] if name not in removed]


def unpack(theta, inputs, hidden):
    size = inputs * hidden
    return (theta[:size].reshape(inputs, hidden), theta[size:size+hidden],
            theta[size+hidden:size+2*hidden], theta[-1])


def nn_objective(theta, x, y, weight, C, hidden):
    W, b, v, c = unpack(theta, x.shape[1], hidden)
    activation = np.tanh(x @ W + b)
    logits = activation @ v + c
    error = weight * (expit(logits) - y)
    loss = weight @ (np.logaddexp(0, logits) - y * logits)
    loss += (np.sum(W * W) + np.sum(v * v)) / (2 * C)
    dh = error[:, None] * v * (1 - activation * activation)
    gradient = np.r_[(x.T @ dh + W / C).ravel(), dh.sum(0),
                     activation.T @ error + v / C, error.sum()]
    return float(loss), gradient


def nn_fit(x, y, weight, C, hidden, seed):
    rng = np.random.default_rng(seed)
    inputs = x.shape[1]
    theta = np.r_[rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden)).ravel(),
                  np.zeros(hidden), rng.normal(0, 1 / np.sqrt(hidden), hidden), 0.]
    attempts = []
    for budget in BUDGETS:
        result = minimize(nn_objective, theta, args=(x, y, weight, C, hidden), jac=True,
                          method='L-BFGS-B', options=dict(NN_OPTIONS, maxiter=budget))
        finite = bool(np.isfinite(result.x).all() and np.isfinite(result.fun)
                      and np.isfinite(result.jac).all())
        success = bool(result.success and finite)
        attempts.append(dict(seed=seed, budget=budget, success=success, finite=finite,
                             status=int(result.status), iterations=int(result.nit),
                             evaluations=int(result.nfev), message=str(result.message),
                             objective=float(result.fun) if np.isfinite(result.fun) else None,
                             gradient_max_abs=float(np.abs(result.jac).max()) if finite else None))
        if success:
            return unpack(result.x, inputs, hidden), attempts
        if finite:
            theta = result.x
    return None, attempts


class Engine:
    def __init__(self, bags, api, store):
        self.bags, self.api, self.store = bags, api, store
        self.prepared = [dict(b, chunks=np.array(api.chunks(b['X'], K))) for b in bags]
        self.means = np.array([b['X'].mean(0) for b in bags])
        self.teachers, self.targets = {}, {}

    def teacher(self, train, signal):
        key = (train, signal)
        if key not in self.teachers:
            teacher = self.api.Teacher.__new__(self.api.Teacher)
            warning = None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    teacher.__init__([self.bags[i] for i in train], SIGNALS[signal], 2)
            except ConvergenceWarning as error:
                warning = str(error)
            parts = [dict(group=group, lr_success=True, ridge_success=True,
                          lr_iterations=np.asarray(part[3].n_iter_).tolist())
                     for group, part in zip(SIGNALS[signal], teacher.parts)]
            if warning is not None:
                parts.append(dict(group=SIGNALS[signal][len(parts)], lr_success=False,
                                  ridge_success=None, warning=warning))
            self.teachers[key] = (teacher if warning is None else None,
                                  dict(success=warning is None, parts=parts))
        return self.teachers[key]

    def target_key(self, train, signal):
        return dict(train_indices=list(train), signal=signal, windows_per_chunk=K)

    def target_bundle(self, train, signal):
        key = (train, signal)
        if key in self.targets:
            return self.targets[key]
        if signal in SIGNALS:
            saved = self.store.get('target_cache', self.target_key(train, signal))
            if saved is not None:
                self.targets[key] = saved
                return saved
        people = shared.subject_ids(self.bags, train)
        labels, notes = {}, []
        if signal in SIGNALS:
            for recipient in people:
                tt = tuple(i for i in train if self.bags[i]['subject'] != recipient)
                teachers = shared.subject_ids(self.bags, tt)
                if set(teachers) != set(people) - {recipient}:
                    raise ValueError('Teacher recipient exclusion failed')
                model, note = self.teacher(tt, signal)
                notes.append(dict(recipient_subject=recipient, teacher_train_subjects=teachers,
                                  teacher_train_indices=list(tt), **note))
                if model is not None:
                    for i in train:
                        if self.bags[i]['subject'] == recipient:
                            labels[str(i)] = self.api.make_labels(self.prepared[i], model,
                                                                  'kss_split', 1 - BETA, 2)[:, 1].tolist()
        else:
            for i in train:
                b = self.prepared[i]
                target = .1 + .8 * b['y'] if signal == 'smooth' else b['y']
                labels[str(i)] = np.full(len(b['chunks']), target).tolist()
        payload = dict(success=len(labels) == len(train), labels=labels, notes=notes)
        if signal in SIGNALS:
            self.store.put('target_cache', self.target_key(train, signal), payload)
        self.targets[key] = payload
        return payload

    def fit_predict(self, train, test, family, signal, C):
        names = feature_names(self.api, family)
        bundle = self.target_bundle(train, signal)
        if not bundle['success']:
            return None, [dict(success=False, solver='teacher_targets', message='Teacher LR convergence failure')]
        tr = [self.prepared[i] for i in train]
        ys = [np.array(bundle['labels'][str(i)]) for i in train]
        xtest = self.means[list(test)]
        if family not in HIDDEN:
            labels = [np.c_[1-y, y] for y in ys]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    predict = self.api.student_fit(tr, labels, names, 2, C)
            except ConvergenceWarning as error:
                return None, [dict(success=False, solver='student_lr', message=str(error))]
            return predict(xtest), [dict(success=True, solver='student_lr', max_iter=3000)]

        cols = self.api.d.cols(names)
        x = np.concatenate([b['chunks'][:, cols] for b in tr])
        mu, sd = x.mean(0), x.std(0) + 1e-6
        x, xtest = (x - mu) / sd, (xtest[:, cols] - mu) / sd
        classes = np.bincount([b['y'] for b in tr], minlength=2)
        if np.any(classes == 0):
            raise ValueError('A student training split lacks a KSS class')
        cw = len(tr) / (2 * classes)
        weight = np.concatenate([np.full(len(b['chunks']), cw[b['y']] / len(b['chunks'])) for b in tr])
        weight *= len(tr)
        models, notes = [], []
        for seed in SEEDS:
            model, attempts = nn_fit(x, np.concatenate(ys), weight, C, HIDDEN[family], seed)
            models.append(model)
            notes.extend(dict(solver='student_tanh', **attempt) for attempt in attempts)
        if any(model is None for model in models):
            return None, notes
        high = np.mean([expit(np.tanh(xtest @ W + b) @ v + c) for W, b, v, c in models], axis=0)
        return np.c_[1-high, high], notes


def fit_branch(engine, outer, train, test, inner, name):
    family, signal = BRANCHES[name]
    key = dict(outer_subject=outer, branch=name, train=list(train), test=list(test),
               inner=[[list(tt), list(vv)] for tt, vv in inner])
    cached = engine.store.get('folds', key)
    if cached is not None:
        return cached

    def fit(tt, vv, C, stage, inner_fold=None):
        p, attempts = engine.fit_predict(tt, vv, family, signal, C)
        if p is not None:
            shared.check_proba(p, len(vv))
        notes.extend(dict(stage=stage, inner_fold=inner_fold, C=C,
                          train_subjects=shared.subject_ids(engine.bags, tt),
                          evaluation_subjects=shared.subject_ids(engine.bags, vv), **n) for n in attempts)
        return p

    start = time.perf_counter()
    scores, notes = [], []
    for C in C_GRID:
        y, p = [], []
        for j, (tt, vv) in enumerate(inner):
            prediction = fit(tt, vv, C, 'inner', j)
            if prediction is not None:
                p.extend(prediction)
                y.extend(engine.bags[i]['y'] for i in vv)
        score = shared.balanced(y, p) if len(y) == len(train) else None
        scores.append(dict(C=C, balanced_accuracy=score))

    C, predictions, status = None, {}, 'inner_fit_failed'
    if all(row['balanced_accuracy'] is not None for row in scores):
        C = max(scores, key=lambda row: row['balanced_accuracy'])['C']
        p = fit(train, test, C, 'final')
        status = 'final_fit_failed' if p is None else 'ok'
        if p is not None:
            predictions = {str(i): row.tolist() for i, row in zip(test, p)}
    result = dict(outer_subject=outer, branch=name, family=family, signal=signal, status=status,
                  train_subjects=shared.subject_ids(engine.bags, train), test_indices=list(test),
                  C=C, inner_scores=scores, predictions=predictions, fit_notes=notes,
                  seconds=time.perf_counter()-start)
    engine.store.put('folds', key, result)
    return result


def run_outer(bags, api, store, outer, names):
    train, test, inner = shared.split_outer(bags, outer)
    engine = Engine(bags, api, store)
    rows = [fit_branch(engine, outer, train, test, inner, name) for name in names]
    tried_signals = {BRANCHES[name][1] for name in names}
    teacher_notes = []
    for stage, j, tt in [('inner', j, t) for j, (t, _) in enumerate(inner)] + [('final', None, train)]:
        for signal in SIGNALS:
            if signal in tried_signals:
                saved = store.get('target_cache', engine.target_key(tt, signal))
                if saved is not None:
                    teacher_notes.extend(dict(outer_subject=outer, stage=stage, inner_fold=j,
                                             signal=signal, **note) for note in saved['notes'])
    splits = [dict(inner_fold=j, train_indices=list(tt), validation_indices=list(vv),
                   train_subjects=shared.subject_ids(bags, tt), validation_subjects=shared.subject_ids(bags, vv))
              for j, (tt, vv) in enumerate(inner)]
    return dict(outer_subject=outer, rows=rows, teacher_notes=teacher_notes, splits=splits)


def worker(task):
    bags_path, source, out, signature, outer, names = task
    api = shared.source_api(source)
    bags, _ = shared.load_input(bags_path, api)
    return run_outer(bags, api, shared.CheckedStore(out, signature), outer, names)


def comparison_specs():
    specs = []
    for family, signal in BRANCHES.values():
        if signal != 'none':
            specs.append(('gain', [f'{family}__{signal}', f'{family}__none']))
        if family not in FAMILIES[:3]:
            specs.append(('feature_group' if family.startswith('no_') else 'exploratory_features',
                          [f'{family}__{signal}', f'dynamic__{signal}']))
    for a, b in [('dynamic', 'nn4'), ('dynamic', 'nn16'), ('nn4', 'nn16')]:
        for signal in SIGNALS:
            specs.append(('difference_in_gains', [f'{a}__{signal}', f'{a}__none',
                                                   f'{b}__{signal}', f'{b}__none']))
    return specs


def paired_results(y, people, predictions, selections, measurements, specs, repetitions=2000):
    subjects = np.unique(people)
    draws = np.random.default_rng(0).choice(subjects, (repetitions, len(subjects)))
    weights = (draws[:, :, None] == people).sum(axis=1)
    den0, den1 = (weights[:, y == c].sum(axis=1) for c in (0, 1))
    keep = (den0 > 0) & (den1 > 0)
    if not keep.any():
        raise ValueError('No paired bootstrap draw contains both KSS classes')
    boot, correct = {}, {}
    for name, p in predictions.items():
        correct[name] = p.argmax(1) == y
        boot[name] = sum(weights[keep][:, y == c] @ correct[name][y == c] / den[keep]
                         for c, den in enumerate((den0, den1))) / 2
    rows, changes = [], []
    for kind, names in specs:
        missing = [name for name in names if name not in predictions]
        row = dict(kind=kind, branches=names, eligible=not missing, ineligible_branches=missing)
        rows.append(row)
        if missing:
            continue
        coeffs = (1, -1) if len(names) == 2 else (1, -1, -1, 1)
        delta = sum(c * boot[n] for c, n in zip(coeffs, names))
        row.update(coefficients=list(coeffs), draws_requested=repetitions, draws_used=int(keep.sum()),
                   ci95_percentage_points=(100 * np.percentile(delta, [2.5, 97.5])).tolist(),
                   metric_deltas={m: sum(c * measurements[n][m] for c, n in zip(coeffs, names))
                                  for m in ('balanced_accuracy', 'recall_low', 'recall_high', 'auc',
                                            'brier', 'log_loss', 'wrong_sessions', 'false_high', 'missed_high')})
        row['delta_bacc_percentage_points'] = 100 * row['metric_deltas']['balanced_accuracy']
        if len(names) == 2:
            a, b = names
            row.update(corrected=int(np.sum(correct[a] & ~correct[b])),
                       broken=int(np.sum(~correct[a] & correct[b])),
                       changed_C_subjects=[int(s) for s in subjects if selections[a][s] != selections[b][s]])
            for i, (pa, pb) in enumerate(zip(predictions[a], predictions[b])):
                if abs(pa[1] - pb[1]) > 1e-10:
                    changes.append(dict(kind=kind, a=a, b=b, index=i, subject=int(people[i]),
                                        y=int(y[i]), p_high_a=float(pa[1]), p_high_b=float(pb[1]),
                                        corrected=bool(correct[a][i] and not correct[b][i]),
                                        broken=bool(not correct[a][i] and correct[b][i]),
                                        near_threshold_a=bool(abs(pa[1]-.5) <= .05),
                                        near_threshold_b=bool(abs(pb[1]-.5) <= .05),
                                        C_a=selections[a][people[i]], C_b=selections[b][people[i]]))
    return rows, changes


def export(out, bags, folds, names, profile, signature):
    complete = profile == 'full'
    subjects = sorted({int(b['subject']) for b in bags})
    attempted = [f['outer_subject'] for f in folds]
    if not attempted or len(set(attempted)) != len(attempted) or (complete and attempted != subjects):
        raise ValueError('Unexpected outer people')
    by_name = {name: [] for name in names}
    for f in folds:
        if [r['branch'] for r in f['rows']] != list(names):
            raise ValueError('Unexpected outer branches')
        for r in f['rows']:
            by_name[r['branch']].append(r)
    session_rows, selection_rows, notes, predictions, selections, status = [], [], [], {}, {}, {}
    for name, rows in by_name.items():
        eligible = complete and all(r['status'] == 'ok' for r in rows)
        P, selected = np.full((len(bags), 2), np.nan), {}
        for r in rows:
            subject = r['outer_subject']
            indices = [i for i, b in enumerate(bags) if b['subject'] == subject]
            predicted = sorted(map(int, r['predictions']))
            if r['test_indices'] != indices or predicted != (indices if r['status'] == 'ok' else []):
                raise ValueError('Wrong outer prediction indices')
            selected[subject] = r['C']
            selection_rows.append(dict(branch=name, outer_subject=subject, status=r['status'], C=r['C'],
                                       scores=shared.canonical(r['inner_scores'])))
            notes.extend(dict(branch=name, outer_subject=subject, **note) for note in r['fit_notes'])
            for i in predicted:
                p, b = np.array(r['predictions'][str(i)]), bags[i]
                shared.check_proba(p[None], 1)
                P[i] = p
                session_rows.append(dict(branch=name, branch_eligible=eligible, index=i,
                                         key=f"{b['subject']}-{b['test']}", subject=subject,
                                         session=int(b['test']), kss=int(b['kss']), y=int(b['y']),
                                         p_low=float(p[0]), p_high=float(p[1]), prediction=int(p.argmax()),
                                         correct=bool(p.argmax() == b['y']), C=r['C'],
                                         margin_from_half=float(abs(p[1] - .5))))
        status[name] = dict(eligible=eligible, successful_subjects=[r['outer_subject'] for r in rows if r['status'] == 'ok'],
                            failed_subjects=[dict(subject=r['outer_subject'], status=r['status'])
                                             for r in rows if r['status'] != 'ok'])
        if eligible:
            shared.check_proba(P, len(bags))
            predictions[name], selections[name] = P, selected
    write = shared.write_json
    shared.write_csv(out/'predictions.csv', session_rows)
    shared.write_csv(out/'selected_configs.csv', selection_rows)
    write(out/'student_convergence.json', notes)
    write(out/'teacher_convergence.json', [note for f in folds for note in f['teacher_notes']])
    write(out/'splits.json', [dict(outer_subject=f['outer_subject'], inner=f['splits']) for f in folds])
    write(out/'branch_status.json', status)
    if complete:
        y = np.array([b['y'] for b in bags])
        people = np.array([b['subject'] for b in bags])
        measurements = {name: shared.metrics(y, p) for name, p in predictions.items()}
        write(out/'metrics.json', measurements)
        comparisons, changes = paired_results(y, people, predictions, selections, measurements, comparison_specs())
        write(out/'comparisons.json', comparisons)
        shared.write_csv(out/'session_changes.csv', [dict(key=f"{bags[r['index']]['subject']}-{bags[r['index']]['test']}",
                                                          session=int(bags[r['index']]['test']), **r) for r in changes])
        reference = {}
        for signal, expected in REFERENCE_LR_BACC.items():
            value = measurements.get(f'dynamic__{signal}', {}).get('balanced_accuracy')
            reference[signal] = dict(kaggle_v2_bacc=expected, current_route_b_bacc=value,
                                     delta_percentage_points=None if value is None else 100 * (value-expected),
                                     same_bacc=None if value is None else abs(value-expected) < 1e-12)
        write(out/'v2_lr_reference_check.json', dict(
            role='historical_diagnostic_only',
            interpretation=('Contrasts archived Kaggle V2 with current nested selection. Differences are not fit '
                            'failures. Check current-platform study.py replay and the inner split and C traces.'),
            affects_branch_eligibility=False, by_signal=reference))
    write(out/'completion.json', dict(signature=signature, profile=profile, complete=complete,
                                      attempted_subjects=attempted, expected_subjects=subjects,
                                      eligible_branches=list(predictions),
                                      failed_branches=[n for n, s in status.items() if s['failed_subjects']],
                                      calibration=shared.CALIBRATION,
                                      intervals='Paired person bootstrap, same draws; fixed outer predictions, no refit or multiplicity correction.',
                                      interpretation='Exploratory comparison on previously inspected sessions; true segment labels are unavailable.'))


@contextmanager
def output_lock(path):
    # The OS releases the lock if a run is interrupted. Keep the file for safe resume.
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(args):
    source = Path(args.source_v2).resolve()
    bags_path = Path(args.bags).resolve()
    out = Path(args.out).resolve()
    for protected in (source, bags_path.parent, Path(__file__).resolve().parents[1]):
        if out == protected or protected in out.parents or out in protected.parents:
            raise ValueError('Output overlaps protected source/input: ' + str(protected))
    api = shared.source_api(source)
    bags, provenance = shared.load_input(bags_path, api)
    subjects = sorted({int(b['subject']) for b in bags})
    names = tuple(BRANCHES)
    if args.profile == 'smoke':
        subjects, names = subjects[:1], SMOKE_BRANCHES
    feature_sets = {family: feature_names(api, family) for family in FAMILIES}
    if [len(feature_sets[f]) for f in FAMILIES] != [10, 10, 10, 4, 8, 8, 13, 19]:
        raise ValueError('Unexpected feature set widths')
    identity = dict(route_b_sha256=shared.file_sha(__file__), route_a_dependency_sha256=shared.file_sha(SHARED_PATH),
                    source_manifest_sha256=api.manifest_sha,
                    provenance_sha256=shared.file_sha(bags_path.with_suffix('.provenance.json')),
                    provenance=provenance,
                    runtime=dict(python=platform.python_version(), platform=platform.platform(),
                                 numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                                 joblib=version('joblib'), threadpoolctl=version('threadpoolctl'),
                                 numeric_libraries=[{k: v for k, v in lib.items() if k != 'filepath'}
                                                    for lib in threadpool_info()]),
                    profile=args.profile, branches={n: list(BRANCHES[n]) for n in names},
                    subjects=subjects, feature_sets=feature_sets, signals=SIGNALS,
                    K=K, beta=BETA, C_grid=list(C_GRID), seeds=list(SEEDS), budgets=list(BUDGETS),
                    nn_options=NN_OPTIONS, calibration=shared.CALIBRATION,
                    selection='GroupKFold(3); pooled session balanced accuracy; smaller C wins ties',
                    threshold='argmax; exactly .5 chooses low')
    signature = shared.digest(identity)
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out/'.run.lock'):
        marker = out/'run_identity.json'
        if marker.exists():
            previous = json.loads(marker.read_text(encoding='utf-8'))
            if previous != dict(signature=signature, identity=identity):
                raise ValueError('Changed data, source, code, profile or runtime. Use a dedicated new --out.')
        elif any(p.name != '.run.lock' for p in out.iterdir()):
            raise ValueError('Nonempty output without run identity. Use a dedicated new --out.')
        else:
            shared.write_json(marker, dict(signature=signature, identity=identity))
        print('ROUTE_B_START', args.profile, len(subjects), 'people,', len(names), 'branches', flush=True)
        tasks = [(bags_path, source, out, signature, subject, names) for subject in subjects]
        folds = []

        def collect(results):
            for result in results:
                folds.append(result)
                failed = [r['branch'] for r in result['rows'] if r['status'] != 'ok']
                print('ROUTE_B_FOLD', result['outer_subject'], 'failed branches:', failed, flush=True)

        if args.jobs == 1:
            collect(map(worker, tasks))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                collect(pool.map(worker, tasks))
        export(out, bags, folds, names, args.profile, signature)
        print('ROUTE_B_DONE', out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bags', required=True)
    parser.add_argument('--source-v2', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--profile', choices=('smoke', 'full'), default='smoke')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be >=1')
    run(args)


if __name__ == '__main__':
    main()
