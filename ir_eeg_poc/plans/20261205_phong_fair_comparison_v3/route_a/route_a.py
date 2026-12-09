"""Route A: matched signal sensitivity and nested policy selection; session unit.

Only load a trusted local pickle with its provenance sidecar. No data extraction.
The original Teacher/student_fit/chunks/make_labels definitions are AST-loaded
unchanged after their source hashes have been checked. See PLAN_A.txt.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import ast
import csv
import hashlib
import json
import pickle
import platform
import time
import types
import uuid
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score

VERSION = 'route-a-1.2'
PINNED = {
    'distill.py': 'd26a3ca914a45d44a15b04eb86260ce49e47eb20b382b979e440abfd7fea1227',
    'distill2.py': '49c6498e839644275ed9fa31cac2d74416b77813bfd5981799e0fd1be5f0730c',
    'features.py': '054f08abdd4884652015beed2c8b8599f1ac8c61275dfeef96b36857a476db76',
    'privileged.py': 'e3a687586f0ab74c7231acbbfa0fecee0494dd90f90762af41b5cdc3898809aa',
    'train.py': '811cae8fbb5a3322d16721ec03cc56b57b4ef21d073d8bab6709a48b397b3a99',
    'verify.py': '648a4df116e62a7e50b9a9f7edbd4876bb38528324d6744ca1c3d48a299b9824',
    'extract.py': '8be2d17718d8b798030ae6ef981c69fe52f0b2a4ccad532e990772e49e0cf8f5',
}
SIGNALS = {
    'camera': ['face', 'face'],
    'pvt': ['pvt+face', 'face'],
    'eeg': ['face', 'eeg+face'],
    'both': ['pvt+face', 'eeg+face'],
}
FULL_GRID = {'windows_per_chunk': [2, 4], 'beta_teacher': [.25, .5, .75, 1.], 'C': [.1, .3, 1.]}
SPLIT_RULE = 'groupkfold3_count_desc_subject_desc_lightest_fold_first_v1'
CALIBRATION = ('Input already normalize(enroll): subtract median of first three windows '
               'of the earliest available session of the SAME person. Applies to held-out people too; '
               'requires personal calibration, not uncalibrated or causal early-warning evaluation.')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0])
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def execute_nodes(path, namespace, names, classes=False):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            found = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(n in names for n in found):
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef) or (classes and isinstance(node, ast.ClassDef)):
            if node.name in names:
                nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    if not set(names).issubset(namespace):
        raise ValueError('Missing source definitions: ' + str(set(names) - namespace.keys()))


def source_api(source):
    source = Path(source).resolve()
    manifest = json.loads((source / 'source_manifest.json').read_text(encoding='utf-8'))
    if manifest['files_sha256'] != PINNED:
        raise ValueError('Source manifest is not the pinned original V2')
    for name, expected in PINNED.items():
        if file_sha(source / 'original' / name) != expected:
            raise ValueError('Changed original source: ' + name)
    for name, expected in manifest['wrapper_sha256'].items():
        if file_sha(source / name) != expected:
            raise ValueError('Changed V2 wrapper: ' + name)
    # No imports from original/: avoids pyedflib, torch, extraction and global warning filters.
    f = {}
    execute_nodes(source / 'original/features.py', f, [
        'EYE_FEATURES', 'MOUTH_FEATURES', 'HEAD_FEATURES', 'BROW_FEATURES',
        'STUDENT_FEATURES', 'DEVICE_FEATURES', 'LEVEL_FEATURES', 'FEATURE_SETS', 'MISSING', 'SESSIONS'])
    p = {}
    execute_nodes(source / 'original/privileged.py', p,
                  ['EOG_FEATURES', 'EEG_FEATURES', 'PVT_FEATURES', 'PRIV_FEATURES'])
    all_names = f['DEVICE_FEATURES'] + p['PRIV_FEATURES']
    d = types.SimpleNamespace(cols=lambda names: [all_names.index(n) for n in names],
                              EYE_FEATURES=f['EYE_FEATURES'], **p)
    ns = dict(np=np, LogisticRegression=LogisticRegression, Ridge=Ridge,
              d=d, FEATURE_SETS=f['FEATURE_SETS'])
    execute_nodes(source / 'original/train.py', ns, ['to_class'])
    execute_nodes(source / 'original/distill2.py', ns,
                  ['G', '_fit_lr', 'Teacher', 'chunks', 'student_fit', 'make_labels'], classes=True)
    return types.SimpleNamespace(**ns, all_names=all_names, features=f,
                                 manifest=manifest, manifest_sha=file_sha(source / 'source_manifest.json'))


def validate_bags(bags, api, real=True):
    if not isinstance(bags, list) or not bags:
        raise ValueError('bags must be a nonempty original list')
    keys = []
    for b in bags:
        if not isinstance(b, dict) or not {'subject', 'test', 'kss', 'y', 'X', 'edges'} <= b.keys():
            raise ValueError('Missing bag schema')
        for name in ('subject', 'test', 'kss', 'y'):
            if not isinstance(b[name], (int, np.integer)) or isinstance(b[name], bool):
                raise ValueError('Noninteger identity/label: ' + name)
        if b['subject'] < 1 or b['test'] < 1 or not 1 <= b['kss'] <= 9:
            raise ValueError('Invalid identity/KSS')
        if b['y'] != int(b['kss'] >= 6):
            raise ValueError('KSS/y disagree')
        x, edges = np.asarray(b['X']), np.asarray(b['edges'])
        if x.ndim != 2 or x.shape[1] != len(api.all_names) or len(x) < 1 or not np.isfinite(x).all():
            raise ValueError('Invalid X dimensions/values')
        if edges.shape != (len(x), 2) or not np.isfinite(edges).all():
            raise ValueError('Invalid time edges')
        if not np.allclose(edges[:, 1] - edges[:, 0], 60) or np.any(edges < 0) or np.any(edges > 600):
            raise ValueError('Expected 60 second windows within 600 second session')
        if np.any(np.diff(edges[:, 0]) <= 0) or not np.allclose(edges[:, 0] / 30, np.round(edges[:, 0] / 30)):
            raise ValueError('Unordered/off-grid edges; expected 30 second stride (missing windows allowed)')
        keys.append((int(b['subject']), int(b['test'])))
    if len(keys) != len(set(keys)) or keys != sorted(keys):
        raise ValueError('Duplicate or noncanonical session order')
    if real and (keys != api.features['SESSIONS'] or np.bincount([b['y'] for b in bags], minlength=2).tolist() != [16, 20]):
        raise ValueError('Expected original 36 sessions / 14 people / 16 low, 20 high')


def load_input(bags_path, api):
    path = Path(bags_path).resolve()
    sidecar = path.with_suffix('.provenance.json')
    provenance = json.loads(sidecar.read_text(encoding='utf-8'))
    bag_bytes = path.read_bytes()
    required = dict(schema_version=1, bags_sha256=hashlib.sha256(bag_bytes).hexdigest(),
                    source_manifest_sha256=api.manifest_sha,
                    feature_names=api.all_names, loader='distill.load(2)', normalization='enroll',
                    trusted_local=True, synthetic=False)
    for name, expected in required.items():
        if name not in provenance or provenance[name] != expected:
            raise ValueError('Input provenance mismatch: ' + name)
    if not isinstance(provenance.get('provenance_note'), str) or not provenance['provenance_note'].strip():
        raise ValueError('Missing provenance_note')
    # Pickle can execute code: the trusted_local attestation and byte hash are prerequisites.
    bags = pickle.loads(bag_bytes)
    validate_bags(bags, api, real=True)
    return bags, provenance


def config(K, signal, beta, C=None):
    result = dict(windows_per_chunk=int(K), signal=signal, beta_teacher=float(beta))
    if C is not None:
        result['C'] = float(C)
    return result


def protocol_key(cfg):
    return f"K{cfg['windows_per_chunk']}__{cfg['signal']}__b{cfg['beta_teacher']:g}"


def make_grid(grid=FULL_GRID):
    # First occurrence breaks ties: no teacher, lower beta, camera before privileged sources,
    # smaller windows_per_chunk and smaller C. This rule never sees outer scores.
    protocols = [config(k, 'none', 0) for k in grid['windows_per_chunk']]
    protocols += [config(k, 'smooth', 0) for k in grid['windows_per_chunk']]
    protocols += [config(k, signal, beta) for beta in grid['beta_teacher']
                  for signal in SIGNALS for k in grid['windows_per_chunk']]
    return protocols, [dict(p, C=c) for p in protocols for c in grid['C']]


def subject_ids(bags, indices):
    return sorted({int(bags[i]['subject']) for i in indices})


def split_outer(bags, outer_subject):
    train = tuple(i for i, b in enumerate(bags) if b['subject'] != outer_subject)
    test = tuple(i for i, b in enumerate(bags) if b['subject'] == outer_subject)
    if not test or len(subject_ids(bags, train)) < 4:
        raise ValueError('Need outer recipient and >=4 training people')
    # Assign largest groups first, explicitly breaking equal-size ties by subject ID.
    counts = Counter(bags[i]['subject'] for i in train)
    fold_sizes = [0, 0, 0]
    fold_by_subject = {}
    for subject in sorted(counts, key=lambda s: (counts[s], s), reverse=True):
        fold_index = fold_sizes.index(min(fold_sizes))
        fold_by_subject[subject] = fold_index
        fold_sizes[fold_index] += counts[subject]
    inner = []
    for fold_index in range(len(fold_sizes)):
        tt = tuple(i for i in train if fold_by_subject[bags[i]['subject']] != fold_index)
        vv = tuple(i for i in train if fold_by_subject[bags[i]['subject']] == fold_index)
        if set(subject_ids(bags, tt)) & set(subject_ids(bags, vv)):
            raise ValueError('Overlapping inner people')
        if {bags[i]['y'] for i in tt} != {0, 1}:
            raise ValueError('Single-class inner training set')
        for recipient in subject_ids(bags, tt):
            if {bags[i]['y'] for i in tt if bags[i]['subject'] != recipient} != {0, 1}:
                raise ValueError('Single-class teacher training after excluding recipient')
        inner.append((tt, vv))
    return train, test, inner


def balanced(y, p):
    y = np.asarray(y)
    pred = np.asarray(p).argmax(1)
    if set(y.tolist()) != {0, 1}:
        raise ValueError('Balanced accuracy needs both classes in pooled evaluation')
    return float(np.mean([np.mean(pred[y == k] == k) for k in [0, 1]]))


class CheckedStore:
    """JSON envelope detects truncated/tampered payloads and changed run identities."""
    def __init__(self, root, signature):
        self.root, self.signature = Path(root), signature

    def get(self, category, key):
        path = self.root / category / (digest(key) + '.json')
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        if (value.get('signature') != self.signature or value.get('key') != key
                or value.get('payload_sha256') != digest(value.get('payload'))):
            raise ValueError('Stale/corrupt cache: ' + str(path))
        return value['payload']

    def put(self, category, key, payload):
        write_json(self.root / category / (digest(key) + '.json'),
                   dict(signature=self.signature, key=key, payload_sha256=digest(payload), payload=payload))


class Engine:
    def __init__(self, bags, api, root, signature):
        self.bags, self.api = bags, api
        self.store = CheckedStore(root, signature)
        self.counts = Counter()
        self.teachers, self.raw_memory = {}, {}

    def raw_labels(self, train, recipient, K, signal):
        people = subject_ids(self.bags, train)
        if recipient not in people:
            raise ValueError('Label recipient outside student training people')
        tt = tuple(i for i in train if self.bags[i]['subject'] != recipient)
        teacher_people = subject_ids(self.bags, tt)
        key = dict(student_train_indices=list(train), teacher_train_subjects=teacher_people,
                   recipient_subject=recipient,
                   windows_per_chunk=K, signal=signal)
        hkey = digest(key)
        if hkey in self.raw_memory:
            self.counts['target_memory_hits'] += 1
            return self.raw_memory[hkey]
        cached = self.store.get('target_cache', key)
        if cached is not None:
            self.counts['target_disk_hits'] += 1
            self.raw_memory[hkey] = cached
            return cached
        if recipient in teacher_people or set(teacher_people) != set(people) - {recipient}:
            raise ValueError('Recipient leakage')
        # Teacher is session-based, independent of K; reuse it across K and beta.
        tkey = (tt, signal)
        if tkey not in self.teachers:
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                self.teachers[tkey] = self.api.Teacher([self.bags[i] for i in tt], SIGNALS[signal], 2)
            self.counts['teacher_objects'] += 1
            self.counts['teacher_logistic_fits'] += 2
            self.counts['teacher_ridge_fits'] += 2
        teacher = self.teachers[tkey]
        payload = []
        for i in train:
            b = self.bags[i]
            if b['subject'] != recipient:
                continue
            chunks = np.array(self.api.chunks(b['X'], K))
            bcopy = dict(b, chunks=chunks)
            hard = self.api.make_labels(bcopy, teacher, 'kss_split', 0., 2)[:, 1]
            raw_kss = teacher.kss(chunks)
            centered_kss = b['kss'] + (raw_kss - raw_kss.mean())
            payload.append(dict(index=i, hard=hard.tolist(), teacher_kss=raw_kss.tolist(),
                                shifted_kss=centered_kss.tolist()))
        self.store.put('target_cache', key, payload)
        self.raw_memory[hkey] = payload
        self.counts['target_bundles_computed'] += 1
        return payload

    def fit_predict(self, train, test, cfg, diagnostics=False):
        if set(subject_ids(self.bags, train)) & set(subject_ids(self.bags, test)):
            raise ValueError('Student training/evaluation overlap')
        K, signal, beta, C = (cfg[k] for k in ('windows_per_chunk', 'signal', 'beta_teacher', 'C'))
        raw = {}
        if signal in SIGNALS:
            for recipient in subject_ids(self.bags, train):
                for record in self.raw_labels(train, recipient, K, signal):
                    raw[record['index']] = record
        tr, labels, notes = [], [], []
        for i in train:
            b = dict(self.bags[i], chunks=np.array(self.api.chunks(self.bags[i]['X'], K)))
            hard = np.full(len(b['chunks']), b['y'], dtype=float)
            if signal == 'smooth':
                y = .8 * hard + .1  # fixed 0.1 symmetric smoothing, no teacher
            elif signal == 'none':
                y = hard
            else:
                y = (1 - beta) * hard + beta * np.asarray(raw[i]['hard'])
            tr.append(b)
            labels.append(np.c_[1-y, y])
            if diagnostics and signal in SIGNALS:
                notes.append(dict(index=i, subject=int(b['subject']), session=int(b['test']),
                                  y=int(b['y']), kss=int(b['kss']), chunks=len(y),
                                  changed_chunks=int(np.sum(np.abs(y-b['y']) > 1e-10)),
                                  mean_abs_label_change=float(np.mean(np.abs(y-b['y']))),
                                  target_p_high=y.tolist(), teacher_hard=raw[i]['hard'],
                                  teacher_kss=raw[i]['teacher_kss'], shifted_kss=raw[i]['shifted_kss'],
                                  teacher_train_subjects=[s for s in subject_ids(self.bags, train) if s != b['subject']]))
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model = self.api.student_fit(tr, labels, self.api.features['FEATURE_SETS']['dynamic'], 2, C)
        self.counts['student_fits'] += 1
        prediction = model(np.array([self.bags[i]['X'].mean(0) for i in test]))
        check_proba(prediction, len(test))
        return prediction, notes


def check_proba(p, count):
    p = np.asarray(p)
    if p.shape != (count, 2) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(1), 1):
        raise ValueError('Invalid probability predictions')


def fold(bags, api, out, signature, outer_subject, grid=FULL_GRID):
    engine = Engine(bags, api, out, signature)
    protocols, candidates = make_grid(grid)
    train, test, inner = split_outer(bags, outer_subject)
    splits = [dict(inner_fold=j, student_train_subjects=subject_ids(bags, tt),
                   validation_subjects=subject_ids(bags, vv), student_train_indices=list(tt),
                   validation_indices=list(vv),
                   teacher_exclusions=[dict(recipient_subject=s,
                                            teacher_train_subjects=[p for p in subject_ids(bags, tt) if p != s])
                                       for s in subject_ids(bags, tt)])
              for j, (tt, vv) in enumerate(inner)]
    key = dict(outer_subject=int(outer_subject), outer_train_subjects=subject_ids(bags, train),
               outer_test_indices=list(test), inner_splits=splits, candidates=candidates)
    saved = engine.store.get('folds', key)
    if saved is not None:
        return saved, {'completed_fold_reused': 1}
    start = time.time()
    trace = []
    for cfg in candidates:
        ikey = dict(outer_subject=int(outer_subject), config=cfg, inner_splits=splits)
        result = engine.store.get('inner_cache', ikey)
        if result is None:
            rows = []
            for j, (tt, vv) in enumerate(inner):
                p, _ = engine.fit_predict(tt, vv, cfg)
                rows += [dict(index=i, inner_fold=j, probability=p[z].tolist()) for z, i in enumerate(vv)]
            rows.sort(key=lambda row: row['index'])
            result = dict(config=cfg, score=balanced([bags[r['index']]['y'] for r in rows],
                                                    [r['probability'] for r in rows]), predictions=rows)
            engine.store.put('inner_cache', ikey, result)
        else:
            engine.counts['inner_candidate_disk_hits'] += 1
        trace.append(result)
    selected = {}
    for proto in protocols:
        eligible = [j for j, c in enumerate(candidates) if protocol_key(c) == protocol_key(proto)]
        best = max(eligible, key=lambda j: trace[j]['score'])
        selected['fixed__' + protocol_key(proto)] = best
    policies = {
        'optimized__all': [j for j, c in enumerate(candidates) if c['signal'] != 'smooth'],
        'optimized__none': [j for j, c in enumerate(candidates) if c['signal'] == 'none'],
        'optimized__camera': [j for j, c in enumerate(candidates) if c['signal'] == 'camera'],
    }
    for name, eligible in policies.items():
        selected[name] = max(eligible, key=lambda j: trace[j]['score'])
    # A2 reuses the corresponding A1 final fit when the chosen configuration matches.
    outer_by_cfg = {}
    for j in sorted(set(selected.values())):
        p, notes = engine.fit_predict(train, test, candidates[j], diagnostics=True)
        outer_by_cfg[j] = dict(predictions={str(i): p[z].tolist() for z, i in enumerate(test)}, label_diagnostics=notes)
    outputs = {}
    for name, j in selected.items():
        outputs[name] = dict(config=candidates[j], selected_candidate=j, inner_score=trace[j]['score'], **outer_by_cfg[j])
    result = dict(outer_subject=int(outer_subject), outer_train_subjects=subject_ids(bags, train),
                  outer_test_indices=list(test), split_signature=digest(key), inner_splits=splits,
                  selection_trace=trace, outputs=outputs, seconds=time.time()-start, fit_counts=dict(engine.counts))
    engine.store.put('folds', key, result)
    return result, dict(engine.counts)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    check_proba(p, len(y))
    cm = confusion_matrix(y, p.argmax(1), labels=[0, 1])
    recalls = [float(cm[k, k] / cm[k].sum()) for k in (0, 1)]
    return dict(balanced_accuracy=float(np.mean(recalls)), recall_low=recalls[0], recall_high=recalls[1],
                auc=float(roc_auc_score(y, p[:, 1])), log_loss=float(log_loss(y, p, labels=[0, 1])),
                brier=float(np.mean((p[:, 1]-y)**2)), wrong_sessions=int(np.sum(p.argmax(1) != y)),
                false_high=int(cm[0, 1]), missed_high=int(cm[1, 0]), confusion_matrix=cm.tolist())


def comparison_pairs(grid=FULL_GRID):
    pairs = []
    def fixed(k, s, b):
        return 'fixed__' + protocol_key(config(k, s, b))
    for k in grid['windows_per_chunk']:
        for beta in grid['beta_teacher']:
            for signal in SIGNALS:
                a = fixed(k, signal, beta)
                for b in (fixed(k, 'none', 0), fixed(k, 'smooth', 0)):
                    pairs.append((a, b, 'sensitivity'))
            for a, b in [('pvt', 'camera'), ('eeg', 'camera'), ('both', 'camera'), ('both', 'pvt'), ('both', 'eeg')]:
                pairs.append((fixed(k, a, beta), fixed(k, b, beta), 'signal_primary'))
        pairs.append((fixed(k, 'smooth', 0), fixed(k, 'none', 0), 'smoothing_control'))
    pairs += [('optimized__all', 'optimized__none', 'policy_primary'),
              ('optimized__all', 'optimized__camera', 'policy_primary')]
    return pairs


def paired_bootstrap(y, subjects, predictions, pairs, repetitions=2000):
    """Same person resamples across all comparisons; fixed outer predictions, no refit."""
    people = np.unique(subjects)
    rng = np.random.default_rng(0)
    draw = rng.choice(people, size=(repetitions, len(people)))
    weights = (draw[:, :, None] == subjects[None, None, :]).sum(axis=1)
    den = [weights[:, y == k].sum(1) for k in (0, 1)]
    ok = (den[0] > 0) & (den[1] > 0)
    weights, den = weights[ok], [d[ok] for d in den]
    boot = {}
    for name, p in predictions.items():
        pred = p.argmax(1)
        boot[name] = sum(weights[:, y == k] @ (pred[y == k] == k) / den[k] for k in (0, 1)) / 2
    rows = []
    for a, b, kind in pairs:
        delta = boot[a] - boot[b]
        rows.append(dict(a=a, b=b, kind=kind,
                         delta_bacc_percentage_points=100*(balanced(y, predictions[a])-balanced(y, predictions[b])),
                         ci95_percentage_points=(100*np.percentile(delta, [2.5, 97.5])).tolist(),
                         draws_requested=repetitions, draws_used=int(ok.sum()),
                         method='paired subject bootstrap of fixed outer predictions, no refit; exploratory, no multiplicity correction'))
    return rows


def export(bags, folds, out, grid=FULL_GRID, complete=True):
    out = Path(out)
    rows, selection, diagnostics = [], [], []
    configs_by_session = {}
    names = list(folds[0]['outputs'])
    index = sorted(i for f in folds for i in f['outer_test_indices'])
    if len(index) != len(set(index)):
        raise ValueError('Repeated outer prediction index')
    expected = list(range(len(bags)))
    if complete and index != expected:
        raise ValueError('Incomplete outer folds')
    local_index = {i: j for j, i in enumerate(index)}
    predictions = {name: np.full((len(index), 2), np.nan) for name in names}
    for f in folds:
        if set(f['outputs']) != set(names):
            raise ValueError('Mismatched output protocols')
        for name, result in f['outputs'].items():
            selection.append(dict(analysis=name, outer_subject=f['outer_subject'], **result['config'], inner_score=result['inner_score']))
            diagnostics += [dict(analysis=name, outer_subject=f['outer_subject'], **d) for d in result['label_diagnostics']]
            if sorted(map(int, result['predictions'])) != sorted(f['outer_test_indices']):
                raise ValueError('Wrong session predictions in fold')
            for i_str, p in result['predictions'].items():
                i = int(i_str)
                if bags[i]['subject'] != f['outer_subject']:
                    raise ValueError('Wrong outer subject prediction')
                predictions[name][local_index[i]] = p
                configs_by_session[name, i] = result['config']
                b = bags[i]
                rows.append(dict(analysis=name, index=i, key=f"{b['subject']}-{b['test']}",
                                 subject=int(b['subject']), session=int(b['test']), kss=int(b['kss']), y=int(b['y']),
                                 p_low=float(p[0]), p_high=float(p[1]), prediction=int(np.argmax(p)),
                                 correct=bool(np.argmax(p) == b['y']), margin_from_half=float(abs(p[1]-.5))))
    for p in predictions.values():
        check_proba(p, len(index))
    write_csv(out/'predictions.csv', rows)
    write_csv(out/'selected_configs.csv', selection)
    write_json(out/'label_diagnostics.json', dict(
        meaning='Training recipients only, teacher excludes recipient and all held-out subjects. Changed labels are not known-correct chunk labels.',
        rows=diagnostics))
    split_records = [dict(outer_subject=f['outer_subject'], outer_train_subjects=f['outer_train_subjects'],
                          outer_test_indices=f['outer_test_indices'], inner_splits=f['inner_splits'])
                     for f in folds]
    write_json(out/'splits.json', dict(rule=SPLIT_RULE, folds=split_records))
    write_json(out/'selection_trace.json', [dict(record, candidates=f['selection_trace'])
                                           for record, f in zip(split_records, folds)])
    y = np.array([bags[i]['y'] for i in index])
    subjects = np.array([bags[i]['subject'] for i in index])
    # Never publish partial smoke folds as study performance.
    if not complete:
        write_json(out/'SMOKE_ONLY.json', dict(complete=False, outer_subjects=[f['outer_subject'] for f in folds],
                   note='Execution check only. Full performance/CI deliberately not exported.'))
        return
    frequencies = []
    for name in names:
        counts = Counter(canonical(f['outputs'][name]['config']) for f in folds)
        for encoded_config, count in sorted(counts.items()):
            frequencies.append(dict(analysis=name, **json.loads(encoded_config),
                                    selected_people=count, total_people=len(folds), fraction=count/len(folds)))
    write_csv(out/'selection_frequencies.csv', frequencies)
    measurements = {name: metrics(y, p) for name, p in predictions.items()}
    write_json(out/'metrics.json', measurements)
    pairs = comparison_pairs(grid)
    write_json(out/'paired_bootstrap.json', paired_bootstrap(y, subjects, predictions, pairs))
    changes, comparisons = [], []
    for a, b, kind in pairs:
        pa, pb = predictions[a], predictions[b]
        pred_a, pred_b = pa.argmax(1), pb.argmax(1)
        ca, cb = pred_a == y, pred_b == y
        class_changed = pred_a != pred_b
        prob_changed = abs(pa[:, 1]-pb[:, 1]) > 1e-10
        comparisons.append(dict(a=a, b=b, kind=kind, corrected=int(np.sum(ca & ~cb)),
                                broken=int(np.sum(~ca & cb)),
                                prediction_changed=int(class_changed.sum()),
                                probability_changed=int(prob_changed.sum()),
                                C_changed_people=sum(f['outputs'][a]['config']['C'] != f['outputs'][b]['config']['C']
                                                     for f in folds),
                                deltas={m: measurements[a][m]-measurements[b][m]
                                        for m in ['balanced_accuracy', 'recall_low', 'recall_high', 'auc', 'log_loss', 'brier']}))
        for j, i in enumerate(index):
            if class_changed[j] or prob_changed[j]:
                changes.append(dict(a=a, b=b, index=i, subject=int(bags[i]['subject']),
                                    session=int(bags[i]['test']), kss=int(bags[i]['kss']), y=int(y[j]),
                                    p_high_a=float(pa[j, 1]), p_high_b=float(pb[j, 1]),
                                    pred_a=int(pred_a[j]), pred_b=int(pred_b[j]), class_changed=bool(class_changed[j]),
                                    C_a=configs_by_session[a, i]['C'], C_b=configs_by_session[b, i]['C'],
                                    corrected=bool(ca[j] and not cb[j]), broken=bool(cb[j] and not ca[j]),
                                    near_threshold_a=bool(abs(pa[j, 1]-.5) <= .05),
                                    near_threshold_b=bool(abs(pb[j, 1]-.5) <= .05)))
    write_json(out/'comparisons.json', comparisons)
    write_csv(out/'session_changes.csv', changes, fieldnames=[
        'a', 'b', 'index', 'subject', 'session', 'kss', 'y', 'p_high_a', 'p_high_b',
        'pred_a', 'pred_b', 'class_changed', 'C_a', 'C_b', 'corrected', 'broken',
        'near_threshold_a', 'near_threshold_b',
    ])


def worker(task):
    bags_path, source, out, signature, subject, grid = task
    api = source_api(source)
    bags, _ = load_input(bags_path, api)
    return fold(bags, api, out, signature, subject, grid)


def cost_plan(subjects, grid=FULL_GRID):
    protocols, candidates = make_grid(grid)
    n = len(subjects)
    return dict(outer_folds=n, fixed_protocols=len(protocols), C_candidates_per_protocol=len(grid['C']),
                candidates_per_outer=len(candidates), policy_candidates=len([c for c in candidates if c['signal'] != 'smooth']),
                inner_student_fits_without_restart=n*3*len(candidates),
                outer_student_fits_upper_bound=n*(len(protocols)+3),
                note='Selected policies reuse fixed-protocol final fits where configs coincide; teacher/target cache independent of C and beta. Two branches per teacher each fit logistic+Ridge.')


def run(args):
    api = source_api(args.source_v2)
    bags, provenance = load_input(args.bags, api)
    out = Path(args.out).resolve()
    source = Path(args.source_v2).resolve()
    # Never overwrite immutable source or input directories.
    for protected in (source, Path(args.bags).resolve().parent):
        if out == protected or protected in out.parents or out in protected.parents:
            raise ValueError('Output overlaps protected source/input: ' + str(protected))
    subjects = sorted({int(b['subject']) for b in bags})
    if args.profile == 'smoke':
        subjects = subjects[:2]
    identity = dict(version=VERSION, implementation_sha256=file_sha(__file__),
                    bags_sha256=provenance['bags_sha256'], provenance=provenance,
                    source_manifest=api.manifest, source_manifest_sha256=api.manifest_sha,
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__, profile=args.profile, subjects=subjects, grid=FULL_GRID,
                    signals=SIGNALS, calibration=CALIBRATION, threshold='argmax; exactly .5 chooses low',
                    split_rule=SPLIT_RULE,
                    selection='pooled inner3 session balanced accuracy; deterministic first candidate on exact tie')
    signature = digest(identity)
    marker = out/'run_identity.json'
    if out.exists() and any(out.iterdir()) and not marker.exists():
        raise ValueError('Nonempty output has no run identity; choose dedicated OUT')
    if marker.exists():
        old = json.loads(marker.read_text(encoding='utf-8'))
        if old.get('signature') != signature or old.get('identity') != identity:
            raise ValueError('Changed input/code/profile/library; choose new OUT, cannot reuse stale cache')
    out.mkdir(parents=True, exist_ok=True)
    write_json(marker, dict(signature=signature, identity=identity))
    write_json(out/'cost_plan.json', cost_plan(subjects))
    write_json(out/'session_manifest.json', [dict(index=i, subject=int(b['subject']), session=int(b['test']),
                   y=int(b['y']), kss=int(b['kss']), windows=len(b['X'])) for i, b in enumerate(bags)])
    print('ROUTE_A_START', args.profile, canonical(cost_plan(subjects)), flush=True)
    tasks = [(str(Path(args.bags).resolve()), str(source), str(out), signature, s, FULL_GRID) for s in subjects]
    folds, actual = [], Counter()
    start = time.time()
    if args.jobs == 1:
        results = map(worker, tasks)
        for result, counts in results:
            folds.append(result)
            actual.update(counts)
            print('ROUTE_A_FOLD', result['outer_subject'], round(result['seconds'], 2), counts, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for future in as_completed([pool.submit(worker, task) for task in tasks]):
                result, counts = future.result()
                folds.append(result)
                actual.update(counts)
                print('ROUTE_A_FOLD', result['outer_subject'], round(result['seconds'], 2), counts, flush=True)
    folds.sort(key=lambda f: f['outer_subject'])
    export(bags, folds, out, complete=args.profile == 'full')
    report = dict(profile=args.profile, complete=args.profile == 'full', signature=signature,
                  seconds_this_invocation=time.time()-start, counts_this_invocation=dict(actual),
                  original_fold_fit_counts={str(f['outer_subject']): f['fit_counts'] for f in folds},
                  caveats=['Exploratory re-use of previously inspected 36 sessions, not a pristine test.',
                           CALIBRATION,
                           'Outer predictions evaluate inner-only selection; no mathematical guarantee of unbiasedness on repeatedly inspected data.',
                           'Not exact verify.py replication; parent legacy_ablation.py handles original-grid bridge.',
                           'Bootstrap conditions on fitted outer predictions; no retraining, no multiplicity correction.',
                           'KSS session labels do not establish true chunk labels or correctness of a specific nod.'])
    write_json(out/'completion.json', report)
    print('ROUTE_A_DONE', out, round(report['seconds_this_invocation'], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bags', required=True)
    parser.add_argument('--source-v2', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--profile', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be >=1')
    run(args)


if __name__ == '__main__':
    main()
