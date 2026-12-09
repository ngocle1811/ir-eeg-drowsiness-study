import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import route_a as a


@pytest.fixture
def api():
    source = Path(__file__).resolve().parents[2] / '20261203_phong_kaggle_full_v2'
    return a.source_api(source)


@pytest.fixture
def artificial_bags(api):
    rng = np.random.default_rng(42)
    starts = np.arange(19) * 30
    edges = np.column_stack([starts, starts + 60])
    bags = []
    for subject in range(1, 8):
        for y in (0, 1):
            x = rng.normal(size=(19, len(api.all_names))) + y * .4
            x += np.linspace(-3, 3, len(x))[:, None]
            bags.append(dict(subject=subject, test=y + 1, y=y, kss=5 + y, X=x, edges=edges))
    a.validate_bags(bags, api, real=False)
    return bags


@pytest.fixture
def scratch():
    with TemporaryDirectory(prefix='.synthetic-route-a-', dir=Path(__file__).resolve().parent) as path:
        yield Path(path)


def test_v2_columns_grid_and_chunk_remainder(api):
    assert len(api.all_names) == 33
    assert len(api.features['FEATURE_SETS']['dynamic']) == 10
    assert a.SIGNALS == {
        'camera': ['face', 'face'],
        'pvt': ['pvt+face', 'face'],
        'eeg': ['face', 'eeg+face'],
        'both': ['pvt+face', 'eeg+face'],
    }
    protocols, candidates = a.make_grid()
    assert len(protocols) == 36
    assert len(candidates) == 108
    for k in (2, 4):
        assert [p['signal'] for p in protocols if p['windows_per_chunk'] == k and p['beta_teacher'] == 0] == [
            'none', 'smooth',
        ]
        for signal in a.SIGNALS:
            assert {p['beta_teacher'] for p in protocols
                    if p['windows_per_chunk'] == k and p['signal'] == signal} == {.25, .5, .75, 1.}
    x = np.arange(19)[:, None]
    for k, sizes in ((2, [2] * 8 + [3]), (4, [4] * 3 + [7])):
        chunks = np.asarray(api.chunks(x, k))[:, 0]
        np.testing.assert_allclose(chunks, [part.mean() for part in np.split(x, np.cumsum(sizes)[:-1])])


def test_targets_reuse_original_labels_and_never_fit_recipient(api, artificial_bags, scratch, monkeypatch):
    bags = artificial_bags
    original_teacher = api.Teacher
    teacher_training = []

    def record_teacher(training, *args):
        teacher_training.append(frozenset(b['subject'] for b in training))
        return original_teacher(training, *args)

    monkeypatch.setattr(api, 'Teacher', record_teacher)
    train, test, _ = a.split_outer(bags, 7)
    engine = a.Engine(bags, api, scratch, 'synthetic')
    for k in (4, 2):
        for beta, c in ((1., .1), (.25, .3), (.5, 1.)):
            p, diagnostics = engine.fit_predict(train, test, a.config(k, 'both', beta, c), diagnostics=True)
            a.check_proba(p, 2)
            for row in diagnostics:
                b = bags[row['index']]
                allowed = [bags[i] for i in train if bags[i]['subject'] != b['subject']]
                teacher = original_teacher(allowed, a.SIGNALS['both'], 2)
                prepared = dict(b, chunks=np.array(api.chunks(b['X'], k)))
                expected = api.make_labels(prepared, teacher, 'kss_split', 1-beta, 2)
                np.testing.assert_allclose(row['target_p_high'], expected[:, 1])
                assert row['teacher_train_subjects'] == sorted({r['subject'] for r in allowed})
    assert teacher_training == [frozenset(range(1, 7)) - {recipient} for recipient in range(1, 7)]
    assert engine.counts['teacher_objects'] == 6
    assert engine.counts['target_bundles_computed'] == 12
    retry = a.Engine(bags, api, scratch, 'synthetic')
    retry.fit_predict(train, test, a.config(4, 'both', 1., .1))
    assert retry.counts['target_disk_hits'] == 6
    assert retry.counts['teacher_objects'] == 0


def test_split_uses_descending_subject_ids_to_resolve_tied_session_counts(artificial_bags):
    bags = artificial_bags
    train, test, inner = a.split_outer(bags, 7)
    assert a.subject_ids(bags, train) == [1, 2, 3, 4, 5, 6]
    assert a.subject_ids(bags, test) == [7]
    assert [a.subject_ids(bags, val) for _, val in inner] == [[3, 6], [2, 5], [1, 4]]
    for tt, vv in inner:
        assert not set(a.subject_ids(bags, tt)) & set(a.subject_ids(bags, vv))
        assert sorted((*tt, *vv)) == list(train)


def test_full_grid_nested_fold_and_resume(api, artificial_bags, scratch, monkeypatch):
    bags = artificial_bags
    outer = 7
    fit, counters = a.fold(bags, api, scratch, 'synthetic-full-grid', outer)
    assert counters['student_fits'] == 3*108 + 36
    assert len(fit['outputs']) == 39
    assert len(fit['inner_splits']) == 3
    outer_judged = set(fit['outer_test_indices'])
    trace = fit['selection_trace']
    for split in fit['inner_splits']:
        assert outer not in split['student_train_subjects'] + split['validation_subjects']
        assert not set(split['student_train_subjects']) & set(split['validation_subjects'])
        for entry in split['teacher_exclusions']:
            assert set(entry['teacher_train_subjects']) == set(split['student_train_subjects']) - {
                entry['recipient_subject'],
            }
    for row in trace:
        indices = [p['index'] for p in row['predictions']]
        assert indices == sorted(set(range(len(bags))) - outer_judged)
    for name, output in fit['outputs'].items():
        assert set(map(int, output['predictions'])) == outer_judged
        elig = []
        for j, row in enumerate(trace):
            cfg = row['config']
            if (name == 'fixed__' + a.protocol_key(cfg)
                    or name == 'optimized__' + cfg['signal']
                    or (name == 'optimized__all' and cfg['signal'] != 'smooth')):
                elig.append(j)
        assert output['selected_candidate'] == max(elig, key=lambda j: trace[j]['score'])
        for row in output['label_diagnostics']:
            assert set(row['teacher_train_subjects']) == set(fit['outer_train_subjects']) - {row['subject']}

    def unexpected_fit(*args):
        pytest.fail('Resume should load completed fold without fitting')

    monkeypatch.setattr(api, 'student_fit', unexpected_fit)
    reused, counts = a.fold(bags, api, scratch, 'synthetic-full-grid', outer)
    assert reused == fit
    assert counts == {'completed_fold_reused': 1}
    with pytest.raises(ValueError, match='Stale/corrupt cache'):
        a.fold(bags, api, scratch, 'changed-fingerprint', outer)


def test_synthetic_exports_and_smoke_gate(api, artificial_bags, scratch):
    bags = artificial_bags
    grid = dict(windows_per_chunk=[4], beta_teacher=[1.], C=[.3])
    folds = [a.fold(bags, api, scratch, 'synthetic-small-grid', s, grid)[0] for s in range(1, 8)]
    a.export(bags, folds, scratch, grid=grid)
    splits = json.loads((scratch/'splits.json').read_text())
    assert splits['rule'] == a.SPLIT_RULE
    for split, fold in zip(splits['folds'], folds, strict=True):
        assert split['outer_subject'] == fold['outer_subject']
        assert split['inner_splits'] == fold['inner_splits']
    results = json.loads((scratch/'metrics.json').read_text())
    selected = 'optimized__all'
    assert set(results[selected]) >= {'balanced_accuracy', 'recall_low', 'recall_high',
                                      'auc', 'log_loss', 'brier'}
    with (scratch/'predictions.csv').open(newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if r['analysis'] == selected]
    assert sorted(int(r['index']) for r in rows) == list(range(len(bags)))
    with (scratch/'selection_frequencies.csv').open(newline='') as handle:
        frequencies = [r for r in csv.DictReader(handle) if r['analysis'] == selected]
    assert sum(int(r['selected_people']) for r in frequencies) == 7
    with (scratch/'session_changes.csv').open(newline='') as handle:
        assert set(csv.DictReader(handle).fieldnames) >= {'class_changed', 'corrected', 'broken', 'C_a', 'C_b'}
    intervals = json.loads((scratch/'paired_bootstrap.json').read_text())
    assert len(intervals) == len(a.comparison_pairs(grid))
    assert all(row['draws_used'] == 2000 for row in intervals)
    p = np.array([[.8, .2], [.2, .8], [.4, .6], [.3, .7]])
    ci = a.paired_bootstrap(np.array([0, 1, 0, 1]), np.array([1, 1, 2, 2]),
                            {'a': p, 'b': p.copy()}, [('a', 'b', 'test')])
    assert ci[0]['ci95_percentage_points'] == [0., 0.]
    smoke = scratch/'smoke'
    smoke.mkdir()
    a.export(bags, folds[:2], smoke, grid=grid, complete=False)
    assert not json.loads((smoke/'SMOKE_ONLY.json').read_text())['complete']
    for filename in ('metrics.json', 'paired_bootstrap.json', 'session_changes.csv'):
        assert not (smoke/filename).exists()
    with pytest.raises(ValueError, match='Incomplete outer folds'):
        a.export(bags, folds[:2], smoke, grid=grid)


def test_reject_synthetic_provenance_before_unpickle(api, scratch):
    path = scratch/'study_bags.pkl'
    path.write_bytes(b'Synthetic placeholder is intentionally not a pickle')
    a.write_json(path.with_suffix('.provenance.json'), dict(
        schema_version=1, bags_sha256=a.file_sha(path), source_manifest_sha256=api.manifest_sha,
        feature_names=api.all_names, loader='distill.load(2)', normalization='enroll',
        trusted_local=True, synthetic=True, provenance_note='Fabricated only for unit tests',
    ))
    with pytest.raises(ValueError, match='Input provenance mismatch: synthetic'):
        a.load_input(path, api)
