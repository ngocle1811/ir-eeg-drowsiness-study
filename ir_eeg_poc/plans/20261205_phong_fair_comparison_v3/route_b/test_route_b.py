"""Synthetic tests for the Route B math, isolation, and fail-closed output."""
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

import route_b as b


class MemoryStore:
    def __init__(self):
        self.items = {}

    def get(self, category, key):
        return self.items.get((category, b.shared.digest(key)))

    def put(self, category, key, payload):
        self.items[category, b.shared.digest(key)] = payload


@pytest.fixture
def dataset():
    source = Path(__file__).resolve().parents[2] / '20261203_phong_kaggle_full_v2'
    api = b.shared.source_api(source)
    rng = np.random.default_rng(984)
    bags = []
    for subject in range(1, 8):
        for label, kss in enumerate((4, 7)):
            x = rng.normal(size=(19, len(api.all_names))) + (label - .5) * .7
            bags.append(dict(subject=subject, test=label + 1, y=label, kss=kss, X=x))
    return bags, api


@pytest.mark.parametrize('hidden', (4, 16))
def test_gradient_finite_difference(hidden):
    rng = np.random.default_rng(14)
    x = rng.normal(size=(9, 5))
    y = np.array([0., 1., .5, .1, .9, .2, .7, 0., 1.])
    weight = np.linspace(.3, 4, len(y))
    theta = rng.normal(0, .6, x.shape[1] * hidden + 2 * hidden + 1)
    args = (x, y, weight, .3, hidden)
    loss, analytic = b.nn_objective(theta, *args)
    diffs = np.eye(len(theta)) * 1e-5
    numerical = np.array([(b.nn_objective(theta+delta, *args)[0]
                           - b.nn_objective(theta-delta, *args)[0]) / 2e-5 for delta in diffs])
    assert np.isfinite(loss)
    np.testing.assert_allclose(analytic, numerical, atol=3e-8, rtol=1e-7)


def test_subject_exclusion_and_target_cache(dataset, monkeypatch):
    bags, api = dataset
    calls = []
    teacher = api.Teacher

    class SpyTeacher(teacher):
        def __init__(self, tr, groups, n):
            calls.append({row['subject'] for row in tr})
            super().__init__(tr, groups, n)

    monkeypatch.setattr(api, 'Teacher', SpyTeacher)
    train, test, inner = b.shared.split_outer(bags, 1)
    store = MemoryStore()
    engine = b.Engine(bags, api, store)
    assert len(engine.prepared[0]['chunks']) == 4
    validation_training, validation = inner[0]
    held_out = {bags[i]['subject'] for i in (*test, *validation)}
    trained = {bags[i]['subject'] for i in validation_training}
    bundle = engine.target_bundle(validation_training, 'both')
    recipients = sorted(trained)
    assert bundle['success']
    assert set(map(int, bundle['labels'])) == set(validation_training)
    assert calls == [trained - {recipient} for recipient in recipients]
    assert all(not (people & held_out) for people in calls)
    assert all(note['recipient_subject'] not in note['teacher_train_subjects'] for note in bundle['notes'])
    assert engine.target_bundle(validation_training, 'both') is bundle
    assert b.Engine(bags, api, store).target_bundle(validation_training, 'both') == bundle
    assert len(calls) == len(recipients)
    for i in (*test, *validation):
        bags[i]['X'] += 1000
        bags[i]['kss'] = 9
    assert b.Engine(bags, api, MemoryStore()).target_bundle(validation_training, 'both') == bundle
    final = engine.target_bundle(train, 'both')
    assert all(1 not in note['teacher_train_subjects'] for note in final['notes'])
    assert any(note['recipient_subject'] in held_out - {1} for note in final['notes'])


def test_nn_retries_then_invalidates_entire_inner_selection(dataset, monkeypatch):
    bags, api = dataset
    calls = []

    def fail(fun, x, args, jac, method, options):
        calls.append((args[3], options['maxiter'], x.copy()))
        next_x = x + .001
        loss, grad = fun(next_x, *args)
        success = args[3] != .3
        return SimpleNamespace(success=success, status=int(not success), nit=options['maxiter'], nfev=7,
                               fun=loss, jac=grad, x=next_x, message='forced iteration limit')

    monkeypatch.setattr(b, 'minimize', fail)
    engine = b.Engine(bags, api, MemoryStore())
    train, test, inner = b.shared.split_outer(bags, 1)
    result = b.fit_branch(engine, 1, train, test, inner, 'nn4__none')
    assert result['status'] == 'inner_fit_failed'
    assert result['predictions'] == {}
    assert result['C'] is None
    assert [row['balanced_accuracy'] is None for row in result['inner_scores']] == [False, True, False]
    expected = [(C, seed, budget) for C in b.C_GRID for _ in inner
                for seed in b.SEEDS for budget in (b.BUDGETS if C == .3 else b.BUDGETS[:1])]
    assert [(n['C'], n['seed'], n['budget']) for n in result['fit_notes']] == expected
    assert all(n['stage'] == 'inner' and n['success'] == (n['C'] != .3) for n in result['fit_notes'])
    start = len(inner) * len(b.SEEDS)
    np.testing.assert_allclose(calls[start+1][2], calls[start][2] + .001)
    np.testing.assert_allclose(calls[start+2][2], calls[start+1][2] + .001)
    np.testing.assert_array_equal(calls[0][2], calls[start][2])


def test_dynamic_lr_matches_route_a_given_same_splits_and_c(dataset):
    bags, api = dataset
    train, test, inner = b.shared.split_outer(bags, 1)
    route_a = b.shared.Engine(bags, api, Path('unused'), 'synthetic')
    route_a.store = MemoryStore()
    route_b = b.Engine(bags, api, MemoryStore())
    for tt, vv in [(train, test), *inner]:
        for signal in ('none', 'smooth', *b.SIGNALS):
            config = b.shared.config(b.K, signal, b.BETA if signal in b.SIGNALS else 0, .3)
            expected, _ = route_a.fit_predict(tt, vv, config)
            actual, _ = route_b.fit_predict(tt, vv, 'dynamic', signal, .3)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_final_warning_blocks_predictions_and_full_metrics(dataset, monkeypatch):
    bags, api = dataset
    store = MemoryStore()
    original = api.student_fit

    def fail_final(tr, labels, feats, n, C):
        if len(set(row['subject'] for row in tr)) == 6 and all(row['subject'] != 1 for row in tr):
            warnings.warn('forced final LR convergence warning', ConvergenceWarning)
        return original(tr, labels, feats, n, C)

    monkeypatch.setattr(api, 'student_fit', fail_final)
    subjects = sorted({row['subject'] for row in bags})
    names = ('dynamic__none', 'dynamic__both')
    folds = [b.run_outer(bags, api, store, subject, names) for subject in subjects]
    assert {row['status'] for row in folds[0]['rows']} == {'final_fit_failed'}
    assert all(row['predictions'] == {} for row in folds[0]['rows'])
    assert all(row['fit_notes'][-1]['message'] == 'forced final LR convergence warning' for row in folds[0]['rows'])
    assert all(row['status'] == 'ok' for f in folds[1:] for row in f['rows'])
    _, rerun_api = dataset
    monkeypatch.setattr(rerun_api, 'student_fit', lambda *args: pytest.fail('unexpected refit'))
    resumed = [b.run_outer(bags, rerun_api, store, subject, names) for subject in subjects]
    assert resumed == folds
    exports = {}
    monkeypatch.setattr(b.shared, 'write_json', lambda path, data: exports.update({path.name: data}))
    monkeypatch.setattr(b.shared, 'write_csv', lambda path, data: exports.update({path.name: data}))
    b.export(Path('unused'), bags, folds, names, 'full', 'synthetic')
    assert exports['metrics.json'] == {}
    assert exports['completion.json']['failed_branches'] == list(names)
    assert not any(row['branch_eligible'] for row in exports['predictions.csv'])
    assert not any(row['eligible'] for row in exports['comparisons.json'])


def test_synthetic_end_to_end_with_neural_and_paired_export(dataset, monkeypatch):
    bags, api = dataset
    store = MemoryStore()
    subjects = sorted({row['subject'] for row in bags})
    names = ('dynamic__none', 'dynamic__both', 'nn4__none', 'nn4__both')
    folds = [b.run_outer(bags, api, store, subject, names) for subject in subjects]
    assert all(row['status'] == 'ok' for f in folds for row in f['rows'])
    exports = {}
    monkeypatch.setattr(b.shared, 'write_json', lambda path, data: exports.update({path.name: data}))
    monkeypatch.setattr(b.shared, 'write_csv', lambda path, data: exports.update({path.name: data}))
    b.export(Path('unused'), bags, folds[:1], names, 'smoke', 'synthetic')
    assert 'metrics.json' not in exports
    b.export(Path('unused'), bags, folds, names, 'full', 'synthetic')
    assert set(exports['metrics.json']) == set(names)
    assert len(exports['predictions.csv']) == len(names) * len(bags)
    gains = [r for r in exports['comparisons.json'] if r['eligible'] and r['kind'] == 'difference_in_gains']
    assert len(gains) == 1
    assert gains[0]['draws_used'] == 2000
    assert gains[0]['coefficients'] == [1, -1, -1, 1]
    historical = exports['v2_lr_reference_check.json']
    assert historical['role'] == 'historical_diagnostic_only'
    assert not historical['affects_branch_eligibility']
    assert historical['by_signal']['camera']['same_bacc'] is None
