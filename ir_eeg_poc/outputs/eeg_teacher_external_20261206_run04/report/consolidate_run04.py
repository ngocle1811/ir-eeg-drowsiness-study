"""Independent score/threshold audit and paired whole-person uncertainty; no fitting."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT.parent
helper_path = OUT / 'early_warning_recall_20261206_run03/report/consolidate_results.py'
spec = importlib.util.spec_from_file_location('previous_independent_audit', helper_path)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vector_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value, dtype='<f8').tobytes()).hexdigest()


def check_scope(train, evaluate, outer, inner, folds):
    fold = next(f for f in folds if f['heldout_subject'] == outer)
    if inner is None or inner == -1:
        expected_train, expected_eval = fold['dev_pool_subjects'], [outer]
    else:
        split = next(s for s in fold['inner_val_folds'] if s['inner_fold'] == inner)
        expected_train, expected_eval = split['inner_train_subjects'], split['inner_val_subjects']
    assert set(train) == set(expected_train) and set(evaluate) == set(expected_eval)
    assert not set(train) & (set(evaluate) | {outer})


def audit_a(score_path, report_path, people, folds):
    data, report = read_npz(score_path), read_json(report_path)
    lock_path = report_path.parent / 'protocol.json'
    lock = read_json(lock_path)
    assert report['locked_protocol_sha256'] == sha(lock_path)
    assert report['scores_sha256'] == sha(score_path)
    for name, digest in lock['source_hashes_sha256_relative_to_outputs'].items():
        assert sha(OUT / name) == digest, name
    original = read_json(ROOT / 'future_aux/result.json')
    reference = read_npz(ROOT / 'future_aux/scores.npz')
    for key in ('future_target_mask', 'shuffle_donor_source_row', 'shuffle_scope_outer_fold', 'shuffle_scope_inner_fold'):
        np.testing.assert_array_equal(data[key], reference[key])
    mask = data['future_target_mask'].astype(bool)
    session = np.array([int(k.split('-')[-1]) for k in data['keys']])
    for scope in report['fit_scopes']:
        i = scope['scope_index']
        check_scope(scope['train_people'], scope['eval_people'], scope['outer_heldout_subject'], scope['inner_fold'], folds)
        old = original['fit_scopes'][i]
        assert scope['camera_preprocessing'] == old['camera_preprocessing']
        expected_init = old['arms']['A_HARD']['core_initialization_sha256']
        assert all(row['core_initialization_sha256'] == expected_init for row in scope['arms'].values())
        allowed = np.flatnonzero(np.isin(people, scope['train_people']) & mask)
        donor = data['shuffle_donor_source_row'][i, allowed]
        np.testing.assert_array_equal(np.sort(donor), allowed)
        assert np.all(people[donor] != people[allowed])
        np.testing.assert_array_equal(session[donor], session[allowed])
    for arm, values in report['heldout_auxiliary_error'].items():
        for field, suffix in [('person_mean_mse', 'mse'), ('person_mean_reference_mse', 'mean_reference_mse')]:
            error = data[f'{arm}_outer_aux_{suffix}']
            np.testing.assert_array_equal(np.isfinite(error), mask)
            measured = np.mean([error[(people == person) & mask].mean() for person in np.unique(people)])
            np.testing.assert_allclose(measured, values[field], atol=1e-12)
    return dict(file=str(report_path), scopes=len(report['fit_scopes']), hashes_and_donors_verified=True)


def audit_b(score_path, report_path, people, y, folds):
    prefix = 'supplemental_' if report_path.name.startswith('supplemental_') else ''
    folder = report_path.parent
    path, target_path = folder / (prefix + 'provenance.json'), folder / (prefix + 'teacher_targets.npz')
    b, targets, scores = read_json(path), read_npz(target_path), read_npz(score_path)
    assert b['protocol_sha256'] == sha(folder / (prefix + 'protocol.json'))
    assert b['target_file_sha256'] == sha(target_path)
    lock = read_json(folder / (prefix + 'protocol.json'))
    donor_hash = b.get('donor_row_sha256')
    if donor_hash is None:
        donor_hash = lock['shuffle']['mapping_sha256']
    assert donor_hash == sha(ROOT / 'past_distill/shuffle_mapping.npz')
    for name, digest in read_json(report_path)['sha256'].items():
        assert sha(folder / name) == digest, name
    for key in ('subjects', 'sample_ids'):
        np.testing.assert_array_equal(targets[key], scores[key])
    mapping = read_npz(ROOT / 'past_distill/shuffle_mapping.npz')
    fits = {(r['fit_id'], r['source']): r for r in b['teacher_fits']}
    checked = 0
    for fit in fits.values():
        allowed = np.flatnonzero(np.isin(people, fit['train_people']))
        donor = mapping['donor_row'][fit['fit_id'], allowed]
        np.testing.assert_array_equal(np.sort(donor), allowed)
        assert np.all(people[donor] != people[allowed])
        np.testing.assert_array_equal(mapping['session_order'][donor], mapping['session_order'][allowed])
    for scope in b['student_scopes']:
        train, evaluate = set(scope['train']), set(scope['evaluate'])
        check_scope(train, evaluate, scope['outer_person'], scope['inner_fold'], folds)
        source_evidence = scope.get('sources', {'EEG24_SHUFFLED': scope})
        tr, ev = np.isin(people, list(train)), np.isin(people, list(evaluate))
        for source, evidence in source_evidence.items():
            matrix = targets[source][scope['scope_id']]
            np.testing.assert_array_equal(np.isfinite(matrix), tr)
            prob_hash = evidence.get('teacher_probability_sha256', evidence.get('target_probability_sha256'))
            assert vector_sha(matrix[tr]) == prob_hash
            assert vector_sha(.7 * y[tr] + .3 * matrix[tr]) == evidence['student_soft_label_sha256']
            direct_fit = fits[scope['direct_fit_id'], source]
            assert set(direct_fit['train_people']) == train
            pred_people = direct_fit.get('predicted_people', direct_fit.get('prediction_people'))
            assert evaluate <= set(pred_people)
            key = 'T_' + source + ('_probability' if scope['inner_fold'] is None else '_inner_probability')
            direct = scores[key] if scope['inner_fold'] is None else scores[key][scope['outer_index']]
            direct_hash = evidence.get('direct_teacher_probability_sha256', evidence.get('direct_probability_sha256'))
            assert vector_sha(direct[ev]) == direct_hash
            for target, fit_id in scope['target_fit_id_by_person'].items():
                target = int(target)
                fit = fits[fit_id, source]
                assert set(fit['train_people']) == train - {target}
                assert not set(fit['train_people']) & (evaluate | {scope['outer_person'], target})
                assert target in fit.get('predicted_people', fit.get('prediction_people'))
                assert vector_sha(matrix[people == target]) == evidence['per_target_person_sha256'][str(target)]
                checked += 1
    return dict(file=str(path), teacher_fits=len(fits), student_scopes=len(b['student_scopes']),
                nested_person_checks=checked, hashes_and_donors_verified=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pair', nargs=2, action='append', default=[])
    parser.add_argument('--output', default='phase1_analysis.json')
    args = parser.parse_args()
    sources = [(ROOT / 'future_aux/scores.npz', ROOT / 'future_aux/result.json'),
               (ROOT / 'past_distill/scores.npz', ROOT / 'past_distill/metrics.json')]
    sources += [(Path(s), Path(r)) for s, r in args.pair]
    reference = read_npz(OUT / 'recall_ba_20261206_run02/followup_scores.npz')
    y, people, ids = (reference[k] for k in ('y', 'subjects', 'sample_ids'))
    folds = read_json(OUT / 'brow_mouth_eye_forecast_20261206_run01/split.json')['outer_folds']
    models, provenance, a_audits, b_audits = {}, [], [], []
    loaded = {}
    threshold_checks = 0
    for score_path, report_path in sources:
        data, report = read_npz(score_path), read_json(report_path)
        for k in ('y', 'subjects', 'sample_ids', 'outer_fold'):
            np.testing.assert_array_equal(data[k], reference[k])
        for arm, policies in report['evaluations'].items():
            p = data[arm + '_probability']
            inner = data[arm + '_inner_probability']
            assert p.shape == (248,) and inner.shape == (13, 248)
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            if arm in models:
                np.testing.assert_array_equal(p, models[arm]['probability'])
                for suffix in ('inner_probability', 'ba_prediction', 'ba_threshold', 'recall_near_ba_prediction', 'recall_near_ba_threshold'):
                    np.testing.assert_array_equal(data[arm + '_' + suffix], loaded[arm][arm + '_' + suffix])
                for policy in ('ba', 'recall_near_ba'):
                    helper.compare_reported(models[arm]['policies'][policy]['metrics'], policies[policy])
                continue
            entry = dict(probability=p, policies={})
            for policy in ('ba', 'recall_near_ba'):
                decision, threshold = (data[f'{arm}_{policy}_{suffix}'] for suffix in ('prediction', 'threshold'))
                for i, fold in enumerate(folds):
                    dev = np.isin(people, fold['dev_pool_subjects'])
                    test = people == fold['heldout_subject']
                    assert np.isfinite(inner[i, dev]).all() and np.isnan(inner[i, test]).all()
                    expected = helper.independent_threshold(y[dev], inner[i, dev], people[dev], policy)
                    np.testing.assert_allclose(threshold[test], expected, atol=1e-12, rtol=0)
                    threshold_checks += 1
                np.testing.assert_array_equal(decision, p >= threshold)
                measured = helper.metrics(y, decision, people)
                helper.compare_reported(measured, policies[policy])
                briers = {str(s): float(np.mean((p[people == s] - y[people == s]) ** 2)) for s in np.unique(people)}
                entry['policies'][policy] = dict(metrics=measured, prediction=decision,
                                                person_brier=float(np.mean(list(briers.values()))), per_person_brier=briers)
            models[arm] = entry
            loaded[arm] = data
        if 'fit_scopes' in report:
            a_audits.append(audit_a(score_path, report_path, people, folds))
        else:
            b_audits.append(audit_b(score_path, report_path, people, y, folds))
        provenance.append(dict(scores=str(score_path), scores_sha256=sha(score_path), report=str(report_path), report_sha256=sha(report_path)))

    # Fixed comparison definitions, adding only comparisons that exist in the registry.
    pairs = set()
    for arm in models:
        if arm.startswith('A_'):
            refs = ['A_HARD', 'F_MEAN']
            if 'EEG' in arm and 'SHUFFLED' not in arm:
                refs += ['A_SMOOTH30', 'A_FUTURE_EOG17' + ('_DELTA' if 'DELTA' in arm else ''), arm + '_SHUFFLED']
                if 'DELTA' in arm:
                    refs += [arm.replace('_DELTA', '')]
        elif arm.startswith('B_'):
            fused = arm.endswith('_FUSED')
            suffix = '_FUSED' if fused else ''
            refs = ['F_MEAN' if fused else 'C_weighted', 'B_SMOOTH30' + suffix]
            if 'EEG' in arm and 'SHUFFLED' not in arm:
                base = arm.removesuffix('_FUSED')
                refs += [base + '_SHUFFLED' + suffix, 'B_PVT4' + suffix, 'B_PVT4_EOG17' + ('_DELTA' if 'DELTA' in arm else '') + suffix]
                if 'DELTA' in arm:
                    refs += [arm.replace('_DELTA', '')]
        elif arm.startswith('T_'):
            refs = ['T_PVT4']
            if 'EEG' in arm and 'SHUFFLED' not in arm:
                refs += [arm + '_SHUFFLED']
        else:
            refs = []
        for ref in refs:
            if ref in models and ref != arm:
                pairs.add((arm, ref))
    payload, uncertainty, changes = {}, {}, {}
    for policy in ('ba', 'recall_near_ba'):
        decisions = {name: m['policies'][policy]['prediction'] for name, m in models.items()}
        uncertainty[policy] = helper.bootstrap(y, people, decisions, sorted(pairs))
        changes[policy] = {f'{new}_minus_{ref}': helper.paired_changes(y, decisions[ref], decisions[new], people, ids)
                           for new, ref in sorted(pairs)}
    for name, m in models.items():
        payload[name] = {policy: {k: v for k, v in row.items() if k != 'prediction'} for policy, row in m['policies'].items()}
    screen = {}
    for policy in ('ba', 'recall_near_ba'):
        screen[policy] = {}
        for arm in models:
            if not arm.startswith(('A_', 'B_')) or 'EEG' not in arm or 'SHUFFLED' in arm:
                continue
            metric = lambda name: models[name]['policies'][policy]['metrics']
            m = metric(arm)
            base = 'A_HARD' if arm.startswith('A_') else ('F_MEAN' if arm.endswith('_FUSED') else 'C_weighted')
            r = metric(base)
            absolute = m['person_ba'] >= .65 and m['person_fpr'] <= .45 and m['pooled']['fn'] <= 18
            matched = ((m['person_ba'] >= r['person_ba'] + .02 - 1e-12 and m['pooled']['fn'] <= r['pooled']['fn'])
                       or (m['pooled']['fn'] <= r['pooled']['fn'] - 3 and m['person_ba'] >= r['person_ba'] - 1e-12))
            suffix = '_FUSED' if arm.endswith('_FUSED') else ''
            controls = ['A_SMOOTH30' if arm.startswith('A_') else 'B_SMOOTH30' + suffix,
                        arm.removesuffix('_FUSED') + '_SHUFFLED' + suffix]
            specific = all(c in models and m['person_ba'] >= metric(c)['person_ba'] - 1e-12
                           and m['pooled']['fn'] <= metric(c)['pooled']['fn'] for c in controls)
            pvt_comparison = None
            if 'PVT' in arm:
                pvt = metric('B_PVT4' + suffix)
                pvt_comparison = dict(reference='B_PVT4' + suffix,
                                      delta_person_ba=m['person_ba'] - pvt['person_ba'],
                                      delta_fn=m['pooled']['fn'] - pvt['pooled']['fn'],
                                      note='Required comparison, not an added post-result screening gate.')
            screen[policy][arm] = dict(absolute=absolute, matched_improvement=matched, EEG_specificity=specific,
                                      matched_reference=base, controls=controls,
                                      incremental_PVT_comparison=pvt_comparison,
                                      pass_screen=absolute and matched and specific)
    auxiliary = {}
    for _, report_path in sources:
        auxiliary.update(read_json(report_path).get('heldout_auxiliary_error', {}))
    result = dict(status='passed_independent_metric_and_threshold_audit',
                  cohort=dict(n=248, positives=51, negatives=197, people=13, sessions=29),
                  n_arms=len(models), n_operating_points=len(models) * 2,
                  threshold_checks=threshold_checks, nested_teacher_person_provenance_checks=sum(r['nested_person_checks'] for r in b_audits),
                  A_scopes_checked=sum(r['scopes'] for r in a_audits), evaluations=payload,
                  provenance_audits=dict(future_aux=a_audits, past_distill=b_audits), independent_screen=screen,
                  uncertainty=uncertainty, paired_changes=changes,
                  future_auxiliary_error=auxiliary, input_provenance=provenance,
                  real_external_predictions_scored=0,
                  limitation='All13 people repeatedly exposed in development. Confidence intervals are conditional on frozen predictions and do not include adaptive model selection. No claim of independent confirmation.',
                  source_sha256={str(helper_path): sha(helper_path), str(Path(__file__)): sha(Path(__file__))})
    HERE.mkdir(exist_ok=True)
    (HERE / args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k in ('status', 'n_arms', 'n_operating_points', 'threshold_checks', 'nested_teacher_person_provenance_checks', 'A_scopes_checked')}, indent=2))


if __name__ == '__main__':
    main()
