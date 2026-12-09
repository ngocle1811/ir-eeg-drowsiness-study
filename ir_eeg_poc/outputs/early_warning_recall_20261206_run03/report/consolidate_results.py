"""Final frozen-prediction audit and whole-person uncertainty; zero model fits."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREV = ROOT.parent / 'recall_ba_20261206_run02'
POLICIES = ('ba', 'recall_near_ba')
SOURCES: set[Path] = set()


def read_json(p):
    SOURCES.add(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))


def read_npz(p):
    SOURCES.add(p)
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def metrics(y, pred, subjects):
    y, pred, subjects = map(np.asarray, (y, pred, subjects))
    assert set(np.unique(y)) <= {0, 1} and set(np.unique(pred)) <= {0, 1}
    def counts(a, b):
        return {name: int(np.sum((a == actual) & (b == decision)))
                for name, actual, decision in [('tp', 1, 1), ('fn', 1, 0), ('tn', 0, 0), ('fp', 0, 1)]}
    c = counts(y, pred)
    c.update(n=len(y), n_pos=c['tp'] + c['fn'], n_neg=c['tn'] + c['fp'])
    c['recall'] = c['tp'] / c['n_pos'] if c['n_pos'] else None
    c['fpr'] = c['fp'] / c['n_neg'] if c['n_neg'] else None
    c['ba'] = (c['recall'] + 1 - c['fpr']) / 2 if c['n_pos'] and c['n_neg'] else None
    people = []
    for person in np.unique(subjects):
        mask = subjects == person
        row = counts(y[mask], pred[mask])
        row.update(subject=int(person), n=int(mask.sum()), n_pos=row['tp'] + row['fn'], n_neg=row['tn'] + row['fp'])
        row['recall'] = row['tp'] / row['n_pos'] if row['n_pos'] else None
        row['fpr'] = row['fp'] / row['n_neg'] if row['n_neg'] else None
        people.append(row)
    recalls = [p['recall'] for p in people if p['recall'] is not None]
    fprs = [p['fpr'] for p in people if p['fpr'] is not None]
    recall, fpr = float(np.mean(recalls)), float(np.mean(fprs))
    return dict(pooled=c, person_recall=recall, person_fpr=fpr,
                person_ba=(recall + 1 - fpr) / 2, per_person=people,
                recall_people=len(recalls), fpr_people=len(fprs))


def compare_reported(actual, reported):
    reported = reported.get('metrics', reported)
    for k in ('person_recall', 'person_fpr', 'person_ba'):
        np.testing.assert_allclose(actual[k], reported[k], atol=1e-12, rtol=0)
    for k in ('tp', 'fn', 'tn', 'fp'):
        assert actual['pooled'][k] == reported['pooled'][k], (k, actual, reported)
    if 'ba' in reported['pooled']:
        np.testing.assert_allclose(actual['pooled']['ba'], reported['pooled']['ba'], atol=1e-12, rtol=0)


def independent_threshold(y, score, subjects, policy):
    """Exhaustive decisions, independent of the optimized production selector."""
    ts = np.append(np.unique(score), np.nextafter(max(score), np.inf))
    decisions = score[None, :] >= ts[:, None]
    rates = {}
    for label in (0, 1):
        values = []
        for s in np.unique(subjects[y == label]):
            mask = (subjects == s) & (y == label)
            values.append(decisions[:, mask].mean(axis=1))
        rates[label] = np.mean(values, axis=0)
    recall, ba = rates[1], (rates[1] + 1 - rates[0]) / 2
    candidates = list(range(len(ts)))
    if policy == 'recall_near_ba':
        candidates = [i for i in candidates if ba[i] >= max(ba) - .02 - 1e-12]
        order = lambda i: (-round(float(recall[i]), 12), -round(float(ba[i]), 12), ts[i])
    else:
        order = lambda i: (-round(float(ba[i]), 12), -round(float(recall[i]), 12), ts[i])
    return float(ts[min(candidates, key=order)])


def independent_rank(reference, values):
    return ((reference[None, :] < values[:, None]).sum(axis=1)
            + .5 * (reference[None, :] == values[:, None]).sum(axis=1)) / len(reference)


def paired_changes(y, before, after, subjects, ids):
    masks = {
        'recovered_misses': (y == 1) & (before == 0) & (after == 1),
        'new_misses': (y == 1) & (before == 1) & (after == 0),
        'removed_false_alarms': (y == 0) & (before == 1) & (after == 0),
        'new_false_alarms': (y == 0) & (before == 0) & (after == 1),
    }
    return {k: {'n': int(mask.sum()), 'sample_ids': ids[mask].tolist(),
                'by_person': {str(int(s)): int(np.sum(mask & (subjects == s))) for s in np.unique(subjects[mask])}}
            for k, mask in masks.items()}


def bootstrap(y, subjects, predictions, contrasts):
    """Resample 13 complete people with multiplicity, pairing both decisions."""
    people = np.unique(subjects)
    draws = np.random.default_rng(2026).integers(0, len(people), size=(2000, len(people)))
    summaries, observations = {}, {}
    for name, prediction in predictions.items():
        observed = metrics(y, prediction, subjects)
        rows = observed['per_person']
        counts = np.array([[r[k] for k in ('tp', 'fn', 'tn', 'fp')] for r in rows], float)
        sampled = counts[draws].sum(axis=1)
        tp, fn, tn, fp = sampled.T
        recall = np.array([np.nan if r['recall'] is None else r['recall'] for r in rows])
        fpr = np.array([np.nan if r['fpr'] is None else r['fpr'] for r in rows])
        person_recall = np.nanmean(recall[draws], axis=1)
        person_fpr = np.nanmean(fpr[draws], axis=1)
        summaries[name] = dict(person_recall=person_recall, person_fpr=person_fpr,
                               person_ba=(person_recall + 1 - person_fpr) / 2,
                               pooled_recall=tp / (tp + fn), pooled_fpr=fp / (fp + tn),
                               pooled_ba=(tp / (tp + fn) + tn / (tn + fp)) / 2, fn=fn, fp=fp)
        observations[name] = dict(person_recall=observed['person_recall'], person_fpr=observed['person_fpr'],
                                  person_ba=observed['person_ba'], pooled_recall=observed['pooled']['recall'],
                                  pooled_fpr=observed['pooled']['fpr'], pooled_ba=observed['pooled']['ba'],
                                  fn=observed['pooled']['fn'], fp=observed['pooled']['fp'])
        # Validate duplicate-person weighting using explicitly relabelled copies.
        for draw_index in (0, 1, 2):
            idx = np.concatenate([np.flatnonzero(subjects == people[p]) for p in draws[draw_index]])
            relabel = np.concatenate([np.full(np.sum(subjects == people[p]), i) for i, p in enumerate(draws[draw_index])])
            reference = metrics(y[idx], prediction[idx], relabel)
            np.testing.assert_allclose(reference['person_ba'], summaries[name]['person_ba'][draw_index], atol=1e-12)
    result = {}
    for a, b in contrasts:
        delta = {}
        for metric in summaries[a]:
            values = summaries[a][metric] - summaries[b][metric]
            valid = values[np.isfinite(values)]
            delta[metric] = dict(delta=float(observations[a][metric] - observations[b][metric]),
                                 ci95=np.quantile(valid, [.025, .975]).tolist(), valid_draws=len(valid))
        result[a + '_minus_' + b] = delta
    return dict(unit='whole participant', draws=2000, seed=2026,
                method='Paired percentile bootstrap; duplicates retain multiplicity; missing-class rates excluded per class.',
                conditional_on_frozen_development_predictions=True,
                excludes_training_threshold_selection_adaptive_search_and_coverage_selection_uncertainty=True,
                contrasts=result)


def main():
    old = read_npz(PREV / 'followup_scores.npz')
    old_results = read_json(PREV / 'all_results_summary.json')
    rank = read_npz(ROOT / 'policy/rank_fusion_scores.npz')
    lapse = read_npz(ROOT / 'lapse/scores.npz')
    boost = read_npz(ROOT / 'boost/scores.npz')
    regression = read_npz(ROOT / 'regression/scores.npz')
    timing = read_npz(ROOT / 'timing/scores.npz')
    fixed = read_npz(ROOT / 'policy/fixed_warning_scores.npz')
    joint = read_npz(ROOT / 'policy/warning_scores.npz')
    rank_results = read_json(ROOT / 'policy/rank_fusion_results.json')
    lapse_results = read_json(ROOT / 'lapse/results.json')
    boost_results = read_json(ROOT / 'boost/results.json')
    regression_results = read_json(ROOT / 'regression/results.json')
    timing_results = read_json(ROOT / 'timing/results.json')
    transition = read_json(ROOT / 'policy/transition_review.json')
    verification = read_json(ROOT / 'verification/verification_warning.json')
    assert verification['status'] == 'passed'
    assert read_json(ROOT / 'lapse/verification.json')['status'] == 'PASS'
    assert transition['status'] == 'PASS'
    for data in (rank, lapse, boost, regression):
        for k in ('y', 'subjects', 'sample_ids', 'outer_fold'):
            np.testing.assert_array_equal(old[k], data[k])
    for k in ('y', 'subjects', 'sample_ids'):
        np.testing.assert_array_equal(timing[k], fixed[k])
        np.testing.assert_array_equal(timing[k], joint[k])
    y, s, ids = old['y'], old['subjects'], old['sample_ids']
    for j, fold in enumerate(rank['fold_ids']):
        test = old['outer_fold'] == fold
        dev = ~test
        assert len(np.unique(s[test])) == 1 and not set(s[test]) & set(s[dev])
        assert np.isnan(old['F_MEAN_inner_probability'][j, test]).all()
        assert np.isnan(lapse['inner_score'][j, test]).all()
        a, b = old['F_MEAN_inner_probability'][j, dev], lapse['inner_score'][j, dev]
        inner = .5 * independent_rank(a, a) + .5 * independent_rank(b, b)
        outer = .5 * independent_rank(a, old['F_MEAN_probability'][test]) + .5 * independent_rank(b, lapse['outer_score'][test])
        np.testing.assert_array_equal(inner, rank['inner_score'][j, dev])
        np.testing.assert_array_equal(outer, rank['outer_score'][test])
        for policy in POLICIES:
            threshold = independent_threshold(y[dev], inner, s[dev], policy)
            np.testing.assert_array_equal(rank[policy + '_threshold'][test], np.full(test.sum(), threshold))
            np.testing.assert_array_equal(rank[policy + '_prediction'][test], (outer >= threshold).astype(int))
    np.testing.assert_allclose(boost['F_BOOST_probability'], .5 * boost['C_weighted_probability'] + .5 * boost['C_boost_probability'], atol=0, rtol=0)
    original_metrics = dict(old_results['metrics'])
    predictions = {'F_MEAN_ba': old['F_MEAN_ba_prediction']}
    for name, data, results in [('C_tree_future_rt', regression, regression_results), ('C_lapse_fraction', lapse, lapse_results), ('F_RANK', rank, rank_results)]:
        for policy in POLICIES:
            key = name + '_' + policy
            predictions[key] = data[policy + '_prediction']
            original_metrics[key] = metrics(y, predictions[key], s)
            compare_reported(original_metrics[key], results['evaluations'][policy])
    for name in ('C_boost', 'F_BOOST'):
        for policy in POLICIES:
            key = name + '_' + policy
            predictions[key] = boost[key + '_prediction']
            original_metrics[key] = metrics(y, predictions[key], s)
            compare_reported(original_metrics[key], boost_results['evaluations'][name][policy])
    compare_reported(metrics(y, predictions['F_MEAN_ba'], s), original_metrics['F_MEAN_ba'])
    # Existing regression and timing uncertainty is reused verbatim.
    learner_contrasts = [(name + '_' + policy, 'F_MEAN_ba') for name in ('C_lapse_fraction', 'F_RANK', 'C_boost', 'F_BOOST') for policy in POLICIES]
    learner_uncertainty = bootstrap(y, s, predictions, learner_contrasts)
    ty, ts, tids = timing['y'], timing['subjects'], timing['sample_ids']
    timing_metrics, time_predictions = {}, {}
    for h in (30, 10, 0):
        for name in ('C_weighted', 'C_tree', 'F_MEAN'):
            for policy in POLICIES:
                key = f'H{h}_{name}_{policy}'
                time_predictions[key] = timing[key + '_prediction']
                timing_metrics[key] = metrics(ty, time_predictions[key], ts)
                compare_reported(timing_metrics[key], timing_results['evaluations'][str(h)][name][policy])
    time_predictions['FIXED_OR'] = fixed['prediction']
    timing_metrics['FIXED_OR'] = metrics(ty, fixed['prediction'], ts)
    compare_reported(timing_metrics['FIXED_OR'], read_json(ROOT / 'policy/fixed_warning_results.json')['metrics'])
    early = time_predictions['H30_F_MEAN_ba'].astype(bool)
    late = time_predictions['H10_F_MEAN_ba'].astype(bool)
    np.testing.assert_array_equal(fixed['prediction'], early | late)
    np.testing.assert_array_equal(fixed['first_warning_gap_s'], np.where(early, 30, np.where(late, 10, -1)))
    for policy in POLICIES:
        q = verification['results']['joint'][policy]
        timing_metrics['JOINT_' + policy] = {k: q[k] for k in ('fn', 'fp', 'tp', 'tn', 'person_ba', 'pooled_ba')}
    timing_uncertainty = bootstrap(ty, ts, time_predictions, [('FIXED_OR', 'H30_F_MEAN_ba'), ('FIXED_OR', 'H10_F_MEAN_ba')])
    groups_by_id = {x['sample_id']: x['group'] for x in transition['samples']}
    group = np.array([groups_by_id[str(i)] for i in tids])
    transition_results = {}
    for name in ('H30_F_MEAN_ba', 'H10_F_MEAN_ba', 'FIXED_OR'):
        pred = time_predictions[name]
        transition_results[name] = {g: {'n': int(np.sum(group == g)), 'positive': int(np.sum(ty[group == g])),
                                       'fn': int(np.sum((group == g) & (ty == 1) & (pred == 0))),
                                       'fp': int(np.sum((group == g) & (ty == 0) & (pred == 1)))} for g in np.unique(group)}
    original_rows = timing['original_row']
    np.testing.assert_array_equal(old['sample_ids'][original_rows], tids)
    excluded = np.ones(len(y), bool)
    excluded[original_rows] = False
    report = dict(
        status='complete', created_utc=datetime.now(timezone.utc).isoformat(), new_model_fits=0,
        original_cohort={'n': len(y), 'positive': int(y.sum()), 'negative': int((y == 0).sum()), 'people': len(np.unique(s)), 'metrics': original_metrics},
        paired_cohort={'n': len(ty), 'positive': int(ty.sum()), 'negative': int((ty == 0).sum()), 'people': len(np.unique(ts)), 'metrics': timing_metrics},
        new_learner_bootstrap=learner_uncertainty,
        reused_regression_bootstrap=regression_results['paired_participant_bootstrap'],
        reused_timing_bootstrap=timing_results['paired_participant_bootstrap'],
        fixed_warning_bootstrap=timing_uncertainty,
        warning_first_gap_counts=verification['results']['fixed_or']['first_gap_counts'],
        transition_original=transition['evaluations']['F_MEAN_ba']['groups'],
        transition_paired=transition_results,
        paired_changes_warning={name: paired_changes(ty, time_predictions[name], fixed['prediction'], ts, tids) for name in ('H30_F_MEAN_ba', 'H10_F_MEAN_ba')},
        paired_changes_learners={name: paired_changes(y, predictions['F_MEAN_ba'], predictions[name], s, ids) for name, _ in learner_contrasts},
        coverage={'original_n': len(y), 'common_n': len(ty), 'excluded_n': int(excluded.sum()), 'excluded_positive': int(y[excluded].sum()),
                  'original_F_MEAN_correct_excluded_positive': int(np.sum(excluded & (y == 1) & (predictions['F_MEAN_ba'] == 1))),
                  'original_frozen_model_restricted_to_common': metrics(ty, old['F_MEAN_ba_prediction'][original_rows], ts),
                  'eligible_by_horizon': timing_results['eligible_by_horizon'],
                  'note': 'Common coverage selected retrospectively; later coverage is not known at early-warning time.'},
        verification={'rank_rows_and_person_folds_exact': True, 'rank_maps_recomputed_without_outer_labels_or_distribution': True,
                      'rank_inner_only_thresholds_replayed': 26, 'new_learner_summaries_recomputed': 10, 'timing_model_summaries_recomputed': 18,
                      'fixed_rule_replayed': True, 'bootstrap_duplicate_person_multiplicity_checked': True,
                      'agent_warning_verification': 'passed', 'agent_lapse_verification': 'PASS', 'agent_transition_and_regression_verification': 'PASS'},
        limitations=['Adaptive development on reused DROZY people; no external confirmation.',
                     'PVT interval means are not sleep-onset times.', 'Nominal gaps only; output latency not measured.',
                     'All uncertainty conditional on frozen predictions; multiple-comparison selection not accounted for.',
                     'No single final deployment model or continuous real-time alarm has been exported.'])
    SOURCES.add(Path(__file__).resolve())
    report['sources_sha256'] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCES)}
    (HERE / 'final_analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'verification': report['verification'], 'fixed_warning_uncertainty': timing_uncertainty['contrasts'],
                      'transition_paired': transition_results,
                      'lapse_vs_baseline': learner_uncertainty['contrasts']['C_lapse_fraction_ba_minus_F_MEAN_ba']['person_ba'],
                      'new_warnings_by_person': report['paired_changes_warning']['H30_F_MEAN_ba']['recovered_misses']['by_person']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
