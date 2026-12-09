"""Technical regression checks only: no external human evaluation or model fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from inference_runtime import metrics, predict_part
from export_reference import predict_part as exported_predict_part
from run_frozen import check_contract

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = json.loads((HERE / 'export_audit.json').read_text(encoding='utf-8'))
    data = dict(np.load(OUT / 'recall_ba_20261206_run02/context_dataset.npz', allow_pickle=False))
    before = {name: sha(HERE / (name + '.json')) for name in audit['models']}
    checks, details = [], {}
    with tempfile.TemporaryDirectory(prefix='run04_runtime_') as folder:
        work = Path(folder)
        # This directory contains no training code, raw data, or sibling runs.
        for name in ['run_frozen.py', 'inference_runtime.py', 'export_audit.json'] + [n + '.json' for n in before]:
            shutil.copy2(HERE / name, work / name)

        def cli(*args, ok=True):
            result = subprocess.run([sys.executable, '-X', 'utf8', str(work / 'run_frozen.py'), *map(str, args)],
                                    cwd=work, capture_output=True, text=True, encoding='utf-8')
            if (result.returncode == 0) != ok:
                raise AssertionError(result.stderr)

        for name in before:
            model = json.loads((work / (name + '.json')).read_text(encoding='utf-8'))
            xb, xc = data['Xbase'].copy(), data['Xcontext40'].copy()
            for part, x in [(model['logistic'], xb), (model['tree'], xc)]:
                np.testing.assert_array_equal(predict_part(part, x), exported_predict_part(part, x))
            tree_p = predict_part(model['tree'], xc)
            desired_p = 2 * model['threshold'] - tree_p
            i = int(np.flatnonzero((desired_p > .05) & (desired_p < .95))[0])
            part = model['logistic']
            z = (np.array(part['median']) - np.array(part['mean'])) / np.array(part['scale'])
            coef = np.array(part['coef'])
            j = int(np.argmax(np.abs(coef)))
            target_logit = np.log(desired_p[i] / (1 - desired_p[i]))
            z[j] += (target_logit - part['intercept'] - z @ coef) / coef[j]
            near = z * np.array(part['scale']) + np.array(part['mean'])
            near_low, near_high = near.copy(), near.copy()
            near_low[j] -= .001 * part['scale'][j] / coef[j]
            near_high[j] += .001 * part['scale'][j] / coef[j]
            base = np.vstack([near_low, near_high, xb[:6]])
            context = np.vstack([xc[i], xc[i], xc[:6]])
            probabilities = .5 * predict_part(model['logistic'], base) + .5 * predict_part(model['tree'], context)
            assert probabilities[0] < model['threshold'] < probabilities[1]
            assert max(abs(probabilities[:2] - model['threshold'])) < .001
            n = len(base)
            features = dict(sample_ids=np.array([f'TECHNICAL_{k}' for k in range(n)]),
                subjects=np.array(['fixture_A'] * 3 + ['fixture_B'] * (n - 3)),
                Xbase=base, Xcontext40=context,
                feature_names_base=np.array(model['feature_names_base']),
                feature_names_context=np.array(model['feature_names_context']),
                history_end_s=np.full(n, 120.), label_start_s=np.full(n, 120. + model['horizon_s']),
                label_end_s=np.full(n, 150. + model['horizon_s']), reference_end_s=np.full(n, 60.),
                valid=np.array([True] * (n - 1) + [False]))
            meta = dict(dataset_id='TECHNICAL_FIXTURE_NOT_PEOPLE', endpoint='mean_completed_future_pvt_rt_ms_ge450',
                reference='observed_first60s_not_assumed_alert', history_seconds=60,
                feature_contract='run02_context40_v1', participant_exposure_audit='Artificial runtime fixture, no new-person evaluation.')
            (work / 'manifest.json').write_text(json.dumps(meta), encoding='utf-8')
            np.savez(work / 'features.npz', **features)
            common = ['predict', '--model', name, '--manifest', work / 'manifest.json', '--features', work / 'features.npz']
            prediction_path = work / (name + '_pred.json')
            cli(*common, '--output', prediction_path)
            pred = json.loads(prediction_path.read_text(encoding='utf-8'))
            for k, r in enumerate(pred['rows']):
                if features['valid'][k]:
                    assert abs(r['score'] - probabilities[k]) < 2e-7
                    assert r['prediction'] == int(probabilities[k] >= model['threshold'])
                else:
                    assert r['prediction'] is None and r['score'] is None and not r['eligible']
            cli(*common, '--output', prediction_path, ok=False)
            permuted = dict(features)
            for xkey, nkey in [('Xbase', 'feature_names_base'), ('Xcontext40', 'feature_names_context')]:
                permuted[xkey] = features[xkey][:, ::-1]
                permuted[nkey] = features[nkey][::-1]
            np.savez(work / 'features.npz', **permuted)
            reordered_path = work / (name + '_reordered.json')
            cli(*common, '--output', reordered_path)
            assert json.loads(reordered_path.read_text(encoding='utf-8'))['rows'] == pred['rows']
            labels = {k: features[k][::-1] for k in ('sample_ids', 'subjects', 'label_start_s', 'label_end_s')}
            labels.update(n_completed_responses=np.full(n, 4), mean_future_rt_ms=np.array([500., 300.] * (n // 2))[::-1])
            for case in ('both_classes', 'positive_only', 'negative_only'):
                current = dict(labels)
                if case != 'both_classes':
                    current['mean_future_rt_ms'] = np.full(n, 500. if case == 'positive_only' else 300.)
                np.savez(work / 'labels.npz', **current)
                result_path = work / (name + '_' + case + '.json')
                cli('score', '--predictions', prediction_path, '--labels', work / 'labels.npz', '--output', result_path)
                result = json.loads(result_path.read_text(encoding='utf-8'))
                assert result['n_excluded'] == 1 and result['n_eligible'] == n - 1
                assert (result['metrics']['person_ba'] is None) == (case != 'both_classes')
                assert result['metrics']['pooled']['n'] == n - 1
            current = dict(labels, n_completed_responses=np.full(n, np.nan))
            np.savez(work / 'labels.npz', **current)
            cli('score', '--predictions', prediction_path, '--labels', work / 'labels.npz', '--output', work / 'invalid.json', ok=False)
            invalid_timing = dict(features, history_end_s=features['history_end_s'] + .0001)
            try:
                check_contract(meta, invalid_timing, model)
            except ValueError:
                pass
            else:
                raise AssertionError('A small future cutoff violation passed')
            details[name] = dict(score_offsets_near_threshold=(probabilities[:2] - model['threshold']).tolist(),
                                 frozen_hash_unchanged=True, export_runtime_exact_parity_rows=len(xb),
                                 standalone_cli_cases=9)
        checks.extend(['standalone_runtime_no_training_imports', 'all_three_model_hashes_unchanged',
            'exact_inference_parity_with_export', 'decisions_both_sides_of_frozen_threshold',
            'reordered_feature_columns', 'excluded_camera_not_negative', 'write_once_predictions',
            'reordered_label_rows', 'both_classes_and_each_single_class', 'invalid_response_count_rejected',
            'strict_timing_tolerance'])
    result = metrics(np.array([1, 1, 0, 1, 0, 0, 0]), np.array([1, 0, 0, 1, 1, 1, 0]), np.array(['A'] * 3 + ['B'] * 4))
    np.testing.assert_allclose(result['person_ba'], (.75 + 1 - 1/3) / 2, atol=1e-12, rtol=0)
    assert not np.isclose(result['person_ba'], result['pooled']['ba'])
    checks.append('person_weighting_independent_hand_calculation')
    assert before == {name: sha(HERE / (name + '.json')) for name in before}
    report = dict(status='passed', checks=checks, models=details, real_external_predictions_scored=0,
        new_model_fits=0, synthetic_scores_are_not_accuracy_results=True,
        source_sha256={p.name: sha(p) for p in [HERE / 'run_frozen.py', HERE / 'inference_runtime.py', Path(__file__)]})
    (HERE / 'runtime_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
