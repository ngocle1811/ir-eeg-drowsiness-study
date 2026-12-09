"""Compare Route A to unmodified V2 study.fold and replay Kaggle's saved C.

Read all study inputs and outputs in place. Save REFERENCE_AUDIT.json alongside
this script. Only V2's setup and result-writing callbacks are bypassed.
"""
import argparse
import csv
import importlib
import json
import platform
import sys
from pathlib import Path
from zipfile import ZipFile

import route_a as route

SIGNALS = ('none', 'smooth', 'camera', 'pvt', 'eeg', 'both')
TOLERANCE = 1e-12


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_table(path, keys):
    with path.open(encoding='utf-8', newline='') as handle:
        return {tuple(row[k] for k in keys): row for row in csv.DictReader(handle)}


def import_study(source):
    sys.path.insert(0, str(source))
    importlib.import_module('legacy_runner')  # Registers original/ as an import location.
    importlib.import_module('runtime').install_train()
    study = importlib.import_module('study')
    if Path(study.__file__).resolve() != source / 'study.py':
        raise RuntimeError('Unexpected study.py imported')
    study.init = lambda path: None  # Bags are injected after Route A provenance validation.
    study.r.dump = lambda path, result: None  # Reference fold stays in memory.
    return study


def compare(study, archive, bags, route_out):
    trace = {r['outer_subject']: r for r in read_json(route_out / 'selection_trace.json')}
    selected = read_table(route_out / 'selected_configs.csv', ('analysis', 'outer_subject'))
    predictions = read_table(route_out / 'predictions.csv', ('analysis', 'index'))
    rows = []
    for signal in SIGNALS:
        beta = 0. if signal in ('none', 'smooth') else .5
        protocol = 'fixed__' + route.protocol_key(route.config(4, signal, beta))
        for subject in route.subject_ids(bags, range(len(bags))):
            name = 'dynamic__' + signal
            old = json.loads(archive.read(f'study_folds/{name}_{subject}.json'))
            local = study.fold((None, '.', name, subject))
            train, test, inner = route.split_outer(bags, subject)
            expected = trace[subject]
            if list(test) != expected['outer_test_indices'] or any(
                list(tt) != split['student_train_indices'] or list(vv) != split['validation_indices']
                for (tt, vv), split in zip(inner, expected['inner_splits'], strict=True)
            ):
                raise RuntimeError(f'Route A split mismatch for subject {subject}')
            expected_config = selected[protocol, str(subject)]
            route_scores = [row['score'] for row in expected['candidates']
                            if route.protocol_key(row['config']) == route.protocol_key(route.config(4, signal, beta))]
            if len(route_scores) != len(study.C_GRID):
                raise RuntimeError(f'Missing C candidates for {protocol} / {subject}')
            old_c_model = study.fit(train, 'dynamic', signal, old['C'])
            if set(old['predictions']) != set(local['predictions']) or set(local['predictions']) != {
                str(i) for i in test
            }:
                raise RuntimeError(f'Reference prediction indices differ for {name} / {subject}')
            sessions = []
            for i in test:
                fixed = predictions[protocol, str(i)]
                sessions.append(dict(
                    index=i, session=int(bags[i]['test']), y=int(bags[i]['y']),
                    route_a=[float(fixed['p_low']), float(fixed['p_high'])],
                    local_study=local['predictions'][str(i)],
                    kaggle_saved=old['predictions'][str(i)],
                    replay_using_kaggle_C=study.predict(old_c_model, i).tolist(),
                ))
            rows.append(dict(signal=signal, outer_subject=subject, route_a_C=float(expected_config['C']),
                             local_study_C=local['C'], kaggle_C=old['C'], route_a_inner_scores=route_scores,
                             local_study_inner_scores=local['inner_scores'], kaggle_inner_scores=old['inner_scores'],
                             predictions=sessions))
    return rows


def max_difference(left, right):
    return max(abs(x-y) for x, y in zip(left, right, strict=True))


def summarize(folds):
    sessions = [p for f in folds for p in f['predictions']]
    return dict(
        folds_checked=len(folds),
        sessions_checked=len(sessions),
        local_study_C_differences=sum(f['route_a_C'] != f['local_study_C'] for f in folds),
        local_study_inner_score_max_difference=max(
            max_difference(f['route_a_inner_scores'], f['local_study_inner_scores']) for f in folds),
        local_study_probability_max_difference=max(max_difference(p['route_a'], p['local_study']) for p in sessions),
        kaggle_C_differences=sum(f['route_a_C'] != f['kaggle_C'] for f in folds),
        kaggle_inner_score_differences=sum(
            max_difference(f['route_a_inner_scores'], f['kaggle_inner_scores']) > TOLERANCE for f in folds),
        replay_using_kaggle_C_probability_max_difference=max(
            max_difference(p['kaggle_saved'], p['replay_using_kaggle_C']) for p in sessions),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bags', type=Path, required=True)
    parser.add_argument('--source-v2', type=Path, required=True)
    parser.add_argument('--route-a-out', type=Path, required=True)
    parser.add_argument('--kaggle-zip', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_v2.resolve()
    api = route.source_api(source)
    bags, provenance = route.load_input(args.bags, api)
    identity = read_json(args.route_a_out / 'run_identity.json')
    complete = read_json(args.route_a_out / 'completion.json')
    if (not complete['complete'] or complete['signature'] != identity['signature']
            or route.digest(identity['identity']) != identity['signature']
            or identity['identity']['bags_sha256'] != provenance['bags_sha256']):
        raise RuntimeError('Expected a completed Route A run for the supplied bags')
    evaluation = read_json(args.bags.parent / 'evaluation_signature.json')
    study = import_study(source)
    study.B = bags
    with ZipFile(args.kaggle_zip) as archive:
        for name in ('evaluation_signature.json', 'study_signature.json'):
            if json.loads(archive.read(name)) != evaluation:
                raise RuntimeError(f'Kaggle signature mismatch: {name}')
        if json.loads(archive.read('source_manifest.json')) != api.manifest:
            raise RuntimeError('Kaggle source manifest mismatch')
        historical_runtime = json.loads(archive.read('run_manifest.json'))
        folds = compare(study, archive, bags, args.route_a_out)
    summary = summarize(folds)
    passed = (
        summary['folds_checked'] == 84 and summary['sessions_checked'] == 216
        and summary['local_study_C_differences'] == 0
        and summary['local_study_inner_score_max_difference'] <= TOLERANCE
        and summary['local_study_probability_max_difference'] <= TOLERANCE
        and summary['replay_using_kaggle_C_probability_max_difference'] <= TOLERANCE
    )
    report = dict(
        schema_version=1, passed=passed, absolute_tolerance=TOLERANCE, summary=summary,
        by_signal={signal: summarize([f for f in folds if f['signal'] == signal]) for signal in SIGNALS},
        inputs=dict(evaluation_signature=evaluation, bags_sha256=provenance['bags_sha256'],
                    source_manifest_sha256=api.manifest_sha, v2_study_sha256=route.file_sha(source/'study.py'),
                    kaggle_zip_sha256=route.file_sha(args.kaggle_zip), route_a_run_signature=identity['signature'],
                    route_a_run_code_sha256=identity['identity']['implementation_sha256'],
                    route_a_audit_dependency_sha256=route.file_sha(route.__file__),
                    audit_script_sha256=route.file_sha(__file__),
                    route_a_trace_sha256=route.file_sha(args.route_a_out/'selection_trace.json'),
                    route_a_predictions_sha256=route.file_sha(args.route_a_out/'predictions.csv')),
        local_environment=dict(python=platform.python_version(), platform=platform.platform(),
                               numpy=route.np.__version__, scipy=route.scipy.__version__,
                               scikit_learn=route.sklearn.__version__),
        kaggle_environment=dict(python=historical_runtime['python'], packages=historical_runtime['packages']),
        folds=folds,
    )
    report_path = Path(__file__).resolve().with_name('REFERENCE_AUDIT.json')
    route.write_json(report_path, report)
    print(json.dumps(dict(report=str(report_path), passed=passed, **summary)))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
