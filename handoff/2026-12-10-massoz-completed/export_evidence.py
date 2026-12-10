"""Export saved predictions and provenance. Never fit, relabel, or select a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = ('main', 'label400', 'label500', 'median450', 'strict_sync',
          'stable_train', 'expanded', 'shuffle_seeds', 'eeg_history')
DIAG = Path('ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01')
RUN = Path('ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1')
FIELDS = ['sample_id', 'person', 'session', 't', 'y', 'current_y', 'eligible',
          'strict_sync', 'stable_label', 'method', 'score', 'threshold', 'strict_threshold']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def table(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(root):
    out = HERE / 'evidence'
    out.mkdir(exist_ok=True)
    manifest = []
    for group in (*GROUPS, 'massoz215'):
        folder = root / (RUN if group == 'massoz215' else DIAG / group)
        source = folder / 'predictions.npz'
        d = dict(np.load(source, allow_pickle=False))
        methods = sorted(k[:-2] for k in d if k.endswith('_p'))
        n = len(d['y'])
        rows = []
        for method in methods:
            for i in range(n):
                eligible = bool(d.get('eligible', np.ones(n, bool))[i])
                score, cut = float(d[method+'_p'][i]), float(d[method+'_threshold'][i])
                if eligible and (not np.isfinite(score) or np.isnan(cut)):
                    raise ValueError((group, method, i, 'Missing eligible prediction'))
                row = dict(sample_id=str(d['sample_ids'][i]), person=int(d['subjects'][i]),
                    session=str(d['keys'][i]), t=int(d['t'][i]), y=int(d['y'][i]),
                    current_y=int(d['current_y'][i]), eligible=int(eligible),
                    strict_sync=int(d['strict_sync'][i]) if 'strict_sync' in d else '',
                    stable_label=int(d['label_loo_stable'][i]) if 'label_loo_stable' in d else '',
                    method=method, score=repr(score) if eligible else '',
                    threshold=repr(cut) if eligible else '', strict_threshold='')
                if eligible and method+'_strict_threshold' in d:
                    row['strict_threshold'] = repr(float(d[method+'_strict_threshold'][i]))
                rows.append(row)
        destination = out / f'{group}_predictions.csv'
        table(destination, rows, FIELDS)
        manifest.append(dict(group=group, source=source.relative_to(root).as_posix(),
            source_sha256=sha(source), export=destination.name, export_sha256=sha(destination),
            samples=n, methods=len(methods), rows=len(rows),
            eligible_samples=int(d.get('eligible', np.ones(n, bool)).sum())))

    run = root / RUN
    completion, verification = read(run/'training_completion.json'), read(run/'final_verification.json')
    if completion['state'] != 'completed' or not verification['passed']:
        raise ValueError('Cannot publish an incomplete comparison')
    provenance = []
    timing = []
    for person in completion['people']:
        previous = 0.
        for arm in completion['arms']:
            path = run/'folds'/f'{arm}_{person}.json'
            item = read(path)
            if item['person'] != person or item['arm'] != arm:
                raise ValueError(path)
            duration = item['elapsed_s'] - previous
            previous = item['elapsed_s']
            timing.append(dict(person=person, method=arm, elapsed_seconds=duration,
                includes='three inner fits and final fit; elapsed, not CPU process time'))
            checkpoint = path.with_suffix('.pt')
            provenance.append(dict(person=person, arm=arm,
                metadata_sha256=sha(path), predictions_sha256=sha(path.with_suffix('.npz')),
                checkpoint_sha256=sha(checkpoint) if checkpoint.exists() else None,
                protocol_sha256=item['protocol_sha256'],
                execution_group='original_pool' if person <= 5 else 'fresh_process_resume',
                execution_group_source='EXECUTION_NOTE.md; reconstructed after completion',
                provenance_recorded_at_training=False))
    table(out/'training_elapsed.csv', timing)
    timing_summary = {}
    for arm in completion['arms']:
        values = [r['elapsed_seconds'] for r in timing if r['method'] == arm]
        timing_summary[arm] = dict(folds=len(values), sum_elapsed_minutes=sum(values)/60,
            minimum_minutes=min(values)/60, median_minutes=statistics.median(values)/60,
            maximum_minutes=max(values)/60)
    dump(out/'training_elapsed_summary.json', dict(methods=timing_summary,
        scope='Sum of elapsed arm durations across concurrently executed people; not end-to-end wall time.',
        excludes=['eye image extraction', 'eye regressor training', 'human labels', 'preprocessing recovery'],
        hardware='Prior run: CPU, PyTorch 2.13.0+cpu, up to four people concurrently; no CUDA'))
    dump(out/'fold_provenance.json', dict(scope='Post-run inventory, not a contemporaneous execution attestation',
        locked_code_hashes=read(run/'preflight.json')['code_hashes'], folds=provenance))
    dump(out/'export_manifest.json', dict(exports=manifest, training_executed=False,
        included='Pseudonymous sample metadata and saved outer-person scores/thresholds only',
        excluded=['images', 'raw video', 'EEG', 'feature arrays', 'weights', 'inner predictions']))
    print(json.dumps(dict(exports=len(manifest), rows=sum(r['rows'] for r in manifest),
                         timing=timing_summary), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    export(parser.parse_args().root.resolve())
