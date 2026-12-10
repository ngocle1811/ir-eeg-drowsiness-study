"""Read the downloaded Kaggle V3 report without retraining any model."""
import csv
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
with ZipFile(HERE / 'PHONG_RESULTS_V2.zip') as archive:
    read_json = lambda name: json.loads(archive.read(name))
    metrics = read_json('study_metrics.json')
    comparisons = read_json('study_comparisons.json')
    predictions = list(csv.DictReader(io.StringIO(archive.read('study_predictions.csv').decode())))
    notes = read_json('neural_convergence.json')
    baseline = {r['key']: r for r in predictions if r['branch'] == 'dynamic__none'}
    changes = []
    for row in predictions:
        if not row['branch'].startswith('dynamic__'):
            continue
        before = baseline[row['key']]
        if row['pred'] != before['pred']:
            changes.append(dict(branch=row['branch'], session=row['key'], kss=int(row['kss']),
                                probability_before=float(before['p_high']),
                                probability_after=float(row['p_high']),
                                now_correct=row['correct'] == 'True'))
    convergence = []
    for branch in sorted({r['branch'] for r in notes}):
        branch_notes = [r for r in notes if r['branch'] == branch]
        final = []
        for subject in range(1, 15):
            fold = read_json(f'study_folds/{branch}_{subject}.json')
            # study.py appends three final fits after all inner selection fits.
            final.extend(fold['neural_fit_notes'][-3:])
        convergence.append(dict(branch=branch, all_fits=len(branch_notes),
                                all_not_converged=sum(not r['success'] for r in branch_notes),
                                final_fits=len(final),
                                final_not_converged=sum(not r['success'] for r in final),
                                failure_messages=dict(Counter(r['message'] for r in branch_notes if not r['success']))))
    output = dict(source_version=3, script_version_id=377941390,
                  metrics=metrics, comparisons=comparisons,
                  dynamic_prediction_changes=changes, convergence=convergence,
                  replication_configs=read_json('selected_configs.json'))
    (HERE / 'analysis.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    for name in ['study_metrics.json', 'study_comparisons.json', 'study_predictions.csv',
                 'neural_convergence.json', 'selected_configs.json', 'KET_QUA.txt', 'NGHIEN_CUU.txt']:
        (HERE / name).write_bytes(archive.read(name))
print(json.dumps(dict(predictions=len(predictions), branches=len(metrics), convergence=convergence), indent=2))
