"""Recompute published metrics from CSV, using only Python's standard library."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
DIAG = Path('ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01')
RUN = Path('ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load(path):
    groups = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            for key in ('person', 't', 'y', 'current_y', 'eligible', 'strict_sync', 'stable_label'):
                row[key] = int(row[key]) if row[key] != '' else None
            for key in ('score', 'threshold', 'strict_threshold'):
                row[key] = float(row[key]) if row[key] != '' else None
            if row['eligible']:
                if not math.isfinite(row['score']) or math.isnan(row['threshold']):
                    raise ValueError('Missing eligible score or threshold')
                groups[row['method']].append(row)
    for rows in groups.values():
        if len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate sample within method')
    return dict(groups)


def auc(rows, rounding=None):
    pairs = defaultdict(lambda: [0, 0])
    for r in rows:
        score = r['score'] if rounding is None else round(r['score'], rounding)
        pairs[score][r['y']] += 1
    positive = sum(r['y'] for r in rows)
    negative = len(rows) - positive
    if not positive or not negative:
        return None
    below = 0
    concordance = 0.
    for score in sorted(pairs):
        neg, pos = pairs[score]
        concordance += pos * (below + .5*neg)
        below += neg
    return concordance / (positive*negative)


def metrics(rows, threshold='threshold'):
    counts = dict(tp=0, fn=0, fp=0, tn=0)
    for r in rows:
        predicted = r['score'] >= r[threshold]
        name = ('tp' if predicted else 'fn') if r['y'] else ('fp' if predicted else 'tn')
        counts[name] += 1
    p, n = counts['tp']+counts['fn'], counts['fp']+counts['tn']
    recall, fpr = counts['tp']/p if p else None, counts['fp']/n if n else None
    people = sorted({r['person'] for r in rows})
    sens, spec, within = [], [], []
    for person in people:
        part = [r for r in rows if r['person'] == person]
        positive = [r for r in part if r['y']]
        negative = [r for r in part if not r['y']]
        if positive: sens.append(sum(r['score'] >= r[threshold] for r in positive)/len(positive))
        if negative: spec.append(sum(r['score'] < r[threshold] for r in negative)/len(negative))
        value = auc(part)
        if value is not None: within.append(value)
    return dict(n=len(rows), people=len(people), **counts, recall=recall, fpr=fpr,
        ba=(recall+1-fpr)/2 if p and n else None, auc=auc(rows),
        person_ba=(statistics.mean(sens)+statistics.mean(spec))/2 if sens and spec else None,
        within_person_auc=statistics.mean(within) if within else None,
        brier=statistics.mean((r['score']-r['y'])**2 for r in rows) if rows else None)


def compare(actual, expected, where, errors):
    for key, value in actual.items():
        if key not in expected: continue
        target = expected[key]
        if target == '': target = None
        if value is None or target is None:
            same = value is None and target is None
        else:
            same = math.isclose(value, float(target), rel_tol=1e-10, abs_tol=1e-10)
        if not same: errors.append(f'{where}/{key}: {value!r} != {target!r}')


def within_session(rows, rounding=None):
    values = [auc([r for r in rows if r['session'] == session], rounding)
              for session in sorted({r['session'] for r in rows})]
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def verify(root):
    errors, summaries = [], []
    entries = read(HERE/'evidence/export_manifest.json')['exports']
    methods_checked, subsets_checked = 0, 0
    for entry in entries:
        group = entry['group']
        methods = load(HERE/'evidence'/entry['export'])
        if len(methods) != entry['methods']: errors.append(f'{group}: method count')
        if group != 'massoz215':
            saved = read(root/DIAG/group/'results.json')['methods']
            if set(methods) != set(saved): errors.append(f'{group}: method names')
            for name, rows in methods.items():
                masks = dict(all=lambda r: True, new_slow=lambda r: r['current_y']==0 and r['y']==1,
                    persistent_slow=lambda r: r['current_y']==1 and r['y']==1,
                    recovery=lambda r: r['current_y']==1 and r['y']==0,
                    past_nonslow=lambda r: r['current_y']==0, t120=lambda r: r['t']==120,
                    stable_label=lambda r: r['stable_label']==1,
                    unstable_label=lambda r: r['stable_label']==0)
                for subset, mask in masks.items():
                    if subset in saved[name]:
                        compare(metrics([r for r in rows if mask(r)]), saved[name][subset],
                                f'{group}/{name}/{subset}', errors)
                        subsets_checked += 1
                for person, target in saved[name].get('by_person', {}).items():
                    compare(metrics([r for r in rows if r['person']==int(person)]), target,
                            f'{group}/{name}/person{person}', errors)
                methods_checked += 1
                if group in ('main', 'expanded'):
                    summaries.append(dict(group=group, method=name, **metrics(rows),
                        past_nonslow_auc=auc([r for r in rows if r['current_y']==0]),
                        within_session_auc=within_session(rows, 12),
                        new_slow_tp=sum(r['y']==1 and r['current_y']==0 and r['score']>=r['threshold'] for r in rows)))
        else:
            with (root/RUN/'results.csv').open(encoding='utf-8-sig') as f:
                saved = {r['method']:r for r in csv.DictReader(f)}
            with (root/RUN/'strict_sensitivity.csv').open(encoding='utf-8-sig') as f:
                strict_saved = {r['method']:r for r in csv.DictReader(f)}
            with (root/RUN/'within_session.csv').open(encoding='utf-8-sig') as f:
                within = {r['method']:r for r in csv.DictReader(f) if r['session']=='UNWEIGHTED_MEAN'}
            with (root/RUN/'transitions.csv').open(encoding='utf-8-sig') as f:
                transitions = {(r['method'],r['subset']):r for r in csv.DictReader(f)}
            for name, rows in methods.items():
                compare(metrics(rows), saved[name], f'{group}/{name}', errors)
                new = [r for r in rows if r['current_y']==0 and r['y']==1]
                compare(dict(new_slow_n=len(new),new_slow_tp=metrics(new)['tp']),saved[name],name,errors)
                compare(metrics([r for r in rows if r['strict_sync']], 'strict_threshold'),
                        strict_saved[name], f'{group}/{name}/strict',errors)
                compare({'auc':within_session(rows)},within[name],f'{group}/{name}/within_session',errors)
                for subset, part in [('past_nonslow',[r for r in rows if r['current_y']==0]),
                                     ('past_slow',[r for r in rows if r['current_y']==1]),
                                     ('first_anchor',[r for r in rows if r['t']==120])]:
                    compare(metrics(part),transitions[(name,subset)],f'{group}/{name}/{subset}',errors)
                    subsets_checked += 1
                methods_checked += 1
                summaries.append(dict(group=group, method=name, **metrics(rows),
                    past_nonslow_auc=auc([r for r in rows if r['current_y']==0]),
                    within_session_auc=within_session(rows),new_slow_tp=metrics(new)['tp']))
    return dict(passed=not errors, methods_checked=methods_checked, subsets_checked=subsets_checked,
                errors=errors, summaries=summaries, new_training=False,
                scope='CSV score/threshold replay; confusion counts, BA, AUC, Brier, person/session and past-state subsets. No refitting or feature regeneration.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parents[1])
    parser.add_argument('--output', type=Path)
    args=parser.parse_args()
    result=verify(args.root.resolve())
    if args.output: args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='summaries'},ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['passed'] else 1)
