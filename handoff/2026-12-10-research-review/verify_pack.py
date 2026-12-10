"""Read-only verification of a published review snapshot; no experiment execution."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import warnings

HERE = Path('handoff/2026-12-10-research-review')
FORBIDDEN = {'.mp4', '.avi', '.mov', '.edf', '.mat', '.zip', '.7z', '.npy', '.npz',
             '.pt', '.pth', '.onnx', '.joblib', '.sqlite', '.sqlite3', '.db', '.pem', '.key'}
SECRET_PATTERNS = {
    'github_token': re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
    'github_fine_grained_token': re.compile(r'\bgithub_pat_[A-Za-z0-9_]{30,}\b'),
    'openai_token': re.compile(r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{35,}\b'),
    'aws_access_id': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify(root):
    manifest = read(root / HERE / 'MANIFEST.json')
    errors, warnings_found = [], []
    counts = dict(files=0, bytes=0, python_syntax=0, json_parse=0, local_links=0,
                  metric_tables_checked=0, result_methods_checked=0)
    paths = set()
    for row in manifest['files']:
        name = row['path']
        p = root / name
        if name in paths:
            errors.append(f'Duplicate path: {name}')
        paths.add(name)
        if not p.resolve().is_relative_to(root) or not p.is_file():
            errors.append(f'Missing/unsafe path: {name}')
            continue
        data = p.read_bytes()
        counts['files'] += 1
        counts['bytes'] += len(data)
        if hashlib.sha256(data).hexdigest() != row['sha256'] or len(data) != row['bytes']:
            errors.append(f'Hash or size mismatch: {name}')
        if p.suffix.lower() in FORBIDDEN or p.name in {'kaggle.json', '.env'}:
            errors.append(f'Forbidden publication type: {name}')
        if len(data) > 5_000_000:
            errors.append(f'Oversize: {name}')
        try:
            text = data.decode('utf-8-sig')
        except UnicodeDecodeError:
            if p.suffix.lower() != '.png':
                errors.append(f'Unexpected binary: {name}')
            continue
        if p.suffix == '.py':
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', SyntaxWarning)
                    ast.parse(text, filename=name)
                counts['python_syntax'] += 1
            except SyntaxError as e: errors.append(f'Python syntax: {name}:{e.lineno}')
        if p.suffix == '.json':
            try:
                json.loads(text)
                counts['json_parse'] += 1
            except ValueError:
                errors.append(f'JSON parse: {name}')
        for label, pattern in SECRET_PATTERNS.items():
            for m in pattern.finditer(text):
                line = text.count('\n', 0, m.start()) + 1
                errors.append(f'Secret pattern {label}: {name}:{line} (value withheld)')

    docs = [root / 'README.md'] + sorted((root / HERE).glob('*.md'))
    for p in docs:
        for link in re.findall(r'\]\(([^)]+)\)', p.read_text(encoding='utf-8-sig')):
            if link.startswith(('https://', 'http://', 'mailto:', '#')):
                continue
            path = link.split('#', 1)[0]
            if not path:
                continue
            counts['local_links'] += 1
            if not (p.parent / path).exists():
                errors.append(f'Broken review link: {p.relative_to(root)} -> {path}')

    out = root / 'ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01'
    result = read(out / 'main/results.json')['methods']
    expected = {
        'CAM36_LR': (24, 30, 5), 'TRUE_EEG_LR_0.25': (26, 34, 5),
        'TRUE_EOG_LR_0.25': (23, 37, 4), 'TRUE_PVT_LR_0.25': (24, 33, 5),
        'TRUE_KSS_LR_0.25': (24, 31, 5),
    }
    for name, values in expected.items():
        m = result[name]
        actual = (m['all']['tp'], m['all']['fp'], m['new_slow']['tp'])
        if actual != values or m['all']['n'] != 217 or m['all']['people'] != 13:
            errors.append(f'Method summary mismatch: {name}')
    checked = 0
    for group in ['main', 'label400', 'label500', 'median450', 'strict_sync',
                  'stable_train', 'expanded', 'shuffle_seeds', 'eeg_history']:
        d = read(out / group / 'results.json')
        counts['metric_tables_checked'] += 1
        for name, views in d['methods'].items():
            m = views['all']
            positive, negative = m['tp'] + m['fn'], m['tn'] + m['fp']
            if positive + negative != m['n']:
                errors.append(f'Confusion counts mismatch: {group}/{name}')
            if positive and negative:
                ba = .5 * (m['tp'] / positive + m['tn'] / negative)
                if abs(ba - m['ba']) > 1e-10:
                    errors.append(f'BA arithmetic mismatch: {group}/{name}')
            checked += 1
    counts['result_methods_checked'] = checked
    historical = read(out / 'final_verification.json')
    if checked != historical['method_cohort_combinations']:
        errors.append('Method count differs from historical verification')
    for name, expected_hash in historical['code_hashes'].items():
        frozen = out / 'code_snapshot' / name
        if not frozen.is_file() or hashlib.sha256(frozen.read_bytes()).hexdigest() != expected_hash:
            errors.append(f'Frozen diagnosis source mismatch: {name}')
        current = root / 'ir_eeg_poc/tools/forecast36_diagnosis' / name
        if current.is_file() and hashlib.sha256(current.read_bytes()).hexdigest() != expected_hash:
            warnings_found.append(f'Current source differs from frozen diagnosis: {name}')

    return dict(passed=not errors, **counts, base_commit=manifest['base_commit'],
        snapshot_captured_at=manifest['captured_at'], errors=errors, warnings=warnings_found,
        metric_check_scope='Arithmetic and reported count consistency only; no prediction regeneration or AUC recomputation.',
        secret_scan_scope='Common token/private-key patterns in selected text only; not a guarantee of detecting every secret.',
        new_model_training=False, independent_research_review=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = verify(args.root.resolve())
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered)
    sys.exit(0 if result['passed'] else 1)
