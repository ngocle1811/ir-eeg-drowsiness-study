"""Download a bounded public eye-data pack; inspect data without running vendor code."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / 'data' / 'external' / 'public_eye_20261119'
REVISION = '2bafc985c46526fa0dfe3a93bb96fcee1d8d7ac4'
REPO = 'rezaghoddoosian/Early-Drowsiness-Detection'
MRL_PAGE = 'https://mrl.cs.vsb.cz/eyedataset.html'
MRL_ZIP = 'https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip'


def fetch_mrl() -> dict:
    target = PACK / 'mrl' / 'mrlEyes_2018_01.zip'
    total = 341866898
    if target.exists():
        if target.stat().st_size != total:
            raise ValueError('Existing MRL archive has wrong size')
    else:
        pieces = target.parent / 'download_parts'
        pieces.mkdir(parents=True, exist_ok=True)
        chunk_size = 4 * 1024 * 1024

        def piece(start: int) -> Path:
            end = min(start + chunk_size, total) - 1
            path = pieces / f'{start:012d}.part'
            if path.exists() and path.stat().st_size == end - start + 1:
                return path
            for attempt in range(3):
                try:
                    req = urllib.request.Request(MRL_ZIP, headers={
                        'User-Agent': 'Public-eye-research-pack/1.0', 'Range': f'bytes={start}-{end}'})
                    with urllib.request.urlopen(req, timeout=30) as response:
                        expected_range = f'bytes {start}-{end}/{total}'
                        if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                            raise ValueError('Server ignored or changed requested byte range')
                        payload = response.read(end - start + 2)
                    if len(payload) != end - start + 1:
                        raise ValueError('Incomplete range')
                    path.write_bytes(payload)
                    return path
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1)
            raise RuntimeError('Unreachable')

        starts = list(range(0, total, chunk_size))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(piece, starts))
        partial = target.with_suffix('.zip.partial')
        with partial.open('wb') as out:
            for path in paths:
                out.write(path.read_bytes())
        if partial.stat().st_size != total:
            raise ValueError('Assembled MRL size mismatch')
        partial.replace(target)
    return {'path': str(target.relative_to(ROOT)), 'url': MRL_ZIP,
            'bytes': total, 'sha256': sha256(target)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, target: Path, expected_size: int | None = None) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if expected_size is not None and target.stat().st_size != expected_size:
            raise ValueError(f'Existing size mismatch; preserve and inspect: {target}')
    else:
        partial = target.with_suffix(target.suffix + '.partial')
        req = urllib.request.Request(url, headers={'User-Agent': 'Public-eye-research-pack/1.0'})
        with urllib.request.urlopen(req, timeout=45) as response, partial.open('wb') as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if expected_size is not None and partial.stat().st_size != expected_size:
            raise ValueError(f'Incomplete download: {partial}')
        partial.replace(target)
    return {'path': str(target.relative_to(ROOT)), 'url': url,
            'bytes': target.stat().st_size, 'sha256': sha256(target)}


def download() -> dict:
    PACK.mkdir(parents=True, exist_ok=True)
    tree_path = PACK / 'uta' / 'tree.json'
    tree_url = f'https://api.github.com/repos/{REPO}/git/trees/{REVISION}'
    records = [fetch(tree_url, tree_path)]
    tree = json.loads(tree_path.read_text(encoding='utf-8'))
    selected = [x for x in tree['tree'] if x['path'].endswith(('.npy', '.py'))
                or x['path'] in {'README.md', 'LICENSE'}]
    tasks = [(MRL_PAGE, PACK / 'mrl' / 'source_page.html', None),
             ('https://sites.google.com/view/utarldd/home', PACK / 'uta' / 'dataset_page.html', None)]
    for entry in selected:
        name = entry['path']
        if Path(name).name != name:
            raise ValueError(f'Unexpected vendor subpath: {name}')
        tasks.append((f'https://raw.githubusercontent.com/{REPO}/{REVISION}/{name}',
                      PACK / 'uta' / 'author_repo' / name, entry['size']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch_mrl), *[pool.submit(fetch, *task) for task in tasks]]
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records.append(record)
            print('Downloaded/verified:', record['path'], record['bytes'], flush=True)
    manifest = {'date': '2026-11-19', 'uta_revision': REVISION,
                'purpose': 'research; no vendor code executed; no training',
                'files': sorted(records, key=lambda x: x['path'])}
    (PACK / 'download_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def inspect_data() -> dict:
    audit: dict = {'uta': {}, 'mrl': {}, 'training_performed': False}
    repo_dir = PACK / 'uta' / 'author_repo'
    tree = json.loads((PACK / 'uta' / 'tree.json').read_text(encoding='utf-8'))
    git_checks = {}
    for entry in tree['tree']:
        path = repo_dir / entry['path']
        if path.is_file():
            payload = path.read_bytes()
            digest = hashlib.sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
            git_checks[path.name] = digest == entry['sha']
    if not git_checks or not all(git_checks.values()):
        raise ValueError('Vendor files disagree with pinned Git blob hashes')
    audit['vendor_git_blob_checks'] = git_checks
    for path in sorted(repo_dir.glob('*.npy')):
        data = np.load(path, allow_pickle=False, mmap_mode='r')
        item = {'shape': list(data.shape), 'dtype': str(data.dtype),
                'finite': bool(np.isfinite(data).all())}
        if 'Labels' in path.name:
            labels, counts = np.unique(data, return_counts=True)
            item['labels'] = {str(float(label)): int(count) for label, count in zip(labels, counts)}
        audit['uta'][path.name] = item

    def signatures(x, y):
        return collections.Counter(hashlib.sha256(
            np.ascontiguousarray(row, dtype='<f8').tobytes()
            + np.asarray(label, dtype='<f8').tobytes()).hexdigest()
            for row, label in zip(x, y))

    test_rows = {f: signatures(
        np.load(repo_dir / f'BlinksTest_30_Fold{f}.npy', allow_pickle=False),
        np.load(repo_dir / f'LabelsTest_30_Fold{f}.npy', allow_pickle=False)) for f in range(1, 6)}
    audit['uta_fold_consistency'] = []
    for fold in range(1, 6):
        x = np.load(repo_dir / f'Blinks_30_Fold{fold}.npy', allow_pickle=False)
        y = np.load(repo_dir / f'Labels_30_Fold{fold}.npy', allow_pickle=False)
        training = signatures(x, y)
        expected = sum((rows for f, rows in test_rows.items() if f != fold), collections.Counter())
        audit['uta_fold_consistency'].append({
            'fold': fold, 'ntrain': len(x), 'ntest': sum(test_rows[fold].values()),
            'ntrain_labels': len(y),
            'train_exact_overlap_own_test': sum((training & test_rows[fold]).values()),
            'missing_vs_other_test_folds': sum((expected - training).values()),
            'extra_vs_other_test_folds': sum((training - expected).values())})
    archive = PACK / 'mrl' / 'mrlEyes_2018_01.zip'
    counts: dict = {}
    rows = []
    with zipfile.ZipFile(archive) as source:
        error = source.testzip()
        if error:
            raise ValueError(f'Archive CRC failure: {error}')
        image_files = sorted(x for x in source.namelist() if x.lower().endswith('.png'))
        for name in image_files:
            fields = Path(name).stem.split('_')
            if len(fields) != 8 or fields[4] not in {'0', '1'}:
                raise ValueError(f'Unrecognised MRL filename: {name}')
            person, image, gender, glasses, state, reflection, light, sensor = fields
            counts.setdefault(person, {'open': 0, 'closed': 0})
            counts[person]['open' if state == '1' else 'closed'] += 1
            rows.append([name, person, image, gender, glasses, state, reflection, light, sensor])
        sample_indices = np.linspace(0, len(image_files) - 1, min(32, len(image_files)), dtype=int)
        dimensions = []
        for index in sample_indices:
            image = cv2.imdecode(np.frombuffer(source.read(image_files[index]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f'Cannot decode sample image: {image_files[index]}')
            dimensions.append(list(image.shape))
        audit['mrl'] = {'archive_crc_pass': True, 'image_count': len(image_files),
                        'subject_count': len(counts), 'subject_counts': counts,
                        'open': sum(x['open'] for x in counts.values()),
                        'closed': sum(x['closed'] for x in counts.values()),
                        'sample_images_decoded': len(dimensions),
                        'sample_dimensions': sorted(set(map(tuple, dimensions))),
                        'uncompressed_bytes': sum(x.file_size for x in source.infolist()),
                        'all_images_decoded': False}
    with (PACK / 'mrl' / 'image_index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['zip_member', 'subject', 'image_id', 'gender', 'glasses',
                         'eye_state_0_closed_1_open', 'reflection', 'light', 'sensor'])
        writer.writerows(rows)
    (PACK / 'data_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    return audit


def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if not args.audit_only:
        download()
    audit = inspect_data()
    print(json.dumps({'mrl_images': audit['mrl']['image_count'],
                      'mrl_subjects': audit['mrl']['subject_count'],
                      'uta_array_count': len(audit['uta']),
                      'vendor_git_blobs_verified': len(audit['vendor_git_blob_checks'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
