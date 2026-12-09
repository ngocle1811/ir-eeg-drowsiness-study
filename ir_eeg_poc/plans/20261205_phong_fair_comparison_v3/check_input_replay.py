"""Verify cached V3 inputs and replay already-selected V2 models, without new selection."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import io
import json
import pickle
import sys
import zipfile
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags', type=Path, required=True)
    ap.add_argument('--source-v2', type=Path, required=True)
    ap.add_argument('--reference-zip', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.source_v2))
    sys.path.insert(0, str(args.source_v2 / 'original'))
    import runtime
    runtime.install_train()
    import distill2 as d2
    import scipy
    import sklearn
    from sklearn.metrics import balanced_accuracy_score
    bags = pickle.loads(args.bags.read_bytes())  # User-owned generated pickle, acquired by parent.
    with zipfile.ZipFile(args.reference_zip) as z:
        source = json.loads(z.read('source_manifest.json'))
        h = hashlib.sha256(json.dumps(source, sort_keys=True).encode())
        h.update(b'1.26.4|1.5.2|1.13.1')
        for b in bags:
            h.update(f"{b['subject']}|{b['test']}|{b['kss']}|{b['y']}".encode())
            h.update(np.ascontiguousarray(b['X']).tobytes())
        assert h.hexdigest() == json.loads(z.read('evaluation_signature.json'))['sha256']
        configs = json.loads(z.read('selected_configs.json'))
        references = list(csv.DictReader(io.StringIO(z.read('predictions.csv').decode())))
    output = dict(input_signature_matches=True, versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                  purpose='Replay previous selected models only; not a new nested model-selection experiment', branches=[])
    for branch in ['student_no_teacher', 'student_teacher']:
        pred = np.zeros((len(bags), 2))
        for row in configs:
            if row['branch'] != branch:
                continue
            subject = row['subject']
            model = d2.fit_student([dict(b) for b in bags if b['subject'] != subject], row['config'], 2)
            for i, b in enumerate(bags):
                if b['subject'] == subject:
                    pred[i] = model(b['X'].mean(0)[None])[0]
        old = {r['key']: r for r in references if r['branch'] == branch}
        expected = np.array([float(old[f"{b['subject']}-{b['test']}"]['p_high']) for b in bags])
        y = np.array([b['y'] for b in bags])
        delta = float(np.max(np.abs(pred[:, 1] - expected)))
        same = bool(np.array_equal(pred.argmax(1), expected >= .5))
        output['branches'].append(dict(branch=branch, bacc=float(balanced_accuracy_score(y, pred.argmax(1))),
                                       same_decisions_as_kaggle=same, max_probability_difference=delta))
        print(branch, output['branches'][-1], flush=True)
        if not same or delta > 1e-5:
            raise RuntimeError('Replay differs materially; inspect environment before comparison')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
