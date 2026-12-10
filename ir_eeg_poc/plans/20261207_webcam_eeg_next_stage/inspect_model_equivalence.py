"""Compare already frozen equations. No fitting, data selection or scoring."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
MODELS = HERE/'sol_models/models'
FIELDS = ['input_features', 'mean', 'scale', 'coef', 'intercept', 'threshold', 'tie_class']


def main():
    registry = json.loads((MODELS/'model_registry.json').read_text('utf-8'))
    groups = {}
    for entry in registry['models']:
        path = MODELS/entry['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Changed frozen model: '+entry['model_id'])
        model = json.loads(path.read_text('utf-8'))
        equation = {field: model[field] for field in FIELDS}
        key = json.dumps(equation, sort_keys=True, allow_nan=False)
        groups.setdefault(key, []).append(model['model_id'])
    report = dict(
        status='existing_frozen_equations_compared',
        model_registry_sha256=hashlib.sha256((MODELS/'model_registry.json').read_bytes()).hexdigest(),
        exported_model_count=len(registry['models']),
        distinct_prediction_equations=len(groups),
        groups_with_identical_prediction_equations=list(groups.values()),
        compared_fields=FIELDS,
        equality='Exact parsed JSON parameters; same preprocessing and same finite input imply identical outputs.',
        recorded_fit_checks=registry['fit_checks'],
        new_training_runs=0, new_evaluations=0, new_independent_people=0,
        interpretation=[
            'The EEG temporal shuffle changed no chunk targets in the locked deployment fit.',
            'Identical EEG/EEG+PVT equations in this recipe do not establish that PVT is generally useless.',
            'Session-centering then rounding/thresholding discards subthreshold teacher differences by construction.',
            'Raw teacher margins were not retained; the specific balance of rounding versus weak teacher effects is unresolved.',
            'This legacy KSS student has head features; it does not replace head-free F_MEAN for future-PVT analysis.',
        ])
    destination = HERE/'model_equivalence_review.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__=='__main__':
    main()
