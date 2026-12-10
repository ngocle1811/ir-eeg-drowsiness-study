"""Label-free predictions from already enrolled session means in a safe NPZ.

No training, threshold selection, calibration fitting, or label reading here.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.special import expit


def predict(models, feature_file, output):
    registry=json.loads((models/'model_registry.json').read_text(encoding='utf-8'))
    with np.load(feature_file,allow_pickle=False) as data:
        if set(data.files)!={'session_key','feature_names','enrolled_session_mean'}:
            raise ValueError('Expected three fields only; labels belong in a separate scoring file')
        keys=data['session_key'].tolist();names=data['feature_names'].tolist();x=data['enrolled_session_mean']
    if not keys or any(not isinstance(k,str) or not k for k in keys) or len(set(keys))!=len(keys):
        raise ValueError('Unique nonempty string session keys required')
    if len(names)!=len(set(names)) or x.shape!=(len(keys),len(names)) or not np.isfinite(x).all():
        raise ValueError('Feature shape/name/value mismatch')
    rows=[]
    for entry in registry['models']:
        path=models/entry['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Changed frozen model')
        model=json.loads(path.read_text());cols=[names.index(n) for n in model['input_features']]
        z=(x[:,cols]-model['mean'])/model['scale']
        prob=expit(z@np.asarray(model['coef'])[0]+model['intercept'][0])
        rows.extend(dict(session_key=k,model=entry['model_id'],p_high=float(p),prediction=int(p>.5))
                    for k,p in zip(keys,prob))
    if output.exists() or output.with_suffix('.manifest.json').exists():raise FileExistsError('Predictions already locked; choose new output')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    meta=dict(schema_version=1,feature_sha256=hashlib.sha256(feature_file.read_bytes()).hexdigest(),
              registry_sha256=hashlib.sha256((models/'model_registry.json').read_bytes()).hexdigest(),
              predictions_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
              sessions=len(keys),models=len(registry['models']),new_people_evaluation_claim=False,
              note='Caller must verify independent identities, feature extraction, baseline and locked protocol before scoring.')
    output.with_suffix('.manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();predict(a.models,a.features,a.out)
