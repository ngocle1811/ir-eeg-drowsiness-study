"""Select on old DROZY only, export plain JSON camera classifiers, verify replay."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k] = '1'
import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning

HERE = Path(__file__).resolve().parent
V2 = HERE.parent/'20261203_phong_kaggle_full_v2'
sys.path.insert(0, str(HERE.parent/'20261205_phong_fair_comparison_v3/route_a'))
import route_a as shared
sys.path.insert(0, str(V2))
import legacy_runner
import runtime
runtime.install_train()
import distill2 as d2
import verify


def predict(artifact, x):
    names = artifact['input_features']
    z = (np.asarray(x)-artifact['mean'])/artifact['scale']
    if z.ndim != 2 or z.shape[1] != len(names) or not np.isfinite(z).all():
        raise ValueError('Expected finite enrolled session means in exact feature order')
    p = expit(z @ np.array(artifact['coef'])[0] + artifact['intercept'][0])
    return np.c_[1-p, p]


def export(model, api, name, cfg, score, bags, out):
    closure = dict(zip(model.__code__.co_freevars, [c.cell_contents for c in model.__closure__]))
    m, columns = closure['m'], closure['c']
    assert m.classes_.tolist() == [0, 1]
    obj = dict(schema_version=1, model_id=name, selected_configuration=cfg,
               selection_development_bacc=score, input_features=[api.all_names[i] for i in columns],
               input_semantics='enroll-normalized window features averaged over session; not raw landmarks',
               mean=closure['mu'].tolist(), scale=closure['sd'].tolist(),
               coef=m.coef_.tolist(), intercept=m.intercept_.tolist(),
               threshold=.5, tie_class=0, evaluation_on_new_people=False)
    shared.write_json(out/f'{name}.json', obj)
    loaded=json.loads((out/f'{name}.json').read_text(encoding='utf-8'))
    x=np.array([b['X'].mean(0) for b in bags])
    rng=np.random.default_rng(20261205)
    probes=np.r_[x, np.tile(x.mean(0),(50,1))+rng.normal(size=(50,x.shape[1]))]
    error=float(np.max(abs(model(probes)-predict(loaded,probes[:,columns]))))
    assert error < 1e-12
    return dict(model_id=name, file=f'{name}.json', sha256=shared.file_sha(out/f'{name}.json'),
                input_features=obj['input_features'], selected_configuration=cfg,
                replay_max_abs_error=error, replay_vectors=len(probes))


def split_all(bags):
    from collections import Counter
    counts=Counter(b['subject'] for b in bags); sizes=[0]*3; group={}
    for s in sorted(counts,key=lambda s:(counts[s],s),reverse=True):
        j=sizes.index(min(sizes));group[s]=j;sizes[j]+=counts[s]
    return [(tuple(i for i,b in enumerate(bags) if group[b['subject']]!=j),
             tuple(i for i,b in enumerate(bags) if group[b['subject']]==j)) for j in range(3)]


def main():
    p=argparse.ArgumentParser();p.add_argument('--bags',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();api=shared.source_api(V2);bags,provenance=shared.load_input(a.bags,api)
    a.out.mkdir(parents=True,exist_ok=True)
    identity=dict(input_sha256=shared.file_sha(a.bags),code_sha256=shared.file_sha(__file__),
                  source=api.manifest, numpy=np.__version__,sklearn=shared.sklearn.__version__,scipy=shared.scipy.__version__)
    marker=a.out/'training_identity.json'
    if marker.exists():
        assert json.loads(marker.read_text())==identity,'Changed run; choose another output'
    shared.write_json(marker,identity)
    traces=[];registry=[]
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for name,grid in [('M0',verify.NT_CFGS),('M1',verify.T_CFGS)]:
            scores=[]
            for cfg in grid:
                path=a.out/(name+'_'+shared.digest(list(cfg))+'.selection.json')
                if path.exists():r=json.loads(path.read_text())
                else:
                    P=d2.evaluate(bags,cfg,2)
                    r=dict(model=name,configuration=list(cfg),score=shared.balanced([b['y'] for b in bags],P),predictions=P.tolist())
                    shared.write_json(path,r)
                traces.append(r);scores.append(r['score'])
                print('SELECT',name,list(cfg),scores[-1],flush=True)
            j=int(np.argmax(scores));cfg=grid[j]
            model=d2.fit_student([dict(b) for b in bags],cfg,2)
            registry.append(export(model,api,name,list(cfg),scores[j],bags,a.out))
        splits=split_all(bags)
        shared.write_json(a.out/'selection_groups.json',[
            dict(train_subjects=shared.subject_ids(bags,tr),validation_subjects=shared.subject_ids(bags,te)) for tr,te in splits])
        for name,features in [('M2',api.features['FEATURE_SETS']['dynamic']),
                              ('M3',[n for n in api.features['FEATURE_SETS']['dynamic'] if n in ['mar_p95','yawn_frac','brow_std','brow_p95']])]:
            def fit(indices,C):
                tr=[dict(bags[i],chunks=np.array(api.chunks(bags[i]['X'],4))) for i in indices]
                labels=[np.tile(np.eye(2)[b['y']],(len(b['chunks']),1)) for b in tr]
                return api.student_fit(tr,labels,features,2,C)
            scores=[]
            for C in [.1,.3,1.]:
                P=np.zeros((len(bags),2))
                for tr,te in splits:P[list(te)]=fit(tr,C)(np.array([bags[i]['X'].mean(0) for i in te]))
                score=shared.balanced([b['y'] for b in bags],P);scores.append(score)
                traces.append(dict(model=name,C=C,score=score,predictions=P.tolist()))
            j=int(np.argmax(scores));C=[.1,.3,1.][j]
            registry.append(export(fit(range(len(bags)),C),api,name,dict(K=4,C=C,features=features),scores[j],bags,a.out))
    shared.write_json(a.out/'selection_trace.json',traces)
    shared.write_json(a.out/'model_registry.json',dict(status='models_frozen_evaluation_protocol_pending',
        models=registry,development_only=True,new_people_evaluated=0,input_sha256=identity['input_sha256'],
        training_people=list(range(1,15)),calibration=shared.CALIBRATION,
        primary_comparison=['M1','M0'],secondary_comparison=['M3','M2']))
    print('EXPORTED',json.dumps(registry),flush=True)


if __name__=='__main__':main()
