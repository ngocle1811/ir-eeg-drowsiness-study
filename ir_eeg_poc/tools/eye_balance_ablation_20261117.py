"""Separate weighted scaling from weighted fitting, fixed after stage2 observation."""
import argparse
import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .eye_improvement_20261117 import load,record,summarize,DEFAULT
from .eye_current_O_train_20261116 import statistics
from .prepare_eye_learning_20261116 import write,sha

def main(out):
    out.mkdir(parents=True,exist_ok=False);(out/'models').mkdir()
    write(out/'protocol.json',dict(stage=3,reason='isolate cause of stage2 gain, no further search',
      arms=['weighted_scaler_only','weighted_fit_only'],fixed_C=1.,comparison='same raw16, same247LOPO',
      limitations='adaptive development diagnosis; not independent confirmation'))
    a,meta=load();z,_=statistics(a['raw'],a['source_missing']);y=a['labels'];g=a['subjects'];rows=[];manifest=[]
    for p in sorted(set(g)):
        tr=np.flatnonzero(g!=p);te=np.flatnonzero(g==p);w=np.ones(len(tr))
        for person in set(g[tr]):
            mask=g[tr]==person;w[mask]=1/mask.sum()
        for c in range(3):
            mask=y[tr]==c;w[mask]/=w[mask].sum()
        w*=len(tr)/w.sum()
        for arm in ['weighted_scaler_only','weighted_fit_only']:
            imp=SimpleImputer(strategy='median').fit(z[tr]);x=imp.transform(z)
            sc=StandardScaler().fit(x[tr],sample_weight=w if arm=='weighted_scaler_only' else None);x=sc.transform(x)
            mo=LogisticRegression(C=1.,max_iter=2000,solver='lbfgs',random_state=0,
                class_weight='balanced' if arm=='weighted_scaler_only' else None)
            mo.fit(x[tr],y[tr],sample_weight=w if arm=='weighted_fit_only' else None)
            pb=mo.predict_proba(x[te]);record(rows,arm,0,te,pb,a,meta)
            path=out/'models'/f'{arm}_hold{p}.joblib';joblib.dump((imp,sc,mo),path)
            im,sc2,mo2=joblib.load(path);assert np.array_equal(pb,mo2.predict_proba(sc2.transform(im.transform(z[te]))))
            manifest.append(dict(path=str(path),sha256=sha(path),person=int(p),model=arm,train_indices=tr.tolist(),reload_exact=True))
    summarize(rows,out);write(out/'model_manifest.json',manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=__import__('pathlib').Path,default=DEFAULT/'balance_ablation');main(p.parse_args().out)
