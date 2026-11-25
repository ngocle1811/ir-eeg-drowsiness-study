"""One bounded post-integration trial: temporal28 with binary alarm decision."""
from pathlib import Path
import csv,json
import numpy as np
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .alarm_decision_sol_20261117 import weights,errors
from .prepare_eye_learning_20261116 import ROOT,read,write,sha,table

def main():
    root=ROOT/'outputs/eye_alarm_20261117_run01';out=root/'combined_astra'
    out.mkdir(exist_ok=False);(out/'models').mkdir()
    src=root/'temporal/features.npz'
    z=np.load(src);x=z['raw16_temporal28'];y=z['labels'];g=z['subjects'] if 'subjects' in z else np.load(ROOT/'outputs/eye_learning_20261117_run02/current_O_final/data.npz')['subjects']
    meta=read(ROOT/'outputs/eye_learning_20261117_run02/current_O_final/windows.json')
    write(out/'protocol.json',dict(stage='after three agent comparisons',
      reason='test whether temporal features help binary alarm although threeclass temporal did not',
      features=28,classes='O0 vs original O1/O2 for decision only',C=1.,threshold=.5,
      rule='one fixed candidate no sweep',source_sha256=sha(src),data_reused=True))
    rows=[];manifest=[]
    for person in sorted(set(g)):
        tr=np.flatnonzero(g!=person);te=np.flatnonzero(g==person);yb=(y[tr]>0).astype(int)
        w=weights(yb,g[tr]);im=SimpleImputer(strategy='median').fit(x[tr]);xt=im.transform(x)
        sc=StandardScaler().fit(xt[tr],sample_weight=w);xt=sc.transform(xt)
        mo=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,random_state=0).fit(xt[tr],yb,sample_weight=w)
        pb=mo.predict_proba(xt[te])[:,1];path=out/'models'/f'hold{person}.joblib';joblib.dump((im,sc,mo),path)
        im2,sc2,mo2=joblib.load(path);assert np.array_equal(pb,mo2.predict_proba(sc2.transform(im2.transform(x[te])))[:,1])
        manifest.append(dict(person=int(person),path=str(path),sha256=sha(path),train_indices=tr.tolist(),eval_indices=te.tolist(),weights=w.tolist()))
        for i,p in zip(te,pb):rows.append(dict(index=int(i),window_id=meta[i]['window_id'],subject=int(g[i]),label=int(y[i]),p_alarm=float(p),alarm=int(p>=.5)))
    rows.sort(key=lambda r:r['index']);assert [r['index'] for r in rows]==list(range(247))
    result=errors(y,np.array([r['alarm'] for r in rows],bool))
    write(out/'results.json',result);table(out/'predictions.csv',rows);write(out/'model_manifest.json',manifest)
    write(out/'per_person.json',[dict(person=int(p),**errors(y[g==p],np.array([r['alarm'] for r in rows if r['subject']==p],bool))) for p in sorted(set(g))])
    write(out/'verification.json',dict(all_six_model_reloads_exact=True,same247rows=True,original_labels_kept=True,train_only_normalizers=True,source_unchanged=sha(src)==read(out/'protocol.json')['source_sha256']))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
