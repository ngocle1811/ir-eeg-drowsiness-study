"""Independent disk replays and common-row checks for the follow-up artifacts."""
import csv
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .eye_improvement_20261117 import DEFAULT,SOURCE,load
from .eye_current_O_train_20261116 import statistics,input_arrays,Net,probs,metric
from .prepare_eye_learning_20261116 import read,write,sha


def main(root=DEFAULT):
    torch.set_num_threads(4);a,meta=load();raw,_=statistics(a['raw'],a['source_missing']);rel,_=statistics(a['relative'],a['source_missing'])
    last,_=statistics(a['raw'][:,-25:],a['source_missing'][:,-25:])
    feats={'baseline_raw30':raw,'baseline_relative30':rel,'last5':last,'context30_last5':np.concatenate([raw,last],1),
       'raw_relative':np.concatenate([raw,rel],1),'raw_relative_reference':np.concatenate([raw,rel,np.nanmedian(a['reference'],axis=1)],1)}
    checks=[]
    for folder in ['logistic','person_balance','balance_ablation','optimization']:
        out=root/folder;rows=list(csv.DictReader((out/'predictions.csv').open(encoding='utf-8-sig')))
        results=read(out/'results.json');manifest=read(out/'model_manifest.json')
        for m in manifest:
            path=Path(m['path']);assert sha(path)==m['sha256'];arm=m['model'];seed=m.get('seed',0)
            person=m.get('person',m.get('heldout'));ix=np.flatnonzero(a['subjects']==person)
            train=np.flatnonzero(a['subjects']!=person)
            if 'train_indices' in m:assert m['train_indices']==train.tolist()
            if 'train_people' in m:assert m['train_people']==sorted(set(a['subjects'][train].tolist()))
            modelname=arm+f"_e{m['epoch']}" if folder=='optimization' else arm
            rr=sorted((r for r in rows if r['model']==modelname and int(r['seed'])==seed and int(r['subject'])==person),key=lambda r:int(r['index']))
            assert [int(r['index']) for r in rr]==ix.tolist()
            assert [r['window_id'] for r in rr]==[meta[i]['window_id'] for i in ix]
            assert [int(r['label']) for r in rr]==a['labels'][ix].tolist()
            expected=np.array([[float(r['p_O0']),float(r['p_O1']),float(r['p_O2'])] for r in rr])
            if folder=='optimization':
                ck=torch.load(path,weights_only=False);tr=np.array(ck['train_indices']);assert not np.any(a['subjects'][tr]==person)
                x,missing,norm=input_arrays(a,arm,tr);assert norm==ck['normalizer']
                net=Net(arm=='image_E30');net.load_state_dict(ck['state_dict']);got=probs(net,x,missing,ix)
            elif folder=='logistic':
                pipe=joblib.load(path);got=pipe.predict_proba(feats[arm][ix])
                im,sc=pipe.steps[0][1],pipe.steps[1][1]
            else:
                im,sc,mo=joblib.load(path);got=mo.predict_proba(sc.transform(im.transform(raw[ix])))
            if folder!='optimization':
                z=feats[arm] if folder=='logistic' else raw
                expected_im=SimpleImputer(strategy='median').fit(z[train])
                np.testing.assert_equal(im.statistics_,expected_im.statistics_)
                w=None
                if folder=='person_balance':w=np.array(m['weights'])
                elif folder=='balance_ablation' and arm=='weighted_scaler_only':
                    w=np.ones(len(train));g=a['subjects'][train];y=a['labels'][train]
                    for p in set(g):w[g==p]=1/np.sum(g==p)
                    for c in range(3):w[y==c]/=w[y==c].sum()
                    w*=len(train)/w.sum()
                expected_sc=StandardScaler().fit(expected_im.transform(z[train]),sample_weight=w)
                np.testing.assert_allclose(sc.mean_,expected_sc.mean_,rtol=0,atol=0)
                np.testing.assert_allclose(sc.scale_,expected_sc.scale_,rtol=0,atol=0)
            diff=float(np.max(abs(got-expected)));assert diff==0,(path,diff)
            checks.append(dict(folder=folder,model=modelname,seed=seed,person=person,max_abs_diff=diff))
        for r in results:
            rr=[x for x in rows if x['model']==r['model'] and int(x['seed'])==r['seed']]
            assert sorted(int(x['index']) for x in rr)==list(range(247))
            met=metric([int(x['label']) for x in rr],[int(x['prediction']) for x in rr])
            assert met['confusion_matrix']==r['confusion_matrix'] and met['balanced_accuracy']==r['balanced_accuracy']
    write(root/'verification.json',dict(all_passed=True,reloaded_models=len(checks),replays=checks,
        same247_rows=True,all_confusion_counts_recomputed=True,person1_absent=True,
        all_normalizers_recomputed_from_training_people=True,original_labels_and_window_ids_match=True,
        data_sha256=sha(SOURCE/'data.npz'),new_html_files=len(list(root.rglob('*.html')))))
    print('verified',len(checks),'model files; exact replay and all confusion counts',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT);main(p.parse_args().root)
