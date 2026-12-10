"""Read-only source audit. Writes only beside this script. Never calls fit/prepare."""
import sys
sys.dont_write_bytecode = True
import csv, json, hashlib, itertools
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from sklearn.metrics import roc_auc_score

OUT=Path(__file__).resolve().parent
POC=OUT.parents[1]
OLD=POC/'outputs/forecast36_diagnosis_20261210_run01'
def load(p):
    with np.load(p,allow_pickle=False) as z: return dict(z)
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    def conv(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,Path): return str(x)
        raise TypeError(type(x).__name__)
    p=OUT/p; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=conv,allow_nan=False),encoding='utf-8')
def csvout(p,rows):
    if not rows:return
    with (OUT/p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def rank(s):return hashlib.sha256(('massoz-audit-v1|'+str(s)).encode()).hexdigest()
def threshold(y,s):
    good=[]
    for cut in np.r_[np.unique(s),np.nextafter(s.max(),np.inf)]:
        pred=s>=cut; fp=int(pred[y==0].sum());tp=int(pred[y==1].sum())
        fpr=fp/max(1,int((y==0).sum())); recall=tp/max(1,int((y==1).sum()))
        if fpr<=.20+1e-12:good.append(((recall,-fpr,float(cut)),float(cut)))
    return max(good)[1]
def metric(d,ix,score,cut):
    y=d['y'][ix];cur=d['current_y'][ix];pred=score>=cut
    tp=int((pred&(y==1)).sum());fp=int((pred&(y==0)).sum())
    pos=int(y.sum());neg=len(y)-pos;new=(cur==0)&(y==1)
    return dict(n=len(ix),slow=pos,nonslow=neg,tp=tp,fp=fp,new_n=int(new.sum()),new_tp=int((pred&new).sum()),
        recall=tp/pos if pos else None,fpr=fp/neg if neg else None,
        ba=(tp/pos+1-fp/neg)/2 if pos and neg else None,
        auc=float(roc_auc_score(y,score)) if pos and neg else None)

def main():
    d=load(OLD/'common217.npz');A=load(OLD/'main/predictions.npz');B=load(OLD/'strict_sync/predictions.npz')
    bs=load(OLD/'strict_sync/dataset.npz');subjects=np.unique(d['subjects']);strict=d['strict_sync']
    ix=np.flatnonzero(strict); ids=d['sample_ids'];lookup={s:i for i,s in enumerate(ids)}
    bi=np.array([lookup[s] for s in B['sample_ids']]);np.testing.assert_array_equal(ix,bi)
    for field in ('sample_ids','y','subjects','X36'):np.testing.assert_array_equal(d[field][ix],bs[field])
    sources=set(OLD.rglob('*'));sources={p for p in sources if p.is_file() and p.suffix not in ('.png','.pyc')}
    for p in POC.joinpath('tools/forecast36_diagnosis').glob('*.py'):sources.add(p)
    for name in ('source_hashes.json','eeg_history_preparation.json'):
        v=read(OLD/name); mapping=v if name=='source_hashes.json' else v['sources']
        for p,h in mapping.items():
            assert sha(p)==h, p;sources.add(Path(p))
    dump('source_hashes_before.json',{str(p.resolve()):sha(p) for p in sorted(sources)})
    cuts_a=A['CAM36_LR_threshold'].copy();cuts_b=B['CAM36_LR_threshold'].copy();folds=[]
    scopes=[]
    for j,p in enumerate(subjects):
        fa=load(OLD/f'main/fold_{p}.npz');fb=load(OLD/f'strict_sync/fold_{p}.npz')
        tr=np.flatnonzero(d['subjects']!=p);ev=np.flatnonzero((d['subjects']==p)&strict)
        np.testing.assert_array_equal(fa['train'],tr)
        np.testing.assert_array_equal(bs['sample_ids'][fb['train']],ids[tr[strict[tr]]])
        for label,data,f in [('A',d,fa),('B',bs,fb)]:
            assert not set(data['subjects'][f['train']])&set(data['subjects'][f['ev']])
            t=threshold(data['y'][f['train']],f['CAM36_LR__inner'][f['train']])
            assert t==float(f['CAM36_LR__threshold'])
            audit=read(OLD/('main' if label=='A' else 'strict_sync')/f'fold_{p}_audit.json')
            for s in audit['scopes']:
                assert p not in s['train_people']
                assert not set(s['train_people'])&set(s['eval_people'])
        va=tr[strict[tr]]; vb=fb['train']
        ca=threshold(d['y'][va],fa['CAM36_LR__inner'][va]);cb=threshold(bs['y'][vb],fb['CAM36_LR__inner'][vb])
        cuts_a[d['subjects']==p]=ca;cuts_b[bs['subjects']==p]=cb
        folds.append(dict(person=int(p),A_train=len(tr),B_train=int(strict[tr].sum()),inner_strict_n=len(va),A_old_cut=float(fa['CAM36_LR__threshold']),A_common_inner_cut=ca,B_common_inner_cut=cb))
        scopes.append((int(p),'outer',tr))
        people=np.sort(np.unique(d['subjects'][tr]))
        for k in range(3):
            valpeople=people[k::3];learn=tr[~np.isin(d['subjects'][tr],valpeople)]
            scopes.append((int(p),f'inner{k}',learn))
    measures=[];perperson=[]
    for name,score,cut in [('A_saved',A['CAM36_LR_p'][ix],A['CAM36_LR_threshold'][ix]),('B_saved',B['CAM36_LR_p'],B['CAM36_LR_threshold']),('A_common_inner',A['CAM36_LR_p'][ix],cuts_a[ix]),('B_common_inner',B['CAM36_LR_p'],cuts_b)]:
        measures.append(dict(condition=name,**metric(d,ix,score,cut)))
        for p in subjects:
            m=d['subjects'][ix]==p;perperson.append(dict(condition=name,person=int(p),**metric(d,ix[m],score[m],cut[m])))
    csvout('A_metrics.csv',measures);csvout('A_by_person.csv',perperson);csvout('A_threshold_audit.csv',folds)
    plans=[];balance=[]
    for p,scope,tr in scopes:
        bad=tr[~strict[tr]];pool=tr[strict[tr]];target=np.bincount(d['y'][bad],minlength=2)
        target_sessions=set(d['keys'][bad]);n_sessions=len(target_sessions)
        ts=Counter((int(d['subjects'][i]),int(d['y'][i])) for i in bad)
        sessions=sorted(set(d['keys'][pool]));groups={k:pool[d['keys'][pool]==k] for k in sessions}
        feasible=all(int((d['y'][pool]==c).sum())>=int(target[c]) for c in (0,1))
        exact_person=all(sum((d['subjects'][pool]==q)&(d['y'][pool]==c))>=n for (q,c),n in ts.items())
        candidates=[]
        for ss in itertools.combinations(sessions,n_sessions):
            sel=np.concatenate([groups[k] for k in ss]) if ss else np.array([],int)
            if len(sel)!=len(bad) or int(d['y'][sel].sum())!=int(target[1]):continue
            sc=Counter((int(d['subjects'][i]),int(d['y'][i])) for i in sel)
            imbalance=sum(abs(sc[x]-ts[x]) for x in set(sc)|set(ts))
            person_gap=abs(len(set(d['subjects'][sel]))-len(set(d['subjects'][bad])))
            candidates.append(((imbalance,person_gap,rank('|'.join(ss))),sel))
        chosen=np.array([],int);mode='infeasible_class_counts'
        if candidates:chosen=min(candidates,key=lambda z:z[0])[1];mode='whole_sessions_exact_class_count'
        elif feasible:
            chosen_list=[]
            for (q,c),n in sorted(ts.items()):
                options=[int(i) for i in pool if d['subjects'][i]==q and d['y'][i]==c]
                chosen_list+=sorted(options,key=lambda i:rank(ids[i]))[:n]
            for c in (0,1):
                need=int(target[c])-sum(d['y'][i]==c for i in chosen_list)
                options=[int(i) for i in pool if d['y'][i]==c and i not in chosen_list]
                chosen_list+=sorted(options,key=lambda i:rank(ids[i]))[:need]
            chosen=np.array(sorted(chosen_list),int);mode='row_subset_class_only'
        if feasible:
            assert len(chosen)==len(bad) and int(d['y'][chosen].sum())==int(target[1])
            assert strict[chosen].all() and not set(chosen)&set(bad)
            assert set(chosen)<=set(tr)
        sc=Counter((int(d['subjects'][i]),int(d['y'][i])) for i in chosen)
        row=dict(held_person=p,scope=scope,train_n=len(tr),B_drop_n=len(bad),B_drop_slow=int(target[1]),pool_slow=int(d['y'][pool].sum()),class_feasible=bool(feasible),same_person_class_feasible=bool(exact_person),whole_session_candidates=len(candidates),candidate_mode=mode,C_drop_n=len(chosen),C_drop_slow=int(d['y'][chosen].sum()),B_drop_people=len(set(d['subjects'][bad])),C_drop_people=len(set(d['subjects'][chosen])),B_drop_sessions=n_sessions,C_drop_sessions=len(set(d['keys'][chosen])),person_class_L1=sum(abs(sc[x]-ts[x]) for x in set(sc)|set(ts)))
        balance.append(row)
        plans.append(dict(**row,training_ids=ids[tr],B_drop_ids=ids[bad],C_drop_ids=ids[chosen],C_train_ids=ids[np.setdiff1d(tr,chosen)] if feasible else [],status='not_trained'))
    dump('C_manifests.json',plans);csvout('C_feasibility.csv',balance)
    pred=A['CAM36_LR_p']>=A['CAM36_LR_threshold']; y=d['y']
    conf=np.where(y==1,np.where(pred,'TP','FN'),np.where(pred,'FP','TN'))
    constraints=[];lo=[];hi=[]
    def add(m,a,b):constraints.append(np.asarray(m,float));lo.append(a);hi.append(b)
    add(np.ones(len(y)),16,16)
    for c in ('TP','FN','FP','TN'):add(conf==c,4,4)
    for k in ('5-2','7-3','8-3','9-3'):add(d['keys']==k,1,np.inf)
    add(~d['label_loo_stable'],4,np.inf)
    for p in subjects:add(d['subjects']==p,0,3)
    cost=np.array([int(rank(s)[:12],16)/16**12 for s in ids])
    result=milp(cost,integrality=np.ones(len(y)),bounds=Bounds(0,1),constraints=LinearConstraint(np.array(constraints),lo,hi))
    assert result.success,result.message
    chosen=np.flatnonzero(result.x>.5)
    selection=[dict(sample_id=str(ids[i]),index=int(i),person=int(d['subjects'][i]),key=str(d['keys'][i]),t=int(d['t'][i]),label=int(y[i]),prediction=int(pred[i]),confusion=str(conf[i]),strict_sync=bool(strict[i]),sensitive=not bool(d['label_loo_stable'][i]),score=float(A['CAM36_LR_p'][i]),threshold=float(A['CAM36_LR_threshold'][i])) for i in chosen]
    dump('B_selection_locked.json',dict(protocol_sha256=sha(OUT/'audit_protocol.json'),cases=selection,reviewer_type='machine',images_not_yet_viewed=True))
    csvout('B_cases.csv',selection)
    dump('A_verification.json',dict(saved_train_membership_checked=True,thresholds_reproduced=True,common_evaluation_ids_checked=True,n_folds=13,n_C_scopes=len(scopes),training_executed=False))
    print(json.dumps(dict(metrics=measures,C_outer=[r for r in balance if r['scope']=='outer'],selection=selection),ensure_ascii=False))

if __name__=='__main__':main()
