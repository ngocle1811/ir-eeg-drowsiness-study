import json,pickle
import numpy as np
import pandas as pd
import run as r

O=r.O
dev=pickle.loads((O/'bags.pkl').read_bytes())
held=pickle.loads((O/'holdout_bags.pkl').read_bytes())
rows=[]; chunks=[]; stats=[]; quality=[]; counter=[]
for name in ['D1_no_head','D1','C13','D1_no_nod']:
    kind,mu,sd,pca,m=pickle.loads((O/'models'/f'{name}.pkl').read_bytes())
    names=[r.STUDENT_FEATURES[j] for j in r.columns(kind)]
    for b in held:
        groups=r.chunks(len(b['X']),r.CFG[name][1])
        x=np.array([r.data(b,kind)[c].mean(0) for c in groups])
        z=(x-mu)/sd
        contrib=z*m.coef_[0]
        logits=m.intercept_[0]+contrib.sum(1)
        score=float(1/(1+np.exp(-logits.mean())))
        for j,f in enumerate(names):
            rows.append(dict(branch=name,key=b['key'],kss=b['kss'],feature=f,contribution=contrib[:,j].mean(),coefficient=m.coef_[0,j],raw_mean=b['Xraw'][:,r.STUDENT_FEATURES.index(f)].mean(),normalized_mean=x[:,j].mean(),training_mu=mu[j],training_sd=sd[j],intercept=m.intercept_[0],p=score))
        for k,c in enumerate(groups):
            chunks.append(dict(branch=name,key=b['key'],start=b['edges'][c[0],0],end=b['edges'][c[-1],1],p=1/(1+np.exp(-logits[k])),logit=logits[k],**{f'contrib_{f}':contrib[k,j] for j,f in enumerate(names)}))
        if name=='D1' and b['key']=='1-2':
            head=[j for j,f in enumerate(names) if f not in ['mar_p95','yawn_frac','brow_std','brow_p95']]
            noheadlogit=logits.mean()-contrib[:,head].sum(1).mean()
            counter.append(dict(note='Fixed D1 coefficients; set standardized head inputs to training mean. Diagnostic, not real data intervention.',p_original=score,p_head_at_training_mean=1/(1+np.exp(-noheadlogit)),head_contribution=contrib[:,head].sum(1).mean()))
for b in dev+held:
    for j,f in enumerate(r.STUDENT_FEATURES):
        stats.append(dict(key=b['key'],subject=b['subject'],kss=b['kss'],y=b['y'],feature=f,raw_mean=b['Xraw'][:,j].mean(),normalized_mean=b['X'][:,j].mean()))
for b in held:
    z=np.load(O.parent/'fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces'/f"{b['key']}.npz")
    for a,e in b['edges']:
        mask=(z['source_s']>=a)&(z['source_s']<e)
        quality.append(dict(key=b['key'],start=a,end=e,n_frames=int(mask.sum()),valid_fraction=float((z['status_code'][mask]==0).mean()),landmark_finite=float(np.isfinite(z['landmarks_68'][mask]).all((1,2)).mean())))
pd.DataFrame(rows).to_csv(O/'person1_feature_contributions.csv',index=False)
pd.DataFrame(chunks).to_csv(O/'person1_chunk_predictions.csv',index=False)
pd.DataFrame(stats).to_csv(O/'person1_feature_context.csv',index=False)
pd.DataFrame(quality).to_csv(O/'person1_trace_quality.csv',index=False)
(O/'person1_counterfactual.json').write_text(json.dumps(counter,indent=2))
df=pd.DataFrame(rows);cf=pd.DataFrame(chunks)
ref=pd.read_csv(O/'holdout_predictions.csv')
actual=df.groupby(['branch','key'],as_index=False).p.first().merge(ref,on=['branch','key'],suffixes=('_new','_saved'))
assert len(actual)==12 and np.max(abs(actual.p_new-actual.p_saved))<1e-12
print('Verified 12 reconstructed predictions against saved results')
print('PERSON 1 LABELS',[(b['key'],b['kss']) for b in held])
print('WRONG SESSION CONTRIBUTIONS\n',df[df.key=='1-2'].to_string(index=False))
print('NO HEAD CHUNKS\n',cf[(cf.key=='1-2')&(cf.branch=='D1_no_head')].to_string(index=False))
print('QUALITY\n',pd.DataFrame(quality).groupby('key')[['valid_fraction','landmark_finite']].min().to_string())
print('COUNTERFACTUAL',counter)
print('NO HEAD SESSION SUMMARY\n',df[df.branch=='D1_no_head'].to_string(index=False))
