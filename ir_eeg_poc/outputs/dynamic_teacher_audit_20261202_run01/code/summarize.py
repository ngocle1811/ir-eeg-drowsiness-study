import json,hashlib,pickle
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,log_loss
O=Path(__file__).resolve().parents[1]
parts=[pd.read_csv(O/n) for n in ['tabular_predictions.csv','image_predictions.csv','neural_predictions.csv']]
raw=pd.concat(parts,ignore_index=True);raw.to_csv(O/'predictions_by_seed.csv',index=False)
p=raw.groupby(['branch','key','subject','y'],as_index=False).p.mean();p.to_csv(O/'predictions.csv',index=False)
def score(a):
 y=a.y.to_numpy();q=a.p.to_numpy();return dict(bacc=balanced_accuracy_score(y,q>=.5),auc=roc_auc_score(y,q),logloss=log_loss(y,np.clip(q,1e-6,1-1e-6)),errors=int(np.sum((q>=.5)!=y)))
summ=[]
for name,a in p.groupby('branch'):
 assert len(a)==25 and a.key.nunique()==25 and a.subject.nunique()==13
 summ.append(dict(branch=name,n=len(a),**score(a)))
summ=pd.DataFrame(summ).sort_values('bacc',ascending=False);summ.to_csv(O/'comparison.csv',index=False)
pairs=[('D1','D0'),('D2','D1'),('T10','D1'),('T13','T10'),('TP','T13'),('TE','T13'),('TPE','T13'),('TPE','D1'),('C13_pair_T','C13_pair_base'),('CI_pair_T','CI_pair_base'),('CS_pair_T','CS_pair_base'),('D1_no_head','D1'),('TPE_no_head','TPE')]
diff=[];rng=np.random.default_rng(20261202)
for x,y in pairs:
 a=p[p.branch==x].sort_values('key').reset_index(drop=True);b=p[p.branch==y].sort_values('key').reset_index(drop=True);assert a.key.equals(b.key)
 us,ui=np.unique(a.subject,return_inverse=True)
 sampled=rng.integers(0,len(us),(3000,len(us)))
 counts=np.array([np.bincount(z,minlength=len(us)) for z in sampled]);W=counts[:,ui].astype(float)
 yv=a.y.to_numpy();pos=yv==1;neg=~pos;ok=(W[:,pos].sum(1)>0)&(W[:,neg].sum(1)>0);W=W[ok]
 def boot_metrics(q):
  pred=q>=.5
  ba=.5*((W[:,pos]*pred[pos]).sum(1)/W[:,pos].sum(1)+(W[:,neg]*(~pred[neg])).sum(1)/W[:,neg].sum(1))
  cmp=(q[pos,None]>q[None,neg]).astype(float)+.5*(q[pos,None]==q[None,neg])
  auc=np.einsum('bi,ij,bj->b',W[:,pos],cmp,W[:,neg])/(W[:,pos].sum(1)*W[:,neg].sum(1))
  q=np.clip(q,1e-6,1-1e-6);ll=-(W*(yv*np.log(q)+(1-yv)*np.log(1-q))).sum(1)/W.sum(1)
  return np.c_[ba,auc,ll]
 draws=boot_metrics(a.p.to_numpy())-boot_metrics(b.p.to_numpy());aa=score(a);bb=score(b)
 row=dict(branch=x,reference=y)
 for j,k in enumerate(['bacc','auc','logloss']):row.update({k+'_delta':aa[k]-bb[k],k+'_lo':np.percentile(draws[:,j],2.5),k+'_hi':np.percentile(draws[:,j],97.5)})
 diff.append(row)
pd.DataFrame(diff).to_csv(O/'paired_differences.csv',index=False)
per=[]
for (name,s),a in p.groupby(['branch','subject']):
 per.append(dict(branch=name,subject=s,n=len(a),errors=int(((a.p>=.5)!=a.y).sum()),mean_p=a.p.mean()))
pd.DataFrame(per).to_csv(O/'per_person.csv',index=False)
head=pd.read_csv(O/'head_review_mapping.csv')
verify=dict(branches=len(summ),expected_branches=23,all_have_25_common_sessions=True,subjects=13,person1_in_development=bool((p.subject==1).any()),finite_predictions=bool(np.isfinite(p.p).all()),neural_seeds=sorted(raw.loc[raw.branch.str.startswith('CS'),'seed'].dropna().unique().tolist()),neural_fold_files=len(list((O/'neural_folds').glob('*.json'))),head_labels=18,head_mapped=int(head.key.notna().sum()),head_in_common_eval=int(head.in_common_eval.sum()),historical_labels_preserved=True,source_replication_achieved=False)
assert verify['branches']==23 and not verify['person1_in_development'] and verify['neural_fold_files']==117
(O/'verification.json').write_text(json.dumps(verify,indent=2),encoding='utf-8')
# Provenance manifest covers code and all cached data, not only scores.
mf=json.loads((O/'run_manifest.json').read_text());mf['sha256']={str(z.relative_to(O)):hashlib.file_digest(z.open('rb'),'sha256').hexdigest() for z in [*sorted((O/'code').glob('*.py')),O/'bags.pkl',O/'predictions.csv']};mf['neural_summary']='Three seeds reported individually; comparison table uses equal probability ensemble.';mf['image_input']='CNN64 MRL seed11 frozen; 1Hz eye crops, axis-aligned square, embeddings64, train-only PCA8.'
(O/'run_manifest.json').write_text(json.dumps(mf,indent=2),encoding='utf-8')
# A manifest of historical families, not a claim of replaying every historical run.
inventory=[('Phong dynamic/all13','KSS session','adapted D0/C13, original reproduction unavailable'),('eye statistics/raw16/G30','O or KSS/PVT depending source','CE adapted to same KSS; original scores separate'),('24 channels logistic/sequence','PVT minute originally','C24/CS adapted to KSS'),('CNN/ResNet MRL','open/closed eye','frozen CNN embedding CI; no new MRL training'),('TinyCamera/I5/I30/E30','KSS/O depending source','historical only, not exact old-network replay'),('A_reg and physiological auxiliaries','PVT minute','historical only; not new PVT comparison'),('head event detector','human video event','18 rejected proposals mapped, not prevalence estimate')]
pd.DataFrame(inventory,columns=['family','original_target','status']).to_csv(O/'experiment_inventory.csv',index=False)
wrong=p.pivot(index=['key','subject','y'],columns='branch',values='p').reset_index();wrong['change']=wrong.TPE-wrong.D1
wrong.reindex(wrong.change.abs().sort_values(ascending=False).index).head(5).to_csv(O/'error_examples.csv',index=False)
print(summ.to_string(index=False));print(pd.DataFrame(diff)[['branch','reference','bacc_delta','bacc_lo','bacc_hi']].to_string(index=False));print(verify)
