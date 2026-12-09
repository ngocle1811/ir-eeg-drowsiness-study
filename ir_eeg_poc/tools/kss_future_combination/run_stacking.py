"""One registered adaptive follow-up: two-score logistic fusion, fully cross-fitted."""
from common import *
from run_primary import weights_for_rate,threshold_grid

def logits(k,f):
    p=np.clip(np.c_[k,f],1e-5,1-1e-5)
    return np.log(p/(1-p))

def base_predict(data,tr,te):
    k=fit_kss(data['K9'][tr],data['kss_y'][tr],data['subjects'][tr],data['keys'][tr],data['K9'][te])
    f=fit_future(data['Xbase'][tr],data['Xcontext40'][tr],data['y'][tr],data['subjects'][tr],data['Xbase'][te],data['Xcontext40'][te])
    return k,f

def main():
    path=OUT/'followup_protocol.json'
    if path.exists():raise RuntimeError('Follow-up already registered')
    dump(path,dict(status='registered_before_fitting',
        rationale='OR9 recovers9 missed positives but adds32 false-positive windows; optimal2threshold OR did not generalize. Learn joint evidence with one fixed2input logistic.',
        source_results_sha=sha(OUT/'primary_results.json'),
        inputs='logit(K9_score), logit(F_MEAN_score); C=.3; no interaction or parameter search',
        leakage_control='meta-training inputs cross-fitted inside each inner training population; never reuse outer-globalOOF for inner training',
        evaluation='same235 rows and original13 outer/3inner person partitions',
        thresholds=['personBA','recall within2pp of optimalBA','same innerFPR budget as primaryF'],
        stop='After this one fusion family, finish paired uncertainty/error analysis; no more model grids in this run',
        interpretation='adaptive development followup on already studied data, not independent confirmation'))
    d=loadz(OUT/'paired_dataset.npz');old=loadz(OUT/'primary_scores.npz');s=d['subjects'];y=d['y'];n=len(y)
    folds=json.loads((R1/'split.json').read_text(encoding='utf-8'))['outer_folds']
    p=np.full(n,np.nan);inner=np.full((len(folds),n),np.nan);audits=[];base_fits=0;meta_fits=0
    for i,fold in enumerate(folds):
        for sf in fold['inner_val_folds']:
            train=np.flatnonzero(np.isin(s,sf['inner_train_subjects']));val=np.flatnonzero(np.isin(s,sf['inner_val_subjects']))
            koo=np.full(len(train),np.nan);foo=np.full(len(train),np.nan)
            for aa,bb in split_groups(s[train]):
                tr,te=train[aa],train[bb]
                koo[bb],foo[bb]=base_predict(d,tr,te);base_fits+=3
                assert not set(s[tr])&set(s[te]) and not set(s[tr])&set(s[val]) and fold['heldout_subject'] not in s[tr]
                audits.append(dict(outer_heldout=fold['heldout_subject'],inner_validation=np.unique(s[val]),meta_target_people=np.unique(s[te]),base_fit_people=np.unique(s[tr])))
            z=logits(koo,foo)
            ze=logits(old['K9_inner'][i,val],old['F_inner'][i,val])
            inner[i,val],_=old_fit(z,y[train],s[train],ze,'C_weighted');meta_fits+=1
        tr=np.flatnonzero(s!=fold['heldout_subject']);te=np.flatnonzero(s==fold['heldout_subject'])
        z=logits(old['K9_inner'][i,tr],old['F_inner'][i,tr]);ze=logits(old['K9_score'][te],old['F_score'][te])
        p[te],_=old_fit(z,y[tr],s[tr],ze,'C_weighted');meta_fits+=1
        print('STACK fold',i+1,'/13',flush=True)
    pred={k:np.zeros(n,bool) for k in ('Stack_ba','Stack_recall_near_ba','Stack_matched')};records=[]
    for i,fold in enumerate(folds):
        tr=s!=fold['heldout_subject'];te=~tr;r=dict(heldout=fold['heldout_subject'])
        for policy in ('ba','recall_near_ba'):
            q=choose_threshold(y[tr],inner[i,tr],s[tr],policy)
            pred['Stack_'+policy][te]=p[te]>=q['threshold'];r[policy]=q
        budget=choose_threshold(y[tr],old['F_inner'][i,tr],s[tr])['person_fpr']
        cuts=threshold_grid(inner[i,tr]);pp=inner[i,tr][None,:]>=cuts[:,None]
        recall=pp@weights_for_rate(y[tr],s[tr],1);fpr=pp@weights_for_rate(y[tr],s[tr],0)
        eligible=np.flatnonzero(fpr<=budget+1e-12)
        j=max(eligible,key=lambda j:(round(float(recall[j]),12),-round(float(fpr[j]),12),float(cuts[j])))
        pred['Stack_matched'][te]=p[te]>=cuts[j]
        r['matched']=dict(threshold=float(cuts[j]),budget=float(budget),inner_recall=float(recall[j]),inner_fpr=float(fpr[j]));records.append(r)
    evaluations={a:summarize(y,v,s,d['current_y'].astype(bool)) for a,v in pred.items()}
    np.savez_compressed(OUT/'stack_scores.npz',score=p,inner=inner,**{a+'_prediction':v for a,v in pred.items()})
    dump(OUT/'stack_results.json',dict(status='complete',evaluations=evaluations,thresholds=records,
        crossfit_audit=audits,new_base_fits=base_fits,new_meta_fits=meta_fits,
        protocol_sha=sha(path),primary_scores_sha=sha(OUT/'primary_scores.npz')))
    for a,v in evaluations.items():print('RESULT',a,json.dumps(v['metrics']),json.dumps(v['groups']),flush=True)

if __name__=='__main__':main()
