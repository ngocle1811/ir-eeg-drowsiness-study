"""Nested person-held-out KSS/F_MEAN comparisons on exactly the same windows."""
from common import *

ARMS=('K9','K4','F','Current')

def weights_for_rate(y,s,label):
    w=np.zeros(len(y));people=np.unique(s[y==label])
    for u in people:
        m=(s==u)&(y==label);w[m]=1/(len(people)*m.sum())
    return w

def threshold_grid(p):return np.r_[np.unique(p),np.nextafter(np.max(p),np.inf)]

def matched_or(y,s,k,f,budget):
    kt,ft=threshold_grid(k),threshold_grid(f)
    decisions=(k[None,None,:]>=kt[:,None,None])|(f[None,None,:]>=ft[None,:,None])
    rec=np.einsum('ijn,n->ij',decisions,weights_for_rate(y,s,1))
    fpr=np.einsum('ijn,n->ij',decisions,weights_for_rate(y,s,0))
    eligible=np.flatnonzero(fpr.ravel()<=budget+1e-12)
    rr=rec.ravel()[eligible];ff=fpr.ravel()[eligible]
    # Prefer no KSS contribution if predictions and rates are otherwise tied.
    order=np.lexsort((-eligible,np.round(ff,12),-np.round(rr,12)))
    winner=eligible[order[0]];i,j=np.unravel_index(winner,rec.shape)
    return dict(k_threshold=float(kt[i]),f_threshold=float(ft[j]),inner_recall=float(rec[i,j]),inner_fpr=float(fpr[i,j]),budget=float(budget))

def fit_all(data,tr,te):
    out={};s=data['subjects'];y=data['y'];keys=data['keys']
    for name in ('K9','K4'):
        out[name]=fit_kss(data[name][tr],data['kss_y'][tr],s[tr],keys[tr],data[name][te])
    out['F']=fit_future(data['Xbase'][tr],data['Xcontext40'][tr],y[tr],s[tr],data['Xbase'][te],data['Xcontext40'][te])
    cy=data['current_y'][tr]
    if len(np.unique(cy))==1:out['Current']=np.full(len(te),float(cy[0]))
    else:out['Current']=old_fit(data['Xbase'][tr],cy,s[tr],data['Xbase'][te],'C_weighted')[0]
    return out

def evaluate(data,outer,inner,folds):
    y,s,current=data['y'],data['subjects'],data['current_y'].astype(bool);n=len(y)
    names=[f'{a}_future_ba' for a in ARMS]+['F_recall_near_ba','K9_state','K4_state','Current_state',
        'OR9_own','OR4_own','OR9_matched','OR4_matched','K9_matched','K4_matched','PVT_persistence','Majority']
    preds={k:np.zeros(n,bool) for k in names};records=[]
    for i,f in enumerate(folds):
        tr=s!=f['heldout_subject'];te=~tr;points={};r=dict(heldout=f['heldout_subject'])
        for a in ARMS:
            points[a]=choose_threshold(y[tr],inner[a][i,tr],s[tr])
            preds[a+'_future_ba'][te]=outer[a][te]>=points[a]['threshold']
        rn=choose_threshold(y[tr],inner['F'][i,tr],s[tr],'recall_near_ba')
        preds['F_recall_near_ba'][te]=outer['F'][te]>=rn['threshold']
        for a in ('K9','K4','Current'):
            target=data['current_y'] if a=='Current' else data['kss_y']
            q=choose_threshold(target[tr],inner[a][i,tr],s[tr]);points[a+'_own']=q
            preds[a+'_state'][te]=outer[a][te]>=q['threshold']
        budget=points['F']['person_fpr']
        for a,num in [('K9','9'),('K4','4')]:
            preds['OR'+num+'_own'][te]=preds[a+'_state'][te]|preds['F_future_ba'][te]
            q=matched_or(y[tr],s[tr],inner[a][i,tr],inner['F'][i,tr],budget)
            preds['OR'+num+'_matched'][te]=(outer[a][te]>=q['k_threshold'])|(outer['F'][te]>=q['f_threshold'])
            points['OR'+num+'_matched']=q
            # All-zero second score with a threshold above zero reduces OR to K alone.
            kk=threshold_grid(inner[a][i,tr]);pp=inner[a][i,tr][None,:]>=kk[:,None]
            rr=pp@weights_for_rate(y[tr],s[tr],1);ff=pp@weights_for_rate(y[tr],s[tr],0)
            elig=np.flatnonzero(ff<=budget+1e-12);j=max(elig,key=lambda j:(round(float(rr[j]),12),-round(float(ff[j]),12),float(kk[j])))
            preds[a+'_matched'][te]=outer[a][te]>=kk[j]
            points[a+'_matched']=dict(threshold=float(kk[j]),budget=float(budget))
        preds['PVT_persistence'][te]=current[te]
        preds['Majority'][te]=int(y[tr].sum()>len(y[tr])/2)
        r['points']=points;r['F_recall_near_ba']=rn;records.append(r)
    evaluations={name:summarize(y,p,s,current) for name,p in preds.items()}
    return evaluations,preds,records

def main():
    data=loadz(OUT/'paired_dataset.npz');s=data['subjects'];n=len(s)
    folds=json.loads((R1/'split.json').read_text(encoding='utf-8'))['outer_folds']
    outer={a:np.full(n,np.nan) for a in ARMS};inner={a:np.full((len(folds),n),np.nan) for a in ARMS};audit=[]
    for i,f in enumerate(folds):
        te=np.flatnonzero(s==f['heldout_subject']);tr=np.flatnonzero(s!=f['heldout_subject'])
        for sf in f['inner_val_folds']:
            fit=np.flatnonzero(np.isin(s,sf['inner_train_subjects']));val=np.flatnonzero(np.isin(s,sf['inner_val_subjects']))
            assert not set(s[fit])&set(s[val]) and not set(s[te])&set(s[fit])
            p=fit_all(data,fit,val)
            for a in ARMS:inner[a][i,val]=p[a]
            audit.append(dict(outer_heldout=f['heldout_subject'],stage='inner',train_people=np.unique(s[fit]),validation_people=np.unique(s[val])))
        p=fit_all(data,tr,te)
        for a in ARMS:
            outer[a][te]=p[a]
            assert np.isfinite(inner[a][i,tr]).all() and np.isnan(inner[a][i,te]).all()
        audit.append(dict(outer_heldout=f['heldout_subject'],stage='outer',train_people=np.unique(s[tr]),validation_people=np.unique(s[te])))
        print('FORECAST fold',i+1,'/',len(folds),'person',f['heldout_subject'],flush=True)
    evaluation,preds,decisions=evaluate(data,outer,inner,folds)
    payload={k:data[k] for k in ('y','subjects','keys','t','sample_ids','kss_y','current_y','old_indices')}
    for a in ARMS:payload[a+'_score']=outer[a];payload[a+'_inner']=inner[a]
    for a,p in preds.items():payload[a+'_prediction']=p
    np.savez_compressed(OUT/'primary_scores.npz',**payload)
    dump(OUT/'primary_results.json',dict(status='complete',evaluations=evaluation,threshold_records=decisions,
        fitting_audit=audit,new_base_model_fits=len(audit)*5,protocol_sha=sha(OUT/'protocol.json'),data_sha=sha(OUT/'paired_dataset.npz'),
        matched_budget='selected at equal development person-FPR; outer FPR need not match',
        not_continuous_alert_evaluation=True))
    for a,r in evaluation.items():print('RESULT',a,json.dumps(r['metrics']),flush=True)

if __name__=='__main__':main()
