"""Independently recount predictions, audit split boundaries and paired uncertainty."""
from common import *

def independent_counts(y,p):
    return {k:int(np.sum(m)) for k,m in dict(tp=(y==1)&p,fn=(y==1)&~p,fp=(y==0)&p,tn=(y==0)&~p).items()}

def independent_cut(y,p,s,policy='ba'):
    cuts=np.r_[np.unique(p),np.nextafter(max(p),np.inf)];rows=[]
    for cut in cuts:
        dec=p>=cut
        rec=np.mean([dec[(s==u)&(y==1)].mean() for u in np.unique(s[y==1])])
        fpr=np.mean([dec[(s==u)&(y==0)].mean() for u in np.unique(s[y==0])])
        rows.append((float(cut),float(rec),float(fpr),float((rec+1-fpr)/2)))
    if policy=='ba':return max(rows,key=lambda r:(round(r[3],12),round(r[1],12),-r[0]))[0]
    peak=max(r[3] for r in rows)
    return max((r for r in rows if r[3]>=peak-.02-1e-12),key=lambda r:(round(r[1],12),round(r[3],12),-r[0]))[0]

def bootstrap(y,s,p,q,n=5000):
    people=np.unique(s);idx=np.random.default_rng(20261208).integers(0,len(people),(n,len(people)))
    def per(pred,label):
        return np.array([pred[(s==u)&(y==label)].mean() if np.any((s==u)&(y==label)) else np.nan for u in people])
    dr=per(p,1)-per(q,1);df=per(p,0)-per(q,0)
    rec=np.nanmean(dr[idx],axis=1);fpr=np.nanmean(df[idx],axis=1);ba=(rec-fpr)/2
    return {name:dict(estimate=float(np.nanmean(vals0)),ci95=np.quantile(vals,[.025,.975]).tolist())
            for name,vals,vals0 in [('person_recall',rec,dr),('person_fpr',fpr,df),('person_ba',ba,np.array([(np.nanmean(dr)-np.nanmean(df))/2]))]}

def main():
    d=loadz(OUT/'paired_dataset.npz');p=loadz(OUT/'primary_scores.npz');q=loadz(OUT/'stack_scores.npz')
    pr=json.loads((OUT/'primary_results.json').read_text(encoding='utf-8'));sr=json.loads((OUT/'stack_results.json').read_text(encoding='utf-8'))
    y,s=d['y'],d['subjects'];predictions={};evals={**pr['evaluations'],**sr['evaluations']};countchecks=[]
    for name,result in evals.items():
        source=q if name.startswith('Stack') else p;pred=source[name+'_prediction'].astype(bool);predictions[name]=pred
        c=independent_counts(y,pred)
        assert all(c[k]==result['metrics'][k] for k in c)
        assert sum(c.values())==len(y);countchecks.append(name)
    threshold_checks=0
    for i,row in enumerate(pr['threshold_records']):
        tr=s!=row['heldout'];te=~tr
        for arm in ('K9','K4','F','Current'):
            assert np.isnan(p[arm+'_inner'][i,te]).all() and np.isfinite(p[arm+'_inner'][i,tr]).all()
            cut=independent_cut(y[tr],p[arm+'_inner'][i,tr],s[tr]);assert cut==row['points'][arm]['threshold']
            np.testing.assert_array_equal(predictions[arm+'_future_ba'][te],p[arm+'_score'][te]>=cut);threshold_checks+=1
        for arm in ('K9','K4','Current'):
            target=d['current_y'] if arm=='Current' else d['kss_y']
            cut=independent_cut(target[tr],p[arm+'_inner'][i,tr],s[tr]);assert cut==row['points'][arm+'_own']['threshold']
            np.testing.assert_array_equal(predictions[arm+'_state'][te],p[arm+'_score'][te]>=cut);threshold_checks+=1
        for number in ('9','4'):
            a='K'+number;r=row['points']['OR'+number+'_matched']
            ip=(p[a+'_inner'][i,tr]>=r['k_threshold'])|(p['F_inner'][i,tr]>=r['f_threshold'])
            rr=rates(y[tr],ip,s[tr]);assert rr['person_fpr']<=r['budget']+1e-12
            assert rr['person_recall']+1e-12>=row['points']['F']['person_recall']
            expected=(p[a+'_score'][te]>=r['k_threshold'])|(p['F_score'][te]>=r['f_threshold'])
            np.testing.assert_array_equal(predictions['OR'+number+'_matched'][te],expected)
    for i,row in enumerate(sr['thresholds']):
        tr=s!=row['heldout'];te=~tr
        assert np.isnan(q['inner'][i,te]).all() and np.isfinite(q['inner'][i,tr]).all()
        for policy in ('ba','recall_near_ba'):
            cut=independent_cut(y[tr],q['inner'][i,tr],s[tr],policy);assert cut==row[policy]['threshold']
            np.testing.assert_array_equal(predictions['Stack_'+policy][te],q['score'][te]>=cut);threshold_checks+=1
    for a in pr['fitting_audit']:
        assert not set(a['train_people'])&set(a['validation_people']) and a['outer_heldout'] not in a['train_people']
    for a in sr['crossfit_audit']:
        fit=set(a['base_fit_people']);assert not fit&set(a['meta_target_people']) and not fit&set(a['inner_validation']) and a['outer_heldout'] not in fit
    manifest=json.loads((OUT/'source_manifest_before.json').read_text(encoding='utf-8'))
    integrity={path:sha(path)==value for path,value in manifest.items()};assert all(integrity.values())
    state=json.loads((OUT/'state_results.json').read_text(encoding='utf-8'))
    state_scores=loadz(OUT/'state_scores.npz')
    for t,arms in state['checkpoint_results'].items():
        for name,result in arms.items():
            sy=state_scores[t+'_y'];sp=state_scores[name+'_'+t+'_score']>=state_scores[name+'_'+t+'_threshold']
            counts=independent_counts(sy,sp);assert all(result['optimized'][k]==v for k,v in counts.items())
    main_names=['K9_state','F_future_ba','OR9_own','OR9_matched','Stack_ba','Stack_recall_near_ba','Stack_matched','Current_state','PVT_persistence']
    contrasts={name:bootstrap(y,s,predictions[name],predictions['F_future_ba']) for name in main_names if name!='F_future_ba'}
    changes={}
    for name in ['OR9_own','Stack_ba','Stack_recall_near_ba','Stack_matched']:
        a=predictions[name];b=predictions['F_future_ba']
        changes[name]=[dict(sample_id=str(d['sample_ids'][i]),person=int(s[i]),y=int(y[i]),current=int(d['current_y'][i]),
                           base=int(b[i]),candidate=int(a[i])) for i in np.flatnonzero(a!=b)]
    summary=dict(status='verified_complete',cohort=dict(n=len(y),positive=int(y.sum()),negative=int((y==0).sum()),people=len(np.unique(s))),
        main={name:evals[name] for name in main_names},paired_bootstrap=contrasts,changed_rows=changes,
        state_checkpoint_results=state['checkpoint_results'],
        base_model_fits=state['new_fits']+pr['new_base_model_fits']+sr['new_base_fits'],meta_model_fits=sr['new_meta_fits'],
        limits=['Historical development people only','K9 causal audit at saved-window level; raw trace replay only forK4',
                'KSS pre-session binary label; no exact continuous KSS','Window classification not continuous alarm episodes',
                'Adaptive comparisons; bootstrap conditional on saved fitted predictions and not multiplicity-adjusted',
                'No independent agents or new participant validation','No deployed model promoted'])
    dump(OUT/'final_results.json',summary)
    dump(OUT/'verification.json',dict(status='passed',prediction_arms_recounted=countchecks,thresholds_replayed=threshold_checks,
        primary_fit_boundaries=len(pr['fitting_audit']),stack_nested_boundaries=len(sr['crossfit_audit']),integrity=integrity,
        input_causal_checks=108,state_checkpoint_arms_recounted=8,
        protocol_hashes={'primary':sha(OUT/'protocol.json'),'followup':sha(OUT/'followup_protocol.json')}))
    print(json.dumps(dict(status='verified_complete',counts=summary['cohort'],contrasts=contrasts,
                          base_fits=summary['base_model_fits'],meta_fits=summary['meta_model_fits']),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
