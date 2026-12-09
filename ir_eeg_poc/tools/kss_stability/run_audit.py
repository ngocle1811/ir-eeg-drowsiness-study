"""Reconstruct old outer fits, freeze models across time, and audit alarm budgets."""
from audit_common import *
from sklearn.metrics import roc_auc_score,brier_score_loss

def metrics(y,p,s,score_value=None):
    r=rates(y,p,s)
    if score_value is not None:
        r.update(auc=float(roc_auc_score(y,score_value)),brier=float(brier_score_loss(y,score_value)))
    return r

def main():
    assert (OUT/'protocol.json').exists()
    if (OUT/'results.json').exists() or (OUT/'scores.npz').exists():raise RuntimeError('Audit outputs already exist')
    dump(OUT/'code_before.json',{str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    d=loadz(OLD/'state_dataset.npz');old=loadz(OLD/'scores.npz');folds=read(OLD/'folds.json')
    data={t:{k:v[d['t']==t] for k,v in d.items() if k!='feature_names'} for t in TIMES}
    for name in ('key','subject','kss','label','test'):
        np.testing.assert_array_equal(data[120][name],data[180][name])
    y=data[120]['label'];s=data[120]['subject'];keys=data[120]['key'];models={};payload={};traces=[];matrices={};replays=[]
    for arm in ARMS:
        models[arm]={};matrices[arm]={}
        for train_time in TIMES:
            x=data[train_time][arm];models[arm][train_time]={}
            score_arrays={t:np.full(len(y),np.nan) for t in TIMES};cuts={p:np.full(len(y),np.nan) for p in ('original','budget20')}
            for u in np.unique(s):
                f=next(f for f in folds if f['checkpoint']==train_time and f['arm']==arm and f['heldout_person']==u)
                tr=np.asarray(f['train']);te=np.asarray(f['test']);inner=np.asarray(f['inner_scores'])
                assert np.array_equal(tr,np.flatnonzero(s!=u)) and np.array_equal(te,np.flatnonzero(s==u))
                validation=[]
                for split in f['inner_splits']:
                    a=np.asarray(split['train']);b=np.asarray(split['validation'])
                    assert u not in s[a] and u not in s[b] and not set(s[a])&set(s[b])
                    assert set(a)|set(b)==set(tr) and not set(a)&set(b);validation.extend(b.tolist())
                assert sorted(validation)==tr.tolist()
                model=fit(x[tr],y[tr],s[tr],keys[tr]);models[arm][train_time][int(u)]=model
                for test_time in TIMES:score_arrays[test_time][te]=score(model,data[test_time][arm][te])
                cut=choose_budget(y[tr],inner)
                cuts['original'][te]=f['threshold'];cuts['budget20'][te]=cut['threshold']
                traces.append(dict(arm=arm,train_time=train_time,heldout_person=int(u),train_indices=tr,test_indices=te,
                    inner_splits=f['inner_splits'],inner_scores=inner,original_threshold=f['threshold'],budget_choice=cut,
                    model={k:v for k,v in model.items() if k!='weights'},training_weight_sum=float(model['weights'].sum())))
            # Require diagonal replay before interpreting any new cross-time cell.
            np.testing.assert_allclose(score_arrays[train_time],old[f'{train_time}_{arm}_score'],atol=1e-12,rtol=0)
            np.testing.assert_array_equal(cuts['original'],old[f'{train_time}_{arm}_threshold'])
            np.testing.assert_array_equal(score_arrays[train_time]>=cuts['original'],old[f'{train_time}_{arm}_score']>=old[f'{train_time}_{arm}_threshold'])
            replays.append(dict(arm=arm,train_time=train_time,max_score_error=float(np.max(np.abs(score_arrays[train_time]-old[f'{train_time}_{arm}_score'])))))
            matrices[arm][str(train_time)]={}
            for test_time,p in score_arrays.items():
                assert np.isfinite(p).all()
                matrices[arm][str(train_time)][str(test_time)]={}
                payload[f'p_{arm}_{train_time}_{test_time}']=p
                for policy,c in cuts.items():
                    value=metrics(y,p>=c,s,p);matrices[arm][str(train_time)][str(test_time)][policy]=value
                    print('CELL',arm,train_time,'->',test_time,policy,'TP',value['tp'],'FP',value['fp'],'BA',round(value['pooled_ba'],5),flush=True)
            for policy,c in cuts.items():payload[f'cut_{arm}_{train_time}_{policy}']=c
    decomposition={};feature_names=d['feature_names'].tolist()
    for arm in ARMS:
        names=([n for n in feature_names if n!='yawn_frac'] if arm==ARMS[0] else feature_names if arm=='enrolled10' else ['absolute_'+n for n in feature_names]+['delta_'+n for n in feature_names])
        pA=payload[f'p_{arm}_120_120'];pB=payload[f'p_{arm}_120_180'];pC=payload[f'p_{arm}_180_180']
        tA=payload[f'cut_{arm}_120_original'];tD=payload[f'cut_{arm}_180_original']
        assert np.all((tA>0)&(tA<1)&(tD>0)&(tD<1))
        margins=np.c_[logit(pA)-logit(tA),logit(pB)-logit(tA),logit(pC)-logit(tA),logit(pC)-logit(tD)]
        changes=np.diff(margins,axis=1);feature_changes=[];cases=[]
        for i,(u,key) in enumerate(zip(s,keys)):
            contribution=models[arm][120][int(u)]['beta']*(data[180][arm][i]-data[120][arm][i]);feature_changes.append(contribution)
            np.testing.assert_allclose(contribution.sum(),changes[i,0],atol=1e-10,rtol=0)
            np.testing.assert_allclose(changes[i].sum(),margins[i,3]-margins[i,0],atol=1e-12,rtol=0)
            cases.append(dict(key=key,label=int(y[i]),predictions_A_B_C_D=(margins[i]>=0).astype(int),margins=margins[i],
                input_change=changes[i,0],model_refit_change=changes[i,1],threshold_change=changes[i,2],
                feature_input_contributions=dict(zip(names,contribution))))
        feature_changes=np.asarray(feature_changes);before=margins[:,0]>=0;after=margins[:,3]>=0
        decomposition[arm]=dict(sequence='A:model120/x120/cut120; B:model120/x180/cut120; C:model180/x180/cut120; D:model180/x180/cut180',
            metrics={letter:metrics(y,margins[:,i]>=0,s) for i,letter in enumerate('ABCD')},cases=cases,
            mean_absolute_component=dict(zip(['input','refit','threshold'],np.abs(changes).mean(0))),
            mean_absolute_input_feature_contribution=dict(zip(names,np.abs(feature_changes).mean(0))),
            newly_wrong=keys[(before==y)&(after!=y)],newly_correct=keys[(before!=y)&(after==y)],
            interpretation='Exact additive score-margin accounting in the specified order; not physiological causality and not observed changes in KSS')
    # The sole candidate comparison for the primary120s checkpoint and budget.
    a=payload['p_absolute_plus_enrolled20_120_120']>=payload['cut_absolute_plus_enrolled20_120_budget20']
    b=payload['p_enrolled10_120_120']>=payload['cut_enrolled10_120_budget20']
    per_person=[]
    for u in np.unique(s):
        m=s==u;ma=metrics(y[m],a[m],s[m]);mb=metrics(y[m],b[m],s[m])
        per_person.append(dict(person=int(u),tp_gain=ma['tp']-mb['tp'],fp_change=ma['fp']-mb['fp']))
    largest=max(per_person,key=lambda r:(r['tp_gain'],-r['person']))['person'];keep=s!=largest
    reduced_a=metrics(y[keep],a[keep],s[keep]);reduced_b=metrics(y[keep],b[keep],s[keep])
    ma=metrics(y,a,s);mb=metrics(y,b,s)
    eligible=ma['tp']>mb['tp'] and ma['fp']/ma['negative']<=.2 and reduced_a['tp']>reduced_b['tp']
    comparison=dict(baseline10=mb,candidate20=ma,paired_interval=paired_interval(y,a,b,s),
        fixed_errors=keys[(b!=y)&(a==y)],new_errors=keys[(b==y)&(a!=y)],per_person=per_person,
        largest_gain_person=largest,without_largest_gain_person=dict(baseline10=reduced_b,candidate20=reduced_a),
        candidate_passes_development_gate=bool(eligible),
        limitation='Neither candidate has been confirmed on independent people; an observed FPR budget failure cannot be repaired using heldout labels')
    np.savez_compressed(OUT/'scores.npz',**payload,y=y,subject=s,key=keys)
    dump(OUT/'models_and_folds.json',traces);dump(OUT/'margin_decomposition.json',decomposition)
    dump(OUT/'results.json',dict(status='complete',fits=len(traces),matrices=matrices,primary_budget_comparison=comparison,
        diagonal_replays=replays,protocol_sha=sha(OUT/'protocol.json'),dataset_sha=sha(OLD/'state_dataset.npz'),
        input_fold_sha=sha(OLD/'folds.json'),scores_sha=sha(OUT/'scores.npz')))
    dump(OUT/'status.json',dict(status='running',stage='cross_time_and_budget_audit_complete',fits=len(traces)))
    print('DONE',len(traces),'fits; primary gate',eligible,'largest gain person',largest,flush=True)

if __name__=='__main__':main()
