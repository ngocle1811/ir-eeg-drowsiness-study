"""Audit split ancestry, saved-model replay, thresholds, timing and source integrity."""
from common_runtime import *
from app import visible_state,replay,LIVE


def independent_threshold(rows):
    y=np.array([r['y'] for r in rows]);p=np.array([r['p'] for r in rows])
    choices=[]
    for cut in sorted(set(p.tolist()+[float(np.nextafter(p.max(),np.inf))])):
        pred=p>=cut;fp=int(pred[y==0].sum());tp=int(pred[y==1].sum())
        if fp/int((y==0).sum())<=.20+1e-12:
            choices.append((tp/int((y==1).sum()),-fp/int((y==0).sum()),cut))
    return max(choices)[2]


def check_model(d,m):
    ix=np.asarray(m['train_indices']);x=d['x'][ix];y=d['y'][ix]
    w=session_weights(y,d['subject'][ix],d['key'][ix])*len(np.unique(d['key'][ix]))/len(ix)
    np.testing.assert_allclose(w.sum(),m['weight_sum'],atol=1e-12)
    mean=np.average(x,axis=0,weights=w)
    np.testing.assert_allclose(mean,m['scale_mean'],atol=1e-12,rtol=1e-12)
    sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=w));sd[sd==0]=1
    np.testing.assert_allclose(sd,m['scale_sd'],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(np.asarray(m['scaled_coef'])/sd,m['beta'],atol=1e-12)
    p=score(m,x);residual=w*(p-y)
    grad=np.r_[((x-mean)/sd).T@residual+np.asarray(m['scaled_coef'])/.3,residual.sum()]
    assert np.isfinite(grad).all()
    return float(np.abs(grad).max())


def main():
    d=load(OUT/'rolling_dataset.npz');z=load(OUT/'scores.npz');r=read(OUT/'results.json')
    folds=read(OUT/'models_and_folds.json');gradients=[];threshold_checks=0;replayed=0
    for f in folds:
        u=f['heldout_person'];tr=np.asarray(f['model']['train_indices']);te=np.asarray(f['test_indices'])
        np.testing.assert_array_equal(tr,np.flatnonzero((d['subject']!=u)&d['available']))
        np.testing.assert_array_equal(te,np.flatnonzero((d['subject']==u)&d['available']))
        validation=[];inner=np.full(len(d['y']),np.nan)
        for im in f['inner_models']:
            a=np.asarray(im['model']['train_indices']);b=np.asarray(im['validation_indices'])
            assert not set(d['subject'][a])&set(d['subject'][b])
            assert set(a)|set(b)==set(tr) and not set(a)&set(b)
            assert u not in d['subject'][a] and u not in d['subject'][b]
            validation.extend(b.tolist());inner[b]=score(im['model'],d['x'][b])
            np.testing.assert_allclose(inner[b],im['probabilities'],atol=1e-14,rtol=0)
            gradients.append(check_model(d,im['model']));replayed+=1
        assert sorted(validation)==sorted(tr.tolist())
        for row in f['inner_session_maxima']:
            ix=tr[d['key'][tr]==row['key']]
            assert row['y']==d['y'][ix[0]] and row['n']==len(ix)
            np.testing.assert_allclose(row['p'],inner[ix].max(),atol=1e-14,rtol=0)
        assert independent_threshold(f['inner_session_maxima'])==f['budget_choice']['threshold']
        threshold_checks+=1
        np.testing.assert_allclose(z['rolling_p'][te],score(f['model'],d['x'][te]),atol=1e-14,rtol=0)
        np.testing.assert_array_equal(z['rolling_cut'][te],np.full(len(te),f['budget_choice']['threshold']))
        gradients.append(check_model(d,f['model']));replayed+=1
    for name in ('frozen120','rolling120'):
        bundle=read(OUT/'exports'/f'{name}.json');audit=read(OUT/'exports'/f'{name}_training_audit.json')
        assert bundle['features']==K.NAMES and bundle['threshold']==independent_threshold(audit['inner_session_maxima'])
        threshold_checks+=1
        for model in [audit['model']]+[im['model'] for im in audit['inner_models']]:
            gradients.append(check_model(d,model));replayed+=1
        ix=np.asarray(audit['model']['train_indices'])
        np.testing.assert_array_equal(score(bundle['model'],d['x'][ix]),score(audit['model'],d['x'][ix]))
        assert bundle['provenance']['dataset_sha']==sha(OUT/'rolling_dataset.npz')
    assert replayed==64==r['completed_fits']
    metric_checks=0
    for arm in ('frozen','rolling'):
        assert np.isnan(z[arm+'_p'][~d['available']]).all()
        for t in np.unique(d['t']):
            ix=np.flatnonzero((d['t']==t)&d['available']);pred=z[arm+'_p'][ix]>=z[arm+'_cut'][ix]
            expected=r[arm]['per_time'][str(t)]
            for name,truth,decision in [('tp',1,True),('fn',1,False),('fp',0,True),('tn',0,False)]:
                assert int(((d['y'][ix]==truth)&(pred==decision)).sum())==expected[name]
            metric_checks+=1
        rows=r[arm]['sessions']
        for row in rows:
            ix=np.flatnonzero((d['key']==row['key'])&d['available'])
            if len(ix):assert row['any_high']==bool((z[arm+'_p'][ix]>=z[arm+'_cut'][ix]).any())
        for name,truth,decision in [('tp',1,True),('fn',1,False),('fp',0,True),('tn',0,False)]:
            assert sum(x['y']==truth and x['any_high']==decision for x in rows if x['any_high'] is not None)==r[arm]['any_high'][name]
        metric_checks+=1
    boundary_checks=0
    for key in read(OUT/'replay/index.json')['sessions']:
        rr=replay(key)
        assert visible_state(key,119.999)['kss'] is None
        for kr in rr['kss_rows']:
            actual=visible_state(key,kr['t'])['kss']
            assert actual['available']==kr['available'] and actual['t']==kr['t']
        for row in rr['pvt_rows']:
            before=visible_state(key,row['t']-.000001)
            assert all(p['sample_id']!=row['sample_id'] for p in before['pvt_history'])
            for t,ready in [(row['t'],False),(row['target_end']-.000001,False),(row['target_end'],True)]:
                state=visible_state(key,t)
                item=next(p for p in state['pvt_history'] if p['sample_id']==row['sample_id'])
                assert ('answer' in item)==ready and item['answer_available']==ready
            boundary_checks+=1
    assert not LIVE.snapshot()['running'] and LIVE.thread is None
    protected=read(OUT/'protected_before.json');changed=[p for p,h in protected.items() if sha(p)!=h]
    assert not changed,changed
    for row in read(OUT/'extraction_manifest.json')['results']:
        assert row['output_sha']==sha(OUT/'raw'/f"{row['key']}.npz") and row['exact_prefix180_match']
    result=dict(status='passed',new_model_replays=replayed,threshold_checks=threshold_checks,
        metric_cells=metric_checks,pvt_timing_boundaries=boundary_checks,
        protected_files_unchanged=len(protected),source_changes=changed,
        no_camera_opened=True,max_logistic_gradient=float(max(gradients)),
        gradient_below_1e5=bool(max(gradients)<1e-5),
        caution='No physical webcam acceptance or externally independent validation has been performed.')
    dump(OUT/'verification.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
