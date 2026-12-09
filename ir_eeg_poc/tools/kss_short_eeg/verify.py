from shared import *
from run import primary_matrices
from prepare import ratios,eye_features

def check_model(m,x,y,s,keys,xe,p,soft=None):
    w=C.session_weights(y,s,keys);sc=StandardScaler().fit(x,sample_weight=w)
    np.testing.assert_array_equal(sc.mean_,m['mean']);np.testing.assert_array_equal(sc.scale_,m['scale'])
    assert m['train_people']==np.unique(s).tolist() and m['n']==len(y)
    np.testing.assert_allclose(replay(m,xe),p,atol=1e-12,rtol=0)
    z=sc.transform(x); coef=np.asarray(m['coef'])
    residual=(expit(z@coef+m['intercept'])-(y if soft is None else soft))*w
    gradient=np.r_[z.T@residual+coef/.3,residual.sum()]/w.sum()
    maximum=float(np.max(np.abs(gradient)))
    assert maximum<1e-5,maximum
    return maximum

def threshold(y,p):
    levels=np.r_[np.unique(p),np.nextafter(p.max(),np.inf)]
    decisions=p[:,None]>=levels[None,:];recall=decisions[y==1].mean(0);fpr=decisions[y==0].mean(0)
    ba=(recall+1-fpr)/2
    j=min(range(len(levels)),key=lambda i:(-round(float(ba[i]),12),-round(float(recall[i]),12),levels[i]))
    return levels[j]

def independent_metrics(y,p,expected):
    tp=int(np.sum((y==1)&p));fn=int(np.sum((y==1)&~p));fp=int(np.sum((y==0)&p));tn=int(np.sum((y==0)&~p))
    for k,v in dict(tp=tp,fn=fn,fp=fp,tn=tn).items():assert expected[k]==v
    assert abs(expected['pooled_ba']-(tp/(tp+fn)+tn/(tn+fp))/2)<1e-12

def synthetic():
    t=np.arange(3840)/128
    wave=np.sin(2*np.pi*2*t)+2*np.sin(2*np.pi*6*t)+.5*np.sin(2*np.pi*10*t)+np.sin(2*np.pi*18*t)
    x=np.tile(wave,(4,1));expected=np.log([1,4,.25])
    np.testing.assert_allclose(ratios(x),expected,atol=1e-8,rtol=0)
    np.testing.assert_allclose(ratios(3*x),ratios(x),atol=1e-8,rtol=0)
    changed=x.copy();changed[0]+=30*np.sin(2*np.pi*6*t)
    np.testing.assert_allclose(ratios(changed),ratios(x),atol=1e-8,rtol=0)
    np.testing.assert_allclose(eye_features(np.ones((2,3840))),[np.log(1e-12),np.log(1e-12),0],atol=1e-12)
    assert abs(eye_features(np.stack([wave,-wave]))[-1]-1)<1e-12
    return dict(passed=5,known_band_ratios=ratios(x))

def main():
    d=load(OUT/'data.npz'); ix=d['paired_index'];s=d['subjects'][ix];y=d['y'][ix];keys=d['keys'][ix]
    x=primary_matrices(d);models=read(OUT/'models.json');prov=read(OUT/'provenance.json')
    scores=load(OUT/'scores.npz');cache=load(OUT/'teacher_cache.npz');targets=load(OUT/'teacher_targets.npz')
    mappings=load(OUT/'shuffle_mapping.npz')['mapping'];r=read(OUT/'results.json')
    folds=read(OUT/'folds.json')['paired'];scopes,requested=B.make_scopes(folds)
    assert json.loads(json.dumps(scopes))==prov['scopes']
    assert prov['requested']==[dict(train=list(a),evaluate=sorted(b)) for a,b in requested.items()]
    seen=set();grad=[];replays=0;boundaries=0
    for j,req in enumerate(prov['requested']):B.check_mapping(mappings[j],s,d['session_order'][ix],req['train'])
    for rec in models['teachers']:
        j,a=rec['fit_id'],rec['arm'];assert (j,a) not in seen;seen.add((j,a))
        tr=np.asarray(rec['train']);te=np.asarray(rec['evaluate']);req=prov['requested'][j]
        np.testing.assert_array_equal(tr,np.flatnonzero(np.isin(s,req['train'])))
        np.testing.assert_array_equal(te,np.flatnonzero(np.isin(s,req['evaluate'])))
        assert not set(s[tr])&set(s[te])
        other=np.ones(len(y),bool);other[te]=False;assert np.isnan(cache[a][j,other]).all()
        xx=x[a][tr]
        if a=='CAM_SHUFFLE3':xx=np.c_[x['CAM'][tr],d['eeg3'][mappings[j,tr]]]
        grad.append(check_model(rec['model'],xx,y[tr],s[tr],keys[tr],x[a][te],cache[a][j,te]));replays+=1
    assert len(seen)==len(requested)*len(TEACHERS)
    for j,scope in enumerate(scopes):
        train=np.isin(s,scope['train'])
        for a in TEACHERS:
            assert np.isnan(targets[a][j,~train]).all()
            for u in scope['train']:
                allowed=tuple(p for p in scope['train'] if p!=u);fid=list(requested).index(allowed)
                assert not set(allowed)&(set(scope['evaluate'])|{scope['outer_person'],u})
                np.testing.assert_array_equal(targets[a][j,s==u],cache[a][fid,s==u]);boundaries+=1
    seen=set()
    for rec in models['students']:
        j,a=rec['scope_id'],rec['arm'];assert (j,a) not in seen;seen.add((j,a));scope=scopes[j]
        tr=np.asarray(rec['train']);te=np.asarray(rec['evaluate'])
        np.testing.assert_array_equal(tr,np.flatnonzero(np.isin(s,scope['train'])))
        np.testing.assert_array_equal(te,np.flatnonzero(np.isin(s,scope['evaluate'])))
        for u in scope['train']:
            assert prov['requested'][rec['donors'][str(u)]]['train']==[p for p in scope['train'] if p!=u]
        soft=None if a=='HARD' else .7*y[tr]+.15 if a=='SMOOTH' else .7*y[tr]+.3*targets[a][j,tr]
        score=scores[a+'_outer'][0] if scope['inner_fold'] is None else scores[a+'_inner'][scope['outer_index']]
        cam=d['camera'][:,ix]
        grad.append(check_model(rec['model'],cam[0,tr],y[tr],s[tr],keys[tr],cam[0,te],score[te],soft));replays+=1
        if scope['inner_fold'] is None:
            for k in [1,2]:
                np.testing.assert_allclose(replay(rec['model'],cam[k,te]),scores[a+'_outer'][k,te],atol=1e-12,rtol=0);replays+=1
    assert len(seen)==len(scopes)*len(STUDENTS)
    for rec in models['all36']:
        tr=np.asarray(rec['train']);te=np.asarray(rec['evaluate']);j=rec['outer_index'];ss=d['subjects'];yy=d['y']
        assert not set(ss[tr])&(set(ss[te])|{rec['heldout_person']})
        p=scores['ALL36_outer'][0] if rec['is_outer'] else scores['ALL36_inner'][j]
        grad.append(check_model(rec['model'],d['camera'][0,tr],yy[tr],ss[tr],d['keys'][tr],d['camera'][0,te],p[te]));replays+=1
        if rec['is_outer']:
            for k in [1,2]:
                np.testing.assert_allclose(replay(rec['model'],d['camera'][k,te]),scores['ALL36_outer'][k,te],atol=1e-12,rtol=0);replays+=1
    threshold_checks=0;cells=0
    configurations=[(a,r['primary'][a],y,s,folds) for a in STUDENTS]+[
        ('T_'+a,r['direct_teachers'][a],y,s,folds) for a in TEACHERS]+[
        ('ALL36',r['all36_camera_only'],d['y'],d['subjects'],prov['all36_folds'])]
    for a,report,yy,ss,ff in configurations:
        for j,f in enumerate(ff):
            tr=np.isin(ss,f['dev_pool_subjects']);te=ss==f['heldout_subject'];p=scores[a+'_inner'][j]
            assert np.isnan(p[te]).all() and np.isfinite(p[tr]).all()
            cut=threshold(yy[tr],p[tr])
            np.testing.assert_array_equal(scores[a+'_threshold'][te],np.full(te.sum(),cut));threshold_checks+=1
        for k,p in enumerate(scores[a+'_outer']):
            pred=p>=scores[a+'_threshold'];np.testing.assert_array_equal(pred,scores[a+'_prediction'][k])
            independent_metrics(yy,pred,report['rolling'][k]);independent_metrics(yy,p>=.5,report['fixed_half'][k]);cells+=2
    audit=read(OUT/'data_audit.json');assert audit['data_sha']==sha(OUT/'data.npz')
    assert len(audit['camera_checks'])==108 and len(audit['eeg_checks'])==29
    for p,h in audit['source_code'].items():assert sha(p)==h,p
    for p,h in read(OUT/'fit_code_before.json').items():assert sha(p)==h,p
    protected={p:sha(p)==h for p,h in read(OUT/'protected_before.json').items()};assert all(protected.values())
    dump(OUT/'verification.json',dict(status='passed',models=len(grad),saved_model_replays=replays,
        scaler_checks=len(grad),maximum_objective_gradient=max(grad),ancestor_checks=boundaries,
        shuffle_scopes=len(mappings),threshold_checks=threshold_checks,metric_cells=cells,
        camera_future_invariance_checks=216,eeg_eog_future_invariance_checks=58,synthetic=synthetic(),
        protected=protected,independent_agent=False))
    print('VERIFIED',len(grad),'models;',replays,'replays;',threshold_checks,'thresholds;',cells,'metric cells',flush=True)

if __name__=='__main__':main()
