"""Isolated, preregistered long-context KSS experiment; never changes prior runs."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import sys,json,csv,hashlib,importlib.util,warnings,itertools,time
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

HERE=Path(__file__).resolve().parent
POC=HERE.parents[1]
OUT=POC/'outputs/phong_long_context_20261209_side01'
ROLL=POC/'outputs/kss_rolling_runtime_20261209_run01'
SOURCE=POC/'plans/20261203_phong_kaggle_full_v2'
INPUT=POC/'outputs/phong_fair_comparison_v3_20261205/input/study_bags.pkl'
sys.path.insert(0,str(POC/'tools/kss_rolling_runtime'))
import common_runtime as R
import feature_engine as FE
spec=importlib.util.spec_from_file_location('long_route',POC/'plans/20261205_phong_fair_comparison_v3/route_a/route_a.py')
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
POLICIES={'roll120':120,'roll180':180,'roll300':300,'roll480':480,'roll600':600,'grow':0}
METHODS=['matched','phong_none','phong_teacher']
FIT_COUNTS={'matched':0,'phong':0,'teacher':0}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def dump(p,v):R.dump(p,v)
def sha(p):return R.sha(p)
def write_csv(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score(m,x):return expit(np.asarray(x)@np.asarray(m['beta'])+m['intercept'])
def rates(y,p,s):return R.rates(np.asarray(y),np.asarray(p,dtype=bool),np.asarray(s))

def register():
    assert not (OUT/'protocol.json').exists(),'Refuse protocol overwrite'
    OUT.mkdir(parents=True,exist_ok=True)
    keys=read(ROLL/'protocol.json')['sessions'];mod=R.E.original_module();durations=[]
    protected=[HERE/'PLAN.md',Path(__file__),INPUT,INPUT.with_suffix('.provenance.json'),
        R.E.DROZY/'KSS.txt',ROLL/'references.json',ROLL/'rolling_dataset.npz',ROLL/'scores.npz',
        R.PREFIX/'state_dataset.npz',ROLL/'results.json',ROLL/'extraction_manifest.json',
        SOURCE/'source_manifest.json']
    for key in keys:
        path=R.E.DROZY/'timestamps'/f'{key}.txt';ts=np.loadtxt(path);start=mod.pvt_t0(key)
        durations.append(dict(key=key,first_s=(mod.ts_to_dt(ts[0])-start).total_seconds(),
                             last_s=(mod.ts_to_dt(ts[-1])-start).total_seconds(),frames=len(ts)))
        protected.extend([path,ROLL/'raw'/f'{key}.npz'])
    protected.extend((SOURCE/'original').glob('*.py'))
    protected.extend((POC/'tools/kss_rolling_runtime').glob('*.py'))
    protected.extend([POC/'tools/kss_causal_prefix/build_data.py',POC/'tools/kss_stability/audit_common.py',
                      POC/'tools/kss_future_combination/common.py'])
    dump(OUT/'protected_before.json',{str(p):sha(p) for p in protected})
    dump(OUT/'duration_audit.json',dict(sessions=durations,at_least630s=sum(r['last_s']>=630 for r in durations),
        at_least660s=sum(r['last_s']>=660 for r in durations),continuous10min_after_warmup_testable=False))
    dump(OUT/'protocol.json',dict(status='locked_before_new_fits',policies=POLICIES,methods=METHODS,
        sessions=keys,update_s=30,last_s=600,label='Pre-session KSS>=6; no time-local sleep truth',
        features=R.K.NAMES,quality=FE.QUALITY,quality_requires_all_subwindows=True,
        personal_reference='Existing first three windows of earliest session; must already be available',
        primary_cut='inner out-of-person session maxima, <=20% low-KSS sessions alerted',
        secondary_cut=.5,phong_K=4,phong_alpha=.5,phong_C_grid=[.1,.3,1.],
        matched_C=.3,plan_sha=sha(HERE/'PLAN.md'),source_code_sha=sha(Path(__file__)),
        no_independent_confirmation=True,no_future_pvt_claim=True))
    print('REGISTERED; no sessions extend to 630 seconds',flush=True)

def vectors(raw,end,ref,retained):
    S=R.K.series(raw,end);valid=np.flatnonzero(S['valid']);rows={};checks={}
    ready=len(valid)>=720 and (retained or ref['ready_s']<=end)
    if ready:
        base=float(np.nanmedian(S['mar'][valid[:720]]))
        for stop in range(60,end+1,30):
            q=FE.coverage(S,stop-60,stop);f=R.K.window(S,stop-60,stop,base)
            checks[stop]=q['ok'] and f is not None
            if f is not None:rows[stop]=np.array([f[n] for n in R.K.NAMES])
    result={}
    for policy,width in POLICIES.items():
        if width and end<width:continue
        stops=list(range((end-width if width else 0)+60,end+1,30))
        ok=ready and all(checks.get(t,False) for t in stops)
        x=np.mean([rows[t] for t in stops],axis=0)-np.asarray(ref['baseline']) if ok else np.full(10,np.nan)
        if ok:assert np.isfinite(x).all()
        result[policy]=dict(available=bool(ok),x=x,n_windows=len(stops),
            valid_windows=sum(checks.get(t,False) for t in stops),history_start=end-width if width else 0,
            last_source_s=float(S['t'][-1]),reason='' if ok else 'reference_or_subwindow_quality')
    return result

def build():
    assert not (OUT/'dataset.npz').exists()
    proto=read(OUT/'protocol.json');refs=read(ROLL/'references.json')
    kss=np.loadtxt(R.E.DROZY/'KSS.txt',dtype=int);records=[];causal=[]
    for key in proto['sessions']:
        raw=load(ROLL/'raw'/f'{key}.npz');u,v=map(int,key.split('-'));ref=refs[str(u)]
        retained=key!=ref['key']
        assert not retained or int(ref['key'].split('-')[1])<v
        if not retained:
            q=FE.reference_from(raw,180);np.testing.assert_array_equal(q['baseline'],ref['baseline'])
            assert q['ready_s']==ref['ready_s']
        for end in range(120,601,30):
            vs=vectors(raw,end,ref,retained)
            for policy,r in vs.items():
                assert r['last_source_s']<end
                records.append(dict(key=key,subject=u,t=end,policy=policy,y=int(kss[u-1,v-1]>=6),
                    kss=int(kss[u-1,v-1]),retained=retained,**r))
            if end in (120,300,600):
                short=R.raw_prefix(raw,end);poison={k:v.copy() for k,v in raw.items()}
                future=raw['t']>=end
                for name in ('pts','box','mar_pfld'):poison[name][future]=1e8
                poison['face'][future]=False
                for variant in (short,poison):
                    z=vectors(variant,end,ref,retained)
                    for policy,r in vs.items():
                        assert r['available']==z[policy]['available']
                        np.testing.assert_array_equal(r['x'],z[policy]['x'])
                causal.append(dict(key=key,t=end,policies=list(vs),truncation=True,future_poison=True))
        print('FEATURES',key,len(records),flush=True)
    d={k:np.asarray([r[k] for r in records]) for k in records[0]}
    old=load(ROLL/'rolling_dataset.npz');ix=np.flatnonzero(d['policy']=='roll120')
    assert len(ix)==len(old['y'])
    for k in ('key','subject','t','y','available'):np.testing.assert_array_equal(d[k][ix],old[k])
    np.testing.assert_array_equal(d['x'][ix],old['x'])
    np.savez_compressed(OUT/'dataset.npz',**d)
    dump(OUT/'feature_checks.json',dict(status='passed',causal_checks=causal,exact_roll120_rows=len(ix),
        policies={p:dict(rows=int((d['policy']==p).sum()),available=int(((d['policy']==p)&d['available']).sum()))
                  for p in POLICIES},dataset_sha=sha(OUT/'dataset.npz')))
    print('DATA READY',len(records),flush=True)

def fit_matched(d,ix):
    x,y,s,keys=(d[k][ix] for k in ('x','y','subject','key'))
    w=R.session_weights(y,s,keys)*len(np.unique(keys))/len(ix)
    sc=StandardScaler().fit(x,sample_weight=w)
    lr=LogisticRegression(C=.3,max_iter=2500,tol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        lr.fit(sc.transform(x),y,sample_weight=w)
    beta=lr.coef_[0]/sc.scale_
    FIT_COUNTS['matched']+=1
    return dict(beta=beta,intercept=float(lr.intercept_[0]-beta@sc.mean_),
        train_people=np.unique(s),train_rows=ix,weight_sum=float(w.sum()))

def cut_for(d,ix,p):
    ys=[];ps=[]
    for key in np.unique(d['key'][ix]):
        jj=ix[d['key'][ix]==key];assert np.isfinite(p[jj]).all()
        ys.append(int(d['y'][jj[0]]));ps.append(float(p[jj].max()))
    return R.A.choose_budget(ys,ps,.20)

class Phong:
    def __init__(self):
        self.api=A.source_api(SOURCE)
        self.bags,self.provenance=A.load_input(INPUT,self.api)
        self.cols=[self.api.all_names.index(n) for n in R.K.NAMES]
        self.labels={};self.teacher_audit=[]
    def targets(self,train,teacher):
        key=(tuple(train),teacher)
        if key in self.labels:return self.labels[key]
        tr=[dict(self.bags[i],chunks=np.array(self.api.chunks(self.bags[i]['X'],4))) for i in train]
        models={};ys=[]
        for b in tr:
            u=int(b['subject'])
            if teacher and u not in models:
                others=[z for z in tr if z['subject']!=u]
                models[u]=self.api.Teacher(others,['pvt+face','eeg+face'],2)
                FIT_COUNTS['teacher']+=1
                self.teacher_audit.append(dict(training_people=sorted({int(z['subject']) for z in others}),recipient=u))
            ys.append(self.api.make_labels(b,models[u] if teacher else None,'kss_split',.5,2))
        self.labels[key]=(tr,ys)
        return tr,ys
    def fit(self,train,teacher,C):
        tr,ys=self.targets(train,teacher)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            f=self.api.student_fit(tr,ys,R.K.NAMES,2,C)
        cells=dict(zip(f.__code__.co_freevars,[z.cell_contents for z in f.__closure__]))
        lr,mu,sd=cells['m'],cells['mu'],cells['sd']
        beta=lr.coef_[0]/sd
        model=dict(beta=beta,intercept=float(lr.intercept_[0]-beta@mu),C=C,
            train_people=sorted({int(b['subject']) for b in tr}),train_bags=list(train))
        probe=np.array([b['X'].mean(0) for b in tr])
        np.testing.assert_allclose(score(model,probe[:,self.cols]),f(probe)[:,1],atol=1e-12)
        FIT_COUNTS['phong']+=1
        return model

def run_phong(d,prob,cuts,folds):
    engine=Phong();bags=engine.bags;n=len(d['y'])
    by=np.array([b['y'] for b in bags]);bs=np.array([b['subject'] for b in bags])
    bx=np.array([b['X'].mean(0)[engine.cols] for b in bags])
    anchors={m:np.full(len(bags),np.nan) for m in METHODS[1:]}
    for u in np.unique(bs):
        tr,te,inner=A.split_outer(bags,int(u))
        for method in METHODS[1:]:
            teacher=method=='phong_teacher';candidates=[]
            for C in (.1,.3,1.):
                pp=np.full(n,np.nan);ap=np.full(len(bags),np.nan)
                for tt,vv in inner:
                    model=engine.fit(tt,teacher,C);vs={bags[i]['subject'] for i in vv}
                    jj=np.flatnonzero(d['available']&np.isin(d['subject'],list(vs)))
                    assert not set(model['train_people'])&vs
                    pp[jj]=score(model,d['x'][jj]);ap[list(vv)]=score(model,bx[list(vv)])
                ba=rates(by[list(tr)],ap[list(tr)]>=.5,bs[list(tr)])['pooled_ba']
                candidates.append((ba,C,pp))
            best=int(np.argmax([r[0] for r in candidates]));ba,C,innerp=candidates[best]
            model=engine.fit(tr,teacher,C)
            test=np.flatnonzero((d['subject']==u)&d['available'])
            assert int(u) not in model['train_people']
            prob[method][test]=score(model,d['x'][test])
            anchors[method][list(te)]=score(model,bx[list(te)])
            choices={}
            for policy in POLICIES:
                ix=np.flatnonzero((d['subject']!=u)&d['available']&(d['policy']==policy))
                choice=cut_for(d,ix,innerp);choices[policy]=choice
                jj=np.flatnonzero((d['subject']==u)&(d['policy']==policy))
                cuts[method][jj]=choice['threshold']
            folds.append(dict(method=method,heldout=int(u),model=model,choices=choices,
                C_inner_scores=[r[0] for r in candidates],teacher_scope='whole training sessions only'))
        print('PHONG PERSON',int(u),FIT_COUNTS,flush=True)
    dump(OUT/'teacher_scope_audit.json',engine.teacher_audit)
    for r in engine.teacher_audit:assert r['recipient'] not in r['training_people']
    return dict(keys=[f"{b['subject']}-{b['test']}" for b in bags],y=by,subject=bs,
        scores=anchors,metrics={m:rates(by,p>=.5,bs) for m,p in anchors.items()})

def run():
    assert not (OUT/'scores.npz').exists(),'Refuse result overwrite'
    started=time.perf_counter();d=load(OUT/'dataset.npz');n=len(d['y'])
    prob={m:np.full(n,np.nan) for m in METHODS};cuts={m:np.full(n,np.nan) for m in METHODS}
    folds=[]
    for policy in POLICIES:
        for u in np.unique(d['subject']):
            tr=np.flatnonzero((d['subject']!=u)&d['available']&(d['policy']==policy))
            te=np.flatnonzero((d['subject']==u)&d['available']&(d['policy']==policy))
            innerp=np.full(n,np.nan)
            for a,b in R.split_groups(d['subject'][tr]):
                a,b=tr[a],tr[b];model=fit_matched(d,a)
                assert not set(d['subject'][a])&set(d['subject'][b])
                innerp[b]=score(model,d['x'][b])
            choice=cut_for(d,tr,innerp);model=fit_matched(d,tr)
            assert int(u) not in model['train_people']
            prob['matched'][te]=score(model,d['x'][te])
            jj=np.flatnonzero((d['subject']==u)&(d['policy']==policy))
            cuts['matched'][jj]=choice['threshold']
            folds.append(dict(method='matched',policy=policy,heldout=int(u),model=model,choice=choice))
        print('MATCHED POLICY',policy,FIT_COUNTS,flush=True)
    anchors=run_phong(d,prob,cuts,folds)
    for method in METHODS:
        assert np.isfinite(prob[method][d['available']]).all()
        assert np.isfinite(cuts[method]).all()
    old=load(ROLL/'scores.npz');ix=np.flatnonzero(d['policy']=='roll120')
    np.testing.assert_allclose(prob['matched'][ix],old['rolling_p'],atol=1e-9,rtol=0,equal_nan=True)
    av=d['available'][ix]
    np.testing.assert_allclose(cuts['matched'][ix][av],old['rolling_cut'][av],atol=1e-9,rtol=0)
    np.testing.assert_array_equal(prob['matched'][ix][av]>=cuts['matched'][ix][av],
                                  old['rolling_p'][av]>=old['rolling_cut'][av])
    np.savez_compressed(OUT/'scores.npz',**{m+'_p':prob[m] for m in METHODS},
        **{m+'_cut':cuts[m] for m in METHODS})
    dump(OUT/'models_and_folds.json',folds)
    dump(OUT/'historical_anchors.json',anchors)
    dump(OUT/'fit_audit.json',dict(status='complete',fits=FIT_COUNTS,elapsed_s=time.perf_counter()-started,
        exact_120_decisions=True,roll120_max_probability_difference=float(
            np.nanmax(np.abs(prob['matched'][ix]-old['rolling_p'])))))
    print('FITTING COMPLETE',FIT_COUNTS,flush=True)

def session_rows(d,p,cut,ix):
    result=[]
    for key in np.unique(d['key'][ix]):
        allix=ix[d['key'][ix]==key];jj=allix[d['available'][allix]]
        pred=p[jj]>=cut[jj];first=allix[0]
        changes=sum(bool(p[a]>=cut[a])!=bool(p[b]>=cut[b]) for a,b in zip(allix[:-1],allix[1:])
                    if d['available'][a] and d['available'][b] and d['t'][b]-d['t'][a]==30)
        result.append(dict(key=str(key),subject=int(d['subject'][first]),y=int(d['y'][first]),
            expected=len(allix),available=len(jj),any_high=bool(pred.any()) if len(jj) else None,
            fraction_high=float(pred.mean()) if len(jj) else None,
            first_high_s=int(d['t'][jj[np.flatnonzero(pred)[0]]]) if pred.any() else None,
            flips=changes,retained=bool(d['retained'][first])))
    return result

def session_metric(rows):
    good=[r for r in rows if r['any_high'] is not None]
    return dict(**rates([r['y'] for r in good],[r['any_high'] for r in good],
                       [r['subject'] for r in good]),unknown_sessions=len(rows)-len(good))

def paired(d,z,method,policy):
    lookup={(str(k),int(t)):i for i,(k,t,p) in enumerate(zip(d['key'],d['t'],d['policy'])) if p=='roll120'}
    ix=np.flatnonzero((d['policy']==policy)&d['available'])
    ix=np.array([i for i in ix if d['available'][lookup[str(d['key'][i]),int(d['t'][i])]]],int)
    bi=np.array([lookup[str(d['key'][i]),int(d['t'][i])] for i in ix])
    a=session_rows(d,z[method+'_p'],z[method+'_cut'],ix)
    b=session_rows(d,z['matched_p'],z['matched_cut'],bi)
    assert [r['key'] for r in a]==[r['key'] for r in b]
    y=np.array([r['y'] for r in a]);s=np.array([r['subject'] for r in a])
    pa=np.array([r['any_high'] for r in a],bool);pb=np.array([r['any_high'] for r in b],bool)
    uncertainty=R.A.paired_interval(y,pa,pb,s,seed=20261210,n=3000)
    pieces=[]
    for u in np.unique(s):
        pos=(s==u)&(y==1);neg=(s==u)&(y==0)
        pieces.append(((pa[pos].sum()-pb[pos].sum())/sum(y==1)+
                       ((~pa[neg]).sum()-(~pb[neg]).sum())/sum(y==0))/2)
    null=np.array(list(itertools.product((-1,1),repeat=len(pieces))))@np.array(pieces)
    pvalue=float((np.abs(null)>=abs(sum(pieces))-1e-12).mean())
    return dict(method=method,policy=policy,paired_timepoints=len(ix),candidate=session_metric(a),
        baseline=session_metric(b),uncertainty=uncertainty,signflip_p=pvalue,
        availability=float(d['available'][d['policy']==policy].mean()))

def summarize():
    d=load(OUT/'dataset.npz');z=load(OUT/'scores.npz')
    summary={};flat=[];time_rows=[];sessions=[]
    for method in METHODS:
        for policy in POLICIES:
            ix=np.flatnonzero(d['policy']==policy)
            for cutname in ('budget20','half'):
                cut=z[method+'_cut'] if cutname=='budget20' else np.full(len(d['y']),.5)
                p=z[method+'_p'];rr=session_rows(d,p,cut,ix);per_time={}
                for t in np.unique(d['t'][ix]):
                    ii=ix[d['t'][ix]==t];vv=ii[d['available'][ii]]
                    metric=dict(**rates(d['y'][vv],p[vv]>=cut[vv],d['subject'][vv]),
                        expected=len(ii),unknown=len(ii)-len(vv))
                    per_time[str(t)]=metric
                    time_rows.append(dict(method=method,policy=policy,threshold=cutname,t=int(t),**metric))
                q=dict(any_high=session_metric(rr),per_time=per_time,
                    availability=float(d['available'][ix].mean()),flips=sum(r['flips'] for r in rr),
                    first_time_s=int(d['t'][ix].min()),sessions=rr,
                    reference_strata={name:session_metric([r for r in rr if r['retained']==value])
                        for name,value in [('first_session',False),('retained_reference',True)]})
                name=method+'__'+policy+'__'+cutname;summary[name]=q
                first=per_time[str(q['first_time_s'])];end=per_time['600']
                flat.append(dict(method=method,policy=policy,threshold=cutname,first_s=q['first_time_s'],
                    availability=q['availability'],flips=q['flips'],**q['any_high'],
                    first_tp=first['tp'],first_fn=first['fn'],first_fp=first['fp'],first_tn=first['tn'],
                    first_unknown=first['unknown'],end_tp=end['tp'],end_fn=end['fn'],
                    end_fp=end['fp'],end_tn=end['tn'],end_unknown=end['unknown']))
                sessions.extend(dict(method=method,policy=policy,threshold=cutname,**r) for r in rr)
    comparisons=[paired(d,z,m,p) for m in METHODS for p in POLICIES if (m,p)!=('matched','roll120')]
    order=np.argsort([r['signflip_p'] for r in comparisons]);running=0.
    for j,i in enumerate(order):
        running=max(running,min(1.,comparisons[i]['signflip_p']*(len(order)-j)))
        comparisons[i]['holm_p']=running
    for q in comparisons:
        a,b=q['candidate'],q['baseline']
        q['gate']=dict(delta5=q['uncertainty']['delta_session_ba']>=.05-1e-12,
            no_tp_loss=a['tp']>=b['tp'],no_fp_increase=a['fp']<=b['fp'],
            availability95=q['availability']>=.95,ci_positive=q['uncertainty']['ci95'][0]>0,
            holm05=q['holm_p']<.05)
        q['gate_passed']=all(q['gate'].values())
    dump(OUT/'summary.json',summary);dump(OUT/'paired_comparisons.json',comparisons)
    write_csv(OUT/'all_comparisons.csv',flat);write_csv(OUT/'per_time.csv',time_rows)
    write_csv(OUT/'per_session.csv',sessions)
    return summary,comparisons,flat

def verify(summary):
    d=load(OUT/'dataset.npz');z=load(OUT/'scores.npz')
    folds=read(OUT/'models_and_folds.json');checked=0
    for f in folds:
        u=f['heldout'];assert u not in f['model']['train_people']
        m=(d['subject']==u)&d['available']
        if f['method']=='matched':m&=d['policy']==f['policy']
        np.testing.assert_allclose(score(f['model'],d['x'][m]),z[f['method']+'_p'][m],atol=1e-12)
        checked+=1
    for method in METHODS:
        for policy in POLICIES:
            for cutname in ('budget20','half'):
                counts=dict(tp=0,fp=0,tn=0,fn=0);unknown=0
                for key in np.unique(d['key']):
                    ix=np.flatnonzero((d['key']==key)&(d['policy']==policy)&d['available'])
                    if not len(ix):unknown+=1;continue
                    threshold=z[method+'_cut'][ix] if cutname=='budget20' else .5
                    pred=bool(np.any(z[method+'_p'][ix]>=threshold));y=int(d['y'][ix[0]])
                    counts['tp' if pred and y else 'fp' if pred else 'fn' if y else 'tn']+=1
                q=summary[method+'__'+policy+'__'+cutname]['any_high']
                assert all(q[k]==v for k,v in counts.items()) and q['unknown_sessions']==unknown
    original=read(OUT/'protected_before.json')
    changes=[p for p,h in original.items() if sha(p)!=h]
    assert not changes,changes
    return dict(status='passed',models_replayed=checked,independent_count_groups=36,
        protected_files=len(original),sources_unchanged=True)

def poison_check():
    d=load(OUT/'dataset.npz');folds=read(OUT/'models_and_folds.json')
    fake={k:v.copy() for k,v in d.items()};fake['y'][fake['subject']==4]^=1
    f=next(q for q in folds if q['method']=='matched' and q['policy']=='grow' and q['heldout']==4)
    tr=np.array(f['model']['train_rows']);model=fit_matched(fake,tr)
    np.testing.assert_allclose(model['beta'],f['model']['beta'],atol=1e-13)
    assert abs(model['intercept']-f['model']['intercept'])<1e-13
    inner=np.full(len(d['y']),np.nan)
    for a,b in R.split_groups(fake['subject'][tr]):
        a,b=tr[a],tr[b];m=fit_matched(fake,a);inner[b]=score(m,fake['x'][b])
    cut=cut_for(fake,tr,inner)
    assert abs(cut['threshold']-f['choice']['threshold'])<1e-13
    return dict(heldout_person=4,changed_heldout_labels=True,model_unchanged=True,threshold_unchanged=True)

def write_report(summary,comparisons):
    labels={'matched':'Học cửa sổ cập nhật','phong_none':'Phong đoạn, không thầy','phong_teacher':'Phong đoạn, có thầy'}
    names={'roll120':'2 phút','roll180':'3 phút','roll300':'5 phút','roll480':'8 phút','roll600':'10 phút','grow':'Tích lũy từ 2 phút'}
    passed=[q for q in comparisons if q['gate_passed']]
    lines=['# Thử quan sát dài hơn theo cách Phong — 10/12/2026','',
        'Đã chạy 3 cách học × 6 cách quan sát, mỗi cách có ngưỡng chọn trong người học và ngưỡng 0,5 để đối chiếu. Giữ 10 đặc trưng camera. Đây là nghiên cứu thăm dò trên 36 phiên của 14 người đã được dùng phát triển nhiều lần.','',
        '**Giới hạn quyết định:** mọi video gốc kết thúc quanh 600 giây. Không có phiên tới 630 giây. Cửa sổ 10 phút chỉ có một lần xuất điểm, chưa kiểm chứng cập nhật liên tục sau phút 10. Không nối hoặc lặp phiên.','',
        'KSS là mức tự báo trước phiên, cao từ 6. “Phiên thấp xuất cao” là bất đồng với nhãn phiên, chưa phải báo nhầm sinh lý theo giây. Các kết quả không chứng minh dự báo phản ứng chậm trong tương lai hoặc thời điểm bắt đầu ngủ.','',
        f'Số ứng viên vượt đủ cổng cải thiện rõ đã đặt trước: **{len(passed)}/{len(comparisons)}**. Cổng gồm tăng ít nhất 5 điểm độ đúng cân bằng, không giảm bắt cao, không tăng phiên thấp xuất cao, đủ dữ liệu 95%, khoảng bất định trên 0 và kiểm ghép sau hiệu chỉnh nhiều phép so đạt 0,05.','',
        '## Kết quả vận hành trên khoảng thời gian có thể chấm','',
        'Mỗi hàng: có từng xuất cao từ khi đủ lịch sử đến hết phiên. Các hàng chờ lâu có ít cơ hội bật báo hơn; dùng bảng ghép ở phần sau để so công bằng.','',
        '| Cách học | Quan sát | Bắt phiên cao | Phiên thấp xuất cao | Chưa chấm được /36 | Đúng cân bằng | Có đầu vào | Đổi mức |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        for policy in POLICIES:
            q=summary[method+'__'+policy+'__budget20'];a=q['any_high']
            lines.append(f"| {labels[method]} | {names[policy]} | {a['tp']}/{a['positive']} | {a['fp']}/{a['negative']} | {a['unknown_sessions']} | {100*a['pooled_ba']:.2f}% | {100*q['availability']:.2f}% | {q['flips']} |")
    lines+=['','## So trên cùng thời điểm, cùng phiên','',
        'Đối chứng là bản học cửa sổ 120 giây. Với mỗi hàng, chỉ giữ thời điểm cả hai bản có đầu vào hợp lệ, rồi tính có từng xuất cao trong chính khoảng chung đó. Vì vậy số đối chứng có thể khác nhau giữa các hàng.','',
        '| Cách học / quan sát | Bắt cao: mới / đối chứng | Thấp xuất cao: mới / đối chứng | Chênh đúng cân bằng | Khoảng 95% | p đã hiệu chỉnh | Đạt đủ cổng |',
        '|---|---:|---:|---:|---|---:|---|']
    for q in comparisons:
        a,b=q['candidate'],q['baseline'];u=q['uncertainty']
        lo,hi=100*np.array(u['ci95'])
        lines.append(f"| {labels[q['method']]} / {names[q['policy']]} | {a['tp']} / {b['tp']} trên {a['positive']} | {a['fp']} / {b['fp']} trên {a['negative']} | {100*u['delta_session_ba']:+.2f} điểm | [{lo:+.2f}; {hi:+.2f}] | {q['holm_p']:.4f} | {'Có' if q['gate_passed'] else 'Chưa'} |")
    lines+=['','## Kết quả lần đầu và khi hết phiên','',
        '| Cách học / quan sát | Lần đầu (giây) | Bắt cao lần đầu | Thấp xuất cao lần đầu | Chưa có đầu vào | Bắt cao ở giây 600 | Thấp xuất cao ở giây 600 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        for policy in POLICIES:
            q=summary[method+'__'+policy+'__budget20'];t=q['first_time_s']
            f=q['per_time'][str(t)];e=q['per_time']['600']
            lines.append(f"| {labels[method]} / {names[policy]} | {t} | {f['tp']}/{f['positive']} | {f['fp']}/{f['negative']} | {f['unknown']} | {e['tp']}/{e['positive']} | {e['fp']}/{e['negative']} |")
    anchors=read(OUT/'historical_anchors.json')['metrics']
    lines+=['','## Phần kế thừa Phong và khác biệt dữ liệu','',
        'Hai bản Phong giữ cách học đoạn K=4 và công thức gốc; C được chọn trong ba nhóm người bên trong. Bản có thầy dùng camera+PVT và camera+EEG, trộn 50% nhãn KSS gốc. Mô hình khi chạy chỉ dùng 10 số camera. Đây là phép kiểm soát cố định, không phải nguyên toàn bộ lưới lựa chọn lịch sử.']
    for method,q in anchors.items():
        lines.append(f"- {labels[method]} trên đặc trưng cả phiên lịch sử: {100*q['pooled_ba']:.3f}%; bắt {q['tp']}/{q['positive']}, thấp xuất cao {q['fp']}/{q['negative']}.")
    lines+=['','Mốc lịch sử dùng bộ đặc trưng gốc; bảng vận hành dùng bộ trích camera nhân quả mới. Không được quy mọi chênh lệch cho độ dài quan sát. Ngưỡng 0,5, từng mốc 30 giây, phân tầng chuẩn cá nhân và toàn bộ dự đoán đều đã lưu để kiểm lại.','',
        '## Kiểm chứng và bước tiếp theo','',
        'Đã tái tạo đúng đặc trưng, điểm và quyết định của bản 120 giây cũ; cắt hoặc đổi ảnh tương lai không làm đổi đầu vào quá khứ. Đã đổi nhãn người giữ ngoài để kiểm mô hình/ngưỡng không đổi. Đã chấm lại số đếm từ dự đoán, tái chạy điểm từ các hệ số và kiểm dữ liệu nguồn không thay đổi. Chi tiết trong verification.json.','',
        'Kết quả theo KSS cả phiên không xác định được độ trễ so với lúc thật sự buồn ngủ. Muốn kiểm cửa sổ 10 phút cập nhật sau khởi động, cần bản ghi liên tục dài hơn 10 phút; nếu chấm 20 phút vận hành sau khởi động thì mỗi bản ghi phải dài ít nhất 30 phút. Muốn khẳng định cảnh báo đúng thời điểm còn cần nhãn theo thời gian hoặc phép đo phản ứng đồng bộ.','',
        'Không chọn dòng cao nhất sau khi xem dữ liệu rồi gọi là đã xác nhận. Mô hình có tín hiệu tốt chỉ là ứng viên cho nhóm người mới; không sửa ứng dụng hiện có trong lượt này.','',
        '## Tệp và chạy lại','',
        '- PLAN.md: kế hoạch đã viết trước khi chạy; protocol.json và protected_before.json ghi dấu vân tay.',
        '- all_comparisons.csv, per_time.csv, per_session.csv: số đếm theo cấu hình, thời điểm và phiên.',
        '- paired_comparisons.json: phép so trên cùng phạm vi; summary.json: đầy đủ phân tầng.',
        '- dataset.npz, scores.npz, models_and_folds.json: đầu vào, điểm và từng lượt chia người.',
        '- duration_audit.json, feature_checks.json, teacher_scope_audit.json, verification.json: các kiểm chứng.',
        '- Chạy lại bước chấm/kiểm: python -B ir_eeg_poc/plans/20261209_phong_long_context_side01/run.py finish.',
        '- Các bước register, build, run từ chối ghi đè đầu ra nghiên cứu đã tồn tại.']
    (OUT/'BAO_CAO_KET_QUA.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def finish():
    summary,comparisons,flat=summarize()
    check=verify(summary);check['heldout_label_test']=poison_check()
    dump(OUT/'verification.json',check);write_report(summary,comparisons)
    print(json.dumps(dict(verification=check,passed=sum(q['gate_passed'] for q in comparisons),
        report=str(OUT/'BAO_CAO_KET_QUA.md')),ensure_ascii=False),flush=True)

if __name__=='__main__':
    action=sys.argv[1]
    {'register':register,'build':build,'run':run,'finish':finish}[action]()
