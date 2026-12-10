from common import *
from event_metrics import context,alarms

def signflip(y,a,b,s):
    people=np.unique(s);n0=(y==0).sum();n1=(y==1).sum();terms=[]
    for u in people:
        m=s==u;terms.append(.5*(np.sum((a-b)[m&(y==1)])/n1-np.sum((a-b)[m&(y==0)])/n0))
    terms=np.array(terms);signs=2*((np.arange(2**len(people))[:,None]>>np.arange(len(people)))&1)-1
    null=signs@terms;delta=terms.sum();p=float(np.mean(np.abs(null)>=abs(delta)-1e-12))
    return dict(delta=float(delta),conditional_two_sided_p=p,people=len(people),enumerated_sign_patterns=len(null))

def holm(tests):
    pairs=sorted(tests.items(),key=lambda kv:kv[1]['conditional_two_sided_p']);running=0.
    for rank,(name,q) in enumerate(pairs):
        running=max(running,min(1.,(len(pairs)-rank)*q['conditional_two_sided_p']));q['holm_p']=running

def main():
    out={}
    for folder in ('pvt','pvt_nonlinear','pvt_first120','pvt_expanded','pvt_expanded_tree','pvt_rich36'):
        z=load(OUT/folder/'predictions.npz');y=z['y'];s=z['subjects'];r=read(OUT/folder/'results.json');tests={}
        decision=lambda a:(z[a+'_p']>=z[a+'_threshold']).astype(float)
        for a in r['methods']:
            if not a.startswith('S_'):continue
            for b in ('CAM10','SMOOTH','SH_'+a[2:]):tests[a+'_vs_'+b]=signflip(y,decision(a),decision(b),s)
        holm(tests);out[folder]=tests
    z=load(OUT/'representation/predictions.npz');r=read(OUT/'representation/results.json');tests={}
    for a in r['methods']:
        if a in ('mean10_LR','mean10_TREE'):continue
        b='mean10_'+a.split('_')[-1]
        tests[a]=signflip(z['y'],(z[a+'_p']>=z[a+'_threshold']).astype(float),(z[b+'_p']>=z[b+'_threshold']).astype(float),z['subjects'])
    holm(tests);out['representation']=tests
    # Same model/cohort recipes independently reconstruct the same predictions.
    p=load(OUT/'pvt/predictions.npz');tree=load(OUT/'pvt_nonlinear/predictions.npz');rich=load(OUT/'pvt_rich36/predictions.npz')
    for a,b,source in [('mean10_LR','CAM10',p),('mean10_TREE','CAM10',tree),('ordered30_eye6_LR','CAM10',rich)]:
        for suffix in ('_p','_threshold'):np.testing.assert_array_equal(z[a+suffix],source[b+suffix])
    fragility={}
    for folder in ('events','events_lead1'):
        d=load(OUT/folder/'dataset.npz');z=load(OUT/folder/'predictions.npz');r=read(OUT/folder/'results.json');events=read(OUT/folder/'machine_events.json')
        fragility[folder]={}
        for a,q in r['methods'].items():
            hitpeople=sorted({int(v['key'].split('-')[0]) for v in q['alarms'] if v['kind']=='hit'})
            per={}
            for u in hitpeople:
                ids=np.flatnonzero(d['subjects']!=u);c=context(d,events,ids);m=alarms(c,z[a+'_p'][ids]-z[a+'_threshold'][ids],0)
                per[str(u)]=dict(hits=m['hits'],events=m['events'],false_per_hour=m['false_per_hour'],refit=False)
            fragility[folder][a]=dict(success_people=hitpeople,remove_success_person=per)
    single={}
    for folder in ('pvt','pvt_first120','events'):
        d=load(OUT/folder/'predictions.npz');y=d['y'];s=d['subjects'];scopes=read(OUT/folder/'nested_scope_audit.json');fits=read(OUT/folder/'teacher_fit_audit.json')
        single[folder]=dict(student_scopes_one_class=sum(len(np.unique(y[np.isin(s,q['train_people'])&(y>=0)]))<2 for q in scopes),
            teacher_fits_one_class=sum(len(np.unique(y[np.isin(s,q['training_people'])&(y>=0)]))<2 for q in fits))
    dump(OUT/'statistical_supplement.json',dict(comparisons=out,success_person_sensitivity=fragility,single_class_scopes=single,
        representation_predictions_reproduced_exact=True,method='Enumerate person-level sign flips of fixed paired prediction contributions, then Holm within each reported family',
        limitation='Conditional descriptive sensitivity: overlapping fitted models, adaptive followups and prior cohort reuse are not resolved by these p values. Not confirmatory inference.'))
    print('REPRESENTATION',json.dumps(tests));print('SINGLE_CLASS',json.dumps(single))
if __name__=='__main__':main()
