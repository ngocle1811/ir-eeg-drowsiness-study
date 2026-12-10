from common import *
from prepare_pvt import TEACHERS

def cluster_delta(y,a,b,s,draws=3000):
    people=np.unique(s);rng=np.random.default_rng(SEED);values=[]
    def ba(yy,dd):return (dd[yy==1].mean()+1-dd[yy==0].mean())/2
    for _ in range(draws):
        ids=np.concatenate([np.flatnonzero(s==u) for u in rng.choice(people,len(people),replace=True)])
        if len(np.unique(y[ids]))==2:values.append(ba(y[ids],a[ids])-ba(y[ids],b[ids]))
    return dict(delta=float(ba(y,a)-ba(y,b)),ci95=np.quantile(values,[.025,.975]),draws=len(values))

def main():
    out=OUT/'pvt';assert not (out/'predictions.npz').exists()
    d=load(out/'dataset.npz');ex=Nested(d,TEACHERS);n=len(d['y']);all_ids=np.arange(n)
    ps={a:np.full(n,np.nan) for a in ex.arms};ths={a:np.full(n,np.nan) for a in ex.arms}
    inner_arrays={a:np.full((len(np.unique(ex.s)),n),np.nan) for a in ex.arms};selection=[]
    for fold,person in enumerate(np.unique(ex.s)):
        train=all_ids[ex.s!=person];test=all_ids[ex.s==person]
        for j,g in enumerate(groups(ex.s[train])):
            tr=train[~np.isin(ex.s[train],g)];val=train[np.isin(ex.s[train],g)]
            scores=ex.scope(tr,val,f'outer{person}_inner{j}')
            for a in ex.arms:inner_arrays[a][fold,val]=scores[a]
        scores=ex.scope(train,test,f'outer{person}_final')
        for a in ex.arms:
            p=inner_arrays[a][fold,train];assert np.isfinite(p).all()
            cut=threshold(ex.y[train],p);ps[a][test]=scores[a];ths[a][test]=cut
            selection.append(dict(person=int(person),arm=a,threshold=cut,inner=metric(ex.y[train],p,p>=cut,ex.s[train])))
        dump(out/'status.json',dict(stage='fitting',outer_done=fold+1,outer_total=13,teacher_fits=len(ex.audit)))
        print('PVT outer',person,'completed',flush=True)
    # Past PVT is a sensor-dependent persistence diagnostic, not a camera product.
    ps['PAST_PVT']=d['PVT'][:,0];ths['PAST_PVT']=np.full(n,.450)
    np.savez_compressed(out/'raw_scores.npz',**{a+'_p':v for a,v in ps.items()},**{a+'_threshold':v for a,v in ths.items()},**{a+'_inner':v for a,v in inner_arrays.items()})
    payload={k:d[k] for k in ('y','subjects','keys','t','sample_ids','current_y')};results={}
    for a in ps:
        pred=ps[a]>=ths[a]
        payload[a+'_p']=ps[a];payload[a+'_threshold']=ths[a];payload[a+'_prediction']=pred
        if a in inner_arrays:payload[a+'_inner']=inner_arrays[a]
        results[a]=dict(all=metric(ex.y,ps[a],pred,ex.s))
        for tag,mask in [('t120',d['t']==120),('new_slow',(d['current_y']==0)&(ex.y==1)),('recovery',(d['current_y']==1)&(ex.y==0))]:
            results[a][tag]=metric(ex.y[mask],ps[a][mask],pred[mask],ex.s[mask])
        if a!='PAST_PVT':
            results[a]['versus_camera']=cluster_delta(ex.y,pred,ps['CAM10']>=ths['CAM10'],ex.s)
            if a.startswith('S_'):
                sh='SH_'+a[2:];results[a]['versus_shuffle']=cluster_delta(ex.y,pred,ps[sh]>=ths[sh],ex.s)
                results[a]['versus_smooth']=cluster_delta(ex.y,pred,ps['SMOOTH']>=ths['SMOOTH'],ex.s)
        dominant=max(np.unique(ex.s),key=lambda u:int(((ex.s==u)&(ex.y==1)).sum()))
        m=ex.s!=dominant;results[a]['without_largest_positive_person']=dict(person=int(dominant),metrics=metric(ex.y[m],ps[a][m],pred[m],ex.s[m]),refit=False)
    np.savez_compressed(out/'predictions.npz',**payload)
    dump(out/'results.json',dict(methods=results,uncertainty='whole-person bootstrap of fixed outer predictions; no refit; unadjusted exploratory intervals, not independent confirmation'))
    dump(out/'teacher_fit_audit.json',ex.audit);dump(out/'nested_scope_audit.json',ex.scope_audit);dump(out/'thresholds.json',selection)
    dump(out/'status.json',dict(stage='complete',rows=n,arms=len(ps),teacher_fits=len(ex.audit)))
    for a in ps:
        m=results[a]['all'];print(a,'TP',m['tp'],'FP',m['fp'],'BA',round(m['ba'],4),flush=True)
if __name__=='__main__':main()
