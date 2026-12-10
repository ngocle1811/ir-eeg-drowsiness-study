"""Check whether high appearance scores need temporal updating at all."""
from base import *

def main(latest=False):
    f=Features();out=OUT/'sensitivity';out.mkdir(exist_ok=True)
    summary=read(out/'results.json') if (out/'results.json').exists() else {}
    names=['notes_latest_lead30','notes_latest_lead60'] if latest else ['O_ge1_lead30','O_O2_lead30','O_ge1_lead60','O_O2_lead60','notes_lead30','notes_lead60']
    for name in names:
        d=load(OUT/'human'/f'{name}.npz');x=[];valid=[];ready={}
        for key in np.unique(d['keys']):
            c=f.cache(str(key));last=float(d['t'][d['keys']==key].min())
            for t in np.arange(120,last+1):
                z=c.vector(float(t))
                if z is not None:ready[str(key)]=(t,z);break
        for i,(key,t) in enumerate(zip(d['keys'],d['t'])):
            if str(key) in ready and ready[str(key)][0]<=t:valid.append(i);x.append(ready[str(key)][1])
        ix=np.array(valid);s=d['subjects'][ix];y=d['y'][ix];xx=np.array(x);result={}
        for arm,features,fit in [('FROZEN_FIRST120_LR',xx,fit_predict),('FROZEN_FIRST120_TREE',xx,fit_tree_student),
                ('SESSION_ONLY',d['NUISANCE'][ix,1:],fit_predict),('TIME_ONLY',d['NUISANCE'][ix,:1],fit_predict)]:
            p=np.full(len(y),np.nan);th=np.full(len(y),np.nan);ids=np.arange(len(y))
            for u in np.unique(s):
                tr=ids[s!=u];ev=ids[s==u];inner=np.full(len(y),np.nan)
                for g in groups(s[tr]):
                    a=tr[~np.isin(s[tr],g)];b=tr[np.isin(s[tr],g)]
                    inner[b]=fit(features[a],y[a],s[a],features[b])
                p[ev]=fit(features[tr],y[tr],s[tr],features[ev]);th[ev]=threshold(y[tr],inner[tr])
            result[arm]=metric(y,p,p>=th,s)
            np.savez_compressed(out/f'{name}_{arm}.npz',y=y,subjects=s,source_index=ix,p=p,threshold=th)
        summary[name]=dict(methods=result,original_rows=len(d['y']),included_rows=len(y),
            per_person_class_counts={str(u):dict(positive=int(y[s==u].sum()),negative=int((y[s==u]==0).sum())) for u in np.unique(s)},
            first_available_t={k:v[0] for k,v in ready.items()})
        print(name,{k:(v['tp'],v['fp']) for k,v in result.items()},flush=True)
    dump(out/'results.json',summary)
if __name__=='__main__':main('--latest' in sys.argv)
