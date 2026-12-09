"""One label per session at each checkpoint; grouped thresholds, no future input."""
from common import *

def main():
    data=loadz(OUT/'state_dataset.npz');results={};payload={};traces=[]
    for t in [120,180,300,600]:
        m=data['t']==t;y=data['label'][m];s=data['subject'][m];keys=data['key'][m]
        checkpoint={}
        for name,field in [('K9','k9'),('K4','k4')]:
            x=data[field][m];p=np.full(len(y),np.nan);cut=np.full(len(y),np.nan)
            for u in np.unique(s):
                tr=np.flatnonzero(s!=u);te=np.flatnonzero(s==u);inner=np.full(len(tr),np.nan)
                for a,b in split_groups(s[tr]):
                    inner[b]=fit_kss(x[tr[a]],y[tr[a]],s[tr[a]],keys[tr[a]],x[tr[b]])
                # Each session is one scoring unit for session KSS.
                threshold=choose_threshold(y[tr],inner,np.arange(len(tr)))['threshold']
                p[te]=fit_kss(x[tr],y[tr],s[tr],keys[tr],x[te]);cut[te]=threshold
                traces.append(dict(checkpoint=t,arm=name,heldout=int(u),train_people=np.unique(s[tr]),threshold=threshold))
            checkpoint[name]=dict(n=len(y),positive=int(y.sum()),negative=int((y==0).sum()),
                optimized=rates(y,p>=cut,s),fixed_05=rates(y,p>=.5,s),
                sessions=[dict(key=k,label=int(yy),score=float(pp),threshold=float(cc)) for k,yy,pp,cc in zip(keys,y,p,cut)])
            payload[f'{name}_{t}_score']=p;payload[f'{name}_{t}_threshold']=cut
            payload[f'{t}_keys']=keys;payload[f'{t}_y']=y;payload[f'{t}_people']=s
            print('STATE',t,name,json.dumps(checkpoint[name]['optimized']),flush=True)
        results[str(t)]=checkpoint
    np.savez_compressed(OUT/'state_scores.npz',**payload)
    dump(OUT/'state_results.json',dict(status='complete',checkpoint_results=results,folds=traces,
        scoring_unit='one session at a fixed elapsed-time checkpoint; target is pre-session binary KSS',
        new_fits=len(traces)*4,protocol_sha=sha(OUT/'protocol.json'),data_sha=sha(OUT/'state_dataset.npz')))

if __name__=='__main__':main()
