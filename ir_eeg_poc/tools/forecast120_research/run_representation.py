"""Finite camera-only ablation: temporal ordering and direct eye features."""
from common import *
from camera import Cached
from run_pvt import cluster_delta

def main():
    out=OUT/'representation';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'predictions.npz').exists()
    dump(out/'protocol.json',dict(status='locked_before_fit',reason='Separate compression/input bottleneck from teacher transfer',
        exploratory_followup=True,cohort='same217',representations=['mean10','ordered30','mean10_eye6','ordered30_eye6'],
        models=['same LR C=.3','ExtraTreesRegressor256 depth4 leaf6'],threshold='inner3 people FPR<=.20',
        no_teacher=True,no_search=True,eyes='six frozen ResNet eye summaries from past60s; additional input, never credited to teacher'))
    d=load(OUT/'pvt/dataset.npz');roll=POC/'outputs/kss_rolling_runtime_20261209_run01';refs=read(roll/'references.json');ordered=np.empty((len(d['y']),30))
    for key in np.unique(d['keys']):
        ref=refs[key.split('-')[0]];cache=Cached(load(roll/'raw'/f'{key}.npz'),ref,key!=ref['key'])
        for i in np.flatnonzero(d['keys']==key):
            t=d['t'][i];x=cache.vector(t);np.testing.assert_array_equal(x,d['X'][i])
            ordered[i]=np.concatenate([cache.windows[stop]-np.asarray(ref['baseline']) for stop in (t-60,t-30,t)])
    xx={'mean10':d['X'],'ordered30':ordered,'mean10_eye6':np.c_[d['X'],d['cam_base'][:,4:]],'ordered30_eye6':np.c_[ordered,d['cam_base'][:,4:]]}
    np.savez_compressed(out/'features.npz',**xx)
    n=len(d['y']);people=np.unique(d['subjects']);s=d['subjects'];y=d['y'];results={};payload={k:d[k] for k in ('y','subjects','keys','t','sample_ids','current_y')}
    for name,x in xx.items():
        for model,fit in [('LR',fit_predict),('TREE',fit_tree_student)]:
            arm=name+'_'+model;p=np.full(n,np.nan);th=np.full(n,np.nan);inner=np.full((len(people),n),np.nan)
            for fi,u in enumerate(people):
                tr=np.flatnonzero(s!=u);ev=np.flatnonzero(s==u)
                for g in groups(s[tr]):
                    learn=tr[~np.isin(s[tr],g)];val=tr[np.isin(s[tr],g)]
                    inner[fi,val]=fit(x[learn],y[learn],s[learn],x[val])
                p[ev]=fit(x[tr],y[tr],s[tr],x[ev]);th[ev]=threshold(y[tr],inner[fi,tr])
            pred=p>=th;payload.update({arm+'_p':p,arm+'_threshold':th,arm+'_inner':inner})
            q=dict(all=metric(y,p,pred,s))
            for tag,m in [('t120',d['t']==120),('new_slow',(d['current_y']==0)&(y==1))]:q[tag]=metric(y[m],p[m],pred[m],s[m])
            base='mean10_'+model;q['versus_same_model_mean10']=cluster_delta(y,pred,payload[base+'_p']>=payload[base+'_threshold'],s)
            results[arm]=q;print(arm,q['all']['tp'],q['all']['fp'],q['all']['ba'],flush=True)
    np.savez_compressed(out/'predictions.npz',**payload);dump(out/'results.json',dict(methods=results))
    dump(out/'status.json',dict(stage='complete',arms=len(results)))
if __name__=='__main__':main()
