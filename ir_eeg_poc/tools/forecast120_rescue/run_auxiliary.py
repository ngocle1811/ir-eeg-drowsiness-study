"""Test human-label auxiliary learning without changing the future PVT target."""
from base import *
from run_pvt import cluster_delta
import argparse

class Auxiliary:
    def __init__(self,d,latest=False):
        self.d=d;self.cache={};self.audit=[]
        self.h={k:load(OUT/'human'/f'{v}.npz') for k,v in [('O1','O_ge1_lead0'),('O2','O_O2_lead0'),('NOTES','notes_latest_lead0' if latest else 'notes_lead0')]}
    def helper(self,name,allowed,recipients,shuffle=False):
        s=self.d['subjects'];allowed=tuple(sorted(map(int,allowed)))
        assert not set(allowed)&set(s[recipients])
        key=(name,allowed,shuffle)
        if key not in self.cache:
            h=self.h[name];m=np.isin(h['subjects'],allowed);y=h['y'][m].copy()
            if shuffle:
                rng=np.random.default_rng(np.random.SeedSequence([20261209,*allowed,len(name)]));y=rng.permutation(y)
            self.cache[key]=fit_predict(h['X'][m],y,h['subjects'][m],self.d['X'])
            self.audit.append(dict(name=name,allowed=allowed,human_training_people=np.unique(h['subjects'][m]),
                n_labels=int(m.sum()),positive=int(y.sum()),shuffled=shuffle))
        return self.cache[key][recipients]
    def scope(self,tr,ev,tag):
        d=self.d;s=d['subjects'];y=d['y'];x=d['X'];q={}
        assert not set(s[tr])&set(s[ev])
        for model,fit in [('LR',fit_predict),('TREE',fit_tree_student)]:
            q['CAM10_'+model]=fit(x[tr],y[tr],s[tr],x[ev])
        for sh in [False,True]:
            train_helpers=[];eval_helpers=[]
            for name in ['O1','O2','NOTES']:
                v=np.full(len(tr),np.nan)
                for g in groups(s[tr]):
                    learn=tr[~np.isin(s[tr],g)];mask=np.isin(s[tr],g);val=tr[mask]
                    v[mask]=self.helper(name,np.unique(s[learn]),val,sh)
                assert np.isfinite(v).all()
                train_helpers.append(v);eval_helpers.append(self.helper(name,np.unique(s[tr]),ev,sh))
            a=np.array(train_helpers).T;b=np.array(eval_helpers).T
            for target,cols in [('O',[0,1]),('NOTES',[2]),('ALL',[0,1,2])]:
                for model,fit in [('LR',fit_predict),('TREE',fit_tree_student)]:
                    arm=('SH_' if sh else 'AUX_')+target+'_'+model
                    q[arm]=fit(np.c_[x[tr],a[:,cols]],y[tr],s[tr],np.c_[x[ev],b[:,cols]])
        return q

def run(cohort,latest=False):
    source=OLD/('pvt/dataset.npz' if cohort=='common217' else 'expanded/dataset.npz')
    d=load(source);out=OUT/f'auxiliary_{"latest_" if latest else ""}{cohort}';out.mkdir(exist_ok=True)
    assert not (out/'predictions.npz').exists()
    dump(out/'protocol.json',dict(status='locked_before_fit',target='unchanged future PVT',
        auxiliary_sources=['current human O>=1','current human O2','weak note impression'],
        mechanism='Predict each auxiliary label from camera10, add cross-fitted scores as derived features; no label semantic mixing.',
        no_runtime_extra_sensor=True,student_raw_camera_inputs=10,derived_inputs=3,
        controls=['same camera10 LR/TREE','auxiliary models trained with shuffled labels'],
        split='outer person heldout; helper models re-cross-fitted inside each threshold-training scope',
        class_threshold='inner FPR<=20%',latest_notes=latest,independent_confirmation=False))
    ex=Auxiliary(d,latest);s=d['subjects'];y=d['y'];ids=np.arange(len(y));people=np.unique(s)
    ps={};ths={};audit=[];scopes=[]
    for u in people:
        tr=ids[s!=u];ev=ids[s==u];inner={}
        for j,g in enumerate(groups(s[tr])):
            learn=tr[~np.isin(s[tr],g)];val=tr[np.isin(s[tr],g)]
            q=ex.scope(learn,val,f'outer{u}_inner{j}')
            scopes.append(dict(outer=int(u),phase='inner',train_people=np.unique(s[learn]),eval_people=np.unique(s[val])))
            for a,v in q.items():
                if a not in inner:inner[a]=np.full(len(y),np.nan)
                inner[a][val]=v
        q=ex.scope(tr,ev,f'outer{u}_final');scopes.append(dict(outer=int(u),phase='final',train_people=np.unique(s[tr]),eval_people=np.unique(s[ev])))
        for a,v in q.items():
            if a not in ps:ps[a]=np.full(len(y),np.nan);ths[a]=np.full(len(y),np.nan)
            cut=threshold(y[tr],inner[a][tr]);ps[a][ev]=v;ths[a][ev]=cut
            audit.append(dict(person=int(u),arm=a,threshold=cut,inner=metric(y[tr],inner[a][tr],inner[a][tr]>=cut,s[tr])))
        print(cohort,'person',int(u),'done',flush=True)
    payload={k:d[k] for k in ['y','subjects','keys','t','current_y']};results={}
    for a,p in ps.items():
        pred=p>=ths[a];payload[a+'_p']=p;payload[a+'_threshold']=ths[a]
        base='CAM10_'+a.rsplit('_',1)[-1]
        m=dict(all=metric(y,p,pred,s),versus_camera=cluster_delta(y,pred,ps[base]>=ths[base],s))
        if a.startswith('AUX_'):
            sh='SH_'+a[4:];m['versus_shuffle']=cluster_delta(y,pred,ps[sh]>=ths[sh],s)
        for tag,mask in [('t120',d['t']==120),('new_slow',(d['current_y']==0)&(y==1))]:
            m[tag]=metric(y[mask],p[mask],pred[mask],s[mask])
        results[a]=m
    np.savez_compressed(out/'predictions.npz',**payload);dump(out/'results.json',dict(methods=results))
    dump(out/'helper_fit_audit.json',ex.audit);dump(out/'scope_audit.json',scopes);dump(out/'thresholds.json',audit)
    dump(out/'status.json',dict(stage='complete',n=len(y),arms=len(results)))
    for a,m in results.items():print(cohort,a,m['all']['tp'],m['all']['fp'],round(m['all']['ba'],4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cohorts',nargs='+');p.add_argument('--latest',action='store_true');a=p.parse_args()
    for name in a.cohorts:run(name,a.latest)
