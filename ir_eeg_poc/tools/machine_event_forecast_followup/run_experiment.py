import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
import joblib

BASE={'camera10_lr':'camera10','camera_long_lr':'camera_long','camera_long_hgb':'camera_long',
      'eeg_teacher':'eeg','eog_teacher':'eog','ecg_teacher':'ecg','emg_teacher':'emg','fusion_lr':'fusion'}
TEACHERS=['eeg_teacher','eog_teacher','ecg_teacher','emg_teacher']
METHODS=list(BASE)+['late_fusion','camera_student','camera_student_shuffled']

def weights(y,s):
    w=np.zeros(len(y))
    for label in np.unique(y):
        people=np.unique(s[y==label])
        for p in people:
            m=(y==label)&(s==p); w[m]=1/(len(people)*m.sum())
    return w*len(w)/w.sum()

class Study:
    def __init__(self,feature_path=None):
        self.rows,self.events,self.d=dataset()
        with np.load(feature_path or RUN/'features.npz',allow_pickle=False) as z:
            self.X={k:z[k] for k in z.files}
        self.y=self.d['y'];self.s=self.d['subject'];self.audit=[];self.shuffle=[]
        (RUN/'models').mkdir(exist_ok=True)
        (RUN/'soft_targets').mkdir(exist_ok=True)

    def fit(self,pool,test,method,tag,soft=None):
        assert not set(self.s[pool])&set(self.s[test])
        train=pool[self.y[pool]>=0]
        feature=BASE.get(method,'camera_long')
        x=self.X[feature][train]; v=self.X[feature][test]
        y=self.y[train];w=weights(y,self.s[train])
        scaler=StandardScaler().fit(x)
        x=scaler.transform(x);v=scaler.transform(v)
        if soft is not None:
            q=soft[train]
            assert np.isfinite(q).all() and np.all((q>=0)&(q<=1))
            x=np.concatenate([x,x]); y=np.r_[np.ones(len(train),int),np.zeros(len(train),int)]
            w=np.r_[w*q,w*(1-q)]
        if method.endswith('_hgb'):
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,learning_rate=.05,
                 l2_regularization=5,min_samples_leaf=50,early_stopping=False,random_state=SEED)
        else:
            model=LogisticRegression(C=1,max_iter=2000,solver='lbfgs',random_state=SEED)
        if len(np.unique(y))<2:
            p=np.full(len(test),float(y.mean())); model=None
        else:
            model.fit(x,y,sample_weight=w);p=model.predict_proba(v)[:,1]
        self.audit.append(dict(tag=tag,method=method,train_subjects=sorted(map(int,np.unique(self.s[pool]))),
            test_subjects=sorted(map(int,np.unique(self.s[test]))),train_rows=len(train),soft=soft is not None))
        if tag.endswith('_outer'):
            joblib.dump(dict(model=model,scaler=scaler,feature=feature,train_ids=train,test_ids=test),
                        RUN/'models'/f'{tag}_{method}.joblib')
        return p

    def bundle(self,pool,test,tag):
        out={m:self.fit(pool,test,m,tag) for m in BASE}
        out['late_fusion']=np.mean([out[m] for m in TEACHERS+['camera_long_lr']],axis=0)
        # Teachers must not see the labels of the student-training person they score.
        people=np.unique(self.s[pool]); soft=np.full(len(self.y),np.nan)
        for j in range(3):
            val=pool[np.isin(self.s[pool],people[j::3])]
            learning=pool[~np.isin(self.s[pool],people[j::3])]
            soft[val]=np.mean([self.fit(learning,val,m,tag+f'_soft{j}') for m in TEACHERS],axis=0)
        known=pool[self.y[pool]>=0]
        assert np.isfinite(soft[pool]).all()
        target=np.full(len(self.y),np.nan); target[known]=.5*self.y[known]+.5*soft[known]
        out['camera_student']=self.fit(pool,test,'camera_student',tag,target)
        # Donor labels/scores exclusively inside training pool; deliberately destroy alignment.
        shuffled=soft.copy(); rng=np.random.default_rng(SEED+sum(map(int,np.unique(self.s[pool]))))
        donors=rng.permutation(pool);shuffled[pool]=soft[donors]
        target[known]=.5*self.y[known]+.5*shuffled[known]
        out['camera_student_shuffled']=self.fit(pool,test,'camera_student_shuffled',tag,target)
        self.shuffle.append(dict(tag=tag,donor_people=sorted(map(int,np.unique(self.s[donors]))),
             test_people=sorted(map(int,np.unique(self.s[test]))),type='training-pool permutation; may include same person'))
        np.savez_compressed(RUN/'soft_targets'/f'{tag}.npz',pool=pool,test=test,
                            teacher_oof=soft[pool],shuffle_donors=donors)
        return out

def causal_rank(scores,keys,times):
    out=np.full(len(scores),.5)
    for i,(key,t) in enumerate(zip(keys,times)):
        ix=np.flatnonzero((keys==key)&(times<t)&(times>=t-120))
        if len(ix)>=30:
            out[i]=(np.sum(scores[ix]<scores[i])+.5*np.sum(scores[ix]==scores[i])+1)/(len(ix)+2)
    return out

def main():
    protocol=dict(role='second exploratory development; no independent human validation',
        target='unchanged machine event >=1 s; onset strictly after t through t+10 s',
        rows='exact same 12323 rows and 70 eligible events as run01',
        methods=METHODS,rank_methods=['camera_long_lr','fusion_lr','camera_student'],
        splits='13 whole-person outer folds; 3 inner person groups; student soft labels from additional 3 person groups inside each training pool',
        models='fixed logistic C=1; one fixed shallow histogram gradient booster; no hyperparameter search',
        histories='10-second inputs plus prior 20/60-second summaries; up to 70 s raw. ECG 60-second inputs, up to 120 s with summaries',
        teachers='separate EEG excluding Fz, EOG, ECG, EMG; common future machine target',
        distillation='camera-only student, .5 hard target + .5 mean out-of-person physiological-teacher score; shuffled-soft-target control',
        thresholds='unchanged 201 quantile candidates, train-only budgets 1 and 5 proxy false alarms/hour',
        causal_rank='additional prespecified score variant: rank current score against prior 120 s same-session scores; minimum 30 prior points; no labels',
        limits=['same development data reused; all improvements exploratory','ECG peak heuristic not independently verified','machine eye events are not verified sleep onset'],
        agent_execution='native Sol subagent tools unavailable; executed sequentially by current assistant; no independent agent review')
    write(RUN/'protocol.json',protocol)
    write(RUN/'status.json',dict(state='running',phase='nested teacher and student experiments',model_promoted=False))
    st=Study(); ids=np.arange(len(st.y)); people=np.unique(st.s)
    ranks=['camera_long_lr','fusion_lr','camera_student']
    methods=METHODS+[m+'_rank' for m in ranks]
    scores={m:np.full(len(ids),np.nan) for m in methods}
    thresholds={m:{b:np.full(len(ids),np.nan) for b in (1,5)} for m in methods}
    selection=[]
    for p in people:
        pool=ids[st.s!=p];test=ids[st.s==p];others=np.unique(st.s[pool])
        oof={m:np.full(len(ids),np.nan) for m in methods}
        for j in range(3):
            val=pool[np.isin(st.s[pool],others[j::3])]
            train=pool[~np.isin(st.s[pool],others[j::3])]
            out=st.bundle(train,val,f'p{p}_inner{j}')
            for m in METHODS:oof[m][val]=out[m]
            for m in ranks:oof[m+'_rank'][val]=causal_rank(out[m],st.d['session'][val],st.d['time'][val])
            print('inner',int(p),j,'fits',len(st.audit),flush=True)
        out=st.bundle(pool,test,f'p{p}_outer')
        for m in METHODS:scores[m][test]=out[m]
        for m in ranks:scores[m+'_rank'][test]=causal_rank(out[m],st.d['session'][test],st.d['time'][test])
        c=make_context(st.rows,st.events,pool)
        for m in methods:
            assert np.isfinite(oof[m][pool]).all()
            for b in (1,5):
                th,metric=choose_threshold(c,oof[m][pool],b)
                thresholds[m][b][test]=th
                selection.append(dict(person=int(p),method=m,budget=b,threshold=th,
                    inner_events=metric['events'],inner_hits=metric['hits'],
                    inner_false=metric['false_alarms'],inner_active_fraction=metric['active_fraction']))
        np.savez_compressed(RUN/f'checkpoint_p{p}.npz',test_ids=test,**{m:v[test] for m,v in scores.items()})
        write(RUN/'fit_audit.json',st.audit);write(RUN/'threshold_selection.json',selection)
        print('PERSON FINISHED',int(p),'fits',len(st.audit),flush=True)
    np.savez_compressed(RUN/'predictions.npz',**scores,
        **{f'{m}_threshold_{b}':a for m,bs in thresholds.items() for b,a in bs.items()})
    write(RUN/'shuffle_audit.json',st.shuffle)
    c=make_context(st.rows,st.events,ids); known=c['y']>=0
    results={}
    for m in methods:
        assert np.isfinite(scores[m]).all()
        entry=dict(auc=float(roc_auc_score(c['y'][known],scores[m][known])),
            average_precision=float(average_precision_score(c['y'][known],scores[m][known])),operating_points={},sensitivity={})
        for b in (1,5):
            entry['operating_points'][str(b)]=alarm_metrics(c,scores[m]-thresholds[m][b],0,True)
        for name,ix,duration in [('without14',ids[st.s!=14],1.),('duration1_2',ids,1.2)]:
            cc=make_context(st.rows,st.events,ix,duration)
            entry['sensitivity'][name]=alarm_metrics(cc,scores[m][ix]-thresholds[m][5][ix],0)
        results[m]=entry
    write(RUN/'results.json',results)
    write(RUN/'status.json',dict(state='analysis_complete_verification_pending',fits=len(st.audit),model_promoted=False))
    print('RESULTS',json.dumps({m:{k:v['operating_points']['5'][k] for k in ('hits','events','false_alarms_per_proxy_hour','hits_at_least_5s','active_fraction')} for m,v in results.items()}),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
