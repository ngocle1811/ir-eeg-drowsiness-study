"""Forecast actual reviewed future scopes, with nested teacher/student comparisons."""
from base import *
from run_pvt import cluster_delta
import argparse

def run(name):
    d=load(OUT/'human'/f'{name}.npz');out=OUT/'human'/name;out.mkdir(exist_ok=True)
    assert not (out/'predictions.npz').exists()
    teachers=['EYE','EEG','EOG','EMG','ECG','PVT','KSS','PHYSIO','NUISANCE']
    ex=Nested(d,teachers);arms=ex.arms+['CAM10_TREE','CAM43_LR','CAM43_TREE']
    n=len(d['y']);ids=np.arange(n);s=d['subjects'];y=d['y'];people=np.unique(s)
    ps={a:np.full(n,np.nan) for a in arms};ths={a:np.full(n,np.nan) for a in arms};audit=[]
    dump(out/'protocol.json',dict(dataset=name,teachers=teachers,student_raw_inputs=10,extra_baselines=['CAM10_TREE','CAM43_LR','CAM43_TREE'],
        fixed_models='logistic C=.3, ExtraTrees256 depth4 leaf6',threshold='inner3-person-group FPR<=20%',
        status='locked_before_fit',weak_interpreted_labels=name.startswith('notes'),independent_confirmation=False))
    def scope(tr,ev,tag):
        q=ex.scope(tr,ev,tag)
        q['CAM10_TREE']=fit_tree_student(d['X'][tr],y[tr],s[tr],d['X'][ev])
        q['CAM43_LR']=fit_predict(d['CAM43'][tr],y[tr],s[tr],d['CAM43'][ev])
        # Imputation learned inside the training scope, including for trees.
        x=d['CAM43'];med=np.array([np.nanmedian(v) if np.isfinite(v).any() else 0 for v in x[tr].T])
        q['CAM43_TREE']=fit_tree_student(np.where(np.isfinite(x[tr]),x[tr],med),y[tr],s[tr],np.where(np.isfinite(x[ev]),x[ev],med))
        return q
    for u in people:
        tr=ids[s!=u];ev=ids[s==u];inner={a:np.full(n,np.nan) for a in arms}
        for j,g in enumerate(groups(s[tr])):
            learn=tr[~np.isin(s[tr],g)];val=tr[np.isin(s[tr],g)]
            for a,v in scope(learn,val,f'outer{u}_inner{j}').items():inner[a][val]=v
        q=scope(tr,ev,f'outer{u}_final')
        for a in arms:
            cut=threshold(y[tr],inner[a][tr]);ps[a][ev]=q[a];ths[a][ev]=cut
            audit.append(dict(person=int(u),arm=a,cut=cut,inner=metric(y[tr],inner[a][tr],inner[a][tr]>=cut,s[tr])))
        print(name,'person',int(u),'done',flush=True)
    result={};payload={k:d[k] for k in ['y','subjects','keys','t','target_start','target_end','current_y','source_id']}
    for a in arms:
        pred=ps[a]>=ths[a];payload[a+'_p']=ps[a];payload[a+'_threshold']=ths[a]
        result[a]=dict(all=metric(y,ps[a],pred,s),versus_camera=cluster_delta(y,pred,ps['CAM10']>=ths['CAM10'],s))
        for tag,m in [('new_positive',(d['current_y']==0)&(y==1)),('t120',d['t']==120)]:
            result[a][tag]=metric(y[m],ps[a][m],pred[m],s[m])
        if a.startswith('S_'):
            b='SH_'+a[2:];result[a]['versus_shuffle']=cluster_delta(y,pred,ps[b]>=ths[b],s)
    known=d['current_y']>=0
    result['PAST_HUMAN_STATE_DIAGNOSTIC']=dict(all=metric(y[known],d['current_y'][known],d['current_y'][known]>0,s[known]),
        limitation='Only where a past human5s rating exists; not available to a camera product')
    np.savez_compressed(out/'predictions.npz',**payload)
    dump(out/'results.json',dict(methods=result,source_sha=sha(OUT/'human'/f'{name}.npz'),
        source_feature_finite_fraction={k:float(np.isfinite(d[k]).mean()) for k in teachers},
        limitation='Selected reviewed scopes and repeatedly reused people; O and notes are appearance labels, not physiological sleep or event onset.'))
    dump(out/'teacher_fit_audit.json',ex.audit);dump(out/'nested_scope_audit.json',ex.scope_audit);dump(out/'thresholds.json',audit)
    dump(out/'status.json',dict(stage='complete',rows=n,arms=len(arms),people=people))
    for a in ['CAM10','CAM10_TREE','CAM43_LR','CAM43_TREE','S_EEG','S_EYE','T_EYE','T_EEG']:
        print(name,a,{k:result[a]['all'][k] for k in ['tp','fn','fp','tn','ba']},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+');a=p.parse_args()
    for name in a.names:run(name)
