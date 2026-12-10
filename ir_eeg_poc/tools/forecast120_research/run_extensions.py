"""Registered finite followups: nonlinear same10 and first120-only cohort."""
from common import *
from prepare_pvt import TEACHERS
from run_pvt import cluster_delta
import argparse

def main(variant):
    out=OUT/variant;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'predictions.npz').exists()
    expanded=variant.startswith('pvt_expanded')
    d=load(OUT/('expanded' if expanded else 'pvt')/'dataset.npz')
    teachers=['PVT','KSS','NUISANCE'] if expanded else TEACHERS
    rich=variant=='pvt_rich36'
    if rich:
        d['X']=load(OUT/'representation/features.npz')['ordered30_eye6']
        teachers=['EEG','EOG','PVT','KSS']
    if variant=='pvt_first120':
        m=d['t']==120;d={k:v[m] for k,v in d.items()}
    student='trees' if variant in ('pvt_nonlinear','pvt_expanded_tree') else 'logistic'
    dump(out/'protocol.json',dict(status='locked_before_followup_fit',reason='Primary same10 logistic is weak; test model capacity or first120 train/eval matching',
        exploratory_amendment=True,teachers=teachers,student=student,student_dimensions=int(d['X'].shape[1]),
        selection_note='36-input candidate selected after exploratory representation comparison; not independent confirmation' if rich else 'predefined capacity/cohort sensitivity',
        tree='ExtraTreesRegressor256 depth4 leaf6, same input per paired teacher/no-teacher comparison; soft targets same rows',
        policy='same FPR<=.20 inner3; no new tuning',cohort='expanded422' if expanded else ('only t120' if variant=='pvt_first120' else 'same217'),alpha=.25,
        limits='Followup motivated by primary findings; repeated exploratory use, not confirmation'))
    ex=Nested(d,teachers,student=student);n=len(ex.y);ids=np.arange(n);people=np.unique(ex.s)
    ps={a:np.full(n,np.nan) for a in ex.arms};ths={a:np.full(n,np.nan) for a in ex.arms};selection=[]
    inners={a:np.full((len(people),n),np.nan) for a in ex.arms}
    for fold,person in enumerate(people):
        tr=ids[ex.s!=person];ev=ids[ex.s==person]
        for j,g in enumerate(groups(ex.s[tr])):
            learn=tr[~np.isin(ex.s[tr],g)];val=tr[np.isin(ex.s[tr],g)]
            scores=ex.scope(learn,val,f'outer{person}_inner{j}')
            for a in ex.arms:inners[a][fold,val]=scores[a]
        scores=ex.scope(tr,ev,f'outer{person}_final')
        for a in ex.arms:
            cut=threshold(ex.y[tr],inners[a][fold,tr]);ps[a][ev]=scores[a];ths[a][ev]=cut
            selection.append(dict(person=int(person),arm=a,threshold=cut))
        print(variant,'outer',person,flush=True)
        dump(out/'status.json',dict(stage='fitting',outer_done=fold+1,outer_total=len(people)))
    payload={k:d[k] for k in ('y','subjects','keys','t','sample_ids','current_y')}
    for a in ex.arms:payload.update({a+'_p':ps[a],a+'_threshold':ths[a],a+'_inner':inners[a]})
    np.savez_compressed(out/'predictions.npz',**payload)
    result={}
    for a in ex.arms:
        pred=ps[a]>=ths[a];m=dict(all=metric(ex.y,ps[a],pred,ex.s))
        for tag,mask in [('t120',d['t']==120),('new_slow',(d['current_y']==0)&(ex.y==1)),('recovery',(d['current_y']==1)&(ex.y==0))]:m[tag]=metric(ex.y[mask],ps[a][mask],pred[mask],ex.s[mask])
        m['versus_camera']=cluster_delta(ex.y,pred,ps['CAM10']>=ths['CAM10'],ex.s)
        if a.startswith('S_'):
            sh='SH_'+a[2:];m['versus_shuffle']=cluster_delta(ex.y,pred,ps[sh]>=ths[sh],ex.s)
            m['versus_smooth']=cluster_delta(ex.y,pred,ps['SMOOTH']>=ths['SMOOTH'],ex.s)
        result[a]=m
    dump(out/'results.json',dict(methods=result));dump(out/'nested_scope_audit.json',ex.scope_audit);dump(out/'teacher_fit_audit.json',ex.audit)
    dump(out/'thresholds.json',selection);dump(out/'status.json',dict(stage='complete',rows=n,arms=len(ex.arms)))
    for a,m in result.items():print(a,m['all']['tp'],m['all']['fp'],m['all']['ba'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['pvt_nonlinear','pvt_first120','pvt_expanded','pvt_expanded_tree','pvt_rich36']);main(p.parse_args().variant)
