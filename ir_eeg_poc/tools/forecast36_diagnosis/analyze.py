"""Paired uncertainty by person; never pretend overlapping windows are independent."""
from engine import *
from itertools import product

REPEATS=20000

class Bootstrap:
    def __init__(self,d):
        self.d=d;self.people=np.unique(d['subjects']);k=len(self.people)
        rng=np.random.default_rng(SEED+1)
        self.counts=rng.multinomial(k,np.full(k,1/k),size=REPEATS)
        self.masks=[d['subjects']==p for p in self.people]
    def summarize(self,score,cut):
        y=self.d['y'];pred=score>=cut
        new=(self.d['current_y']==0)&(y==1)
        vectors={name:np.array([v[m].sum() for m in self.masks],float) for name,v in
            dict(pos=y==1,neg=y==0,tp=pred&(y==1),fp=pred&(y==0),new=new,hit=pred&new,
                 n=np.ones(len(y)),sq=(score-y)**2).items()}
        weights=np.vstack([np.ones(len(self.people)),self.counts])
        v={name:weights@value for name,value in vectors.items()}
        def divide(a,b):
            return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
        out=dict(recall=divide(v['tp'],v['pos']),fpr=divide(v['fp'],v['neg']),
                 new_recall=divide(v['hit'],v['new']),brier=divide(v['sq'],v['n']))
        out['ba']=(out['recall']+1-out['fpr'])/2
        sens=divide(vectors['tp'],vectors['pos']);spec=1-divide(vectors['fp'],vectors['neg'])
        out['person_ba']=(divide(weights@np.nan_to_num(sens),weights@np.isfinite(sens))+
                          divide(weights@np.nan_to_num(spec),weights@np.isfinite(spec)))/2
        concordance=np.zeros((len(self.people),len(self.people)))
        for i,a in enumerate(self.masks):
            for j,b in enumerate(self.masks):
                u=score[a&(y==1)][:,None];z=score[b&(y==0)][None,:]
                concordance[i,j]=((u>z)+.5*(u==z)).sum()
        numerator=np.einsum('bi,ij,bj->b',weights,concordance,weights,optimize=True)
        out['auc']=divide(numerator,v['pos']*v['neg'])
        return out

def intervals(stats,metadata,other=None,bonferroni=False):
    rows=[]
    for name,v in stats.items():
        values=v if other is None else v-other[name]
        finite=values[1:][np.isfinite(values[1:])]
        lo,hi=np.quantile(finite,[.025,.975])
        row=dict(**metadata,metric=name,estimate=float(values[0]),ci95_low=float(lo),ci95_high=float(hi),
                 bootstrap_valid=len(finite))
        if bonferroni and name=='ba':
            low,high=np.quantile(finite,[.05/(2*4),1-.05/(2*4)])
            row.update(primary4_family_low=float(low),primary4_family_high=float(high))
        rows.append(row)
    return rows

def analyze_group(folder):
    d=load(folder/'dataset.npz');p=load(folder/'predictions.npz');b=Bootstrap(d)
    names=[k.removesuffix('_p') for k in p if k.endswith('_p')]
    stats={name:b.summarize(p[name+'_p'],p[name+'_threshold']) for name in names}
    all_rows=[];diffs=[]
    for name,value in stats.items():
        all_rows+=intervals(value,dict(group=folder.name,method=name))
        for model in ('LR','TREE','RBF'):
            base='CAM36_'+model
            if base in stats and name!=base and (('_'+model in name) or name.startswith('TEACHER_')):
                primary=name in [f'TRUE_{t}_LR_0.25' for t in ('EEG','EOG','PVT','KSS')]
                diffs+=intervals(value,dict(group=folder.name,method=name,reference=base),stats[base],primary)
        if name.startswith('TRUE_'):
            shuffled=name.replace('TRUE_','SHUFFLE_',1)
            if shuffled in stats:
                diffs+=intervals(value,dict(group=folder.name,method=name,reference=shuffled),stats[shuffled])
            parts=name.split('_');model=parts[-2];alpha=parts[-1]
            smooth=f'SMOOTH_{model}_{alpha}'
            if smooth in stats:
                diffs+=intervals(value,dict(group=folder.name,method=name,reference=smooth),stats[smooth])
    if folder.name=='main':
        for name,ref in [('CAM36_TREE','CAM36_LR'),('CAM36_RBF','CAM36_LR')]+[
            ('TEACHER_'+t,'TEACHER_EEG') for t in ('EEG_TREE','EEG_SHAPE','EEG_DELTA','EEG_RICH','EEG_RICH_TREE')]:
            diffs+=intervals(stats[name],dict(group=folder.name,method=name,reference=ref),stats[ref])
    write_csv(folder/'uncertainty.csv',all_rows);write_csv(folder/'paired_differences.csv',diffs)
    return all_rows,diffs

def cross_cohort():
    main_d=load(OUT/'main/dataset.npz');main=load(OUT/'main/predictions.npz');rows=[];summary=[]
    for group in ('strict_sync','stable_train','expanded'):
        d=load(OUT/group/'dataset.npz');p=load(OUT/group/'predictions.npz')
        lookup={str(s):i for i,s in enumerate(d['sample_ids'])}
        a=np.array([i for i,s in enumerate(main_d['sample_ids']) if str(s) in lookup])
        z=np.array([lookup[str(main_d['sample_ids'][i])] for i in a])
        paired={k:v[a] for k,v in main_d.items()};boot=Bootstrap(paired)
        np.testing.assert_array_equal(main_d['y'][a],d['y'][z])
        names=[k.removesuffix('_p') for k in p if k.endswith('_p') and k in main]
        for name in names:
            left=boot.summarize(p[name+'_p'][z],p[name+'_threshold'][z])
            right=boot.summarize(main[name+'_p'][a],main[name+'_threshold'][a])
            rows+=intervals(left,dict(group=group,method=name,reference='main_same_rows',n=len(a)),right)
            for tag,s,c in [('changed_training',p[name+'_p'][z],p[name+'_threshold'][z]),
                            ('main_same_rows',main[name+'_p'][a],main[name+'_threshold'][a])]:
                m=evaluated(paired,s,c)
                summary.append(dict(group=group,method=name,training=tag,**m['all'],new_slow_tp=m['new_slow']['tp']))
    write_csv(OUT/'matched_cohort_comparisons.csv',rows);write_csv(OUT/'matched_cohort_metrics.csv',summary)

def guidance_diagnostics():
    d=load(OUT/'common217.npz');p=load(OUT/'main/predictions.npz');rows=[]
    for teacher in TEACHERS:
        if 'TEACHER_'+teacher+'_p' not in p: continue
        name='TEACHER_'+teacher;score=p[name+'_p'];within=[]
        for key in np.unique(d['keys']):
            q=score[d['keys']==key];within.extend(q-q.mean())
        for j,person in enumerate(np.unique(d['subjects'])):
            tr=d['subjects']!=person;q=p[name+'_inner'][j,tr];y=d['y'][tr]
            rows.append(dict(teacher=teacher,outer_person=int(person),training_rows=int(tr.sum()),
                guidance_auc=float(roc_auc_score(y,q)),guidance_brier=float(brier_score_loss(y,q)),
                outer_score_sd=float(score.std()),outer_within_session_sd=float(np.std(within))))
    write_csv(OUT/'teacher_guidance_diagnostics.csv',rows)

def session_diagnostics():
    d=load(OUT/'common217.npz');p=load(OUT/'main/predictions.npz');rows=[];sessions=[]
    for name in (k.removesuffix('_p') for k in p if k.endswith('_p')):
        score=p[name+'_p'];auc=[];pair_auc=[];pair_count=[]
        for key in np.unique(d['keys']):
            ix=d['keys']==key;y=d['y'][ix];s=np.round(score[ix],12)
            if len(np.unique(y))==2:
                value=float(roc_auc_score(y,s));pairs=int(y.sum()*(len(y)-y.sum()))
                auc.append(value);pair_auc.append(value*pairs);pair_count.append(pairs)
                sessions.append(dict(method=name,key=str(key),n=int(ix.sum()),auc=value,positive=int(y.sum())))
        m=metrics(d['y'][d['current_y']==0],score[d['current_y']==0],
            (score>=p[name+'_threshold'])[d['current_y']==0],d['subjects'][d['current_y']==0])
        rows.append(dict(method=name,mixed_sessions=len(auc),within_session_auc_mean=float(np.mean(auc)),
            within_session_auc_pair_weighted=float(sum(pair_auc)/sum(pair_count)),
            past_nonslow_auc=m['auc'],new_slow_tp=m['tp'],past_nonslow_fp=m['fp'],
            score_sd=float(score.std())))
    write_csv(OUT/'within_session_diagnostics.csv',rows)
    write_csv(OUT/'per_session_auc.csv',sessions)

def main():
    all_rows=[];diffs=[]
    for group in ('main','label400','label500','median450','strict_sync','stable_train','expanded','shuffle_seeds'):
        a,b=analyze_group(OUT/group);all_rows+=a;diffs+=b
        print('analyzed',group,flush=True)
    write_csv(OUT/'all_uncertainty.csv',all_rows);write_csv(OUT/'all_paired_differences.csv',diffs)
    cross_cohort();guidance_diagnostics();session_diagnostics()
    dump(OUT/'uncertainty_protocol.json',dict(resamples=REPEATS,unit='whole person, paired across methods',
        method='percentile cluster bootstrap, conditional on already fitted held-person predictions',
        primary_family='four original LR teachers at alpha .25 vs same LR camera36; BA family intervals use Bonferroni 98.75% each',
        caveats=['13 exposed development people; no independent confirmatory test',
                 'other intervals are unadjusted exploratory comparisons; no winner selected from test scores',
                 'bootstrap does not retrain models and cannot capture all model-selection uncertainty']))

if __name__=='__main__': main()
