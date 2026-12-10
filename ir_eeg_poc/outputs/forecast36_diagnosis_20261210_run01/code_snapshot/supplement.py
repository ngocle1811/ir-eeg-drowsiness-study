"""Fixed low-cost diagnostics: multiple shuffle controls and past-PVT reconstruction."""
from run import *
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

def mapping_fold(d,person,model):
    tr=d['subjects']!=person;ev=~tr;x=d['X36'];target=d['PVT']
    w=np.array([1/np.sum(d['subjects'][tr]==p) for p in d['subjects'][tr]])
    w*=len(w)/w.sum()
    z,ze=prepare_x(x[tr],x[ev],w)
    mu=np.average(target[tr],axis=0,weights=w)
    sd=np.sqrt(np.average((target[tr]-mu)**2,axis=0,weights=w));sd=np.maximum(sd,1e-8)
    if model=='RIDGE': est=Ridge(alpha=10.)
    else: est=ExtraTreesRegressor(n_estimators=256,max_depth=4,min_samples_leaf=6,max_features=1.,random_state=2026,n_jobs=1)
    est.fit(z,(target[tr]-mu)/sd,sample_weight=w)
    return person,model,est.predict(ze)*sd+mu,np.broadcast_to(mu,(ev.sum(),len(mu)))

def main(workers):
    d=load(OUT/'common217.npz');arms=[]
    for a in registry():
        if a['name'] in ['CAM36_LR']+[f'TRUE_{t}_LR_0.25' for t in ('EEG','EOG','PVT','KSS')]:
            arms.append(a)
        if a['name'] in [f'SHUFFLE_{t}_LR_0.25' for t in ('EEG','EOG','PVT','KSS')]:
            for seed in (101,102,103,104,105):
                b=dict(a);b['shuffle_seed']=seed;b['name']+=f'_seed{seed}';arms.append(b)
    dump(OUT/'supplement_protocol.json',dict(before_supplement_fits=True,
        rationale='Single shuffled guidance can be accidentally favorable; examine 5 additional fixed seeds. Assess camera representation by predicting available past PVT.',
        arms=arms,regression='Camera36 -> past PVT4; leave-person-out; equal people; ridge alpha10 / ExtraTrees256 depth4 leaf6; training-only centering and scaling',
        caveat='Supplement added during main run, not an independent confirmatory experiment. Reconstruction failure does not prove absence of information.'))
    run_group('shuffle_seeds',d,arms,workers)
    predictions={};means={};rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(mapping_fold,d,int(p),m) for p in np.unique(d['subjects']) for m in ('RIDGE','TREE')]
        for job in as_completed(jobs):
            p,m,v,mu=job.result();ev=d['subjects']==p
            predictions.setdefault(m,np.zeros_like(d['PVT']))[ev]=v
            means.setdefault(m,np.zeros_like(d['PVT']))[ev]=mu
    feature_names=['mean_rt_s','fraction_rt_ge_500ms','sd_rt_s_ddof0','log1p_completed_responses']
    for m,values in predictions.items():
        for j,name in enumerate(feature_names):
            y=d['PVT'][:,j];v=values[:,j];mean=means[m][:,j]
            err=(v-y)**2;reference=(mean-y)**2
            person_gain=[]
            for p in np.unique(d['subjects']):
                ix=d['subjects']==p;den=reference[ix].sum()
                if den>1e-16: person_gain.append(1-err[ix].sum()/den)
            rows.append(dict(model=m,feature=name,rmse=float(np.sqrt(err.mean())),
                train_mean_rmse=float(np.sqrt(reference.mean())),
                skill_vs_training_mean=float(1-err.sum()/reference.sum()),
                spearman=float(spearmanr(y,v).statistic),mean_person_skill=float(np.mean(person_gain))))
    write_csv(OUT/'past_pvt_reconstruction.csv',rows)
    np.savez_compressed(OUT/'past_pvt_reconstruction.npz',subjects=d['subjects'],truth=d['PVT'],
        **{m+'_p':v for m,v in predictions.items()},**{m+'_training_mean':v for m,v in means.items()})
    print('supplement complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4)
    main(p.parse_args().workers)
