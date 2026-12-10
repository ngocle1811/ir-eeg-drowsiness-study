from engine import *
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

def small_arms(teachers=('EEG','PVT'),models=('LR',)):
    allowed={'CAM36_'+m for m in models}
    for teacher in teachers:
        for model in models:
            allowed.update([f'TRUE_{teacher}_{model}_0.25',f'SHUFFLE_{teacher}_{model}_0.25',
                            f'DIRECT_CAM36_{teacher}_{model}'])
    return [a for a in registry() if a['name'] in allowed]

def save_fold(folder,result):
    arrays={k:result[k] for k in ('train','ev')}
    for name in result['score']:
        arrays[name+'__score']=result['score'][name]
        arrays[name+'__inner']=result['inner'][name]
        arrays[name+'__threshold']=np.array(result['threshold'][name])
    np.savez_compressed(folder/f'fold_{result["person"]}.npz',**arrays)
    dump(folder/f'fold_{result["person"]}_audit.json',
        {k:result[k] for k in ('person','scopes','teacher_audit','selected') if k in result})

def aggregate(folder,d):
    people=np.unique(d['subjects']);n=len(d['y']);payload={k:d[k] for k in
        ('y','subjects','keys','t','sample_ids','current_y','label_loo_stable')}
    results={};policy=[];selections=[]
    folds={int(person):load(folder/f'fold_{int(person)}.npz') for person in people}
    first=folds[int(people[0])]
    names=[k.removesuffix('__score') for k in first if k.endswith('__score')]
    for name in names:
        score=np.full(n,np.nan);cut=np.full(n,np.nan);inner=np.full((len(people),n),np.nan)
        alternative={b:np.full(n,np.nan) for b in (.1,.2,.3,.4)}
        for j,person in enumerate(people):
            f=folds[int(person)];tr,ev=f['train'],f['ev']
            score[ev]=f[name+'__score'];cut[ev]=float(f[name+'__threshold'])
            inner[j]=f[name+'__inner']
            for budget in alternative:
                alternative[budget][ev]=threshold(d['y'][tr],inner[j,tr],budget)
        assert np.isfinite(score).all() and np.isfinite(cut).all()
        payload[name+'_p']=score;payload[name+'_threshold']=cut;payload[name+'_inner']=inner
        results[name]=evaluated(d,score,cut)
        for budget,thresholds in alternative.items():
            m=metrics(d['y'],score,score>=thresholds,d['subjects'])
            new=(d['current_y']==0)&(d['y']==1)
            policy.append(dict(method=name,budget=budget,**m,new_slow_tp=int(((score>=thresholds)&new).sum())))
    for person in people:
        meta=read(folder/f'fold_{int(person)}_audit.json')
        for name,chosen in meta.get('selected',{}).items():
            selections.append(dict(person=int(person),method=name,chosen=chosen))
    np.savez_compressed(folder/'predictions.npz',**payload)
    dump(folder/'results.json',dict(methods=results,scope='exploratory person-held-out diagnostic'))
    write_csv(folder/'threshold_policy.csv',policy);write_csv(folder/'alpha_selection.csv',selections)
    table=[]
    for name,value in results.items():
        table.append(dict(method=name,**value['all'],new_slow_tp=value['new_slow'].get('tp',0),
            new_slow_n=value['new_slow']['n'],persistent_slow_tp=value['persistent_slow'].get('tp',0)))
    write_csv(folder/'results.csv',table)
    return results

def run_group(name,d,arms,workers=4,train_filter=False):
    folder=OUT/name;folder.mkdir(exist_ok=True)
    if (folder/'completion.json').exists():
        print('completed group already present',name,flush=True);return
    dump(folder/'protocol.json',dict(arms=arms,n=len(d['y']),positive=int(d['y'].sum()),
        people=np.unique(d['subjects']),train_filter=train_filter))
    np.savez_compressed(folder/'dataset.npz',**d)
    pending=[int(p) for p in np.unique(d['subjects']) if not ((folder/f'fold_{int(p)}.npz').exists() and (folder/f'fold_{int(p)}_audit.json').exists())]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(run_fold,d,arms,p,None,train_filter):p for p in pending}
        for job in as_completed(jobs):
            result=job.result();save_fold(folder,result)
            done=len(list(folder.glob('fold_*.npz')))
            dump(OUT/'status.json',dict(group=name,done=done,total=len(np.unique(d['subjects'])),
                                      elapsed_s=round(time.monotonic()-started,1)))
            print(name,'person',result['person'],'done',done,flush=True)
    result=aggregate(folder,d)
    dump(folder/'completion.json',dict(elapsed_s=time.monotonic()-started,methods=len(result),done=True))
    print('completed',name,len(result),'methods',flush=True)

def main(phase,workers):
    d=load(OUT/'common217.npz')
    assert (OUT/'preflight.json').exists() and read(OUT/'preflight.json')['passed']
    if phase=='main':
        run_group('main',d,registry(),workers)
    elif phase=='variants':
        for field in ('label400','label500','median450'):
            variant={k:v.copy() for k,v in d.items()};variant['y']=d[field].astype(int)
            if field!='median450':
                variant['current_y']=(d['PVT'][:,0]>=(.4 if field=='label400' else .5)).astype(int)
            else:
                variant['current_y']=(d['past_median_rt']>=.45).astype(int)
            variant['label_loo_stable']=d[field+'_loo_stable'].copy()
            run_group(field,variant,small_arms(),workers)
        mask=d['strict_sync'];strict={k:v[mask] for k,v in d.items()}
        run_group('strict_sync',strict,small_arms(),workers)
        run_group('stable_train',d,small_arms(),workers,train_filter=True)
        expanded=load(OUT/'expanded_eyeok.npz')
        run_group('expanded',expanded,small_arms(('PVT','KSS'),('LR','TREE')),workers)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['main','variants'])
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    main(args.phase,args.workers)
