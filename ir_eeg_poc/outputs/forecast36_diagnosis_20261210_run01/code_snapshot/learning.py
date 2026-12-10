"""Registered learning curves: paired 4/8/12 training people, unchanged test people."""
from run import *

def main(workers):
    d=load(OUT/'common217.npz');people=np.unique(d['subjects'])
    arms=small_arms(('EEG','PVT'),('LR',))
    arms=[a for a in arms if not a['name'].startswith('DIRECT_')]
    folder=OUT/'learning';folder.mkdir(exist_ok=True)
    design=[]
    for size in (4,8,12):
        for repeat in range(3 if size<12 else 1):
            group=folder/f'n{size}_r{repeat}';group.mkdir(exist_ok=True)
            for person in people:
                rng=np.random.default_rng(np.random.SeedSequence([SEED,772,int(person),repeat]))
                train=np.sort(rng.permutation(people[people!=person])[:size])
                design.append(dict(size=size,repeat=repeat,person=int(person),train_people=train,
                                   file=str(group/f'fold_{int(person)}.npz')))
    dump(folder/'design.json',dict(before_learning_curve_fits=True,arms=arms,design=design,
        caveat='Three fixed subsamples are sensitivity checks, not independent datasets; never stratified using test labels.'))
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(run_fold,d,arms,r['person'],r['train_people']):r for r in design if not Path(r['file']).exists()}
        for job in as_completed(jobs):
            r=jobs[job];save_fold(Path(r['file']).parent,job.result())
            print('learning',r['size'],r['repeat'],r['person'],flush=True)
    rows=[]
    for size in (4,8,12):
        for repeat in range(3 if size<12 else 1):
            group=folder/f'n{size}_r{repeat}';result=aggregate(group,d)
            for name,m in result.items():
                rows.append(dict(train_people=size,repeat=repeat,method=name,**m['all'],
                    new_slow_tp=m['new_slow']['tp'],new_slow_n=m['new_slow']['n']))
    write_csv(folder/'learning_results.csv',rows)
    dump(folder/'completion.json',dict(done=True,elapsed_s=time.monotonic()-started,folds=len(design)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4)
    main(p.parse_args().workers)
