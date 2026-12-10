"""Rescore known human events conservatively; compare with circular timing controls."""
from base import *
from run_events import context
from event_metrics import alarms
import shutil

def main():
    summary={}
    for group in ['events','events_cameraonly']:
        base=OUT/group
        for result_path in sorted(base.glob('*/results.json')):
            out=result_path.parent;name=out.name;proto=read(base/f'{name}_protocol.json')
            d=load(base/'features.npz');d.update(load(base/f'{name}_labels.npz'))
            pred=load(out/'predictions.npz');human=read(base/proto.get('human_event_file','human_events.json'));ids=np.arange(len(d['t']))
            c=context(d,human,ids,proto['lead'],proto['horizon'],True);result=read(result_path)
            for arm,m in result['methods'].items():
                a,b=arm.rsplit('_b',1);margin=pred[a+'_p']-pred[a+f'_threshold_b{b}']
                m['human_known_positive']=alarms(c,margin,0,True)
            result['human_scoring_correction']='Exclude forecast times during any known ongoing human event; model predictions and threshold fitting unchanged.'
            backup=out/'results_before_human_scoring_correction.json'
            if not backup.exists():shutil.copyfile(result_path,backup)
            dump(result_path,result)
            null={}
            for arm in ['CAM10_LR','CAM43_LR']:
                margin=pred[arm+'_p']-pred[arm+'_threshold_b5'];observed=alarms(c,margin,0)
                rng=np.random.default_rng(20261209);hits=[]
                for _ in range(200):
                    shifted=margin.copy()
                    for key in np.unique(d['keys']):
                        ix=np.flatnonzero(d['keys']==key)
                        shift=int(rng.integers(max(1,len(ix)//5),max(2,4*len(ix)//5)))
                        shifted[ix]=np.roll(margin[ix],shift)
                    hits.append(alarms(c,shifted,0)['hits'])
                null[arm]=dict(observed_hits=observed['hits'],events=observed['events'],
                    shifted_median=float(np.median(hits)),shifted_95_interval=np.quantile(hits,[.025,.975]),
                    shifted_at_least_observed_fraction=float(np.mean(np.array(hits)>=observed['hits'])),
                    by_person=observed['by_person'])
            summary[group+'/'+name]=dict(timing_controls=null,
                limitation='Conditional descriptive circular shifts, not an independent significance test. Does not add human negative hours.')
            print(group,name,{k:(v['observed_hits'],v['events'],v['shifted_median']) for k,v in null.items()},flush=True)
    dump(OUT/'event_sensitivity.json',summary)
if __name__=='__main__':main()
