"""Fixed-score audit of alarm restarts at missing-input gaps; never refit thresholds."""
from base import *
from run_events import context
from event_metrics import alarms


def conservative(c,margin,maximum_pause):
    cc=dict(c)
    cc['group']=np.cumsum(np.r_[True,c['keys'][1:]!=c['keys'][:-1]])
    positive=np.flatnonzero(margin>=0)
    starts=positive[np.r_[True,(cc['group'][positive[1:]]!=cc['group'][positive[:-1]])|
        (np.diff(cc['t'][positive])>maximum_pause+1e-6)]] if len(positive) else np.array([],int)
    pulse=np.full(len(margin),-1.);pulse[starts]=1.
    m=alarms(cc,pulse,0,True)
    assert m['episodes']==len(starts)
    m['active_fraction']=float((margin>=0).mean())
    return m


def main():
    fixture=dict(keys=np.array(['2-1']*4),t=np.array([120.,121.,123.,124.]),s=np.full(4,2),
        negative=np.zeros(4,bool),events=[],matches={},group=np.array([1,1,2,2]))
    assert alarms(fixture,np.ones(4),0)['episodes']==2
    assert conservative(fixture,np.ones(4),3)['episodes']==1
    final={}
    for name in ['hybrid5_30','blink1_5']:
        base=OUT/'events_cameraonly';proto=read(base/f'{name}_protocol.json')
        d=load(base/'features.npz');d.update(load(base/f'{name}_labels.npz'))
        p=load(base/name/'predictions.npz');ids=np.arange(len(d['t']))
        references=read(base/proto.get('reference_event_file','hybrid_events.json'))
        humans=read(base/proto.get('human_event_file','human_events.json'))
        c=context(d,references,ids,proto['lead'],proto['horizon'])
        h=context(d,humans,ids,proto['lead'],proto['horizon'],True)
        methods={}
        for arm in ['CAM10_LR','CAM43_LR','CAM43_TREE']:
            margin=p[arm+'_p']-p[arm+'_threshold_b5']
            methods[arm]={}
            for policy,pause in [('original_reset_at_missing',None),('bridge_up_to3s',3),('merge_up_to10s',10)]:
                r=alarms(c,margin,0,True) if pause is None else conservative(c,margin,pause)
                q=alarms(h,margin,0,True) if pause is None else conservative(h,margin,pause)
                methods[arm][policy]=dict(reference=r,human_known_positive=q)
                print(name,arm,policy,'human',q['hits'],q['events'],'reference',r['hits'],r['events'],
                    'episodes',r['episodes'],'false',r['false_alarms'],'unscored',r['unscored_episodes'],flush=True)
        final[name]=dict(methods=methods,thresholds_refitted=False,
            limitation='Post-fit policy sensitivity, not independently selected performance. A 10-second merge also joins genuine brief low-score intervals. Unknown time is not labeled negative.')
    dump(OUT/'alarm_gap_sensitivity.json',final)


if __name__=='__main__':main()
