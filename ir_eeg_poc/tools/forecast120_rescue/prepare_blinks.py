"""Map recent yes-clicks through source frame identities; preserve approximate boundaries."""
from base import *
from prepare_events import make_labels
from collections import Counter

def main():
    out=OUT/'events_cameraonly';name='blink1_5'
    assert not (out/f'{name}_labels.npz').exists()
    mapfile=POC/'plans/20261207_webcam_eeg_next_stage/sol_event/chi_dieu_phoi/khoa_ghep_nhan_cu.json'
    mapping=read(mapfile)['doan'];recent=read(OUT/'recent_assisted_latest.json')
    human=[dict(id='HUMAN-'+r['id'],session=r['key'],subject=r['person'],start_s=r['start'],end_s=r['end'],
        duration_s=r['end']-r['start'],complete=True,source='human_accepted_machine_boundaries')
        for r in read(OUT/'human_eye_events.json')]
    added=[];sources={str(mapfile):sha(mapfile)}
    for record in recent:
        item=record['item'];m=mapping[item['clip_id']];key=m['phien'];frames=m['ma_khung_nguon_theo_thu_tu_phat']
        path=POC/'data/DROZY/timestamps'/f'{key}.txt';times=np.loadtxt(path,usecols=(-1,),dtype=np.int64)/1000
        sources[str(path)]=sha(path);fps=len(frames)/float(m['thoi_luong_phat_s'])
        assert fps==15.
        for event_id,v in item['decisions'].items():
            if v.get('choice')!='yes' or not v.get('viewed'):continue
            a=int(round(v['start_s']*fps));b=int(round(v['end_s']*fps))
            assert 0<=a<b<len(frames)
            start,end=float(times[frames[a]]),float(times[frames[b]])
            e=dict(id='RECENT-'+event_id,session=key,subject=int(key.split('-')[0]),start_s=start,end_s=end,duration_s=end-start,
                complete=True,source='human_yes_partial_review_approximate_boundaries',boundary_status=v['boundary'],
                coverage_status=item['coverage'],playback_start=v['start_s'],playback_end=v['end_s'],
                source_start_frame=frames[a],source_end_frame=frames[b],timing_not_independently_adjudicated=True)
            human.append(e);added.append(e)
    machine=read(out/'machine_events.json')
    hybrid=[e for e in machine if not any(e['session']==h['session'] and e['end_s']>=h['start_s'] and h['end_s']>=e['start_s'] for h in human)]+human
    dump(out/'human_all_events.json',human);dump(out/'any_hybrid_events.json',hybrid)
    d=load(out/'features.npz');f=Features();spans={}
    for key in np.unique(d['keys']):
        tr=f.trace(str(key));spans[str(key)]=[(float(tr['source_s'][b[0]]),float(tr['source_s'][b[-1]])) for b in MC.blocks(tr)]
    y=make_labels(d,hybrid,spans,1,5,minimum=.12,guard=2.)
    np.savez_compressed(out/f'{name}_labels.npz',y=y,negative=y==0,minimum_s=np.array(.12))
    dump(out/f'{name}_protocol.json',dict(status='locked_before_fit',lead=1,horizon=5,human_augmented=True,
        reference_event_file='any_hybrid_events.json',human_event_file='human_all_events.json',
        target='any observed closure >=.12s; ordinary blinks included, NOT drowsiness',
        minimum_duration_s=.12,post_event_negative_guard_s=2.,counts=dict(Counter(map(str,y))),
        label_limit='recent yes choices have approximate boundaries and incomplete coverage; source frame mapping is not a new human confirmation',
        alert_budgets_per_proxy_negative_hour=[5,10],max_active_fraction=.2,independent_confirmation=False))
    dump(OUT/'recent_blink_mapping.json',dict(mapped=added,source_hashes=sources,clocks='player frames -> stored original frame indices -> original timestamps',
        no_unreviewed_human_negatives=True))
    print('mapped',len(added),'recent short events; labels',Counter(y),flush=True)
if __name__=='__main__':main()
