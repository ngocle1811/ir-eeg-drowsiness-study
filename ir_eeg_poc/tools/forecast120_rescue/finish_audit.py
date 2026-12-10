"""Supplement final results with provenance, person dominance and note eligibility."""
from base import *
from prepare_human import fold
from run_events import context
from event_metrics import alarms
from collections import Counter
import re


def event_audit():
    final={}
    for group in ['events','events_cameraonly']:
        base=OUT/group
        for path in sorted(base.glob('*/results.json')):
            result=read(path);proto=read(base/f'{path.parent.name}_protocol.json')
            d=load(base/'features.npz');d.update(load(base/f'{path.parent.name}_labels.npz'))
            h=read(base/proto.get('human_event_file','human_events.json'))
            c=context(d,h,np.arange(len(d['t'])),proto['lead'],proto['horizon'],True)
            # Keep the list consistent with the corrected metric, including denominator.
            result['eligible_known_human_events']=c['events']
            assert all(m['human_known_positive']['events']==len(c['events']) for m in result['methods'].values())
            dump(path,result)
            methods={}
            for a,m in result['methods'].items():
                human=m['human_known_positive'];ref=m['reference']
                dominant=max(human['by_person'],key=lambda p:human['by_person'][p]['events'])
                other=[v for p,v in human['by_person'].items() if p!=dominant]
                methods[a]=dict(human_hits=human['hits'],human_events=human['events'],
                    without_dominant=dict(person=dominant,hits=sum(v['hits'] for v in other),
                        events=sum(v['events'] for v in other),refit=False),
                    proxy_hours=ref['proxy_negative_hours'],false_alarms=ref['false_alarms'],
                    alarm_episodes=ref['episodes'],unscored_episodes=ref['unscored_episodes'],
                    human_lead_median=human['lead_median'])
            final[group+'/'+path.parent.name]=dict(methods=methods,
                limitation='Dropping one person from the score only; no refit and no validated human-negative time.')
    dump(OUT/'event_person_supplement.json',final)


def blink_notes():
    notes=read(OUT/'observation_notes.json');f=Features()
    patterns=[r'chop mat (?:rat |kha |hoi )?nhieu',r'mat chop nhieu',
        r'(?:vai|nhieu) lan chop mat',r'chop mat (?:lien tuc|lien tiep)']
    excluded={'hint:after_plan01:Q005':'explicit time 569 outside 590-595 scope',
        'hint:S05:region:70:325':'mixed changes within 255-second scope'}
    proposals=[]
    for r in notes:
        text=fold(r['original_note'])
        positive=any(re.search(p,text) for p in patterns)
        negative=bool(re.search(r'khong chop mat',text))
        y=1 if positive and not negative else 0 if negative and not positive else None
        if r['source_record_id'] in excluded:y=None
        if not (positive or negative or any('blink' in a['event_type'] for a in r['assertions'])):continue
        proposals.append(dict(id=r['source_record_id'],key=r['key'],person=r['person'],
            start=r['scope_start'],end=r['scope_end'],note=r['original_note'],y=y,
            rule='explicit repeated/frequent blinking or explicit no blinking',
            excluded=excluded.get(r['source_record_id']),new_human_confirmation=False))
    runs={}
    proxy=read(OUT/'events_cameraonly/machine_events.json')
    for lead in [0,30,60]:
        rows=[];attempts=[];packed=[];vectors=[]
        for r in proposals:
            why=None
            if r['person'] in (1,5):why='excluded_person_or_practice'
            elif r['y'] is None:why='ambiguous_frequency_or_mixed_scope'
            elif r['end']-r['start']>60:why='scope_longer_than60'
            t=float(np.floor(r['end'] if lead==0 else r['start']-lead))
            if why is None and t<120:why='no120s_history'
            v=None
            if why is None:
                v=f.vector(r['key'],t)
                if v is None:why='causal_camera_features_unavailable'
            attempts.append(dict(id=r['id'],y=r['y'],t=t,reason=why))
            if v is None:continue
            es=[e for e in proxy if e['session']==r['key'] and e['complete'] and e['duration_s']>=.12]
            duration=r['end']-r['start']
            target_count=sum(r['start']<=e['start_s']<r['end'] for e in es)
            past_count=sum(t-duration<=e['start_s']<t for e in es)
            rows.append(dict(**r,t=t,machine_target_closures=target_count,
                machine_past_closures=past_count,scope_seconds=duration))
            packed.append(dict(y=r['y'],subjects=r['person'],keys=r['key'],t=t,
                target_start=r['start'],target_end=r['end'],current_y=-1,source_id=r['id']))
            vectors.append(v)
        positive=sum(r['y']==1 for r in rows);negative=sum(r['y']==0 for r in rows)
        pp=sorted({r['person'] for r in rows if r['y']==1})
        nn=sorted({r['person'] for r in rows if r['y']==0})
        runs[str(lead)]=dict(rows=rows,attempts=attempts,positive=positive,negative=negative,
            positive_people=pp,negative_people=nn,
            fit_status='not_identifiable_without_two_classes' if not positive or not negative else 'diagnostic_fit_only_one_negative_person',
            reason='A diagnostic fit is allowed, but the only negative belongs to one person. Holding that person out leaves no training negatives. Normal appearance is not a no-blink label.')
        if lead in (30,60):
            path=OUT/'human'/f'notes_blink_lead{lead}.npz'
            assert not path.exists()
            pack(packed,vectors,path)
        print('frequent-blink notes',lead,positive,negative,'people',pp,nn,flush=True)
    dump(OUT/'frequent_blink_note_audit.json',dict(proposals=proposals,runs=runs,
        source_hash=sha(OUT/'observation_notes.json'),no_invented_negatives=True,
        original_notes_unchanged=True,automated_scanner='Frozen closure detector, threshold >=.12s; counts are proxy measurements, not new human labels.'))
    dump(OUT/'human/frequent_blink_protocol.json',dict(status='locked_before_fit',
        target='weak explicit frequent/repeated blink impression vs explicit no blinking in reviewed future scopes',
        interpretation='assistant rule interpretation of the exact human text; not a new human confirmation',
        lead_seconds=[30,60],negative_people=[11],positive_people=[4,7],
        predeclared_limitation='Only one negative scope/person; outer holdout of person11 leaves no training negatives. Results are a degeneracy demonstration, not a valid estimate of deployment specificity.',
        normal_or_O0_never_assumed_no_blink=True))


if __name__=='__main__':
    event_audit()
    blink_notes()
