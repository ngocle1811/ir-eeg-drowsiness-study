"""Account for every rescued note without inventing negative eye labels."""
from base import *
from collections import Counter


def main():
    notes=read(OUT/'human/note_interpretations_latest.json')
    used={lead:set(load(OUT/'human'/f'notes_latest_lead{lead}.npz')['source_id']) for lead in [0,30,60]}
    records=[]
    for r in notes:
        types=Counter((a['event_type'],a['polarity']) for a in r['assertions'])
        records.append(dict(id=r['source_record_id'],key=r['key'],person=r['person'],
            start=r['scope_start'],end=r['scope_end'],text=r['original_note'],
            weak_drowsiness=r['weak_impression_y'],reason=r['interpretation_reason'],
            assertions=[dict(type=k[0],polarity=k[1],n=v) for k,v in types.items()],
            used_lead0=r['source_record_id'] in used[0],used_lead30=r['source_record_id'] in used[30],
            used_lead60=r['source_record_id'] in used[60]))
    counts=Counter((a['event_type'],a['polarity']) for r in notes for a in r['assertions'])
    dump(OUT/'note_usage_audit.json',dict(total=len(notes),records=records,
        assertion_counts=[dict(type=k[0],polarity=k[1],n=v) for k,v in counts.items()],
        note_counts_by_interpretation=dict(Counter(str(r['weak_impression_y']) for r in notes)),
        retained_ids_per_lead={str(k):sorted(v) for k,v in used.items()},
        limitation='No statement about sleepiness/normal appearance is treated as absence of blinking; unmentioned behaviors remain unknown.'))
    print('ASSERTIONS',counts)
    for r in notes:
        a=[a for a in r['assertions'] if 'blink' in a['event_type']]
        if a:
            print(r['source_record_id'],r['key'],r['scope_start'],r['scope_end'],r['original_note'])
            print([(v['event_type'],v['polarity']) for v in a])
    print('NOTE INTERPRETATIONS',Counter(str(r['weak_impression_y']) for r in notes))


if __name__=='__main__':main()
