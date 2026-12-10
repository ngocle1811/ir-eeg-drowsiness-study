from base import *
from prepare_human import interpret

def main():
    out=OUT/'human';assert not (out/'notes_latest_lead30.npz').exists()
    notes=[interpret(r) for r in read(OUT/'observation_notes.json')]
    overrides={
        'hint:after_plan01:Q001':(None,'ambiguous_not_alert_but_not_very_drowsy'),
        'hint:after_plan01:Q002':(1,'explicit_clearly_drowsy'),
        'hint:after_plan01:Q003':(1,'overall_drowsy_despite_attempt_to_stay_alert'),
        'hint:after_plan01:Q004':(1,'explicit_lethargic_and_drowsy'),
        'hint:after_plan01:Q005':(None,'time569_outside_selected590_595_scope')}
    for r in notes:
        if r['source_record_id'] in overrides:
            r['weak_impression_y'],r['interpretation_reason']=overrides[r['source_record_id']]
    dump(out/'note_interpretations_latest.json',notes);f=Features()
    for lead in [0,30,60]:
        rows=[];vectors=[]
        for r in notes:
            if r['person'] in (1,5) or r['weak_impression_y'] is None or r['scope_end']-r['scope_start']>60:continue
            t=float(np.floor(r['scope_end'] if lead==0 else r['scope_start']-lead))
            v=f.vector(r['key'],t) if t>=120 else None
            if v is None:continue
            rows.append(dict(y=r['weak_impression_y'],subjects=r['person'],keys=r['key'],t=t,target_start=float(r['scope_start']),
                target_end=float(r['scope_end']),source_id=r['source_record_id'],current_y=-1));vectors.append(v)
        pack(rows,vectors,out/f'notes_latest_lead{lead}.npz');print('latest notes',lead,len(rows),sum(r['y'] for r in rows),flush=True)
    dump(out/'latest_notes_protocol.json',dict(status='locked_before_fit',rescued_ids=list(overrides),
        reason='Live SQLite history contained five notes absent from normalized export; three usable, two ambiguous.',
        labels_remain_machine_interpretations_of_human_text=True,prior_results_retained=True,notes_total=len(notes)))
if __name__=='__main__':main()
