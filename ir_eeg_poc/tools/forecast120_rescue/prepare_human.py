"""Turn completed human observations into explicitly new exploratory forecast pairs."""
from base import *
import re,unicodedata
from collections import Counter

def fold(text):
    return ''.join(c for c in unicodedata.normalize('NFD',text.lower().replace('đ','d')) if not unicodedata.combining(c))

def interpret(r):
    text=fold(r['original_note']); a=r['assertions']; sid=r['source_record_id']
    pos=[x for x in a if x['event_type']=='drowsiness_impression' and x['polarity'] in ('affirmed','uncertain')]
    neg=[x for x in a if x['event_type']=='drowsiness_impression' and x['polarity']=='denied']
    alert=[x for x in a if x['event_type']=='alertness_impression' and x['polarity']=='affirmed']
    y=None;reason='no_clear_overall_drowsiness_impression'
    # These resolve the exact notes read in this run, without claiming a human relabel.
    overrides={
        'hint:N07:region:120:125':(1,'explicit_not_alert_despite_uncertain_drowsiness'),
        'hint:N07:region:110:115':(1,'explicit_lethargic_impression'),
        'hint:N09:region:95:100':(1,'misspelled_ngu_gat_and_long_closures'),
        'hint:S04:region:200:215':(None,'within_scope_change_at212_uncertain_boundary'),
        'hint:S04:region:250:505':(None,'within_scope_recovery_around423'),
        'hint:S05:region:70:325':(None,'within_scope_worsening_after125'),
        'hint:S05:region:355:370':(None,'within_scope_change_around365'),
        'hint:plan01:Q001':(None,'explicit_question_about_drowsiness'),
        'hint:plan01:Q024':(None,'explicit_not_sure_drowsiness'),
        'hint:S02:region:175:210':(None,'contradictory_overall_alert_and_drowsy'),
        'hint:S02:region:485:520':(None,'mixed_temporal_and_negative_impressions'),
        'hint:S02:region:30:50':(None,'brief_change_and_recovery'),
        'hint:plan01:Q005':(1,'explicit_lethargic'),
        'hint:plan01:Q011':(1,'explicit_lethargic'),
        'hint:plan01:Q020':(1,'explicit_lethargic'),
        'hint:plan01:Q022':(1,'explicit_lethargic')}
    if sid in overrides:y,reason=overrides[sid]
    elif neg and not pos:y=0;reason='explicit_absence_of_visible_drowsiness'
    elif alert and not pos:y=0;reason='explicit_alert_appearance'
    elif pos and not neg and not alert:y=1;reason='affirmed_or_appears_drowsy_impression'
    if 'chua phai' in text and pos:y=None;reason='uncertain_negative_impression'
    return dict(**r,weak_impression_y=y,interpretation_reason=reason,
        new_interpretation_author='assistant_rules_with_verbatim_note_review',
        new_human_confirmation=False,physiological_sleep_inferred=False)

def main():
    out=OUT/'human';out.mkdir(exist_ok=True)
    assert not (out/'O_ge1_lead30.npz').exists()
    dump(out/'protocol.json',dict(status='locked_before_fit',sources='all latest completed O labels plus separately interpreted notes',
        targets=['O>=1 in a labeled future5s interval','O2 in a labeled future5s interval','visible drowsiness impression in a reviewed future note scope'],
        leads_seconds=[30,60],history_seconds=120,person1='excluded',practice_person5='excluded',
        previous_flags='preserved; forecast_training_eligible=false was a collection/export status, not proof of future inputs. These are new explicit exploratory pairs.',
        causality='feature_end=t<=target_start-lead; O means visible signs, not confirmed sleep or precise event onset',
        notes='weak assistant interpretation of verbatim user notes; mixed scopes excluded; never promoted to O or confirmed events',
        selection='sparse targeted observations, not a random population sample',
        evaluation='outer whole-person; inner3 person groups; fixed recipes; exploratory reuse of development people'))
    f=Features();labels=read(OUT/'observer_labels.json')
    labels=[r for r in labels if r['person'] not in (1,5) and r['status']=='completed' and r['value'] in ['O0','O1','O2'] and not r.get('needs_review',False)]
    attempts=[]
    for kind in ['ge1','O2']:
        for lead in [0,30,60]:
            rows=[];vec=[]
            for r in labels:
                t=float(r['end'] if lead==0 else r['start']-lead)
                v=f.vector(r['key'],t) if t>=120 else None
                attempts.append(dict(id=r['id'],kind=kind,lead=lead,t=t,available=v is not None))
                if v is None:continue
                current=[q for q in labels if q['key']==r['key'] and q['end']<=t and q['end']>=t-5.001]
                q=max(current,key=lambda a:a['end']) if current else None
                cy=(-1 if q is None else int(q['value']!='O0' if kind=='ge1' else q['value']=='O2'))
                rows.append(dict(y=int(r['value']!='O0' if kind=='ge1' else r['value']=='O2'),subjects=r['person'],keys=r['key'],t=t,
                    target_start=float(r['start']),target_end=float(r['end']),current_y=cy,source_id=r['id']))
                vec.append(v)
            pack(rows,vec,out/f'O_{kind}_lead{lead}.npz')
    notes=[interpret(r) for r in read(OUT/'observation_notes.json')]
    dump(out/'note_interpretations.json',notes)
    for lead in [0,30,60]:
        rows=[];vec=[]
        for r in notes:
            if r['person'] in (1,5) or r['weak_impression_y'] is None or r['scope_end']-r['scope_start']>60:continue
            t=float(np.floor(r['scope_end'] if lead==0 else r['scope_start']-lead))
            v=f.vector(r['key'],t) if t>=120 else None
            if v is None:continue
            rows.append(dict(y=r['weak_impression_y'],subjects=r['person'],keys=r['key'],t=t,target_start=float(r['scope_start']),
                target_end=float(r['scope_end']),source_id=r['source_record_id'],current_y=-1))
            vec.append(v)
        pack(rows,vec,out/f'notes_lead{lead}.npz')
    for key in f.caches:
        f.verify(key,240)
    dump(out/'feature_audit.json',dict(attempts=attempts,causal_checks=f.audit,source_hashes=f.hashes,
        note_interpretation_counts=dict(Counter(str(r['weak_impression_y']) for r in notes))))
    for p in out.glob('*.npz'):
        d=load(p);print(p.stem,len(d['y']),'pos',int(d['y'].sum()),'people',np.unique(d['subjects']).tolist(),flush=True)

if __name__=='__main__':main()
