"""Verify produced artifacts and unchanged sources without retraining."""
from audit_ab import *
import re,ast
checks={}
sources=read(OUT/'source_hashes_before.json')
sources.update(read(OUT/'B_source_hashes_before.json'))
changed=[p for p,h in sources.items() if sha(p)!=h]
assert not changed,changed
checks['source_files_verified_unchanged']=len(sources)
checks['changed_sources']=[]
for p in OUT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'))
checks['all_audit_python_files_parse']=True
old=read(OLD/'final_verification.json')
for name,h in old['code_hashes'].items():
    assert sha(OLD/'code_snapshot'/name)==h
    assert sha(POC/'tools/forecast36_diagnosis'/name)==h
checks['original_code_matches_verified_snapshot']=True
sel=read(OUT/'B_selection_locked.json')
assert sel['protocol_sha256']==sha(OUT/'audit_protocol.json')
cases=sel['cases']
assert len(cases)==16 and len(set(c['sample_id'] for c in cases))==16
assert Counter(c['confusion'] for c in cases)==dict(TP=4,FN=4,FP=4,TN=4)
assert all(k in {c['key'] for c in cases} for k in ('5-2','7-3','8-3','9-3'))
checks['selection_protocol_and_16_cases_verified']=True
raw=read(OUT/'B_raw_case_results.json')
assert set(c['sample_id'] for c in raw)==set(c['sample_id'] for c in cases)
assert all(c['label_matches'] and c['eye6_equal'] and c['eeg_window_in_bounds'] for c in raw)
assert sum(c['n_future'] for c in raw)==69
for row in csv.DictReader((OUT/'B_frames.csv').open(encoding='utf-8-sig')):
    for name in ('source_png','L_png','R_png'):assert (OUT/row[name]).is_file()
assert len(read(OUT/'B_image_observations.json')['cases'])==16
assert len(read(OUT/'B_case_assessments.json'))==16
checks['raw_labels_eye6_and_image_paths_verified']=True
plans=read(OUT/'C_manifests.json')
d=load(OLD/'common217.npz');lookup={s:i for i,s in enumerate(d['sample_ids'])}
for plan in plans:
    tr={lookup[s] for s in plan['training_ids']}
    assert plan['held_person'] not in set(d['subjects'][list(tr)])
    chosen={lookup[s] for s in plan['C_drop_ids']}
    assert chosen<=tr and all(d['strict_sync'][i] for i in chosen)
    assert not plan['usable_as_fully_matched_control']
    if plan['class_feasible']:
        assert len(chosen)==plan['B_drop_n']
        assert int(d['y'][list(chosen)].sum())==plan['B_drop_slow']
checks['C_training_only_membership_verified']=True
links=0
for p in (OUT/'BAO_CAO_BO_SUNG.md',OUT/'MASSOZ_DA_DOC.md',OUT/'PHUONG_AN_SO_SANH.md'):
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
        if target.startswith('http'):continue
        if target=='final_verification.json':continue
        assert (p.parent/target).is_file(),target
        links+=1
checks['local_document_links_checked']=links+1
checks['training_executed']=False
checks['prepare_executed']=False
checks['human_labels_modified']=False
checks['scope']='No new model fits; limited machine image review, reused existing full-cohort feature and EEG checks.'
checks['passed']=True
dump('final_verification.json',checks)
dump('artifact_hashes.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
print(json.dumps(checks,ensure_ascii=False))
