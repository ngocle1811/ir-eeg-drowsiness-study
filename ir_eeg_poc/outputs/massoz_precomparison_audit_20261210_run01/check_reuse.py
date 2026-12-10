from audit_ab import *
import csv
files=sorted((OUT/'massoz_code').rglob('*'))
dump('massoz_local_code_hashes.json',{str(p.relative_to(OUT)):sha(p) for p in files if p.is_file()})
a=load(OLD/'main/predictions.npz');b=load(OLD/'strict_sync/predictions.npz');d=load(OLD/'common217.npz')
cuts={int(r['person']):float(r['A_common_inner_cut']) for r in csv.DictReader((OUT/'A_threshold_audit.csv').open(encoding='utf-8-sig'))}
ix=np.flatnonzero(d['strict_sync'])
csvout('A_common_predictions.csv',[dict(sample_id=str(d['sample_ids'][i]),person=int(d['subjects'][i]),label=int(d['y'][i]),A_score=float(a['CAM36_LR_p'][i]),A_cut=cuts[int(d['subjects'][i])],B_score=float(b['CAM36_LR_p'][j]),B_cut=float(b['CAM36_LR_threshold'][j])) for j,i in enumerate(ix)])
for person in np.unique(d['subjects']):
 aa=read(OLD/f'main/fold_{person}_audit.json');bb=read(OLD/f'strict_sync/fold_{person}_audit.json')
 assert [(s['train_people'],s['eval_people']) for s in aa['scopes']]==[(s['train_people'],s['eval_people']) for s in bb['scopes']]
v=read(OLD/'final_verification.json')
for name,h in v['code_hashes'].items():
 assert sha(OLD/'code_snapshot'/name)==h
 assert sha(POC/'tools/forecast36_diagnosis'/name)==h
print('Same inner people confirmed; current and snapshot code match original verification.')
