"""Read-only census and deduplication of the user's handed-over annotations."""
import csv, hashlib, json, sqlite3, subprocess, sys, importlib.util, shutil
from pathlib import Path
from collections import Counter

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[3]
POC = ROOT / 'ir_eeg_poc'
OUT = POC / 'outputs/forecast120_label_rescue_20261209_run02'
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = {}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(rel):
    p = POC / rel
    SOURCES[str(p)] = sha(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))

def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def main():
    # Discover ignored work files too. Never infer that backup/fixture rows are new labels.
    paths = subprocess.check_output(['rg','--files','--hidden','--no-ignore',str(ROOT),
        '-g','*.sqlite3','-g','*.db','-g','!**/.venv/**','-g','!**/node_modules/**','-g','!**/.git/**'],text=True,encoding='utf-8').splitlines()
    databases = []
    for path in paths:
        p=Path(path); entry=dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
        entry['nonprimary_path']=any(s in p.as_posix().lower() for s in ('backup','snapshot','verification','sandbox','ui_fixture','evidence/','before'))
        try:
            with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as db:
                tables={}
                for (name,) in db.execute("select name from sqlite_master where type='table'"):
                    q='"'+name.replace('"','""')+'"'
                    tables[name]=db.execute('select count(*) from '+q).fetchone()[0]
                entry['tables']=tables
        except Exception as e:entry['error']=str(e)
        databases.append(entry)
    dump('database_census.json',databases)
    early='outputs/early_warning_01_20261111_run01/'
    p=POC/early/'counts_by_session.csv';SOURCES[str(p)]=sha(p)
    with p.open(encoding='utf-8-sig') as f:
        mapping={r['session_id']:dict(key=r['source_key'],person=int(r['subject_id']),role=r['role']) for r in csv.DictReader(f)}
    q=read('outputs/real_data_03_20261111_run02/quality_review.json')
    for person,key in zip(q['selected_subjects'],q['selected_source_sessions'],strict=True):
        mapping[f'N{person:02d}']=dict(key=key,person=person,role='targeted_new_person_review')
    labels=read('outputs/feature_quality_05_20261111_run01/review_labels.json')
    merged_o=[]
    for r in labels['O_records']:
        rr=dict(r);rr.update(mapping[r['session_id']]);rr['start']=r.get('target_start',r.get('start'));rr['end']=r.get('target_end',r.get('end'))
        merged_o.append(rr)
    dump('observer_labels.json',merged_o)
    # The 44-eye aggregate includes supplemental annotations; retain source fields verbatim.
    events=[]
    for r in labels['eye_events']:
        rr=dict(r);rr.update(mapping[r['session_id']]);events.append(rr)
    dump('human_eye_events.json',events)
    notes=[]
    for rel in ['outputs/assisted_review_02_20261111_run01/normalized_notes.json','outputs/real_data_03_20261111_run02/normalized_notes.json']:
        for r in read(rel)['records']:
            rr=dict(r);rr.update(mapping[r['session_id']]);rr['source_file']=rel;notes.append(rr)
    # Compare exports with the latest live history: exports can be older than saved notes.
    spec=importlib.util.spec_from_file_location('note_normalization',POC/'tools/temporal_annotation/note_normalization.py')
    normalizer=importlib.util.module_from_spec(spec);spec.loader.exec_module(normalizer)
    indexed={r['source_record_id']:r for r in notes};rescued=[]
    for rel in ['outputs/assisted_review_02_20261111_run01/work/assisted_decisions.sqlite3','outputs/real_data_03_20261111_run02/work/assisted_decisions.sqlite3']:
        p=POC/rel;SOURCES[str(p)]=sha(p)
        with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as db:
            latest={}
            for identity,body in db.execute('select id,body from history order by seq'):latest[identity]=json.loads(body)
        for r in latest.values():
            if r.get('kind')!='hint' or not r.get('note','').strip():continue
            if r['id'] in indexed and indexed[r['id']]['original_note']==r['note']:continue
            v=normalizer.normalize(r['note'],dict(session_id=r['session_id'],start=r['start'],end=r['end'],duration=600),source_id=r['id'])
            v.update(mapping[r['session_id']]);v['source_file']=rel
            indexed[r['id']]=v;rescued.append(r['id'])
    notes=list(indexed.values())
    previous=OUT/'observation_notes.json'
    if previous.exists() and not (OUT/'observation_notes_initial97.json').exists():
        shutil.copyfile(previous,OUT/'observation_notes_initial97.json')
    dump('observation_notes.json',notes);dump('live_rescued_note_ids.json',rescued)
    recent=[]
    p=POC/'outputs/assisted_event_review_20261207/round_A/history.sqlite3';SOURCES[str(p)]=sha(p)
    with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as db:
        latest={}
        for clip,rev,body in db.execute('select clip,revision,body from history order by seq'):
            latest[clip]=json.loads(body)
        recent=list(latest.values())
    dump('recent_assisted_latest.json',recent)
    summary=dict(databases=len(databases),primary_databases=[r for r in databases if not r['nonprimary_path']],
        mappings=mapping,observer_counts=dict(Counter(str(r.get('value')) for r in merged_o if r.get('status')=='completed')),
        observer_by_person={str(p):dict(Counter(str(r.get('value')) for r in merged_o if r['person']==p and r.get('status')=='completed')) for p in sorted({r['person'] for r in merged_o})},
        eye_events=len(events),eyes_by_person=dict(Counter(r['person'] for r in events)),
        notes=len(notes),notes_by_person=dict(Counter(r['person'] for r in notes)),
        recent_clips=len(recent),source_hashes=SOURCES,
        limitations='All copied metadata, no human status altered. Old forecast_training_eligible flags retained; new exploratory causal pairs require their own protocol. Person 1 metadata only.')
    dump('annotation_inventory.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('primary_databases','source_hashes')},ensure_ascii=False,indent=2))
    print('EVENT EXAMPLES',json.dumps(events[:1]+[r for r in events if r['person']!=4],ensure_ascii=False,indent=2))
    print('PRIMARY DATABASES',[(r['path'],r.get('tables')) for r in databases if not r['nonprimary_path']])

if __name__=='__main__':main()
