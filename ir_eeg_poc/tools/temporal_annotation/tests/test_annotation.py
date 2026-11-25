"""SYNTHETIC SOFTWARE FIXTURES ONLY — never human DROZY annotations."""
import copy
from contextlib import closing
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
import uuid
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import Store, Invalid, Conflict, atomic_json, digest, windows, compare, file_hash
from prepare import verify_indices
from server import App, handler, ThreadingHTTPServer

def fixture(root, who='A'):
    root.mkdir(parents=True,exist_ok=True);(root/'dataset').mkdir(exist_ok=True);(root/'media').mkdir(exist_ok=True)
    (root/'dataset/protocol_v0.md').write_text('SYNTHETIC TEST ONLY',encoding='utf-8')
    (root/'media/S01-source.mp4').write_bytes(b'SYNTHETIC_NOT_A_VIDEO')
    (root/'media/S01.mp4').write_bytes(bytes(range(100)))
    # Irregular source timestamps, original file PTS independent of source time.
    frames=[dict(decoded_id=i,interp_index=i+1,source_seconds=t,original_pts=i*.033333,
                 original_pts_ticks=i*512,original_time_base='1/15360',player_pts=t-.03)
            for i,t in enumerate([.03,.067,.1,4.8,5.2,6.2,9.8,10.1,10.7])]
    atomic_json(root/'dataset/S01.json',dict(frames=frames,duration=10.7,missing_ranges=[{'start':.1,'end':4.8}]))
    s=dict(id='S01',role='pilot',duration=10.7,sync_status='verified_video_timestamp_mapping',
           source_file='media/S01-source.mp4',player_file='media/S01.mp4',
           source_hashes={'video':file_hash(root/'media/S01-source.mp4')},
           player_sha256=file_hash(root/'media/S01.mp4'),map_sha256=file_hash(root/'dataset/S01.json'))
    m=dict(dataset_id='SYNTHETIC_TEST_ONLY',schema_version=1,manifest_version=1,protocol_version='protocol_v0',
           protocol_sha256=file_hash(root/'dataset/protocol_v0.md'),sessions=[s],observer_tasks=[])
    m['dataset_hash']=digest(m);atomic_json(root/'dataset/manifest.json',m)
    atomic_json(root/'reviewer.json',dict(reviewer_id=who,workspace_id=str(uuid.uuid4())))
    return Store(root)

def rating(store,index=0,value='O0',status='completed'):
    return store.save('rating',dict(task_id=f'S01:w{index:03}',session_id='S01',scale_type='observation',value=value,
                                   status=status,unknown_reason='levels_ambiguous' if value=='unknown' else '',notes='GIẢ ĐỊNH — kiểm phần mềm: mắt, dấu tiếng Việt'))

def event(store,a=3,b=5,typ='eye_closed',side='both',status='confirmed'):
    fs=store.get_map('S01')['frames']
    return store.save('event',dict(session_id='S01',start=fs[a]['source_seconds'],end=fs[b]['source_seconds'],
                                   onset_frame=a,offset_frame=b,type=typ,side=side,status=status,confidence='uncertain',
                                   uncertain_onset=True,uncertain_offset=True,left_censored=False,right_censored=False))

def full(store,values=('O0','O1')):
    for i,v in enumerate(values):rating(store,i,v)
    store.export('observation')
    store.save('coverage',dict(session_id='S01',start=0,end=10.7,status='reviewed',quality='adequate'))

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='Chấm nhãn thử có dấu ')
        self.root=Path(self.temp.name);self.a=fixture(self.root/'A')
    def tearDown(self):self.temp.cleanup()
    def test_empty_draft_unknown_completed_distinct(self):
        self.assertEqual(self.a.progress()['missing'],2)
        r=rating(self.a,0,None,'draft');self.assertIsNone(r['value']);self.assertEqual(self.a.progress()['draft'],1)
        r.update(value='unknown',unknown_reason='blur',status='completed');self.a.save('rating',r,r['revision'])
        self.assertEqual(self.a.progress()['completed'],1);self.assertEqual(self.a.progress()['unknown'],1)
        self.assertEqual(Store(self.a.root).records(),self.a.records())
    def test_tail_and_source_mapping(self):
        ws=windows(self.a.sessions['S01']);self.assertEqual(len(ws),3);self.assertTrue(ws[2]['partial_tail'])
        with self.assertRaises(Invalid):rating(self.a,2)
        f=self.a.get_map('S01')['frames'][4];self.assertNotAlmostEqual(f['source_seconds'],4/30)
        self.assertNotAlmostEqual(f['source_seconds'],f['original_pts'])
    def test_15_30_missing_index_base(self):
        for step in [1/15,1/30]:
            times=[step,2*step,4*step]
            out=verify_indices([[1,0,1],[1,2,.5],[2,0,1],[3,0,1]],3,times)
            self.assertEqual(out['index_base'],1);self.assertEqual(out['interpolated_grid_slots'],1)
        with self.assertRaises(ValueError):verify_indices([[0,0,1],[1,0,1],[2,0,1]],3,[0,.1,.2])
    def test_unknown_requires_reason(self):
        with self.assertRaises(Invalid):self.a.save('rating',dict(task_id='S01:w000',session_id='S01',value='unknown',status='completed'))
        with self.assertRaises(Invalid):rating(self.a,0,None,'completed')
    def test_observer_estimate_default_disabled(self):
        full(self.a)
        with self.assertRaises(Invalid):self.a.save('rating',dict(task_id='S01:w000',session_id='S01',scale_type='kss_observer_estimate',value=4,status='completed'))
    def test_observer_estimate_separate_assigned_pass(self):
        m=self.a.manifest.copy();m['observer_tasks']=['S01:w000'];m['dataset_hash']=digest({k:v for k,v in m.items() if k!='dataset_hash'})
        atomic_json(self.a.root/'dataset/manifest.json',m)
        configured=Store(self.a.root,self.root/'configured_work');full(configured)
        with self.assertRaises(Invalid):configured.export('final')
        r=configured.save('rating',dict(task_id='S01:w000',session_id='S01',scale_type='kss_observer_estimate',value=4,status='completed'))
        self.assertEqual(r['value'],4);self.assertEqual(len(configured.records('rating')),3)
        self.assertEqual(configured.progress()['observer_completed'],1);configured.export('final')
    def test_event_phase_lock(self):
        with self.assertRaises(Invalid):event(self.a)
        with self.assertRaises(Invalid):self.a.export('observation')
        full(self.a)
        with self.assertRaises(Invalid):rating(self.a)
    def test_cross_boundary_overlap_cancel_undo(self):
        full(self.a);r=event(self.a);q=event(self.a,4,5,'yawn','not_applicable')
        self.assertEqual(r['start'],4.8);self.assertEqual(r['end'],6.2)
        self.assertEqual(len(self.a.records('event')),2)
        r['status']='cancelled';r=self.a.save('event',r,r['revision'])
        r=self.a.undo(r['id'],r['revision']);self.assertEqual(r['status'],'confirmed')
        self.assertEqual(len(self.a.records('event')),2)
        self.assertEqual(q['type'],'yawn')
    def test_bad_boundaries_and_censor(self):
        full(self.a)
        for a,b in [(5,3),(4,4)]:
            with self.assertRaises(Invalid):event(self.a,a,b)
        r=event(self.a);r['start']=4.7
        with self.assertRaises(Invalid):self.a.save('event',r,r['revision'])
        r=event(self.a);r['left_censored']=True
        with self.assertRaises(Invalid):self.a.save('event',r,r['revision'])
        r=event(self.a,0,8);r['left_censored']=True;r['right_censored']=True
        self.assertTrue(self.a.save('event',r,r['revision'])['right_censored'])
    def test_coverage_not_event_count_and_unobservable(self):
        for i in range(2):rating(self.a,i)
        self.a.export('observation');event(self.a)
        self.assertEqual(self.a.progress()['reviewed_seconds'],0)
        with self.assertRaises(Invalid):self.a.export('final')
        r=self.a.save('coverage',dict(session_id='S01',start=0,end=5,status='reviewed',quality='adequate'))
        self.a.save('coverage',dict(session_id='S01',start=4,end=7,status='unobservable',quality='unobservable'))
        self.assertEqual(self.a.progress()['reviewed_seconds'],7)
        r['status']='unreviewed';self.a.save('coverage',r,r['revision'])
        self.assertEqual(self.a.progress()['reviewed_seconds'],3)
    def test_revision_multi_tab(self):
        r=rating(self.a);other=Store(self.a.root);r['notes']='Tab 2';other.save('rating',r,r['revision'])
        with self.assertRaises(Conflict):self.a.save('rating',r,r['revision'])
        self.assertEqual(self.a.records()[0]['notes'],'Tab 2')
    def test_unique_task_identity(self):
        rating(self.a)
        with self.assertRaises(Invalid):rating(self.a)
    def test_exposure_persist_reopen(self):
        full(self.a);self.a.log_exposure(dict(session_id='S01',task_id='S01:w000',**{'pass':'events','action':'open'}))
        self.a.set_meta('observation_locked',False);r=self.a.records('rating')[0];r=self.a.save('rating',r,r['revision'])
        self.assertTrue(r['future_exposure']);self.assertTrue(Store(self.a.root).meta('future_exposure'))
    def test_export_import_empty_duplicate_and_history(self):
        full(self.a);event(self.a);sub,path=self.a.export('final');self.assertTrue(path.exists())
        dest=fixture(self.root/'Restore A');preview=dest.preview_import(sub);self.assertFalse(preview['duplicate'])
        dest.import_submission(sub);self.assertEqual(dest.records(),self.a.records())
        self.assertTrue(dest.import_submission(sub)['duplicate']);self.assertEqual(len(dest.submissions()),1)
        sub2,_=dest.export('progress');self.assertEqual(sub2['history'],sub['history'])
    def test_wrong_hash_reviewer_protocol_schema(self):
        sub,_=self.a.export()
        for key,value in [('dataset_hash','bad'),('reviewer_id','B'),('protocol_version','bad'),('schema_version',99)]:
            s=copy.deepcopy(sub);s[key]=value;s['checksum']=digest({k:v for k,v in s.items() if k!='checksum'})
            with self.assertRaises(Invalid):self.a.preview_import(s)
        s=copy.deepcopy(sub);s['records'].append({})
        with self.assertRaises(Invalid):self.a.preview_import(s)
    def test_import_conflicting_submission_and_record(self):
        r=rating(self.a);sub,_=self.a.export();s=copy.deepcopy(sub);s['exported_at']='changed';s['checksum']=digest({k:v for k,v in s.items() if k!='checksum'})
        with self.assertRaises(Conflict):self.a.preview_import(s)
        dest=fixture(self.root/'Conflict A');dest.import_submission(sub)
        s=copy.deepcopy(sub);s['id']=str(uuid.uuid4());s['records'][0]['notes']='conflict';s['checksum']=digest({k:v for k,v in s.items() if k!='checksum'})
        with self.assertRaises(Conflict):dest.preview_import(s)
    def test_backup_restore(self):
        rating(self.a);backup=self.a.backup();target=self.root/'recovered.sqlite3'
        with closing(sqlite3.connect(backup)) as source,closing(sqlite3.connect(target)) as dest:source.backup(dest)
        with closing(sqlite3.connect(target)) as db:self.assertEqual(json.loads(db.execute('SELECT body FROM records').fetchone()[0]),self.a.records()[0])
    def test_manifest_changed_rejected_and_identity_fixed(self):
        conf=self.a.config.copy();conf['reviewer_id']='B';atomic_json(self.a.root/'reviewer.json',conf)
        with self.assertRaises(Invalid):Store(self.a.root)
        m=self.a.manifest.copy();m['dataset_id']='changed';atomic_json(self.a.root/'dataset/manifest.json',m)
        with self.assertRaises(Invalid):Store(self.a.root)
    def test_write_failure_does_not_appear_saved(self):
        with patch.object(self.a,'connect',side_effect=sqlite3.OperationalError('SYNTHETIC disk full')):
            with self.assertRaises(sqlite3.OperationalError):rating(self.a)
        self.assertEqual(self.a.records(),[])
    def test_first_rating_undo_is_empty_draft(self):
        r=rating(self.a);undo=self.a.undo(r['id'],1)
        self.assertIsNone(undo['value']);self.assertEqual(undo['status'],'draft');self.assertEqual(undo['revision'],2)
    def test_backup_failure_after_primary_commit_is_reported(self):
        with patch.object(self.a,'backup',side_effect=OSError('SYNTHETIC backup disk full')):
            r=rating(self.a)
        self.assertEqual(self.a.records()[0],r);self.assertIn('backup disk full',self.a.backup_warning)
    def test_incomplete_event_form_survives_and_conflicts(self):
        form=self.a.save_form('S01',{'event':None,'fields':{'onset':{'value':'4.800','frame':'3'},'offset':{'value':''}}})
        self.assertEqual(Store(self.a.root).forms()['S01'],form)
        with self.assertRaises(Conflict):self.a.save_form('S01',{'fields':{}},0)
        sub,_=self.a.export();dest=fixture(self.root/'Incomplete event restore')
        dest.import_submission(sub);self.assertEqual(dest.forms(),self.a.forms())
        self.assertEqual(dest.records('event'),[])
    def test_comparison_immutable_one_to_one_and_adjudication(self):
        b=fixture(self.root/'B','B');c=fixture(self.root/'coordinator','COORD')
        full(self.a,('O0','unknown'));full(b,('O2','O1'))
        event(self.a);event(self.a,4,5);event(b);event(b,0,1,'blur','not_applicable')
        sa,_=self.a.export('final');sb,_=b.export('final')
        c.import_submission(sa);c.import_submission(sb);r=compare(c,sa['id'],sb['id'])
        self.assertEqual(r['observation']['common_known'],1);self.assertEqual(r['observation']['two_or_more'],1)
        self.assertEqual(r['observation']['unknown']['A'],1);self.assertEqual(r['observation']['weighted_kappa'],0.0)
        self.assertTrue(r['observation']['sample_warning'])
        self.assertEqual(len(r['events']['matched']),1);self.assertEqual(len(r['events']['only_A']),1);self.assertEqual(len(r['events']['only_B']),1)
        original=c.submissions();c.save('adjudication',dict(reference_key='S01:w000',submission_ids=[sa['id'],sb['id']],source_record_ids=[sa['records'][0]['id'],sb['records'][0]['id']],session_id='S01',author='SYNTHETIC',status='unresolved',reason='Kiểm phần mềm',value='Không phải nhãn thật'))
        self.assertEqual(original,c.submissions());self.assertEqual(compare(c,sa['id'],sb['id'])['observation']['matrix'],r['observation']['matrix'])
    def test_compare_requires_two_final(self):
        b=fixture(self.root/'B','B');c=fixture(self.root/'coordinator','COORD');sa,_=self.a.export();sb,_=b.export();c.import_submission(sa);c.import_submission(sb)
        with self.assertRaises(Invalid):compare(c,sa['id'],sb['id'])
    def test_http_range_scope_token_and_no_kss(self):
        (self.a.root/'private').mkdir();(self.a.root/'private/KSS.txt').write_text('SECRET')
        app=App(self.a.root);http=ThreadingHTTPServer(('127.0.0.1',0),handler(app));t=threading.Thread(target=http.serve_forever,daemon=True);t.start();url=f'http://127.0.0.1:{http.server_port}'
        try:
            req=urllib.request.Request(url+'/media/S01.mp4',headers={'Range':'bytes=10-19'})
            with urllib.request.urlopen(req) as f:self.assertEqual(f.status,206);self.assertEqual(f.read(),bytes(range(10,20)))
            for path in ['/private/KSS.txt','/reviewer.json','/work/annotations.sqlite3','/media/../private/KSS.txt','/media/S01-source.mp4']:
                with self.assertRaises(urllib.error.HTTPError) as ctx:urllib.request.urlopen(url+path)
                self.assertEqual(ctx.exception.code,404)
            with urllib.request.urlopen(url+'/api/bootstrap') as f:
                data=json.load(f);self.assertNotIn('kss_self_report',json.dumps(data));self.assertNotIn('SECRET',json.dumps(data))
            req=urllib.request.Request(url+'/api/save',data=b'{}',headers={'Content-Type':'application/json'})
            with self.assertRaises(urllib.error.HTTPError) as ctx:urllib.request.urlopen(req)
            self.assertEqual(ctx.exception.code,403)
            with patch.object(app.store,'save',side_effect=sqlite3.OperationalError('SYNTHETIC disk full')):
                req=urllib.request.Request(url+'/api/save',data=b'{"kind":"rating","record":{}}',headers={'X-App-Token':app.token})
                with self.assertRaises(urllib.error.HTTPError) as ctx:urllib.request.urlopen(req)
                self.assertFalse(json.load(ctx.exception)['saved'])
        finally:http.shutdown();http.server_close();t.join()

if __name__=='__main__':unittest.main(verbosity=2)
