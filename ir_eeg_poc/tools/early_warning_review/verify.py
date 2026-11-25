"""Exercise persistence and HTTP behavior in a temporary store, never the user's store."""
import argparse
import hashlib
import json
import tempfile
import threading
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from http.server import ThreadingHTTPServer
from server import Review,handler


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);args=ap.parse_args()
    project=args.project.resolve();checks=[]
    main_db=project/'work/review_decisions.sqlite3'
    def main_history():
        if not main_db.exists():return []
        with sqlite3.connect(main_db.as_uri()+'?mode=ro',uri=True) as db:return db.execute('SELECT seq,queue_id,revision,body FROM history ORDER BY seq').fetchall()
    main_before=main_history()
    with tempfile.TemporaryDirectory(prefix='plan01_review_test_') as folder:
        app=Review(project,Path(folder)/'work')
        http=ThreadingHTTPServer(('127.0.0.1',0),handler(app));http.daemon_threads=True
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{http.server_port}'
        def check(name,value):
            assert value,name
            checks.append(dict(check=name,status='pass'))
        def request(path,payload=None,headers=None):
            head={'X-App-Token':app.token,'Content-Type':'application/json',**(headers or {})}
            req=urllib.request.Request(base+path,data=json.dumps(payload,ensure_ascii=False).encode() if payload is not None else None,headers=head)
            try:
                with urllib.request.urlopen(req,timeout=10) as response:return response.status,response.read(),dict(response.headers)
            except urllib.error.HTTPError as error:return error.code,error.read(),dict(error.headers)
        try:
            status,raw,_=request('/api/state');state=json.loads(raw)
            check('34_pending_no_label_selected_initially',status==200 and len(state['queue'])==34 and not state['records'])
            q1,q2=state['queue'][0]['queue_id'],state['queue'][1]['queue_id']
            payload=dict(queue_id=q1,label=None,note='không gật, có nhắm mắt; chưa rõ mức O',unknown_reason='',viewed=True,complete=False,expected_revision=0)
            status,raw,_=request('/api/save',payload);r=json.loads(raw)['record']
            check('Unicode_note_only_persists_without_O_label_or_completion',status==200 and r['note']==payload['note'] and r['label'] is None and r['status']=='note_saved')
            payload.update(label='O2',complete=True,expected_revision=1)
            status,raw,_=request('/api/save',payload)
            check('one_5s_O2_can_be_completed',status==200 and json.loads(raw)['record']['status']=='completed')
            stale=dict(payload,expected_revision=0)
            status,_,_=request('/api/save',stale)
            check('stale_revision_returns_409_without_overwriting',status==409 and app.state()[0][q1]['revision']==2)
            payload.update(complete=False,expected_revision=2,note='Đã sửa nhận xét; giữ mức O2.')
            status,raw,_=request('/api/save',payload)
            check('editing_note_retains_existing_completed_label',status==200 and json.loads(raw)['record']['status']=='completed')
            payload2=dict(queue_id=q2,label=None,note='',unknown_reason='',viewed=False,complete=True,expected_revision=0)
            status,_,_=request('/api/save',payload2)
            check('blank_not_implicitly_O0_or_complete',status==400 and q2 not in app.state()[0])
            payload2['label']='unknown'
            status,_,_=request('/api/save',payload2)
            check('unknown_requires_reason',status==400)
            payload2.update(unknown_reason='thiếu ảnh do giật',viewed=True)
            status,raw,_=request('/api/save',payload2)
            check('explicit_unknown_is_completed_but_not_O0',status==200 and json.loads(raw)['record']['label']=='unknown')
            status,_,_=request('/api/save',dict(payload2,expected_revision=1),{'X-App-Token':'wrong'})
            check('foreign_write_token_rejected',status==403)
            reopened=Review(project,Path(folder)/'work')
            check('restart_retains_labels_notes_revisions_and_history',reopened.state()==app.state() and len(reopened.state()[1])==4)
            status,raw,_=request('/api/history?queue_id='+q1)
            check('item_history_retains_three_revisions',status==200 and len(json.loads(raw))==3)
            sid=state['queue'][0]['session_id']
            status,raw,head=request(f'/media/{sid}.mp4',headers={'Range':'bytes=0-31'})
            check('video_range_seek_supported',status==206 and len(raw)==32 and head['Content-Range'].startswith('bytes 0-31/'))
            status,_,_=request(f'/media/{sid}.mp4',headers={'Range':'bytes=99999999999-'})
            check('out_of_bounds_video_range_rejected',status==416)
            status,raw,_=request('/api/export');export=json.loads(raw)
            check('export_has_frozen_queue_labels_notes_and_full_history',status==200 and len(export['queue'])==34 and len(export['history'])==4 and export['completed_count']==2 and not export['source_labels_overwritten'] and not export['training_ready'])
            for path,text in [('/','Chưa xác định'),('/app.js','Đang lưu xuống máy'),('/style.css','.ratings')]:
                status,raw,_=request(path);assert status==200 and text in raw.decode('utf-8')
            check('all_three_UTF8_web_assets_load',True)
            check('main_user_store_not_touched_by_tests',main_history()==main_before)
        finally:http.shutdown();http.server_close();thread.join()
    evidence=project/'evidence';evidence.mkdir(exist_ok=True)
    result=dict(status='pass',checks=checks,check_count=len(checks),test_store='isolated_temporary_directory_removed',user_decisions_created=0)
    (evidence/'functional_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
