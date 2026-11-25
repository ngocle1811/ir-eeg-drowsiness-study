"""Only software fixtures; never human research labels or provider calls."""
import copy
import sqlite3

import pytest

from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w, import_local, review
from ir_eeg_poc.tools.synthetic_video_workbench.comparison import Comparison, source_components, frame_digest
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Conflict, Invalid, digest
from ir_eeg_poc.tools.synthetic_video_workbench.web import create_app, dispatch


def setup(w, branch='image'):
    c=import_local(w)
    p=Comparison(w).pipeline(dict(spec=dict(branch=branch,pipeline_version='fixture_v1',crop_version='fixture_crop',model_sha256='a'*64,preprocessing={'fixture':True},eye_order=['unknown','unknown'])))
    return c,p,Comparison(w)


def output(c,p,**changes):
    row=dict(frame_index=0,capture_seconds=0.,status='ok',inference_capture_seconds=0.)
    row.update(changes)
    return dict(clip_id=c['id'],clip_sha256=c['sha256'],pipeline_id=p['id'],frames=[row])


def test_old_content_is_shared_and_never_promoted_to_temporal_truth(w):
    c,p,comp=setup(w)
    r=review(w,c,note='Giữ nguyên câu người duyệt fixture')
    before=w.store.history('review')
    rows=comp.manifest()
    assert len(rows)==2 and {x['branch'] for x in rows}=={'image','coordinates'}
    assert all(x['content_review']['note']==r['note'] for x in rows)
    assert all(not x['readiness']['eye_training'] for x in rows)
    assert w.store.history('review')==before


def test_model_or_crop_change_has_new_identity_and_scoped_review(w):
    c,p,comp=setup(w)
    comp.extraction(output(c,p))
    x=dict(clip_id=c['id'],pipeline_id=p['id'],scope={'frame_indices':[0]},reviewer_type='human',reviewer_id='software_fixture',decision='usable',confirmed=True)
    old=comp.input_review(x)
    spec=copy.deepcopy(p['spec']);spec['model_sha256']='b'*64
    p2=comp.pipeline(dict(spec=spec))
    assert p2['id']!=p['id']
    rows=comp.manifest()
    assert next(r for r in rows if r['pipeline_id']==p['id'])['input_reviews'][0]['id']==old['id']
    assert not next(r for r in rows if r['pipeline_id']==p2['id'])['input_reviews']
    assert comp.pipeline(dict(spec=p['spec']))==p


def test_concurrent_notes_conflict_and_history_can_be_restored(w):
    c,p,comp=setup(w)
    x=dict(clip_id=c['id'],version=0,reviewer_id='fixture',reviewer_type='human',note='first')
    r=comp.annotate(x)
    with pytest.raises(Conflict):comp.annotate(dict(x,note='stale'))
    comp.annotate(dict(x,version=r['version'],note='second'))
    restored=w.store.restore_record('content_annotation',c['id'],1,2)
    assert restored['note']=='first' and restored['version']==3
    assert len(w.store.history('content_annotation'))==3


def test_transaction_failure_rolls_back_all_records(w):
    c,p,comp=setup(w)
    before=w.store.all('input_review')
    with pytest.raises(RuntimeError):
        with w.store.connect(True) as db:
            w.store.put('input_review',dict(id='atomic_fixture'),0,db)
            raise RuntimeError('failure halfway')
    assert w.store.all('input_review')==before
    assert not w.store.history('input_review')


def test_repeat_exports_retain_failure_rows_and_other_branch(w):
    c,p,comp=setup(w)
    comp.extraction(output(c,p,status='missing_face'))
    for _ in range(2):
        exported=comp.export()
        assert exported['clips']==1 and exported['rows']==2
    assert len(comp.manifest())==2
    assert w.store.get('clip',c['id'])['status']!='exported'


@pytest.mark.parametrize('changes',[dict(capture_seconds=.5),dict(frame_index=999),dict(processing_ms=-1),dict(inference_capture_seconds=1)])
def test_bad_alignment_or_time_is_rejected_atomically(w,changes):
    c,p,comp=setup(w)
    with pytest.raises(Invalid):comp.extraction(output(c,p,**changes))
    assert not w.store.all('extraction')


def test_phong_output_requires_real_schema_never_assumes_68_order(w):
    c,p,comp=setup(w,'coordinates')
    with pytest.raises(Invalid,match='số/thứ tự'):comp.extraction(output(c,p,points=[[0,0]]*68,coordinate_system='source_pixels'))
    # Missing output can be recorded while model/schema is pending.
    comp.extraction(output(c,p,status='missing_output'))
    assert comp.manifest()[1]['extraction_ids']


def test_missing_and_draft_labels_do_not_lock_content_or_enable_training(w):
    c,p,comp=setup(w)
    r=comp.annotate(dict(clip_id=c['id'],version=0,reviewer_id='fixture',reviewer_type='human',note='Chưa biết mốc'))
    assert r['eye_labels']==[] and not r['confirmed']
    assert all(x['readiness']['content_review'] and not x['readiness']['eye_training'] for x in comp.manifest())


def test_machine_cannot_create_human_approval(w):
    c,p,comp=setup(w)
    with pytest.raises(Invalid):comp.annotate(dict(clip_id=c['id'],version=0,reviewer_id='fixture',reviewer_type='machine',viewed=True,confirmed=True,eye_labels=[dict(start=0,end=1,state='closed')]))
    with pytest.raises(Invalid):comp.input_review(dict(clip_id=c['id'],pipeline_id=p['id'],scope={'frame_indices':[0]},reviewer_type='machine',reviewer_id='fixture',decision='usable',confirmed=True))


def test_scope_needs_successful_corresponding_input(w):
    c,p,comp=setup(w)
    with pytest.raises(Invalid,match='chưa trích'):comp.input_review(dict(clip_id=c['id'],pipeline_id=p['id'],scope={'frame_indices':[0]},reviewer_type='human',reviewer_id='fixture',decision='usable',confirmed=True))


def test_lineage_links_parent_person_reference_and_persona():
    data=dict(clip=[dict(id='a',subject_ids=['1'],source_groups=[]),dict(id='b',subject_ids=['1'],source_groups=[]),dict(id='c',parent_clip_id='b',task_id='t'),dict(id='d',task_id='u')],task=[dict(id='t',reference_ids=['ref']),dict(id='u',reference_ids=['ref'])])
    assert len(set(source_components(data).values()))==1


def test_consistent_backup_includes_wal_and_never_overwrites(w,tmp_path):
    c,p,comp=setup(w)
    target=tmp_path/'snapshot.sqlite3'
    w.store.backup(target)
    with sqlite3.connect(target) as db:
        assert db.execute("select count(*) from records where kind='pipeline'").fetchone()[0]==1
    with pytest.raises(Invalid):w.store.backup(target)


def test_generation_need_distinguishes_measured_error_and_missing_examples(w):
    comp=Comparison(w)
    with pytest.raises(Invalid):comp.generation_need(dict(id='needs_more'))
    r=comp.generation_need(dict(id='fixture_need',scenario_id='E01',question='fixture only',evidence='fixture count',control_group='fixture',source_groups=['fixture'],purpose='test',stop_rule='one fixture',basis='missing_examples'))
    assert r['basis']=='missing_examples'


def test_http_uses_shared_rules_and_existing_session_protection(w):
    c,p,comp=setup(w)
    app=create_app(w);client=app.test_client()
    assert client.get('/comparison').status_code==200
    assert client.get('/api/comparison').json['rows']
    assert client.get('/media/clip/'+c['id']).status_code==200
    x=dict(clip_id=c['id'],version=0,reviewer_id='fixture',reviewer_type='human',note='http draft')
    assert client.post('/api/action/comparison_annotation',json=x).status_code==403
    token=client.get('/api/session').json['token']
    assert client.post('/api/action/comparison_annotation',json=x,headers={'X-Workbench-Token':token}).status_code==200
    assert client.post('/api/action/comparison_annotation',json=x,headers={'X-Workbench-Token':token}).status_code==409


def test_mirrored_affine_converts_to_source_and_retains_raw_points(w):
    c,p,comp=setup(w,'coordinates')
    spec=copy.deepcopy(p['spec'])
    spec.update(point_count=2,point_order=['fixture_a','fixture_b'],index_base=0,mirrored=True,laterality='fixture_explicit',phong_equivalence_evidence='software fixture only')
    p=comp.pipeline(dict(spec=spec))
    result=comp.extraction(output(c,p,points=[[1,2],[3,4]],coordinate_system='model_pixels',to_source_affine=[[-1,0,159],[0,1,0]]))
    row=result['frames'][0]
    assert row['points']==[[158,2],[156,4]] and row['raw_points']==[[1,2],[3,4]]
    assert row['coordinate_system']=='source_pixels' and row['result_age_seconds']==0


def test_outside_landmarks_become_failure_without_losing_sample(w):
    c,p,comp=setup(w,'coordinates')
    spec=copy.deepcopy(p['spec']);spec.update(point_count=1,point_order=['fixture'],index_base=0,mirrored=False,laterality='fixture',phong_equivalence_evidence='fixture only')
    p=comp.pipeline(dict(spec=spec))
    result=comp.extraction(output(c,p,points=[[-10,20]],coordinate_system='source_pixels'))
    assert result['frames'][0]['status']=='invalid_points'
    assert next(r for r in comp.manifest() if r['pipeline_id']==p['id'])['extraction_ids']


def test_training_is_intersection_not_whole_clip_and_respects_held_out(w):
    c,p,comp=setup(w)
    # Explicitly marked software-only values in a disposable store.
    c.update(fixture=False,source_groups=['fixture_group'],source_splits=['development'])
    c=w.store.put('clip',c,c['version'])
    comp.extraction(output(c,p))
    comp.annotate(dict(clip_id=c['id'],version=0,reviewer_id='fixture',reviewer_type='human',viewed=True,confirmed=True,eye_labels=[dict(start=0,end=1,state='open')]))
    comp.input_review(dict(clip_id=c['id'],pipeline_id=p['id'],scope={'frame_indices':[0]},reviewer_type='human',reviewer_id='fixture',decision='usable',confirmed=True))
    row=next(r for r in comp.manifest() if r['pipeline_id']==p['id'])
    assert row['readiness']['eye_training'] and [r['frame_index'] for r in row['training_scope']]==[0]
    updated=output(c,p,pair_closed_score=.9)
    updated['version']=1
    comp.extraction(updated)
    assert not next(r for r in comp.manifest() if r['pipeline_id']==p['id'])['readiness']['eye_training']
    c['source_splits']=['held_out'];w.store.put('clip',c,c['version'])
    assert not next(r for r in comp.manifest() if r['pipeline_id']==p['id'])['readiness']['eye_training']


def test_review_only_server_does_not_resume_generation_or_recover_attempts(w):
    before={k:digest(w.store.all(k)) for k in ('task','attempt','batch','review')}
    app=create_app(w,review_only=True);client=app.test_client()
    assert client.get('/').status_code==302
    assert client.get('/comparison').status_code==200
    assert client.post('/api/automation/start',json={}).status_code==403
    assert app.extensions['ir_automation'].thread is None
    assert before=={k:digest(w.store.all(k)) for k in before}


def test_input_fingerprint_uses_image_bytes_not_asset_location():
    a=[dict(frame_index=0,status='ok',input_images=[dict(path='snapshot/a.png',sha256='a'*64)])]
    b=copy.deepcopy(a);b[0]['input_images'][0]['path']='live/a.png'
    assert frame_digest(a)==frame_digest(b)
    b[0]['input_images'][0]['sha256']='b'*64
    assert frame_digest(a)!=frame_digest(b)
