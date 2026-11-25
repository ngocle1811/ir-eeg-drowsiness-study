"""Kiểm trên lượt cô lập. Mọi phản hồi nhà cung cấp là fixture, không sinh thật."""
import base64
import copy
import io
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from ir_eeg_poc.tools.synthetic_video_workbench.core import Workbench,MODEL,PLAN
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Invalid,Conflict,sha,read,write
from ir_eeg_poc.tools.synthetic_video_workbench import media
from ir_eeg_poc.tools.synthetic_video_workbench.providers import GeminiAPI,MockFixture,run_one
from ir_eeg_poc.tools.synthetic_video_workbench.web import create_app


def make_video(path,frames=30,rate=15):
    with av.open(str(path),'w') as dst:
        stream=dst.add_stream('libx264',rate=rate)
        stream.width=160;stream.height=96;stream.pix_fmt='yuv420p'
        for i in range(frames):
            a=np.zeros((96,160,3),dtype=np.uint8)
            a[20:70,20+i%30:70+i%30]=[130,80,30]
            f=av.VideoFrame.from_ndarray(a,format='rgb24');f.pts=i;f.time_base=Fraction(1,rate)
            for p in stream.encode(f):dst.mux(p)
        for p in stream.encode():dst.mux(p)


@pytest.fixture
def w(tmp_path):
    w=Workbench.initialize(tmp_path/'run')
    w.config['bridge_session_dir']=str(tmp_path/'bridge_private')
    write(w.config_path,w.config)
    make_video(w.root/'fixture.mp4')
    s=w.add_source(dict(path=str(w.root/'fixture.mp4'),subject_id='fixture-person',session_id='fixture-session',source_family_id='fixture-family',source_type='local_fixture',purpose='software_test_only',split='development',upload_permission='unknown'))
    r=w.extract(s['id'],3)
    p=w.profile(dict(name='fixture_profile_not_target',reference_ids=[r['id']],description='Fixture only.'))
    w.fixture_source=s;w.fixture_reference=r;w.fixture_profile=p
    w.build_prompt('A-E01-text_only-r1',p['id'],[],method='text_only')
    return w


def authorize(w,credits=500,usd=10):
    return w.update_batch(dict(id='pilot20',credits_limit=credits,usd_limit=usd,authorized=True,state='running'))


def quote(w,tid='A-E01-text_only-r1',credits=24,usd=0):
    t=w.store.get('task',tid)
    return dict(model=MODEL,request_hash=w.request_hash(t),outputs=t['outputs_per_request'],verified=True,
                per_output_credits=credits,per_output_usd=usd,evidence='isolated fixture quote, not live pricing')


def import_local(w):
    return w.import_clip(dict(path=str(w.root/'fixture.mp4'),origin='mock_fixture'))


def review(w,c,**changes):
    x=dict(clip_id=c['id'],version=0,reviewer_type='human',reviewer_id='fixture-reviewer',note='Có chớp; chưa chắc nhắm một giây. Không gật đầu.',
           decision='needs_review',viewed=True,confirmed=False,observed_action='unknown',evidence=[],task_eligibility={},valid_intervals={})
    x.update(changes);return w.save_review(x)


def test_initial_scope_20_44_240(w):
    tasks=w.store.all('task')
    assert len(tasks)==20 and sum(t['stage'].startswith('A') for t in tasks)==8
    assert len(w.scenarios)==44 and len(w.store.all('legacy_decision'))==240
    assert w.store.get('hardware','OV5647')['target_recording_available'] is False
    assert w.config['external_execution_enabled'] is False


def test_init_never_overwrites(w):
    before=sha(w.config_path)
    with pytest.raises(Invalid):Workbench.initialize(w.root)
    assert sha(w.config_path)==before


def test_paths_must_be_configured(w,tmp_path):
    outside=tmp_path/'outside.mp4';make_video(outside)
    with pytest.raises(Invalid):w.allowed(outside)
    w.add_root(tmp_path);assert w.allowed(outside)==outside
    with pytest.raises(Invalid):w.add_root(Path(tmp_path.anchor))


def test_source_hash_change_blocks_extract(w):
    Path(w.fixture_source['path']).write_bytes(b'changed')
    with pytest.raises(Invalid,match='đổi'):w.extract(w.fixture_source['id'],1)


def test_time_map_is_not_index_divided_by_fps(w):
    image,e=media.frame_at(w.root/'fixture.mp4',3)
    mapping=dict(time_map_version='fixture_clock_v1',frames=[])
    with av.open(str(w.root/'fixture.mp4')) as f:
        for i,frame in enumerate(f.decode(video=0)):
            mapping['frames'].append(dict(decoded_id=i,original_pts_ticks=frame.pts,original_time_base=str(frame.time_base),
                 original_pts=float(frame.pts*frame.time_base),source_seconds=10+i*.1))
    _,actual=media.frame_at(w.root/'fixture.mp4',3,mapping)
    assert actual['source_seconds']==10.3 and actual['presentation_seconds']==.2
    mapping['frames'][3]['original_pts_ticks']+=1
    with pytest.raises(Invalid):media.frame_at(w.root/'fixture.mp4',3,mapping)


def test_without_mapping_source_seconds_remains_null(w):
    assert w.fixture_reference['source_seconds'] is None
    assert w.fixture_reference['decoded_frame_index']==3


def test_saved_png_matches_decoded_pixels(w):
    image,_=media.frame_at(w.fixture_source['path'],3)
    with Image.open(w.fixture_reference['path']) as png:assert image.tobytes()==png.tobytes()


def test_sparse_candidates_not_event_labels(w):
    rows=w.candidates(w.fixture_source['id'],0,1.8,1,5)
    assert len(rows)==2 and all(r['purpose']=='layout_only_not_blink_annotation' for r in rows)
    assert all('similarity_group' in r for r in rows)


def test_held_out_propagates_to_text_profile_and_exports(w):
    w.held_out(['fixture-person'])
    with pytest.raises(Invalid):w.build_prompt('A-E05-text_only-r1',w.fixture_profile['id'],[],method='text_only')
    assert any('giữ lại' in b for b in w.blockers(w.store.get('task','A-E01-text_only-r1')))


def test_camera_target_requires_measured_target_source(w):
    with pytest.raises(Invalid,match='OV5647'):w.profile(dict(reference_ids=[w.fixture_reference['id']],appearance_mode='ov5647_noir_measured'))


def test_unknown_upload_blocks_only_external_asset_package(w):
    r=w.approve_reference(w.fixture_reference['id'],w.fixture_reference['version'],'fixture-human','scene_style')
    t=w.build_prompt('A-E01-image_reference-r1',w.fixture_profile['id'],[r['id']],method='image_reference')
    assert t['status']=='ready'
    with pytest.raises(Invalid,match='quyền'):w.export_package(t['id'])
    assert Path(r['path']).is_file()


def test_permission_evidence_required(w):
    s=w.fixture_source
    with pytest.raises(Invalid):w.source_policy(dict(id=s['id'],version=s['version'],split='development',upload_permission='approved'))


def test_first_frame_requires_human_start_confirmation(w):
    r=w.fixture_reference
    with pytest.raises(Invalid):w.approve_reference(r['id'],r['version'],'human','first_frame',False)


def test_unfilled_variable_blocked(w):
    t=w.store.get('task','A-E01-text_only-r1');t['prompt']+=' {{not_filled}}';w.store.put('task',t,t['version'])
    authorize(w)
    with pytest.raises(Invalid,match='biến'):w.reserve(t['id'],'mock_fixture',quote(w))


def test_model_mismatch_blocks_no_fallback(w):
    t=w.store.get('task','A-E01-text_only-r1');t['model']='veo-3';w.store.put('task',t,t['version'])
    authorize(w)
    with pytest.raises(Invalid):w.reserve(t['id'],'mock_fixture',quote(w))
    assert w.store.get('task',t['id'])['model']=='veo-3'


def test_multiple_outputs_fully_reserved(w):
    t=w.store.get('task','A-E01-text_only-r1');t['outputs_per_request']=2;w.store.put('task',t,t['version'])
    authorize(w,credits=47)
    with pytest.raises(Invalid,match='trần'):w.reserve(t['id'],'mock_fixture',quote(w))
    authorize(w,credits=48)
    a=w.reserve(t['id'],'mock_fixture',quote(w))
    assert a['reserved_credits']==48 and w.costs()['currencies']['credits']['remaining']==0


def test_inflight_budget_and_concurrency(w):
    authorize(w,credits=48)
    a=w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))
    w.build_prompt('A-E05-text_only-r1',w.fixture_profile['id'],[],method='text_only')
    with pytest.raises(Invalid):w.reserve('A-E05-text_only-r1','mock_fixture',quote(w,'A-E05-text_only-r1'))
    with pytest.raises(Invalid):w.update_batch(dict(id='pilot20',credits_limit=23))
    assert w.costs()['currencies']['credits']['reserved']==24


def test_restart_unknown_never_resubmits(w):
    authorize(w);a=w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))
    reopened=Workbench(w.root);assert len(reopened.recover())==1 and reopened.recover()==[]
    assert reopened.store.get('attempt',a['id'])['state']=='submitted_or_unknown'
    with pytest.raises(Invalid):reopened.reserve(a['task_id'],'mock_fixture',quote(reopened))
    assert len(reopened.store.all('attempt'))==1


def test_provider_error_mid_submit_stays_unknown(w,monkeypatch):
    w.config['mock_fixture_path']=str(w.root/'fixture.mp4');authorize(w)
    def fail(self,t):raise TimeoutError('fixture interrupted after submit')
    monkeypatch.setattr(MockFixture,'submit',fail)
    with pytest.raises(Invalid,match='chưa rõ'):run_one(w,'A-E01-text_only-r1','mock_fixture',quote(w))
    a=w.store.all('attempt')[0]
    assert a['state']=='submitted_or_unknown' and a['reserved_credits']==24


def test_retry_is_separate_from_replicate_and_limited(w):
    authorize(w)
    for n in range(2):
        a=w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))
        assert a['retry']==n and a['replicate']==1
        w.reconcile(dict(attempt_id=a['id'],outcome='not_created',reviewer_id='human',evidence='fixture verified not created',charged_credits=0,charged_usd=0))
    with pytest.raises(Invalid,match='số lần'):w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))


def test_pause_and_stop_do_not_cancel_provider_jobs(w):
    authorize(w);a=w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))
    w.update_batch(dict(id='pilot20',state='stopped'))
    assert w.store.get('attempt',a['id'])['state']=='submitting'
    assert w.costs()['currencies']['credits']['reserved']==24


def test_failed_provider_does_not_assume_refund(w):
    authorize(w);a=w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))
    w.attempt_state(a['id'],'failed',reason='fixture error')
    assert w.costs()['currencies']['credits']['reserved']==24
    w.reconcile(dict(attempt_id=a['id'],outcome='failed_charged',reviewer_id='human',evidence='fixture invoice',charged_credits=24))
    assert w.costs()['currencies']['credits']['charged']==24


def test_unknown_real_bill_recorded_even_if_over_quote(w):
    authorize(w,credits=24);a=w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))
    w.reconcile(dict(attempt_id=a['id'],outcome='failed_charged',reviewer_id='human',evidence='fixture unexpected extra output bill',charged_credits=48))
    assert w.costs()['currencies']['credits']['remaining']==-24
    assert w.store.get('attempt',a['id'])['budget_overrun']


def test_unicode_notes_saved_reloaded_without_milestones(w):
    c=import_local(w);r=review(w,c)
    after=Workbench(w.root).store.get('review',c['id'])
    assert after['note']=='Có chớp; chưa chắc nhắm một giây. Không gật đầu.'
    assert after['saved'] and after['viewed'] and not after['confirmed']
    assert after['observations']['eye_left']=='unknown' and after['observer_O'] is None


def test_optimistic_concurrency_preserves_human_note(w):
    c=import_local(w);r=review(w,c)
    with pytest.raises(Conflict):review(w,c,note='stale overwrite')
    assert w.store.get('review',c['id'])['note']==r['note']
    assert len(w.store.history('review'))==1


def test_machine_cannot_accept_or_overwrite_human(w):
    c=import_local(w)
    with pytest.raises(Invalid):review(w,c,reviewer_type='machine',decision='accepted_by_human')
    r=review(w,c)
    with pytest.raises(Invalid):review(w,c,version=r['version'],reviewer_type='codex_assisted')


def test_unreviewed_proposals_and_local_demo_not_training_export(w):
    c=import_local(w)
    r=review(w,c,reviewer_type='machine',decision='proposed_useful')
    out=w.export();assert out['dataset_rows']==0
    assert read(Path(out['path'])/'review_records.json')['data'][0]['reviewer_type']=='machine'


def test_partial_intervals_and_crop_required(w):
    c=import_local(w)
    contract=dict(version='fixture_crop_v1',method='fixed_boxes',boxes={'eyes':[10,10,40,20]},channel_policy='preserve_source',output_size=[40,20])
    c=w.set_crop(dict(clip_id=c['id'],version=c['version'],contract=contract))
    spans={'eyes':[{'start':.1,'end':.5},{'start':1,'end':1.5}]}
    r=review(w,c,decision='partial_accept',confirmed=True,observed_action='E02',task_eligibility={'eyes':'eligible','mouth':'unknown'},valid_intervals=spans,
             evidence=[{'frame_index':3}],crop_contract_verified=True)
    assert r['valid_intervals']==spans and r['label_origin']=='local_demo_review'
    assert w.export()['dataset_rows']==0
    with pytest.raises(Invalid):review(w,c,version=r['version'],valid_intervals={'eyes':[{'start':0,'end':99}]})


def test_evidence_pts_mismatch_blocked(w):
    c=import_local(w)
    with pytest.raises(Invalid):review(w,c,evidence=[{'frame_index':3,'pts_ticks':99999}])


def test_mock_provider_direct_return_marked_fixture(w):
    authorize(w);w.config['mock_fixture_path']=str(w.root/'fixture.mp4')
    out=run_one(w,'A-E01-text_only-r1','mock_fixture',quote(w))
    c=out['clips'][0]
    assert c['fixture'] and not c['synthetic'] and c['origin']=='mock_fixture'
    assert w.store.get('task','A-E01-text_only-r1')['status']=='review_pending'


def test_api_contract_uses_omni_interactions_steps(w):
    response=dict(model=MODEL,id='fixture_interaction',status='completed',steps=[{'type':'model_output','content':[{'type':'video','mime_type':'video/mp4','data':base64.b64encode((w.root/'fixture.mp4').read_bytes()).decode()}]}])
    calls=[]
    def transport(method,url,payload):calls.append((method,url,payload));return response
    provider=GeminiAPI(w,transport=transport);t=w.store.get('task','A-E01-text_only-r1')
    r=provider.submit(t);files=provider.download(r,'fixture')
    assert sha(files[0])==sha(w.root/'fixture.mp4')
    assert calls[0][1]=='https://generativelanguage.googleapis.com/v1beta/interactions'
    assert calls[0][2]['model']==MODEL and calls[0][2]['response_format']['duration']=='8s'


def test_api_capability_mismatch_no_fallback(w):
    t=w.store.get('task','A-E01-text_only-r1');t['outputs_per_request']=2
    with pytest.raises(Invalid):GeminiAPI(w).payload(t)
    t['outputs_per_request']=1;t['duration_s']=16
    with pytest.raises(Invalid):GeminiAPI(w).payload(t)


def test_stage_B_requires_A_decision_and_complete_pairs(w):
    t=w.build_prompt('B-E01-REF_A',w.fixture_profile['id'],[],method='text_only')
    assert t['status']=='blocked_reference'
    with pytest.raises(Invalid):w.decide_A('text_only','human','fixture choice')
    assert not w.expansion_gate()['allowed'] and len(w.expansion_gate()['missing_control_cells'])==12


def test_full_decode_duration_and_duplicate_warning_not_auto_rejection(w):
    a=import_local(w);b=import_local(w)
    assert a['technical']['passed'] and a['technical']['decoded_frames']==30
    assert abs(a['technical']['duration_s']-2)<.002
    assert a['id'] in b['technical']['duplicate_of'] and b['decision']=='needs_review'


def test_web_six_screens_unicode_conflict_and_media_range(w):
    c=import_local(w);r=review(w,c)
    app=create_app(w);client=app.test_client()
    for tab in ['sources','references','queue','review','datasets','costs']:
        response=client.get('/?tab='+tab)
        assert response.status_code==200,(tab,response.data[:500])
    assert 'Có chớp'.encode() in client.get('/?tab=review').data
    page=client.get('/').data.decode();import re
    token=json.loads(re.search(r'window.WB_TOKEN=(.*?);',page)[1])
    headers={'X-Workbench-Token':token}
    response=client.post('/api/action/review',json=dict(clip_id=c['id'],version=0,reviewer_type='human',reviewer_id='human',decision='needs_review'),headers=headers)
    assert response.status_code==409
    assert client.post('/api/action/export',json={}).status_code==403
    assert client.post('/api/action/export',json={},headers={**headers,'Origin':'https://external.invalid'}).status_code==403
    response=client.get('/media/clip/'+c['id'],headers={'Range':'bytes=0-31'})
    assert response.status_code==206 and len(response.data)==32


def test_pad_preserves_aspect_and_records_geometry():
    image=Image.new('RGB',(512,424),'red')
    result,meta=media.adapt_image(image,[1280,720],'pad')
    assert result.size==(1280,720) and meta['resized_size']==[869,720]
    assert meta['offset_xy']==[205,0] and not meta['new_observable_detail']


@pytest.mark.parametrize('scenario,params',[('Q08',{'max_translation_px':2,'seed':3}),('Q10',{'scale':.5}),('I04',{'drop_every':5})])
def test_local_corruptions_keep_lineage_require_re_review(w,scenario,params):
    from ir_eeg_poc.tools.synthetic_video_workbench.transforms import transform_clip
    c=import_local(w)
    x=transform_clip(w,dict(clip_id=c['id'],scenario_id=scenario,parameters=params))
    assert x['origin']=='synthetic_corruption' and x['parent_clip_id']==c['id']
    assert x['decision']=='needs_review' and x['observability_must_be_reviewed_again']
    if scenario=='I04':assert x['technical']['gaps'] and x['dropped_source_frames']


def test_review_pack_blind_observation_separate_from_prompt(w):
    from ir_eeg_poc.tools.synthetic_video_workbench.review import create_pack
    c=import_local(w);out=create_pack(w,c['id'])
    observe=read(Path(out['path'])/'01_OBSERVE_FIRST.json')
    assert 'requested_action' not in observe and not out['uploaded']
    assert observe['criteria']['schema']['observations']['eye_left']=='unknown'


def simulated_synthetic(w,tid):
    """Phản hồi dịch vụ giả lập trong thư mục pytest; không là video mới sinh."""
    a=w.reserve(tid,'gemini_api',quote(w,tid))
    c=w.import_clip(dict(path=str(w.root/'fixture.mp4'),task_id=tid,attempt_id=a['id'],origin='synthetic_provider',
                        provider_asset_id='FIXTURE-'+a['id'],mapping_evidence='SIMULATED PROVIDER ONLY'))
    w.reconcile(dict(attempt_id=a['id'],outcome='downloaded',reviewer_id='fixture',evidence='SIMULATED',charged_credits=24))
    c=w.set_crop(dict(clip_id=c['id'],version=c['version'],contract=dict(version='fixture-full',method='full_frame',channel_policy='preserve_source')))
    return c


def accepted_review(w,c,observed='E01',spans=None):
    return review(w,c,decision='partial_accept',confirmed=True,observed_action=observed,prompt_match='yes',
        task_eligibility={'eyes':'eligible','mouth':'eligible'},valid_intervals=spans or {'eyes':[{'start':.1,'end':1}]},
        evidence=[{'frame_index':3}],crop_contract_verified=True)


def test_positive_export_only_reviewed_intervals_and_preserved_null_O_KSS(w):
    authorize(w)
    c=simulated_synthetic(w,'A-E01-text_only-r1');accepted_review(w,c)
    out=w.export();rows=read(Path(out['path'])/'dataset_manifest.json')['data']
    assert len(rows)==1 and rows[0]['label_origin']=='synthetic_reviewed'
    assert rows[0]['observer_O'] is None and rows[0]['self_reported_KSS'] is None
    assert rows[0]['valid_intervals']['eyes']==[{'start':.1,'end':1}]
    assert not rows[0]['final_real_test_eligible']
    assert w.coverage()[0]['request_satisfied']
    w.held_out(['fixture-person']);assert w.export()['dataset_rows']==0


def test_observed_blink_does_not_satisfy_requested_sustained_closure(w):
    authorize(w)
    w.build_prompt('A-E05-text_only-r1',w.fixture_profile['id'],[],method='text_only')
    c=simulated_synthetic(w,'A-E05-text_only-r1');accepted_review(w,c,observed='E02')
    row=next(r for r in w.coverage() if r['task_id']=='A-E05-text_only-r1')
    assert not row['request_satisfied']
    out=w.export();data=read(Path(out['path'])/'dataset_manifest.json')['data'][0]
    assert data['requested_action']=='E05' and data['observed_action']=='E02'


def test_rejected_costs_kept_accepted_seconds_union_not_double_counted(w):
    authorize(w)
    c=simulated_synthetic(w,'A-E01-text_only-r1')
    accepted_review(w,c,spans={'eyes':[{'start':.1,'end':1}],'mouth':[{'start':.5,'end':1}]})
    w.build_prompt('A-E05-text_only-r1',w.fixture_profile['id'],[],method='text_only')
    d=simulated_synthetic(w,'A-E05-text_only-r1');review(w,d,decision='rejected')
    report=w.costs()
    assert report['currencies']['credits']['cost_per_accepted_clip']==48
    assert report['accepted_seconds']==.9
    assert abs(report['currencies']['credits']['cost_per_accepted_second']-48/.9)<1e-6


def test_changed_crop_invalidates_old_review_export(w):
    authorize(w);c=simulated_synthetic(w,'A-E01-text_only-r1');accepted_review(w,c)
    assert w.export()['dataset_rows']==1
    c=w.store.get('clip',c['id'])
    w.set_crop(dict(clip_id=c['id'],version=c['version'],contract=dict(version='other-pipeline',method='full_frame',channel_policy='pipeline_grayscale')))
    assert w.export()['dataset_rows']==0


def test_verified_refund_recorded_not_inferred(w):
    authorize(w);a=w.reserve('A-E01-text_only-r1','mock_fixture',quote(w))
    w.reconcile(dict(attempt_id=a['id'],outcome='failed_charged',reviewer_id='human',evidence='SIMULATED bill',charged_credits=24))
    a=w.store.get('attempt',a['id'])
    with pytest.raises(Invalid):w.refund(dict(attempt_id=a['id'],version=a['version'],refunded_credits=24))
    w.refund(dict(attempt_id=a['id'],version=a['version'],refunded_credits=24,evidence='SIMULATED refund receipt',reviewer_id='fixture-human'))
    assert w.costs()['currencies']['credits']['charged']==0


def test_prompt_revision_diff_and_history_not_silent_global_edit(w):
    t=w.store.get('task','A-E01-text_only-r1')
    r=w.revise_prompt(dict(task_id=t['id'],version=t['version'],prompt=t['prompt']+'\nKeep camera fixed.',reason='Đề xuất riêng ô này',author_type='codex_assisted'))
    assert r['prompt_version']==2 and 'Keep camera fixed' in r['prompt_history'][-1]['diff']
    assert w.store.get('task','A-E05-text_only-r1')['prompt_version']==0


def test_single_image_can_be_imported_without_fabricated_frame_time(w):
    path=w.root/'image.png';Image.new('RGB',(80,60),(120,50,70)).save(path)
    s=w.add_source(dict(path=str(path),subject_id='fixture-image',session_id='still',source_family_id='still-family',source_type='other_real',purpose='image_ref',split='development'))
    r=w.image_reference(s['id'])
    assert r['image_source'] and r['pts_ticks'] is None and r['source_seconds'] is None


def test_A_method_cells_and_profile_pairs_cannot_be_confounded(w):
    with pytest.raises(Invalid):w.build_prompt('A-E05-text_only-r1',w.fixture_profile['id'],[],method='image_reference')
    p=w.profile(dict(reference_ids=[w.fixture_reference['id']],description='different profile'))
    with pytest.raises(Invalid):w.build_prompt('A-E05-text_only-r1',p['id'],[],method='text_only')


def test_manual_zip_complete_prompt_roles_hash_and_mapping(w):
    import zipfile
    s=w.fixture_source
    w.source_policy(dict(id=s['id'],version=s['version'],split='development',upload_permission='approved',permission_evidence='FIXTURE permission only'))
    r=w.store.get('reference',w.fixture_reference['id'])
    r=w.approve_reference(r['id'],r['version'],'fixture-human','scene_style')
    t=w.build_prompt('A-E01-image_reference-r1',w.fixture_profile['id'],[r['id']],method='image_reference')
    package=w.export_package(t['id'])
    with zipfile.ZipFile(package['path']) as z:
        mapping=json.loads(z.read('mapping.json'))
        assert z.read('PROMPT.txt').decode()==t['prompt']
        assert mapping['task']['id']==t['id'] and mapping['assets'][0]['role']=='scene_style'
        import hashlib
        assert hashlib.sha256(z.read(mapping['assets'][0]['file'])).hexdigest()==r['png_sha256']


def test_API_missing_key_or_disabled_fails_before_reserving_money(w,monkeypatch):
    authorize(w)
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    with pytest.raises(Invalid):run_one(w,'A-E01-text_only-r1','gemini_api',quote(w))
    assert not w.store.all('attempt')
    assert w.costs()['currencies']['credits']['reserved']==0


def test_reviewer_action_typo_does_not_become_label(w):
    c=import_local(w)
    with pytest.raises(Invalid):review(w,c,observed_action='O2')


@pytest.mark.parametrize('scenario,reason',[('Q08','biến đổi'),('Q04','OV5647'),('H08','lượt sau')])
def test_library_routes_enforce_local_transform_real_capture_and_defer(w,scenario,reason):
    t=w.new_task(dict(scenario_id=scenario))
    t=w.build_prompt(t['id'],w.fixture_profile['id'],[],method='text_only')
    assert t['status']=='blocked_reference'
    assert any(reason in b for b in t['blockers'])
    assert any('đối chứng B' in b for b in t['blockers'])


def test_duplicate_provider_asset_cannot_count_as_second_output_after_recovery(w):
    authorize(w);a=w.reserve('A-E01-text_only-r1','manual_import',quote(w))
    x=dict(path=str(w.root/'fixture.mp4'),origin='synthetic_provider',task_id=a['task_id'],attempt_id=a['id'],
           provider_asset_id='FIXTURE-SAME-ASSET',mapping_evidence='SIMULATED mapping')
    w.import_clip(x)
    with pytest.raises(Invalid,match='đã được nhập'):w.import_clip(x)
    assert len(w.store.get('attempt',a['id'])['result_ids'])==1
