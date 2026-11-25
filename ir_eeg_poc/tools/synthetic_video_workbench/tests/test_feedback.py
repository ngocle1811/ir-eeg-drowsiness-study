"""Isolated fixture only: revision lineage, paid history and realism are separate."""
import pytest
from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w, import_local, review, make_video
from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_automation import FixtureFlow
from ir_eeg_poc.tools.synthetic_video_workbench.automation import Automation
from ir_eeg_poc.tools.synthetic_video_workbench.feedback import create_pair
from ir_eeg_poc.tools.synthetic_video_workbench.feedback import create_followup
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Invalid, sha


def inputs(w):
    c=import_local(w)
    review(w,c,note='FIXTURE human feedback: looks acted')
    r=w.fixture_reference
    r=w.approve_reference(r['id'],r['version'],'fixture-human','scene_style')
    w.reference_permission(dict(id=r['id'],version=r['version'],reviewer_id='fixture-human',
        upload_permission='approved',permission_evidence='SIMULATED permission only'))
    proof=w.root/'motion_notes.txt';proof.write_text('FIXTURE motion observation',encoding='utf-8')
    return dict(id='revision_fixture',clip_ids=[c['id']],note='Looks acted, not a physiological label.',reason='Try irregular motion.',
        evidence_path=str(proof),evidence_sha256=sha(proof),motion_source_ids=[w.fixture_source['id']],
        profile_id=w.fixture_profile['id'],reference_id=r['id'],control_action='Keep eyes open; brief blinks.',
        candidate_action='Irregular narrowing and recovery; do not squeeze.')


def test_pair_is_small_idempotent_and_preserves_originals(w):
    x=inputs(w);old_tasks=w.store.all('task');old_reviews=w.store.all('review')
    f=create_pair(w,x)
    assert len(f['task_ids'])==2
    assert create_pair(w,x)==f
    assert w.store.all('review')==old_reviews
    assert w.store.all('task')[:20]==old_tasks
    for tid in f['task_ids']:
        t=w.store.get('task',tid)
        assert t['motion_source_ids']==x['motion_source_ids'] and t['stage']=='R_feedback'
        assert not w.blockers(t,external=True)
        assert w.request_hash(t)!=w.request_hash(dict(t,motion_source_ids=[]))
    with pytest.raises(Invalid):create_pair(w,dict(x,note='changed'))
    w.held_out(['fixture-person'])
    assert any('giữ lại' in e for e in w.blockers(w.store.get('task',f['task_ids'][0])))


def test_no_revision_from_held_out_or_changed_evidence(w):
    x=inputs(w)
    with pytest.raises(Invalid):create_pair(w,dict(x,evidence_sha256='wrong'))
    assert not w.store.all('realism_feedback')
    w.held_out(['fixture-person'])
    with pytest.raises(Invalid):create_pair(w,x)


def test_revision_automation_sends_only_pair_not_original_or_expansion(w):
    x=inputs(w);driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    auto.start(dict(provider='flow_managed',budget=1050,reviewer_id='fixture-human',goal='all_available'))
    auto.pause();f=auto.feedback_pair(x);auto.resume()
    for _ in range(8):auto.tick()
    assert driver.sends==f['task_ids']
    assert auto.record()['step']=='review'
    assert auto.record()['stage']=='R'
    assert len([d for d in auto.snapshot()['decisions'] if d['kind']=='video'])==2
    assert all(c['observer_O'] is None and c['self_reported_KSS'] is None for c in w.store.all('clip'))
    assert w.store.get('batch','pilot20')['winner_of_A'] is None
    assert auto.snapshot()['campaign']['planned']==74
    assert not any(t['campaign_id']=='all_scenarios_v2' and t['scenario_id'].startswith(x['id']) for t in w.store.all('task') if t.get('campaign_id'))


def test_realism_review_does_not_assign_O_or_KSS_and_survives_other_edit(w):
    c=import_local(w)
    r=review(w,c,appearance_realism='acted',note='Useful eye motion, looks acted.')
    assert r['appearance_realism']=='acted' and r['observer_O'] is None and r['self_reported_KSS'] is None
    r2=review(w,c,version=r['version'],note='Clarified action only.')
    assert r2['appearance_realism']=='acted'
    with pytest.raises(Invalid):review(w,c,version=r2['version'],appearance_realism='O2')


def test_clip_inherits_text_motion_sources_and_repair_preserves_reviews(w):
    x=inputs(w)
    make_video(w.root/'motion.mp4',frames=31)
    motion=w.add_source(dict(path=str(w.root/'motion.mp4'),subject_id='motion-person',session_id='motion-session',
        source_family_id='motion-family',source_type='local_fixture',purpose='isolated_software_test',split='development',upload_permission='denied'))
    x['motion_source_ids']=[motion['id']]
    f=create_pair(w,x)
    c=w.import_clip(dict(path=str(w.root/'fixture.mp4'),origin='mock_fixture',task_id=f['task_ids'][0]))
    assert motion['id'] in c['source_ids'] and 'motion-person' in c['subject_ids'] and 'motion-family' in c['source_groups']
    r=review(w,c,appearance_realism='acted')
    # Simulate metadata created before the lineage fix.
    c=w.store.get('clip',c['id']);c['source_ids']=[w.fixture_source['id']]
    w.store.put('clip',c,c['version'])
    repaired=w.refresh_motion_lineage(c['id'])
    assert motion['id'] in repaired['source_ids'] and 'motion-person' in repaired['subject_ids']
    assert w.store.get('review',c['id'])==r
    assert repaired['sha256']==c['sha256']
    assert w.refresh_motion_lineage(c['id'])==repaired


def followup_inputs(w):
    x=inputs(w);parent=create_pair(w,x)
    for tid in parent['task_ids']:
        c=w.import_clip(dict(path=str(w.root/'fixture.mp4'),origin='mock_fixture',task_id=tid))
        review(w,c,appearance_realism='natural',decision='accepted_by_human',viewed=True,confirmed=True,
            observed_action='E04',evidence=[dict(frame_index=0,pts_ticks=0)],
            task_eligibility={'quality':'eligible'},valid_intervals={'quality':[dict(start=0,end=2)]})
    r=w.extract(w.fixture_source['id'],4)
    r=w.approve_reference(r['id'],r['version'],'fixture-human','scene_style')
    r=w.reference_permission(dict(id=r['id'],version=r['version'],reviewer_id='fixture-human',
        upload_permission='approved',permission_evidence='SIMULATED only'))
    return dict(id='followup_fixture',parent_feedback_id=parent['id'],groups=[
        dict(reference_slot='REF_A',profile_id=w.fixture_profile['id'],reference_id=x['reference_id']),
        dict(reference_slot='REF_B',profile_id=w.fixture_profile['id'],reference_id=r['id'])])


def test_followup_requires_actual_human_natural_reviews(w):
    x=followup_inputs(w)
    cid=w.task_clips(w.store.get('realism_feedback',x['parent_feedback_id'])['task_ids'][1])[0]['id']
    r=w.store.get('review',cid);r['appearance_realism']='acted';w.store.put('review',r,r['version'])
    count=len(w.store.all('task'))
    with pytest.raises(Invalid):create_followup(w,x)
    assert len(w.store.all('task'))==count and not w.store.all('realism_followup')


def test_followup_two_groups_four_jobs_idempotent_preserves_parent_and_gates(w):
    x=followup_inputs(w);reviews=w.store.all('review');old=[t for t in w.store.all('task')]
    f=create_followup(w,x)
    assert len(f['task_ids'])==4 and len(f['feedback_ids'])==2
    assert create_followup(w,x)==f
    assert w.store.all('review')==reviews
    assert w.store.all('task')[:len(old)]==old
    assert w.store.get('batch','pilot20')['winner_of_A'] is None
    for slot in ['REF_A','REF_B']:
        tasks=[w.store.get('task',tid) for tid in f['task_ids'] if w.store.get('task',tid)['reference_slot']==slot]
        assert len(tasks)==2 and tasks[0]['reference_ids']==tasks[1]['reference_ids']
    with pytest.raises(Invalid):create_followup(w,dict(x,id='another',groups=x['groups'][:1]))


def test_followup_automation_sends_four_only_and_respects_original_budget(w):
    x=followup_inputs(w);driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    auto.start(dict(provider='flow_managed',budget=1050,reviewer_id='fixture-human',goal='all_available'))
    auto.pause();f=auto.continue_feedback(x);auto.resume()
    for _ in range(14):auto.tick()
    assert driver.sends==f['task_ids'] and auto.snapshot()['progress']['planned']==4
    assert auto.snapshot()['progress']['downloaded']==4
    assert w.store.get('batch','pilot20')['credits_limit']==1050
    assert w.costs()['currencies']['credits']['charged']==96
    assert w.store.get('batch','pilot20')['winner_of_A'] is None


def test_followup_budget_shortfall_never_sends_extra_or_increases_cap(w):
    x=followup_inputs(w);driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    auto.start(dict(provider='flow_managed',budget=48,reviewer_id='fixture-human'))
    auto.pause();auto.continue_feedback(x);auto.resume()
    for _ in range(12):auto.tick()
    assert len(driver.sends)==2
    assert w.store.get('batch','pilot20')['credits_limit']==48
    assert any(d['kind']=='budget' for d in auto.snapshot()['decisions'])


def text_inputs(w,base,key,slot):
    p=w.profile(dict(name='FIXTURE fictional appearance only',reference_ids=[w.fixture_reference['id']],
        description='Fixed lab camera. A fictional adult with a neutral expression.'))
    p.update(requested_persona_id='fictional_'+slot,identity_consistency='unverified')
    p=w.store.put('profile',p,p['version'])
    x=dict(base,id=key,method='text_only',reference_slot=slot,profile_id=p['id'])
    x.pop('reference_id',None)
    return x


def test_text_pairs_send_no_images_and_do_not_invent_independent_people(w):
    base=inputs(w)
    pairs=[create_pair(w,text_inputs(w,base,'text_c','TEXT_C')),create_pair(w,text_inputs(w,base,'text_d','TEXT_D'))]
    # The camera source stays in ancestry even though no image is uploaded.
    r=w.store.get('reference',w.fixture_reference['id']);r['upload_permission']='denied';w.store.put('reference',r,r['version'])
    driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    auto.start(dict(provider='flow_managed',budget=1050,reviewer_id='fixture-human',goal='all_available'))
    auto.pause();auto.activate_feedback(dict(feedback_ids=[p['id'] for p in pairs]));auto.resume()
    for _ in range(14):auto.tick()
    ids=[tid for p in pairs for tid in p['task_ids']]
    assert driver.sends==ids and auto.snapshot()['progress']['downloaded']==4
    assert not any(d['kind']=='reference' for d in auto.snapshot()['decisions'])
    for tid in ids:
        t=w.store.get('task',tid);assert t['reference_ids']==[] and t['method']=='text_only'
        c=w.task_clips(tid)[0]
        assert c['requested_persona_id']==t['requested_persona_id'] and c['identity_consistency']=='unverified'
        assert c['new_independent_real_subject'] is False
        assert w.fixture_source['id'] in c['source_ids']
    assert w.store.get('batch','pilot20')['winner_of_A'] is None


def test_text_pair_cannot_smuggle_reference_or_drop_held_out_ancestry(w):
    base=inputs(w);x=text_inputs(w,base,'text_c','TEXT_C')
    with pytest.raises(Invalid):create_pair(w,dict(x,reference_id=base['reference_id']))
    create_pair(w,x)
    w.held_out(['fixture-person'])
    auto=Automation(w,driver=FixtureFlow(w),background=False)
    with pytest.raises(Invalid):auto.activate_feedback(dict(feedback_ids=['text_c']))
    assert not w.store.all('attempt')


def test_activation_is_bounded_and_does_not_reinterpret_review_decisions(w):
    base=inputs(w);p=create_pair(w,text_inputs(w,base,'text_c','TEXT_C'))
    auto=Automation(w,driver=FixtureFlow(w),background=False)
    with pytest.raises(Invalid):auto.activate_feedback(dict(feedback_ids=[p['id']]*3))
    assert not w.store.all('attempt')


def test_larger_prepared_batch_uses_budget_and_reloads_external_scenarios(w):
    from ir_eeg_poc.tools.synthetic_video_workbench.core import Workbench
    base=inputs(w)
    driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    auto.start(dict(provider='flow_managed',budget=144,reviewer_id='fixture-human'))
    auto.pause()
    external=Workbench(w.root)
    external.fixture_reference=w.fixture_reference
    profiles={slot:text_inputs(external,base,'bulk_base_'+slot,slot) for slot in ['TEXT_C','TEXT_D']}
    pairs=[create_pair(external,dict(profiles['TEXT_C' if i<2 else 'TEXT_D'],id='bulk_'+str(i))) for i in range(4)]
    reviews=w.store.all('review')
    assert pairs[0]['id']+'_control' not in w.scenarios
    auto.activate_feedback(dict(feedback_ids=[p['id'] for p in pairs]))
    auto.resume()
    for _ in range(24):auto.tick()
    assert auto.snapshot()['progress']['planned']==8
    assert len(driver.sends)==6
    assert w.costs()['currencies']['credits']['charged']==144
    assert w.store.get('batch','pilot20')['credits_limit']==144
    assert any(d['kind']=='budget' for d in auto.snapshot()['decisions'])
    assert w.store.all('review')==reviews
    assert w.store.get('batch','pilot20')['winner_of_A'] is None


def test_machine_quality_warning_is_visible_without_becoming_human_review(w):
    driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    auto.start(dict(provider='flow_managed',budget=24,reviewer_id='fixture-human'))
    auto.tick();auto.pause();auto.tick()
    c=next(c for c in w.store.all('clip') if c.get('attempt_id'))
    original_hash=c['sha256'];before=w.store.all('review')
    c['generation_warnings']=[dict(reviewer_type='codex_assisted',message='FIXTURE invented timestamp overlay',frame_index=0,pts_ticks=0)]
    w.store.put('clip',c,c['version'])
    auto._queue_reviews()
    decision=next(d for d in auto.snapshot()['decisions'] if d.get('clip_id')==c['id'])
    assert 'FIXTURE invented timestamp overlay' in decision['why']
    assert 'FIXTURE invented timestamp overlay' in decision['warnings']
    assert w.store.all('review')==before and w.store.get('clip',c['id'])['sha256']==original_hash
