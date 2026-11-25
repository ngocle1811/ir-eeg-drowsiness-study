"""Isolated fixtures: no Google calls, paid jobs or fabricated human labels."""
import pytest
from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w,make_video,review
from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_automation import FixtureFlow
from ir_eeg_poc.tools.synthetic_video_workbench.local_comparison import prepare
from ir_eeg_poc.tools.synthetic_video_workbench.automation import Automation
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Invalid,sha
import av


def inputs(w):
    make_video(w.root/'second.mp4',frames=31)
    clips=[]
    for name in ['fixture.mp4','second.mp4']:
        c=w.import_clip(dict(path=str(w.root/name),origin='mock_fixture'))
        review(w,c,decision='accepted_by_human',viewed=True,confirmed=True,observed_action='E01',
            evidence=[dict(frame_index=0,pts_ticks=0)],task_eligibility={'eyes':'eligible'},
            valid_intervals={'eyes':[dict(start=0,end=2)]})
        clips.append(c['id'])
    return dict(id='local_fixture_detail',parent_clip_ids=clips,scales=[.5,.25])


def test_local_pair_is_symmetric_idempotent_costless_and_needs_new_review(w):
    x=inputs(w);old_reviews=w.store.all('review');old_hashes=[sha(w.store.get('clip',cid)['path']) for cid in x['parent_clip_ids']]
    result=prepare(w,x);again=prepare(w,x)
    assert result['clip_ids']==again['clip_ids'] and len(result['clip_ids'])==4
    assert w.store.all('review')==old_reviews and not w.store.all('attempt')
    assert [sha(w.store.get('clip',cid)['path']) for cid in x['parent_clip_ids']]==old_hashes
    assert w.costs()['currencies']['credits']['charged']==0
    assert {(i['parent_clip_id'],i['scale']) for i in result['items']}=={(p,s) for p in x['parent_clip_ids'] for s in [.5,.25]}
    for cid in result['clip_ids']:
        c=w.store.get('clip',cid)
        assert c['decision']=='needs_review' and c['observer_O'] is None and c['self_reported_KSS'] is None
        assert c['technical']['pts_strictly_increasing'] and not c['technical']['gaps']
        assert c['new_independent_real_subject'] is False


def test_local_comparison_validates_before_making_outputs(w):
    x=inputs(w);n=len(w.store.all('clip'))
    with pytest.raises(Invalid):prepare(w,dict(x,scales=[.5,2]))
    r=w.store.get('review',x['parent_clip_ids'][0]);r['task_eligibility']['eyes']='unknown';w.store.put('review',r,r['version'])
    with pytest.raises(Invalid):prepare(w,x)
    assert len(w.store.all('clip'))==n


def test_local_automation_inbox_has_originals_and_never_calls_flow(w):
    x=inputs(w);driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    s=auto.local_comparison(x)
    for _ in range(3):auto.tick()
    s=auto.snapshot()
    assert s['automation']['stage']=='L' and s['progress']['planned']==s['progress']['downloaded']==4
    assert len(s['decisions'])==4 and all(d['local_transform'] and d['parent_clip_id'] in x['parent_clip_ids'] for d in s['decisions'])
    assert not driver.sends and not driver.reads and not w.store.all('attempt')
    assert s['campaign']['downloaded']==0 and s['campaign']['local_transforms']==4
    assert len(w.store.all('review'))==2
    assert all(d['kind']=='video' for d in s['decisions'])


def test_unregistered_local_demo_not_silently_put_in_production_inbox(w):
    x=inputs(w)
    auto=Automation(w,driver=FixtureFlow(w),background=False);auto._queue_reviews()
    assert not auto.snapshot()['decisions']


def test_local_batch_cannot_reuse_id_for_new_parameters(w):
    x=inputs(w);prepare(w,x)
    with pytest.raises(Invalid):prepare(w,dict(x,scales=[.75,.25]))


def test_reviewed_derivatives_do_not_inflate_generation_success_cost_denominator(w):
    x=inputs(w)
    for cid in x['parent_clip_ids']:
        c=w.store.get('clip',cid);c['synthetic']=True;w.store.put('clip',c,c['version'])
    before=w.costs();assert before['accepted_clips']==2
    b=prepare(w,x)
    for cid in b['clip_ids']:
        c=w.store.get('clip',cid)
        review(w,c,decision='accepted_by_human',viewed=True,confirmed=True,observed_action='E01',
            evidence=[dict(frame_index=0,pts_ticks=0)],task_eligibility={'eyes':'eligible'},
            valid_intervals={'eyes':[dict(start=0,end=2)]})
    after=w.costs()
    assert after['accepted_clips']==2 and after['accepted_derived_clips']==4
    assert after['accepted_seconds']==before['accepted_seconds']
    assert after['currencies']==before['currencies']


def stream_inputs(w):
    x=inputs(w);x.pop('scales')
    x['variants']=[dict(scenario_id='Q08',parameters=dict(max_translation_px=3,seed=17)),
        dict(scenario_id='I04',parameters=dict(drop_every=6,seed=0))]
    return x


def pts(path):
    with av.open(str(path)) as video:return [float(f.pts*f.time_base) for f in video.decode(video=0)]


def test_paired_jitter_and_drop_preserve_provenance_and_missing_frame_evidence(w):
    x=stream_inputs(w);before=w.store.all('review');b=prepare(w,x)
    assert len(b['clip_ids'])==4 and prepare(w,x)['clip_ids']==b['clip_ids']
    assert w.store.all('review')==before and not w.store.all('attempt')
    assert {i['scenario_id'] for i in b['items']}=={'Q08','I04'}
    for item in b['items']:
        c=w.store.get('clip',item['clip_id']);parent=w.store.get('clip',c['parent_clip_id'])
        source_pts=pts(parent['path']);actual=pts(c['path'])
        if c['scenario_id']=='Q08':
            assert c['parameters']['seed']==17 and len(actual)==len(source_pts)
            assert max(abs(a-z) for a,z in zip(actual,source_pts))<1/90000
        else:
            missing=[i for i in range(len(source_pts)) if i>0 and i%6==0]
            expected=[t for i,t in enumerate(source_pts) if i not in missing]
            assert len(actual)==len(expected) and max(abs(a-z) for a,z in zip(actual,expected))<1/90000
            assert [d['frame_index'] for d in c['dropped_source_frames']]==missing
            assert c['technical']['gaps'] and c['observability_must_be_reviewed_again']
        assert c['physical_nir_simulation'] is False and c['observer_O'] is None and c['self_reported_KSS'] is None


def test_drop_review_cannot_join_label_over_missing_observation(w):
    x=stream_inputs(w);b=prepare(w,x)
    c=next(w.store.get('clip',cid) for cid in b['clip_ids'] if w.store.get('clip',cid)['scenario_id']=='I04')
    with pytest.raises(Invalid):
        review(w,c,decision='accepted_by_human',viewed=True,confirmed=True,observed_action='E01',
            evidence=[dict(frame_index=0,pts_ticks=0)],task_eligibility={'eyes':'eligible'},
            valid_intervals={'eyes':[dict(start=0,end=c['technical']['duration_s'])]})
    assert not any(r['clip_id']==c['id'] for r in w.store.all('review'))


def test_invalid_local_variant_cannot_become_paid_generation_or_partial_outputs(w):
    x=stream_inputs(w);count=len(w.store.all('clip'))
    for bad in [dict(scenario_id='M05',parameters={}),dict(scenario_id='Q08',parameters=dict(max_translation_px=90)),
                dict(scenario_id='I04',parameters=dict(drop_every=1))]:
        with pytest.raises(Invalid):prepare(w,dict(x,variants=[x['variants'][0],bad]))
    assert len(w.store.all('clip'))==count and not w.store.all('local_review_batch') and not w.store.all('attempt')


def test_missing_frame_warning_reaches_review_inbox_without_flow_or_fake_labels(w):
    x=stream_inputs(w);auto=Automation(w,driver=FixtureFlow(w),background=False)
    s=auto.local_comparison(x)
    assert len(s['decisions'])==4
    assert sum('không bù khung' in d['why'] for d in s['decisions'])==2
    assert sum('dịch ảnh ngẫu nhiên' in d['why'] for d in s['decisions'])==2
    assert len(w.store.all('review'))==2 and not w.store.all('attempt')


def test_local_batch_records_finished_human_reviews_without_sending_next_jobs(w):
    x=inputs(w);driver=FixtureFlow(w);auto=Automation(w,driver=driver,background=False)
    auto.local_comparison(x)
    b=w.store.get('local_review_batch',x['id'])
    for cid in b['clip_ids']:
        c=w.store.get('clip',cid)
        review(w,c,decision='accepted_by_human',viewed=True,confirmed=True,observed_action='E01',
            evidence=[dict(frame_index=0,pts_ticks=0)],task_eligibility={'eyes':'eligible'},
            valid_intervals={'eyes':[dict(start=0,end=2)]})
    auto.tick()
    assert auto.record()['mode']=='paused' and not auto.snapshot()['decisions']
    assert w.store.get('local_review_batch',x['id'])['status']=='reviewed'
    assert not driver.sends and not w.store.all('attempt')
