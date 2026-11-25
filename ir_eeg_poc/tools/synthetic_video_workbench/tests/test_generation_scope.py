"""The current eyes-first scope also covers old tasks and feedback comparisons."""
import pytest

from ir_eeg_poc.tools.synthetic_video_workbench.automation import Automation
from ir_eeg_poc.tools.synthetic_video_workbench.storage import Invalid, write
from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w


@pytest.mark.parametrize('scenario_id,comparison_target', [
    ('H06', None), ('H07', None), ('H08', None), ('H01', 'H07')])
def test_scope_blocks_existing_tasks_before_any_reservation(w, scenario_id, comparison_target):
    task=w.store.all('task')[0]
    task.update(scenario_id=scenario_id, comparison_target=comparison_target)
    task=w.store.put('task',task,task['version'])
    w.config['generation_scope']={'excluded_scenario_ids':['H06','H07','H08']}
    write(w.config_path,w.config)
    before_attempts=w.store.all('attempt')
    before_reviews=w.store.all('review')
    with pytest.raises(Invalid,match='13/11/2026'):
        w.reserve(task['id'],'mock_fixture',{})
    assert w.store.all('attempt')==before_attempts
    assert w.store.all('review')==before_reviews


def test_library_keeps_eye_pose_controls_and_skips_excluded_head_scenarios(w):
    w.config['generation_scope']={'excluded_scenario_ids':['H06','H07','H08']}
    write(w.config_path,w.config)
    auto=Automation(w,background=False)
    before=w.store.all('task')
    result=auto.plan_library()
    created=[w.store.get('task',tid) for tid in result['created']]
    assert not any(t['scenario_id'] in {'H06','H07','H08'} for t in created)
    assert any(t['scenario_id']=='H01' for t in created)
    assert all(w.store.get('task',t['id'])==t for t in before)
    task=dict(before[0],scenario_id='H03')
    assert not any('13/11/2026' in e for e in w.blockers(task))
