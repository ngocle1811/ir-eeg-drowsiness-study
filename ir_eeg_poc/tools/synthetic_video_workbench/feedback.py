"""Small, traceable comparison after human realism feedback; never rewrites paid jobs."""
import re
from .storage import require, sha, now, digest
from .core import ACTIVE


def create_pair(w, x):
    key = x['id']
    method=x.get('method','image_reference')
    require(method in {'image_reference','text_only'},'Sai phương pháp cho cặp thử.')
    slot=x.get('reference_slot','REF_A')
    require(slot in ({'REF_A','REF_B'} if method=='image_reference' else {'TEXT_C','TEXT_D'}), 'Sai nhóm cảnh/nhân vật cho cặp thử.')
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,48}', key), 'Mã lượt sửa không hợp lệ.')
    previous = next((f for f in w.store.all('realism_feedback') if f['id'] == key), None)
    if previous:
        require(previous['input_hash'] == digest(x), 'Mã lượt sửa đã có nội dung khác; tạo mã mới.')
        return previous
    require(not any(a['state'] in ACTIVE for a in w.store.all('attempt')), 'Chờ đối soát video đang chạy trước khi sửa lô.')
    require(x.get('note','').strip() and x.get('reason','').strip(), 'Cần nhận xét gốc và lý do sửa.')
    require(x.get('clip_ids'), 'Cần liên kết video đã được góp ý.')
    for cid in x['clip_ids']:
        w.store.get('clip', cid)
        require(any(r['clip_id'] == cid and r['reviewer_type'] == 'human' for r in w.store.all('review')), 'Video góp ý cần nhận xét người thật đã lưu.')
    evidence = w.allowed(x['evidence_path'])
    require(sha(evidence) == x['evidence_sha256'], 'Bằng chứng tham khảo đã đổi.')
    motion_ids = list(x['motion_source_ids'])
    require(motion_ids, 'Cần nguồn chuỗi thật đã đối chiếu.')
    w.check_sources(motion_ids)
    p = w.store.get('profile', x['profile_id'])
    w.check_sources(p['source_ids'])
    refs=[]
    if method=='image_reference':
        reference = w.store.get('reference', x['reference_id'])
        require(reference['reference_role'] == 'scene_style' and w.reference_ready(reference), 'Cần ảnh cảnh đã chọn hợp lệ.')
        require(reference['upload_permission'] == 'approved', 'Ảnh cảnh cần quyền tải đã có.')
        require(reference['source_id'] in p['source_ids'], 'Ảnh cảnh phải cùng hồ sơ.')
        refs=[reference['id']]
    else:
        require(not x.get('reference_id'),'Cặp chỉ chữ không được gắn ảnh.')
        require(p.get('requested_persona_id') and p.get('identity_consistency')=='unverified',
            'Cần mô tả nhân vật hư cấu; không coi mã nhân vật là danh tính đã kiểm.')
    ids = []
    # Only two jobs per revision. Expansion still requires the original A/B gates.
    for slot, title, action in [
        ('control', 'Đối chứng: mắt mở và chớp tự nhiên', x['control_action']),
        ('candidate', 'Thử sửa: mí hạ không đều, vẻ lờ đờ nhẹ', x['candidate_action'])]:
        require(action.strip(), 'Thiếu mô tả hành động của cặp thử.')
        sid = key + '_' + slot
        if sid not in w.scenarios:
            scenario = dict(id=sid, scenario_id=sid, title_vi=title, group='Thử độ tự nhiên',
                route='generate_after_reference', action_prompt_en=action,
                review_rule_vi='Ghi điều nhìn thấy và cảm giác tự nhiên riêng; không gán O/KSS.',
                motion_source_ids=motion_ids, feedback_id=key)
            w.store.put('scenario', scenario, 0)
            w.scenarios[sid] = scenario
        tid = 'R-' + key + '-' + slot
        existing = next((t for t in w.store.all('task') if t['id'] == tid), None)
        if not existing:
            t = w.new_task(dict(id=tid, scenario_id=sid, campaign_id=key,
                reference_slot=x.get('reference_slot','REF_A'), method=method))
            t.update(stage='R_feedback', feedback_id=key, comparison_role=slot,
                     motion_source_ids=motion_ids, realism_review_required=True)
            if method=='text_only':
                t.update(requested_persona_id=p['requested_persona_id'],identity_consistency='unverified')
            w.store.put('task', t, t['version'])
            w.build_prompt(tid, p['id'], refs, method)
        ids.append(tid)
    record = dict(id=key, input_hash=digest(x), note=x['note'], reason=x['reason'],
        author_type=x.get('author_type','user_chat_feedback'), clip_ids=x['clip_ids'], task_ids=ids,
        evidence_path=str(evidence), evidence_sha256=x['evidence_sha256'],
        motion_source_ids=motion_ids, at=now(), observer_O=None, self_reported_KSS=None,
        method=method,reference_slot=x.get('reference_slot','REF_A'),
        human_review_overwritten=False, new_real_source_upload=False)
    return w.store.put('realism_feedback', record, 0)


def create_followup(w, x):
    """Repeat an actually reviewed natural pair on two lawful scenes, at most four jobs."""
    key=x['id']
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,44}',key),'Mã lô tiếp không hợp lệ.')
    previous=next((f for f in w.store.all('realism_followup') if f['id']==key),None)
    if previous:
        require(previous['input_hash']==digest(x),'Lô tiếp đã có nội dung khác; không ghi đè lịch sử.')
        return previous
    require(not any(a['state'] in ACTIVE for a in w.store.all('attempt')),'Còn video đang chạy; không tạo lô tiếp trùng.')
    parent=w.store.get('realism_feedback',x['parent_feedback_id'])
    parent_tasks=[w.store.get('task',tid) for tid in parent['task_ids']]
    require(len(parent_tasks)==2 and {t.get('comparison_role') for t in parent_tasks}=={'control','candidate'},'Nguồn tiếp tục phải là một cặp đối chứng và ứng viên.')
    parent_reviews=[]
    for t in parent_tasks:
        clips=w.task_clips(t['id'])
        require(len(clips)==1,'Cặp trước chưa có đúng một đầu ra mỗi yêu cầu.')
        r=next((r for r in w.store.all('review') if r['clip_id']==clips[0]['id']),None)
        require(r and r['reviewer_type']=='human' and r['decision'] in {'accepted_by_human','partial_accept'} and
            r['viewed'] and r['confirmed'] and r.get('appearance_realism')=='natural' and not r.get('severe_artifacts'),
            'Chỉ tiếp tục sau khi người thật đã xem, xác nhận và đánh giá cả cặp tự nhiên.')
        parent_reviews.append(r)
    groups=x.get('groups',[])
    require(len(groups)==2 and {g['reference_slot'] for g in groups}=={'REF_A','REF_B'},'Lô lặp gồm đúng hai cảnh A/B, mỗi cảnh một cặp.')
    require(len({g['reference_id'] for g in groups})==2,'Hai cảnh cần hai ảnh khác nhau.')
    # Validate every group before creating any tasks; do not propagate upload rights to real videos.
    for g in groups:
        p=w.store.get('profile',g['profile_id']);r=w.store.get('reference',g['reference_id'])
        w.check_sources(p['source_ids']+[r['source_id']]+parent['motion_source_ids'])
        require(r['source_id'] in p['source_ids'] and r['reference_role']=='scene_style' and w.reference_ready(r)
            and r['upload_permission']=='approved' and sha(r['path'])==r['png_sha256'],'Cảnh tiếp theo chưa đủ ảnh/hồ sơ/quyền hợp lệ.')
    actions={t['comparison_role']:w.scenarios[t['scenario_id']]['action_prompt_en'] for t in parent_tasks}
    pairs=[]
    for g in groups:
        pair_input=dict(id=key+'_'+g['reference_slot'][-1],
            clip_ids=[r['clip_id'] for r in parent_reviews],
            note='\n'.join(r['note'] for r in parent_reviews),
            reason='Lặp lại nguyên hướng mô tả đã được người dùng đánh giá tự nhiên trên hai cảnh; chưa mở rộng tình huống hoặc gán O/KSS.',
            author_type='codex_followup_from_saved_human_reviews',
            evidence_path=parent['evidence_path'],evidence_sha256=parent['evidence_sha256'],
            motion_source_ids=parent['motion_source_ids'],**g,
            control_action=actions['control'],candidate_action=actions['candidate'])
        pairs.append(create_pair(w,pair_input))
    record=dict(id=key,input_hash=digest(x),parent_feedback_id=parent['id'],
        feedback_ids=[f['id'] for f in pairs],task_ids=[tid for f in pairs for tid in f['task_ids']],
        groups=groups,parent_review_snapshots=parent_reviews,at=now(),
        reason='Check repeatability of the human-reviewed direction on two scenes.',
        author_type='codex_assisted',human_method_winner_inferred=False,
        original_A_B_gates_unchanged=True,observer_O=None,self_reported_KSS=None)
    return w.store.put('realism_followup',record,0)
