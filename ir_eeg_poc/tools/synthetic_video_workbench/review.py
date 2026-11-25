"""Gói nhận xét hai bước: quan sát mù trước, so prompt sau. Không upload ngầm."""
from .storage import ident,write,require,sha,now
from . import media

CRITERIA = {
    'language':'vi',
    'instructions':[
        'Quan sát nội dung trước; không suy hành động từ tên tệp hay prompt.',
        'Ảnh 1 fps chỉ đánh giá bố cục; không xác nhận chớp 0,2 giây. Để unknown nếu chưa rà đủ khung quanh sự kiện.',
        'Tách mắt trái/phải khi xác minh được bên; không thấy không có nghĩa nhắm.',
        'Ghi mốc frame_index/pts_ticks, visibility, artifacts, uncertainty, khoảng hợp lệ từng bộ phận.',
        'Không suy O, KSS, góc vật lý hoặc nguyên nhân buồn ngủ. Không tự gán human-reviewed.'
    ],
    'schema':{'proposed_observed_action':'scenario ID or unknown','observations':{'eye_left':'unknown','eye_right':'unknown','mouth':'unknown','head':'unknown',
              'eye_left_visibility':'unknown','eye_right_visibility':'unknown','mouth_visibility':'unknown','head_visibility':'unknown'},
              'evidence':[{'frame_index':0,'pts_ticks':0}], 'task_eligibility':{'eyes':'unknown','mouth':'unknown','head':'unknown','quality':'unknown'},
              'valid_intervals':{},'artifacts':[],'uncertainty':'unknown','note':'','decision':'proposed_useful'}
}


def create_pack(w,clip_id):
    c=w.store.get('clip',clip_id)
    out=w.root/'review_packs'/ident('review_pack');out.mkdir(parents=True)
    frames=[]
    for image,entry in media.sparse_candidates(c['path'],None,0,min(c['technical']['duration_s'],12),1,12):
        name=f'frame_{entry["decoded_frame_index"]}.png';image.save(out/name)
        frames.append(dict(file=name,sha256=sha(out/name),**entry))
    write(out/'01_OBSERVE_FIRST.json',dict(clip_id=clip_id,clip_sha256=c['sha256'],video_path=c['path'],criteria=CRITERIA,
          temporal_resolution_s=c['technical']['temporal_resolution_s'],frames=frames,
          instruction='Đọc chuỗi video đầy đủ quanh sự kiện trước khi đề xuất thời gian. Gói chưa được gửi ra dịch vụ.'))
    t=w.store.get('task',c['task_id']) if c['task_id'] else None
    write(out/'02_COMPARE_AFTER_OBSERVATION.json',dict(requested_action=t['scenario_id'] if t else None,
          prompt=t['prompt'] if t else None,compare_only_after_observation=True))
    return dict(path=str(out),clip_id=clip_id,uploaded=False)


def import_proposal(w,x):
    c=w.store.get('clip',x['clip_id'])
    require(x['clip_sha256']==c['sha256'],'Đề xuất không khớp video.')
    proposal=x['proposal']
    proposal.update(id=ident('proposal'),clip_id=c['id'],clip_sha256=c['sha256'],reviewer_type='codex_assisted',
                    reviewer_id=x['reviewer_id'],label_origin='synthetic_machine_proposal',created_at=now(),
                    observer_O=None,self_reported_KSS=None,human_confirmed=False)
    for e in proposal.get('evidence',[]):
        _,entry=media.frame_at(c['path'],int(e['frame_index']))
        require('pts_ticks' not in e or e['pts_ticks']==entry['pts_ticks'],'PTS bằng chứng không khớp.')
        e.update(entry)
    return w.store.put('proposal',proposal,0)
