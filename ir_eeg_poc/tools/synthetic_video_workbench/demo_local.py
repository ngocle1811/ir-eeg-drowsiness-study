"""Chạy minh họa thật trên tệp cục bộ. Không gọi dịch vụ hay gán nhãn nội dung."""
import json
import shutil
import sys
from pathlib import Path

if __package__ in {None,''}:
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    __package__='ir_eeg_poc.tools.synthetic_video_workbench'

from .core import Workbench,PLAN,PROJECT,VERIFIED,csv_out
from .storage import sha,read,write,now,digest
from . import media


def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    w=Workbench.initialize()
    Path(__file__).with_name('latest_run.txt').write_text(str(w.root),'utf-8')
    old_paths=[VERIFIED/'verification.json',VERIFIED/'summary.json',VERIFIED/'label_inventory.csv',
               PROJECT/'plans/20261110_canh_bao_som/TASK_STATUS.csv',PROJECT/'outputs/flow_eye_review_20261107_run01/source.mp4']
    before={str(p):sha(p) for p in old_paths}
    imported=w.import_demo_sources()
    checks=[]
    refs=[]
    for item in read(PLAN/'reference_demo/manifest.json'):
        source=next(s for s in w.store.all('source') if s['path']==item['source_path'])
        r=w.extract(source['id'],item['decoded_frame_index'])
        from PIL import Image
        with Image.open(PLAN/item['file']) as existing,Image.open(r['path']) as actual:
            pixels_equal=existing.tobytes()==actual.tobytes()
        assert pixels_equal and r['pixel_hash']==item['pixel_hash']
        for key in ['pts_ticks','time_base','presentation_seconds','source_seconds','time_map_version']:
            assert r[key]==item[key],key
        checks.append(dict(check='DROZY decoded PNG and clock map',source_id=source['id'],frame=r['decoded_frame_index'],
                           presentation_seconds=r['presentation_seconds'],source_seconds=r['source_seconds'],pixels_equal=True,status='pass'))
        refs.append(r)
    profile=w.profile(dict(name='DROZY · hồ sơ minh họa cục bộ',reference_ids=[r['id'] for r in refs],
                           description='DROZY laboratory scene; measured 512 x 424 source frames. Keep actual face scale and existing dark background. Camera/lens physical parameters unknown.'))
    task=w.build_prompt('A-E01-text_only-r1',profile['id'],[],method='text_only')
    prior=PROJECT/'outputs/flow_eye_review_20261107_run01/source.mp4'
    w.add_root(prior.parent)
    clip=w.import_clip(dict(path=str(prior),origin='local_import_unverified'))
    note='Ghi chú minh họa kiểm lưu tiếng Việt: chưa đánh giá nội dung video; chưa xác nhận mắt, miệng hay đầu.'
    saved=w.save_review(dict(clip_id=clip['id'],version=0,note=note,reviewer_type='machine',reviewer_id='software_smoke_test_not_visual_review',
                             decision='needs_review',viewed=False,confirmed=False))
    reopened=Workbench(w.root)
    assert reopened.store.get('review',clip['id'])['note']==note
    checks.append(dict(check='Existing local video decode, Unicode note save/reopen',clip_id=clip['id'],
                       decoded_frames=clip['technical']['decoded_frames'],duration_s=clip['technical']['duration_s'],
                       new_generation=False,status='pass'))
    exported=w.export();assert exported['dataset_rows']==0
    checks.append(dict(check='No unreviewed or historical demonstration clip exported for training',dataset_rows=0,status='pass'))
    after={str(p):sha(p) for p in old_paths}
    assert before==after
    write(w.root/'preservation_check.json',dict(before=before,after=after,unchanged=True,training_ready_changed=False))
    csv_out(w.root/'QUEUE_PILOT_20.csv',w.store.all('task'))
    csv_out(w.root/'legacy_240_decisions.csv',w.store.all('legacy_decision'))
    write(w.root/'local_verification.json',dict(run_id=w.config['run_id'],at=now(),status='pass',checks=checks,
          external_generation=False,local_decode_only=True,export_directory=exported['path']))
    print(json.dumps(dict(run=str(w.root),clip_id=clip['id'],checks=len(checks),export=exported['path'],
                         generation_calls=0,credits_spent=0,api_usd_spent=0),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
