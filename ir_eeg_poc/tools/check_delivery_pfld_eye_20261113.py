"""Audit delivered files, exact frame joins, live additive changes and UI."""
import json
import shutil
import sqlite3
import urllib.request

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from .run_pfld_eye_20261113 import OUT, ROOT, csvread
from .synthetic_video_workbench.storage import read,write,sha,now,require
from .synthetic_video_workbench.comparison import pipeline_digest
from .synthetic_video_workbench.core import csv_out


def main():
    checks=[]
    def check(name,condition):
        checks.append(dict(name=name,passed=bool(condition)))
        require(condition,name)
    required=['inventory.json','model_manifest.json','reference_manifest.json','preprocessing_contract.json','experiment_contract.json','sample_manifest.csv',
              'technical_check.json','technical_results.json','technical_variants.json','frame_results.json','frame_results.csv','shared_face_detections.json',
              'KET_QUA.md','XEM_KET_QUA.html','HUONG_DAN_CHAY.md','DE_XUAT_BO_SUNG_DU_LIEU.md','CAN_PHONG_DOI_CHIEU.md','stage_status.json',
              'verification.json','frontend_verification.json','metrics_historical_pairs.csv','metrics_segments.csv','error_cases.csv','next_review_queue.csv',
              'runtime.csv','runtime_environment.json','crop_sensitivity.json','preview_manifest.json','plan_update.json','live_application.json','live_before_apply.sqlite3']
    check('required_files_present',all((OUT/name).is_file() for name in required))
    contract=read(OUT/'experiment_contract.json')
    check('frozen_manifest_preserved',sha(OUT/'sample_manifest.csv')==contract['sample_manifest_sha256'])
    check('original_model_unchanged',sha('D:/pfld.onnx')==sha(OUT/'models/pfld.onnx')==read(OUT/'model_manifest.json')['pfld']['sha256'])
    rows=read(OUT/'frame_results.json')
    frozen=csvread(OUT/'sample_manifest.csv')
    check('every_frozen_frame_kept',[(r['source_id'],r['frame_index']) for r in rows]==[(r['source_id'],int(r['frame_index'])) for r in frozen])
    check('both_timing_coordinates_match_manifest',all(abs(r['capture_seconds']-float(m['capture_seconds']))<1e-9 and abs(r['source_seconds']-float(m['source_seconds']))<1e-9 and r['pts_ticks']==int(m['pts_ticks']) for r,m in zip(rows,frozen)))
    check('no_stale_results_or_invented_point_confidence',all(r['result_age_seconds']==0 and r['inference_capture_seconds']==r['capture_seconds'] and r['landmark_confidence'] is None for r in rows))
    for r in rows:
        if r['raw_points']:
            expected=np.array(r['raw_points'])*r['preprocessing']['size']+np.array(r['preprocessing']['square_xyxy'][:2])
            require(np.allclose(expected,r['points'],atol=1e-8),'Phép đổi điểm về nguồn sai.')
        images=[OUT/r['source_image']]+[image['path'] for image in r['input_images']]
        if r['face_input']:images.append(OUT/r['face_input'])
        for image in images:
            with Image.open(image) as im:im.verify()
    check('all_delivered_images_decode_and_inverse_points_match',True)
    check('held_out_person_excluded',not any(r['subject_id']=='1' for r in rows if r['dataset']=='DROZY'))
    check('no_new_human_labels',read(OUT/'summary.json')['new_human_labels']==0)
    check('three_proposals_only',len(read(OUT/'generation_needs.json'))==3 and all(r['status']=='proposal_only' for r in read(OUT/'generation_needs.json')))
    for path,value in read(OUT/'protected_sources.json').items():check('protected_'+str(path).split('\\')[-1],sha(path)==value)
    application=read(OUT/'live_application.json')
    live=read(OUT/'inventory.json')['live_run']
    with sqlite3.connect(str(OUT/'live_before_apply.sqlite3')) as before, sqlite3.connect('file:'+live.replace('\\','/')+'/workbench.sqlite3?mode=ro',uri=True) as after:
        baseline={(k,i):b for k,i,b in before.execute('SELECT kind,id,body FROM records')}
        current={(k,i):b for k,i,b in after.execute('SELECT kind,id,body FROM records')}
        check('all_previous_live_records_byte_identical',all(current.get(key)==body for key,body in baseline.items()))
        old_history=before.execute('SELECT * FROM history ORDER BY seq').fetchall()
        history=after.execute('SELECT * FROM history ORDER BY seq').fetchall()
        check('all_previous_history_preserved',history[:len(old_history)]==old_history)
        additions=set(current)-set(baseline)
        check('exactly_authorized_additions',additions=={tuple(item) for item in application['inserted']} and len(additions)==14)
        pipelines=[json.loads(body) for (kind,_),body in current.items() if kind=='pipeline']
        check('pipeline_ids_stable_after_asset_copy',all(p['id']=='pipeline_'+pipeline_digest(p['spec'])[:24] for p in pipelines))
    detail=json.load(urllib.request.urlopen('http://127.0.0.1:8768/api/comparison/detail/clip_bc6d4e3a8bde'))
    new_ids=set(read(OUT/'integration.json')['pipeline_ids'])
    new=[e for e in detail['extractions'] if e['pipeline_id'] in new_ids]
    check('live_server_serves_both_new_branches',len(new)==2)
    check('live_branch_frame_and_face_cache_identical',[(r['frame_index'],r['capture_seconds'],r['shared_detection_id']) for r in new[0]['frames']]==[(r['frame_index'],r['capture_seconds'],r['shared_detection_id']) for r in new[1]['frames']])
    check('live_reference_unverified_esp',all(r['equivalence_status']=='unverified_esp' for r in detail['rows'] if r['pipeline_id'] in new_ids))
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport=dict(width=1440,height=1000))
        page.goto('http://127.0.0.1:8768/comparison?clip=clip_bc6d4e3a8bde&frame=96')
        page.wait_for_selector('#clip-detail:not([hidden])')
        page.wait_for_function("document.querySelector('#source-video').readyState>=2")
        check('live_source_first',page.locator('#branch-detail').is_hidden())
        page.locator('#show-branches').click()
        page.wait_for_function("Array.from(document.querySelectorAll('#branch-detail img')).every(i=>i.complete && i.naturalWidth>0)")
        check('live_real_assets_load',page.locator('#branch-detail img').count()>=15)
        page.screenshot(path=str(OUT/'live_comparison.png'),full_page=True)
        browser.close()
    check('software_verification_passed',read(OUT/'verification.json')['passed'] and read(OUT/'verification.json')['pytest_tests']==158 and read(OUT/'frontend_verification.json')['passed'])
    status=read(OUT/'stage_status.json')
    check('all_six_stages_recorded',set(status['phases'])==set('ABCDEF'))
    csv_out(OUT/'stage_status.csv',[dict(stage=k,**v) for k,v in status['phases'].items()])
    code=['run_pfld_eye_20261113.py','report_pfld_eye_20261113.py','verify_pfld_eye_20261113.py','check_delivery_pfld_eye_20261113.py','update_pfld_plans_20261113.py',
          'synthetic_video_workbench/comparison.py','synthetic_video_workbench/pfld_reference.py','synthetic_video_workbench/static/comparison.js',
          'synthetic_video_workbench/templates/comparison.html','synthetic_video_workbench/tests/test_pfld_reference.py','build_early_warning_plans_20261110.py']
    for relative in code:
        dest=OUT/'delivered_code'/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'tools'/relative,dest)
    write(OUT/'delivered_code_manifest.json',dict(at=now(),role='delivered reproducible implementation after verification',files={relative:sha(ROOT/'tools'/relative) for relative in code}))
    report=OUT/'KET_QUA.md'
    text=report.read_text('utf-8')
    text=text.replace('31 phép kiểm giao diện',str(read(OUT/'verification.json')['frontend_checks'])+' phép kiểm giao diện')
    if '## Kết quả kiểm và áp dụng cuối lượt' not in text:
        text+='''

## Kết quả kiểm và áp dụng cuối lượt

Đã đạt 158 phép kiểm mã nguồn và 31 phép kiểm giao diện. Đây là kiểm chức năng phần mềm, chất lượng mô hình được báo bằng mẫu số riêng ở trên. Trang đang phục vụ tại http://127.0.0.1:8768/comparison bằng chế độ chỉ duyệt. Đã thêm hai cấu hình cùng 12 kết quả trích vào kho đang dùng sau sao lưu. 49 clip, 40 nhận xét, hai xác nhận vùng cắt và toàn bộ bản ghi/lịch sử có trước giữ nguyên theo đối chiếu trực tiếp với bản sao lưu. [Kiểm bàn giao](delivery_verification.json), [nguồn mã bàn giao](delivered_code_manifest.json).
'''
    report.write_text(text,'utf-8')
    new_plan=ROOT/'plans/20261113_pfld_va_mat/KE_HOACH_GIAO_CODEX.md'
    if not (OUT/'before_plans/KE_HOACH_GIAO_CODEX_20261113.md').exists():shutil.copy2(new_plan,OUT/'before_plans/KE_HOACH_GIAO_CODEX_20261113.md')
    text=new_plan.read_text('utf-8')
    if '## 12. Tiến độ thực hiện ngày 13/11/2026' not in text:
        text+='''

## 12. Tiến độ thực hiện ngày 13/11/2026

Đã hoàn tất phần triển khai A–F theo phạm vi khảo sát với dữ liệu sẵn có. Xem [báo cáo và giới hạn](../../outputs/pfld_eye_20261113_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/pfld_eye_20261113_run01/stage_status.csv) và [trang đối chiếu](../../outputs/pfld_eye_20261113_run01/XEM_KET_QUA.html). PFLD đã nhận và chạy tham khảo trên máy tính. Phần cần duyệt nhãn, ngưỡng chưa có căn cứ và đối chiếu ESP được ghi rõ. Kết quả kiểm phần mềm và giao diện được lưu cùng lượt, có sao lưu trước áp dụng.
'''
        new_plan.write_text(text,'utf-8')
    write(OUT/'delivery_verification.json',dict(at=now(),passed=all(r['passed'] for r in checks),checks=checks,server='http://127.0.0.1:8768/comparison',
        original_records_unchanged=len(baseline),original_history_rows_preserved=len(old_history),added_records=len(additions),human_research_labels_added=0,provider_calls=0))
    print(json.dumps(read(OUT/'delivery_verification.json'),ensure_ascii=False))


if __name__=='__main__':main()
