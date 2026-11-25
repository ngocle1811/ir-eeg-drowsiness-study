"""Final delivery checks and conservative binding of two historical approvals."""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

from .compare_streams_20261112 import ROOT,OUT,RECEIPT,csvread
from .synthetic_video_workbench.core import Workbench
from .synthetic_video_workbench.comparison import Comparison,frame_digest
from .synthetic_video_workbench.storage import read,write,sha,digest,require,now


def main():
    live=Path(read(OUT/'inventory.json')['live_run'])
    checks=[]
    def check(name,value):
        checks.append(dict(name=name,passed=bool(value)))
        require(value,name)
    receipts={r['source_clip_id']:r for r in read(RECEIPT/'crop_review_registry.json')['records']}
    w=Workbench(live)
    backup=OUT/'live_before_scope_binding.sqlite3'
    if not backup.exists():w.store.backup(backup)
    protected=('clip','review','attempt','task','batch','reference','source','authorization','decision')
    before={k:digest(w.store.all(k)) for k in protected}
    bindings=[]
    for root in (OUT/'workbench_snapshot',live):
        store=Workbench(root).store
        with store.connect(True) as db:
            for r in store.all('input_review',db):
                if r.get('extraction_versions'):continue
                receipt=receipts[r['clip_id']]
                require(r['clip_sha256']==receipt['source_sha256'] and r['scope']['frame_indices']==receipt['sampled_frame_indices'] and r['note']==receipt['original_note'], 'Không tự sửa xác nhận đã thay đổi.')
                require(r['provenance']['sha256']==sha(RECEIPT/'crop_review_registry.json'),'Nguồn xác nhận đổi.')
                extracts=[e for e in store.all('extraction',db) if e['clip_id']==r['clip_id'] and e['pipeline_id']==r['pipeline_id']]
                r['extraction_versions']=[dict(id=e['id'],frames_sha256=frame_digest(e['frames'])) for e in extracts]
                store.put('input_review',r,r['version'],db)
                bindings.append(dict(root=str(root),review_id=r['id'],frames=receipt['sampled_frame_indices']))
    check('old_clip_review_queue_source_records_unchanged',before=={k:digest(w.store.all(k)) for k in protected})
    check('no_new_human_content_annotations_in_live_run',not w.store.all('content_annotation'))
    check('exactly_two_historical_crop_approvals',len(w.store.all('input_review'))==2)
    check('both_approvals_bound_to_exact_outputs',all(r.get('extraction_versions') for r in w.store.all('input_review')))
    rows=Comparison(w).manifest()
    check('all_clip_branch_rows_preserved',len(rows)==98 and len({r['clip_id'] for r in rows})==49)
    check('missing_phong_branch_retained',sum(r['branch']=='coordinates' and not r['extraction_ids'] for r in rows)==49)
    check('no_unsupported_eye_training_or_forecast_claim',not any(r['readiness']['eye_training'] or r['readiness']['forecast_evaluation'] for r in rows))
    for path,value in read(OUT/'protected_sources.json').items():
        if Path(path).name!='TASK_STATUS.csv':check('preserved_'+Path(path).name,sha(path)==value)
    plan=ROOT/'plans/20261110_canh_bao_som'
    page=(plan/'XEM_KE_HOACH.html').read_text('utf-8')
    prompt_json=re.search(r'<script id="prompt-data" type="application/json">(.*?)</script>',page,re.S).group(1)
    prompt_data=json.loads(prompt_json)
    check('all_240_prompts_and_links_preserved',prompt_data==csvread(plan/'GENERATION_QUEUE_240.csv') and len(prompt_data)==240)
    check('html_has_current_status_and_update_date','two_stream_20261112_run01' in page and 'Cập nhật' in page)
    check('no_obsolete_all_tasks_not_started_claim','Mọi nhiệm vụ đang' not in page)
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True)
        tab=browser.new_page(viewport=dict(width=1365,height=1000))
        check('live_review_route_ok',tab.goto('http://127.0.0.1:8767/comparison').ok)
        tab.wait_for_function("document.querySelectorAll('#clip-list button').length===49")
        tab.get_by_role('button',name='clip_bc6d4e3a8bde',exact=False).click()
        tab.wait_for_function("document.querySelector('#clip-title').textContent==='clip_bc6d4e3a8bde'")
        tab.locator('#show-branches').click()
        tab.wait_for_function("Array.from(document.querySelectorAll('#branch-detail img')).every(i=>i.complete && i.naturalWidth>0)")
        check('live_source_crop_and_overlay_assets_load',tab.locator('#branch-detail img').count()>=12)
        tab.screenshot(path=str(OUT/'live_comparison.png'),full_page=True)
        tab.goto((plan/'XEM_KE_HOACH.html').as_uri())
        check('plan_opens_with_240_prompts',tab.locator('#promptText').input_value()==prompt_data[0]['prompt'])
        tab.screenshot(path=str(OUT/'updated_plan.png'),full_page=True)
        browser.close()
    write(OUT/'comparison_manifest.json',rows)
    # Current summaries point at the additive live application and its backup.
    summary=OUT/'KET_QUA.md'
    text=summary.read_text('utf-8').split('\n\n## Đã áp dụng vào lượt đang dùng')[0]
    frontend=read(OUT/'frontend_verification.json')
    count=lambda file:sum(int(s.get('tests',0)) for s in ET.parse(OUT/file).getroot().iter('testsuite'))
    text=re.sub(r'kiểm phần so sánh sau thay đổi cuối: \*\*\d+ đạt\*\*',f"kiểm phần so sánh sau thay đổi cuối: **{count('pytest_comparison_final.xml')} đạt**",text)
    text=re.sub(r'giao diện Chrome: \*\*\d+ đạt\*\*',f"giao diện Chrome: **{len(frontend['assertions'])} đạt**",text)
    text+='\n\n## Đã áp dụng vào lượt đang dùng\n\n`live_application.json` ghi việc thêm 1 cấu hình, 2 kết quả trích và chuyển đúng 2 xác nhận cũ. Ảnh đầu vào được sao chép có kiểm hash vào lượt hiện tại. Xác nhận còn gắn dấu nhận diện nội dung đầu ra để lần trích đổi dữ liệu không tự kế thừa. Giữ nguyên clip, nhận xét, nguồn, quyền, chi phí và hàng đợi. Các bản sao SQLite trước áp dụng nằm tại `live_before_apply_*.sqlite3` và `live_before_scope_binding.sqlite3`. `delivery_verification.json` kiểm lại kho và trang đang chạy. Máy chủ chỉ duyệt đang phục vụ tại http://127.0.0.1:8767/comparison; không khởi động tiến trình sinh.\n'
    summary.write_text(text,'utf-8')
    report=OUT/'XEM_KET_QUA.html'
    original=report.read_text('utf-8');style=original[:original.index('</style>')+8]
    report.write_text(style+MarkdownIt('commonmark').enable('table').render(text)+'</html>','utf-8')
    verification=read(OUT/'verification.json')
    verification.update(focused_tests=count('pytest_comparison_final.xml'),post_change_workbench_tests=count('pytest_final_changes.xml'),frontend_checks=len(frontend['assertions']),delivery_checks=len(checks),delivery_passed=True)
    verification['historical_sources_preserved']=all(sha(path)==value for path,value in read(OUT/'protected_sources.json').items() if Path(path).name!='TASK_STATUS.csv')
    verification['intentional_plan_updates']=['TASK_STATUS.csv']
    write(OUT/'verification.json',verification)
    write(OUT/'delivery_verification.json',dict(at=now(),passed=True,checks=checks,scope_bindings=bindings,live_server='http://127.0.0.1:8767/comparison',read_only_browser_checks=True,provider_calls=0))
    print(json.dumps(dict(passed=True,checks=len(checks),server='http://127.0.0.1:8767/comparison')))


if __name__=='__main__':main()
