"""Build descriptive metrics and a source-first, frame-synchronous local report."""
import html
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .run_pfld_eye_20261113 import OUT, ROOT, PREVIOUS, OLD, RECEIPT, csvread, stage
from .synthetic_video_workbench.storage import read, write, sha, now, require
from .synthetic_video_workbench.core import csv_out, Workbench


def metrics(rows,dimension='all',category='all'):
    labelled=[r for r in rows if r['label'] in {'open','closed'}]
    opened=[r for r in labelled if r['label']=='open']
    closed=[r for r in labelled if r['label']=='closed']
    valid=lambda r:r['image_status']=='ok' and r['pair_closed_score'] is not None
    return dict(dimension=dimension,category=category,total_frames=len(rows),labelled_pairs=len(labelled),
        open_total=len(opened),closed_total=len(closed),closed_correct=sum(valid(r) and r['image_candidate_state']=='closed' for r in closed),
        open_false_alarm=sum(valid(r) and r['image_candidate_state']=='closed' for r in opened),
        closed_missing=sum(not valid(r) for r in closed),open_missing=sum(not valid(r) for r in opened),
        image_missing=sum(r['image_status']!='ok' for r in rows),pfld_raw_missing=sum(r['coordinates_status']!='ok' for r in rows),
        pfld_binary_unknown=len(labelled),visibility_unknown=sum(r['visibility']=='unknown' for r in rows),
        note='fixed historical A ensemble on YuNet crops; reused development labels; PFLD EAR has no classification threshold')


def main():
    rows=read(OUT/'frame_results.json')
    sources=read(OUT/'sources.json')
    segments=read(OUT/'selected_segments.json')['segments']
    historical=[r for r in rows if r['historical_pair']]
    overall=metrics(historical)
    tables=[overall]
    for dim in ('dataset','subject_id','source_id','human_pose','human_glasses','source_component'):
        values=sorted({str(r.get(dim,'unknown')) for r in historical})
        tables.extend(metrics([r for r in historical if str(r.get(dim,'unknown'))==value],dim,value) for value in values)
    csv_out(OUT/'metrics_historical_pairs.csv',tables)
    ear_tables=[]
    for state in ('open','closed'):
        group=[r for r in historical if r['label']==state]
        values=[max(r['eye_ratios']) for r in group if r['coordinates_status']=='ok' and r['eye_ratios'] and all(v is not None for v in r['eye_ratios'])]
        ear_tables.append(dict(pair_label=state,labelled_total=len(group),available=len(values),missing=len(group)-len(values),
            max_group_EAR_min=min(values) if values else None,max_group_EAR_median=float(np.median(values)) if values else None,max_group_EAR_max=max(values) if values else None,
            unit='maximum of two index-group EAR ratios, descriptive only, no threshold search'))
    csv_out(OUT/'ear_descriptive.csv',ear_tables)
    coverage=[]
    for sid,source in sources.items():
        subset=[r for r in rows if r['source_id']==sid]
        coverage.append(dict(source_id=sid,dataset=source['dataset'],subject_id=source['subject_id'],source_component=source['source_component'],
            **{k:v for k,v in metrics(subset).items() if k not in {'dimension','category'}}))
    csv_out(OUT/'coverage_by_source.csv',coverage)
    segment_stats=[]
    for segment in segments:
        subset=[r for r in rows if segment['id'] in r['segment_ids']]
        visible_seconds=0.
        image_input_seconds=0.
        pfld_input_seconds=0.
        gap_seconds=0.
        observed_support=0.
        for current,nxt in zip(subset,subset[1:]):
            delta=nxt['source_seconds']-current['source_seconds']
            support=min(delta,current['source_interval_median'])
            observed_support+=support
            gap_seconds+=max(0,delta-support)
            visible_seconds+=support*(current['visibility']=='visible')
            image_input_seconds+=support*(current['image_status']=='ok')
            pfld_input_seconds+=support*(current['coordinates_status']=='ok')
        segment_stats.append(dict(segment,frames=len(subset),historical_frame_labels=sum(r['historical_pair'] for r in subset),
            explicit_pair_labels=sum(r['label'] is not None for r in subset),source_observed_span=subset[-1]['source_seconds']-subset[0]['source_seconds'],
            internal_observed_support_seconds=observed_support,internal_missing_support_seconds=gap_seconds,
            image_input_support_seconds=image_input_seconds,pfld_input_support_seconds=pfld_input_seconds,human_visible_support_seconds=visible_seconds,
            timing_limit='last frame support excluded; real support capped at median interval; internal gaps retained; technical input coverage differs from semantic visibility',
            **{k:v for k,v in metrics(subset).items() if k not in {'dimension','category','total_frames'}}))
    csv_out(OUT/'metrics_segments.csv',segment_stats)
    event_rows=[r for r in rows if r['label_scope']=='confirmed_positive_pair_event_machine_bounds']
    event_stats=metrics(event_rows,'positive_event','S04:eye_closed:4206:4227')
    write(OUT/'event_summary.json',dict(positive_labelled_frames=event_stats,event_count=1,matching_rule=None,onset_error_seconds=None,offset_error_seconds=None,false_alarms_per_hour=None,
        reasons=['No PFLD binary rule fitted','Only one positive event with accepted machine-proposed endpoints in selected intervals','Negative surrounding time and visibility not exhaustively reviewed','No independent event timing reference'],
        missing_observation='No closure runs emitted from unknown visibility. Explicit gaps terminate eligible duration.'))
    latency=[]
    for step in sorted({k for r in rows for k in r['timings_ms']}):
        values=np.array([r['timings_ms'][step] for r in rows if step in r['timings_ms']])
        latency.append(dict(step=step,n=len(values),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),mean_ms=float(values.mean())))
    csv_out(OUT/'runtime.csv',latency)
    write(OUT/'runtime_environment.json',dict(machine=read(OUT/'machine.json'),runtime=read(OUT/'model_manifest.json')['runtime'],warmup_iterations=5,
        threads=dict(onnx=2,torch=2,opencv=2),schedule='all source frames in selected intervals; full decode, no frame-rate reduction',
        measured_decode='next(decoded_iterator) + selected frame BGR conversion, demux/decoder buffering can make individual measurements uneven',
        systems='each hypothetical branch adds shared YuNet cost once; actual paired runner executes YuNet once',
        exclusions=['asset encoding and writes','database validation and writes','video seek/skip over unselected portions','model startup/warmup'],
        esp_speed_measured=False))
    errors=[]
    for r in rows:
        reasons=[]
        if r['image_status']!='ok':reasons.append('shared_face_failure' if r['detected_faces']!=1 else 'image_crop_failure')
        if r['coordinates_status']!='ok':reasons.append('shared_face_failure' if r['detected_faces']!=1 else 'invalid_source_points')
        if r['historical_pair'] and r['image_status']=='ok' and r['image_candidate_state']!=r['label']:reasons.append('image_pair_mismatch_on_historical_label')
        if reasons:
            errors.append(dict(source_id=r['source_id'],frame_index=r['frame_index'],source_seconds=r['source_seconds'],player_seconds=r['capture_seconds'],
                reasons=sorted(set(reasons)),label=r['label'],label_origin=r['label_origin'],image_candidate=r['image_candidate_state'],eye_ratios=r['eye_ratios'],
                image_status=r['image_status'],coordinates_status=r['coordinates_status'],visibility=r['visibility'],
                report_link=f"XEM_KET_QUA.html?source={r['source_id']}&frame={r['frame_index']}",source_image=r['source_image'],
                root_cause='unknown_without_additional_input/visibility_review' if r['detected_faces']==1 else r['reason']))
    csv_out(OUT/'error_cases.csv',errors)
    queue=[]
    for segment in segments:
        subset=[r for r in rows if segment['id'] in r['segment_ids']]
        first=subset[0]
        queue.append(dict(priority=1 if segment['id'] in {'R04','S03','S04','S05','S06'} else 2,segment_id=segment['id'],source_id=segment['source_id'],
            source_start=segment['start'],source_end=segment['end'],first_frame=first['frame_index'],frames=len(subset),
            request='Xem nguồn rồi xác nhận các khoảng mở/nhắm/chưa biết và mắt nhìn rõ/khuất. Giữ nhãn cặp mắt.',
            existing_labels='Giữ sự kiện nhắm 289.161–290.559 giây đã duyệt, chỉ bổ sung vùng chưa có nhãn và độ nhìn rõ.' if segment['id']=='R04' else 'Giữ đúng nhãn khung/nhận xét/cách cắt lịch sử, chưa mở rộng sang khung khác.',
            new_input_review='PFLD là đầu vào mới. Cấu hình ảnh ensemble mới chưa kế thừa xác nhận pipeline cũ.',
            label_origin='pending_human_review',machine_suggestion_is_truth=False,
            report_link=f"XEM_KET_QUA.html?source={segment['source_id']}&frame={first['frame_index']}",
            comparison_link=f"http://127.0.0.1:8768/comparison?clip={segment['source_id']}&frame={first['frame_index']}" if first['dataset']=='synthetic' else 'Xem nguồn trong báo cáo, ghi nhận xét theo đoạn'))
    csv_out(OUT/'next_review_queue.csv',sorted(queue,key=lambda r:r['priority']))
    write(OUT/'missing_labels.json',dict(temporal_review_queue=queue,technical_mapping_review=dict(frames=18,path='technical_sample_manifest.csv',human_confirmed=False),
        historical_pairs=len(historical),positive_event_frames=len(event_rows),synthetic_temporal_state_labels=0,
        unavailable=['exhaustively reviewed open negative time','per-eye visibility timelines','independent held-out real people and target camera','PFLD classification threshold calibrated on labelled development groups'],
        label_policy='Crop quality, prompt, observer O and KSS are separate from eye-state truth.'))
    costs=Workbench(OUT/'workbench_snapshot').costs()
    write(OUT/'cost_reconciliation.json',dict(at=now(),local_ledger=costs,new_provider_calls=0,new_credit_cost=0,provider_account_balance_verified=False))
    summary=dict(at=now(),frames=len(rows),technical_frames=18,technical_face_success=16,segments=len(segments),source_videos=len(sources),
        real_source_videos=sum(s['dataset']=='DROZY' for s in sources.values()),synthetic_source_videos=sum(s['dataset']=='synthetic' for s in sources.values()),
        real_people=len({s['subject_id'] for s in sources.values() if s['dataset']=='DROZY'}),source_components=len({s['source_component'] for s in sources.values()}),
        image_success=sum(r['image_status']=='ok' for r in rows),pfld_success=sum(r['coordinates_status']=='ok' for r in rows),
        shared_face_failures=sum(r['detected_faces']!=1 for r in rows),historical_pair_metrics=overall,event_positive_metrics=event_stats,
        review_queue_rows=len(queue),new_human_labels=0,new_training=False,paid_calls=0,esp_equivalence='unverified',
        image_model_limit='historical E4A-trained model run on YuNet5 crops; normalization/eye order preserved, real test people excluded from historical training fold; exploratory repeated development labels',
        PFLD_limit='reference index order visually supported by machine only; no visibility confidence, threshold, ESP equivalence or ground-truth point coordinates')
    if (OUT/'crop_sensitivity.json').exists():
        summary['posthoc_crop_sensitivity']=read(OUT/'crop_sensitivity.json')['metrics']
    write(OUT/'summary.json',summary)
    build_html(rows,sources,segments,summary,latency)
    build_docs(summary,latency,queue,errors)
    stage('E','completed_with_explicit_label_limits','summary.json; metrics_historical_pairs.csv; metrics_segments.csv; event_summary.json; runtime.csv; error_cases.csv','PFLD classification and event timing need appropriate labels and a locked threshold. ESP unverified.')
    stage('F','completed_proposals_only','DE_XUAT_BO_SUNG_DU_LIEU.md; generation_needs.json; next_review_queue.csv','Ưu tiên duyệt nguồn có sẵn trước khi quyết định sinh mới.')
    print(json.dumps(summary,ensure_ascii=False))


def build_html(rows,sources,segments,summary,latency):
    compact=[]
    for r in rows:
        compact.append({k:r.get(k) for k in ('source_id','frame_index','capture_seconds','source_seconds','source_image','points','eye_ratios','face_input','image_status','coordinates_status','visibility','label','label_origin','label_scope','pair_closed_score','image_candidate_state','gap_before')})
        compact[-1]['eyes']=[str(Path(i['path']).relative_to(OUT)).replace('\\','/') for i in r['input_images']]
    videos={sid:os.path.relpath(source['path'],OUT).replace('\\','/') for sid,source in sources.items()}
    preview_windows={}
    if (OUT/'preview_manifest.json').exists():
        for sid,windows in read(OUT/'preview_manifest.json')['windows'].items():
            preview_windows[sid]=[dict(url=w.get('relative_path') or os.path.relpath(w['path'],OUT).replace('\\','/'),start=w['start_capture_seconds'],end=w['end_capture_seconds']) for w in windows]
    from .pfld_review_page import render_review
    diagnostic=read(OUT/'crop_sensitivity.json')['frames'] if (OUT/'crop_sensitivity.json').exists() else []
    render_review(dict(rows=compact,videos=videos,segments=segments,diagnostic=diagnostic,
                      preview_windows=preview_windows), OUT/'XEM_KET_QUA.html')


def build_docs(summary,latency,queue,errors):
    m=summary['historical_pair_metrics']
    runtime={r['step']:r for r in latency}
    report=f'''# Kết quả PFLD và ảnh mắt ngày 13/11/2026

Mở [trang đối chiếu](XEM_KET_QUA.html). Xem video nguồn trước, chọn khung rồi hiện điểm và ảnh mắt. [Hướng dẫn chạy](HUONG_DAN_CHAY.md) ghi cách mở trang lưu nhận xét.

## Phần đã hoàn tất

Đã chạy tệp PFLD nhận từ `D:/pfld.onnx`, SHA-256 `1dced238bd58395ab37b0a500338a33938ff0ec4e424752d4d86987e3b87b339`. SHA-256 là mã nhận diện nội dung tệp. Bản quản lý nằm ở `models/pfld.onnx`. Môi trường hiện có chạy được nên giữ nguyên.

Đã khóa danh mục trước chấm, kiểm điểm trên 18 khung và ba biến đổi ảnh thật có nguồn gồm lật gương, giảm kích thước và mặt sát biên. YuNet tìm đúng một mặt ở 16/18 khung kỹ thuật. Nhóm điểm 36–41 và 42–47 nằm quanh vùng mắt trên ảnh đã xem. Đây là quan sát của Codex, chưa có tọa độ chuẩn do người đo và chưa xác nhận bên giải phẫu.

Cấu hình chuẩn bị ảnh theo `camera.py` của repo Phong chỉ tới, commit `c83be931d6e96536e1f8297d6437ff32b91980f9`. Mở rộng mặt thành vuông 1,1 lần, đệm đen, thu 112×112, đổi sang RGB và chia 256. RGB là ba kênh đỏ, xanh lá, xanh dương. Quy tắc làm tròn và đổi điểm ghi trong [hợp đồng xử lý](preprocessing_contract.json). Cấu hình tham khảo trên máy tính chưa xác nhận tương đương bản ESP. Nguồn repo của chính tệp ONNX còn chưa xác minh. [Mã tham khảo](https://github.com/github-luffy/PFLD_68points_Pytorch/blob/c83be931d6e96536e1f8297d6437ff32b91980f9/camera.py).

Hai nhánh dùng chung đúng mã khung và kết quả tìm mặt YuNet đã lưu. Đã xử lý **{summary['frames']} khung** thuộc **{summary['source_videos']} video nguồn**, gồm {summary['real_source_videos']} video DROZY của {summary['real_people']} người thật và {summary['synthetic_source_videos']} clip sinh hoặc biến đổi. Có **9 đoạn ngắn** được giải mã đủ khung, cộng các khung nhãn lịch sử. Các khung liên tiếp cùng đoạn phụ thuộc nhau. Có {summary['source_components']} nhóm nguồn liên thông, các clip sinh dùng chung nguồn tham chiếu nên không tính thành người độc lập mới.

## Số đo và giới hạn

| Đại lượng | Kết quả | Đơn vị và giới hạn |
|---|---|---|
| Nhánh ảnh có đầu vào | {summary['image_success']}/{summary['frames']} | Khung, kiểm kỹ thuật cách cắt |
| PFLD có điểm hợp lệ trong ảnh | {summary['pfld_success']}/{summary['frames']} | Khung, chưa chứng minh mắt nhìn rõ |
| Lỗi tìm mặt chung | {summary['shared_face_failures']}/{summary['frames']} | Khung của cả hai nhánh |
| Nhánh ảnh nhận đúng nhắm | {m['closed_correct']}/{m['closed_total']} | Cặp mắt có nhãn khung lịch sử |
| Nhánh ảnh gọi nhầm mở thành nhắm | {m['open_false_alarm']}/{m['open_total']} | Cặp mắt có nhãn khung lịch sử |
| Nhánh ảnh thiếu ở lớp nhắm / mở | {m['closed_missing']}/{m['closed_total']} và {m['open_missing']}/{m['open_total']} | Giữ trong mẫu số đầy đủ |
| PFLD chưa có đáp án phân loại | {m['pfld_binary_unknown']}/{m['labelled_pairs']} | Chưa chọn ngưỡng, vẫn giao tỷ số EAR |

EAR là tỷ số khoảng cách dọc mí trên bề ngang mắt. Giá trị nhỏ chưa tự xác định nhắm. Không thử ngưỡng mới vì chưa có nhóm nhãn độc lập đủ để chọn rồi kiểm. Mô hình PFLD không xuất độ tin cậy từng điểm, trường này giữ trống.

Tập lịch sử gốc có 54 cặp, 49 mở và 5 nhắm. Lượt mới loại 6 cặp của người số 1 theo nhóm giữ lại đang cấu hình, còn {m['labelled_pairs']} cặp gồm {m['open_total']} mở và {m['closed_total']} nhắm. Các mô hình ảnh A dùng ba mã khởi tạo ngẫu nhiên 11, 29, 47, trung bình điểm với ngưỡng lịch sử 0,5. Người thật được chấm nằm ngoài người học của mô hình tương ứng. Cách cắt YuNet khác E4A dùng khi học, nên số mới cần đọc cùng giới hạn này. Đây là nhãn phát triển từng dùng trước, chưa có tập kiểm cuối độc lập.

Đã dùng lại sự kiện nhắm cặp mắt S04, giây nguồn 289,161–290,559. Các mốc do máy đề xuất rồi được người dùng duyệt. [Bảng sự kiện](event_summary.json) giữ số khung dương, thiếu nhãn âm và giới hạn mốc. Chưa đủ căn cứ chấm sai số đầu/cuối, báo nhầm mỗi giờ hoặc chọn nhánh thắng. Nhãn O của người quan sát và KSS tự báo giữ riêng. Gật/rũ và góc/tốc độ đầu được bỏ khỏi đầu vào trực tiếp cảnh báo.

### Thời gian xử lý trên máy tính

Máy và phiên bản thư viện ở [runtime_environment.json](runtime_environment.json). Mỗi mô hình chạy làm nóng 5 lần trước đo, dùng hai luồng tính toán. Mỗi hệ thống giả định cộng thời gian YuNet chung một lần. Số đo gồm giải mã/chuyển ảnh và xử lý tương ứng, phần ghi ảnh/kho dữ liệu được tính ngoài phép đo.

| Cấu hình | Trung vị | p95 | Số khung |
|---|---|---|---|
| Ảnh mắt, ba mô hình A | {runtime['image_system_total']['median_ms']:.2f} ms | {runtime['image_system_total']['p95_ms']:.2f} ms | {runtime['image_system_total']['n']} |
| PFLD tham khảo | {runtime['pfld_system_total']['median_ms']:.2f} ms | {runtime['pfld_system_total']['p95_ms']:.2f} ms | {runtime['pfld_system_total']['n']} |

Trung vị là giá trị giữa của các lần đo. p95 là mức 95% lần đo không chậm hơn. Máy tính chạy thư viện khác ESP nên tốc độ ESP vẫn chờ đo trên thiết bị. Giải mã có bộ đệm nên phân bố từng khung phụ thuộc bộ giải mã. [Thời gian từng bước](runtime.csv).

## Phần cần người dùng duyệt

[next_review_queue.csv](next_review_queue.csv) gom **9 lượt xem theo đoạn**. Ưu tiên đoạn quay đầu S03/S04, nhìn xuống S05, đoạn bỏ khung và quay lại S06, cùng độ nhìn rõ trong sự kiện R04. Xác nhận mở/nhắm/chưa biết và khoảng thấy rõ/khuất. Các nhận xét cũ cùng hai xác nhận vùng cắt ở đúng sáu khung giữ nguyên. PFLD và cấu hình ensemble ảnh mới cần xác nhận đầu vào trong phạm vi được xem. Lượt này thêm 0 nhãn người thật.

Các clip quay đầu được chọn theo tài liệu phạm vi và bằng chứng sẵn có. Hướng quay thực tế, trạng thái mắt và độ nhìn rõ trong từng khung còn chờ người duyệt. Câu lệnh yêu cầu sinh chưa được dùng làm nhãn. [Khung lỗi và liên kết](error_cases.csv) giữ {len(errors)} hàng cần kiểm nguyên nhân, kể cả lỗi tìm mặt. Lỗi phân loại đã đo trên nhãn khung được ghi riêng với lỗi kỹ thuật.

## Phần chờ Phong và việc tiếp theo

[CAN_PHONG_DOI_CHIEU.md](CAN_PHONG_DOI_CHIEU.md) liệt kê mã thực tế, sơ đồ điểm và gói ảnh/đầu ra cùng khung cần đối chiếu. Bo/camera và nhật ký thực tế phục vụ đo thiết bị sau. Lượt máy tính đã chạy bằng đầu vào hiện có.

[DE_XUAT_BO_SUNG_DU_LIEU.md](DE_XUAT_BO_SUNG_DU_LIEU.md) có ba nhóm ưu tiên cùng điều kiện dừng. Trước mắt dùng nguồn sẵn có và duyệt phần thiếu, sau đó mới quyết định bổ sung. Lượt này có 0 yêu cầu sinh trả phí, 0 lần học lại và 0 thay đổi firmware.

## Truy vết và kiểm tra

Phát hiện danh mục đầu tiên dùng nhầm giây phát làm giây nguồn DROZY. Đã giữ bản đó ở `frozen_v1_superseded`, sửa bằng bảng thời gian gốc và khóa hợp đồng v2 trước chấm chất lượng. Ví dụ khung 4.146 của 4-2 ứng với giây nguồn 285,091 và giây phát 276,4. [Kiểm bản đồ thời gian](time_mapping_verification.json).

[stage_status.json](stage_status.json) ghi tiến độ A–F. [verification.json](verification.json) và [live_application.json](live_application.json) ghi phép kiểm, sao lưu và việc áp dụng thêm vào kho đang dùng. Mọi nhận xét tự động trong lượt này giữ nguồn máy. Hợp đồng và số đo lịch sử tiếp tục giữ nguyên.
'''
    if (OUT/'crop_sensitivity.json').exists():
        crop=read(OUT/'crop_sensitivity.json')
        lines=['## Kiểm độ nhạy với vùng cắt sau kết quả chính','','Giữ đúng mô hình A, nhóm người, chuẩn hóa và ngưỡng 0,5. Sau khi thấy lỗi đầu vào mới, đã khóa một cấu hình bổ sung dùng điểm PFLD với quy tắc cắt E4A, chạy trên toàn bộ 48 cặp đã chọn. Ảnh E4A lịch sử được đọc lại để đối chiếu. Đây là phép giải thích lỗi trong phần phát triển, chưa có lượt học phù hợp vùng cắt mới.','','| Cách lấy ảnh | Nhắm đúng / tổng nhắm | Mở gọi nhầm / tổng mở | Thiếu mở |','|---|---|---|---|']
        names={'primary':'YuNet, phép chính','cached_E4A':'E4A lịch sử, điểm tự động của DROZY','PFLD_E4A_rule':'Điểm PFLD, quy tắc cắt E4A'}
        for item in crop['metrics']:
            lines.append(f"| {names[item['variant']]} | {item['closed_correct']}/{item['closed_total']} | {item['open_false_alarm']}/{item['open_total']} | {item['open_missing']}/{item['open_total']} |")
        lines+=['','Đầu vào thay đổi làm đầu ra cùng mô hình thay đổi rõ. Ưu tiên kiểm vùng cắt, kích thước khe mắt và độ bám mí trên các ca lỗi trước khi tăng dữ liệu sinh. Kết quả ảnh cắt PFLD chưa xác định chất lượng phân loại EAR của PFLD. Điểm tự động của DROZY vẫn giữ đúng nguồn. [Hợp đồng đối chứng](crop_diagnostic_contract.json), [đầu ra từng khung](crop_sensitivity.csv).','']
        report=report.replace('## Phần cần người dùng duyệt','\n'.join(lines)+'\n## Phần cần người dùng duyệt')
    if (OUT/'preview_manifest.json').exists():
        report=report.replace('## Truy vết và kiểm tra','DROZY gốc dùng mã nén MPEG4 Part 2 mà Chrome hiện không phát được. Đã tạo bản xem H.264 của các khoảng cần xem, giữ kích thước và từng khung với bảng ánh xạ thời gian. Bản xem có nén lại ảnh, phần suy luận dùng ảnh giải mã gốc. [preview_manifest.json](preview_manifest.json) ghi mã băm và sai số mốc.\n\n## Truy vết và kiểm tra')
    report=report.replace('## Phần cần người dùng duyệt','Hai nhóm EAR của PFLD được thống kê mô tả trên nhãn khung trong [ear_descriptive.csv](ear_descriptive.csv). Việc trích được điểm và vị trí quanh vùng mắt chưa xác nhận độ bám sát mí khi khép.\n\n## Phần cần người dùng duyệt')
    (OUT/'KET_QUA.md').write_text(report,'utf-8')
    (OUT/'CAN_PHONG_DOI_CHIEU.md').write_text('''# Phần cần Phong đối chiếu

Đã nhận và chạy `D:/pfld.onnx` trên video thật và sinh bằng cấu hình tham khảo trên máy tính. Tệp có 68 cặp tọa độ, chưa xác nhận tương đương bản ESP. Repo tham khảo và bản tệp có thể khác nguồn hoặc phiên bản.

| Mục đích | Đầu vào cần thêm | Khi nhận được sẽ làm gì |
|---|---|---|
| Đối chiếu xử lý ảnh | Mã chuẩn bị ảnh đang chạy, kích thước, màu, phép chia, cắt/đệm/lật | So từng bước với preprocessing_contract.json |
| Xác nhận sơ đồ điểm | Sơ đồ đánh số, bên giải phẫu, hệ tọa độ và bản mô hình ESP | Kiểm hai nhóm điểm mắt và phép đổi ảnh gốc |
| Đối chiếu cùng khung | Ảnh gốc cùng hộp mặt, 68 điểm thô, thời gian nguồn và mã khung | Đo sai khác số của đúng phiên bản |
| Đối chiếu tìm mặt | Cấu hình thực tế của human_face_detect_mnp_s8_v1.espdl và lịch chạy | Tách lỗi tìm mặt khỏi lỗi đọc mắt |
| Đo thiết bị sau | Bo/camera, phiên bản thư viện, cấu hình, nhật ký từng bước, bộ nhớ | Đo tốc độ và độ trễ trên thiết bị |

Nhãn mắt theo thời gian, độ nhìn rõ và nguồn người thật độc lập cần người duyệt hoặc nguồn dữ liệu phù hợp. Những phần này được ghi trong missing_labels.json. Người dùng chưa cần mua bo để hoàn tất khảo sát đã bàn giao.
''','utf-8')
    proposals=[
        dict(id='pfld_eye_20261113_turn_pair',scenario_id='eyes_at_angle',question='Mắt mở có bị gọi nhầm nhắm khi quay, và nhắm thật ở cùng góc có bị bỏ sót?',basis='missing_examples',
             evidence=['S03 clip_b87436e82d6a','S04 clip_cda35594b342','S05 clip_2f66fa5e07d7','missing_labels.json'],control_group='same scene and angle, open vs closed while both observable',
             source_groups=['existing connected synthetic development component'],purpose='eye robustness and visible coverage',stop_rule='Review existing clips first. If both states and visibility covered, request zero new clips. Otherwise propose at most four 8-second clips, stop after one reviewed pair per direction.',
             proposed_count=4,cost='unverified_current_price',status='proposal_only'),
        dict(id='pfld_eye_20261113_occlusion_return',scenario_id='eyes_missing_and_return',question='Có giữ chưa biết và ngắt thời lượng khi mắt khuất hoặc mất mặt rồi trở lại?',basis='missing_examples',
             evidence=['S06 clip_8081cc6bd692 source gaps','S03/S04 far-eye technical landmarks','technical_check.json'],control_group='same eye state before/after, continuous source vs genuine occlusion vs existing dropped-frame transform',
             source_groups=['reuse existing development sources; retain parent lineage'],purpose='unknown-state and duration reset',stop_rule='Verify current dropped-frame case locally. Search existing real footage before any generation. At most two genuinely occluded source clips if coverage remains missing, stop after recovery is reviewed.',
             proposed_count=2,cost='unverified_current_price',status='proposal_only'),
        dict(id='pfld_eye_20261113_real_labels',scenario_id='real_eye_state_diversity',question='Có đủ nhắm thật và mở đối chứng ở nhiều người để khóa ngưỡng rồi kiểm riêng?',basis='missing_examples',
             evidence=[f"historical labels {m['closed_total']} closed and {m['open_total']} open",'event_summary.json','metrics_historical_pairs.csv'],control_group='real same-angle open/closed pairs, grouped by people, plus source-matched synthetic only after labels',
             source_groups=['existing reviewed development people 7/9 before acquiring new people; reserve final-test people'],purpose='calibrate and validate thresholds without source leakage',
             stop_rule='Review 2-3 existing short closures and matched open intervals per development person first. Stop expansion when classes/visibility/groups can support a frozen threshold check. Synthetic cannot supply independent real-test people.',
             proposed_count='reuse 2 development people x 2-3 events plus controls',cost='local_review_first',status='proposal_only')]
    write(OUT/'generation_needs.json',proposals)
    (OUT/'DE_XUAT_BO_SUNG_DU_LIEU.md').write_text(f'''# Ba nhóm bổ sung ưu tiên

Trước mắt duyệt 9 đoạn trong [hàng chờ](next_review_queue.csv). Từng đề xuất trong `generation_needs.json` đang ở trạng thái đề xuất. Giá hiện hành chưa xác minh, lượt này chưa gửi yêu cầu trả phí.

## 1. Mở và nhắm ở cùng góc còn thấy rõ mắt

S03/S04 có clip quay được chọn trước chạy nhưng thiếu nhãn mắt và độ nhìn rõ. S05 nhìn xuống được tài liệu 13/11 ghi khó thấy khe mắt. Đây là khoảng trống độ phủ nhãn. Duyệt ba clip đang có trước. Nếu còn thiếu, đề xuất tối đa bốn clip 8 giây gồm hai hướng với cặp mở/nhắm cùng cảnh. Đối chiếu mí và mắt bên xa, giữ khuất là chưa biết. Dừng khi mỗi hướng đã có một cặp nội dung và đầu vào được người thật duyệt, hoặc khi một lần sửa vẫn không tạo được khe mắt phân biệt.

## 2. Mất quan sát rồi trở lại

S06 là video bỏ khung có thời gian nguồn, dùng ngay để kiểm ngắt đoạn và khôi phục. Điểm PFLD vẫn có thể xuất ở mắt bên xa trong S03 nên cần nhãn khuất riêng. Biến đổi bỏ khung chỉ kiểm phần mềm thời gian. Tìm khoảng mắt khuất/mất mặt thật trong video hiện có trước, nếu còn thiếu thì đề xuất tối đa hai clip cùng cảnh trước–khuất–trở lại. Đối chứng giữ cùng trạng thái mắt trước và sau. Duyệt mốc khuất và mốc quan sát trở lại, dừng khi đã kiểm được cơ chế chưa biết và không nối nhắm xuyên đoạn khuất.

## 3. Nhắm thật và mở đối chứng ở người thật khác

Trên {m['labelled_pairs']} cặp nhãn được dùng mới chỉ có {m['closed_total']} cặp nhắm. Sự kiện dương trong đoạn chọn thuộc một người và dùng mốc máy đã được duyệt. Bắt đầu bằng nguồn người 7 và 9 đã có ở kế hoạch 03, chọn 2–3 lần nhắm cùng khoảng mở đối chứng mỗi người, xem đủ chuỗi ảnh. Chưa cần tạo video để lấp nhãn thật. Sau khi có nhãn và chia người phù hợp mới khóa ngưỡng PFLD rồi kiểm. Giữ người kiểm cuối độc lập. Dừng mở rộng khi đủ lớp/độ nhìn rõ/nhóm nguồn cho phép thử đó, hoặc ghi thiếu người thật cụ thể nếu nguồn cũ không có.

## Cách dùng bên công cụ tạo video

Gắn lý do thiếu, bằng chứng và cặp đối chứng trong `generation_needs.json` khi chuẩn bị lượt sau. Giữ nguồn thật, ảnh tham chiếu, nhân vật và dẫn xuất trong cùng nhóm chia. Bỏ H06–H08 khỏi lượt sinh tiếp theo theo phạm vi đã chốt. Góc đầu phục vụ kiểm mắt. Nhãn O của người quan sát và KSS tự báo cần nguồn phù hợp. Phép học thật so với thật+sinh chờ nhãn mắt, mô hình nền và người thật kiểm ngoài phần học.
''','utf-8')
    (OUT/'HUONG_DAN_CHAY.md').write_text('''# Mở và chạy lại

## Xem kết quả ngay

**Cách nhanh: đọc nhận xét Codex đã viết sẵn.** Trong `XEM_KET_QUA.html`, chọn ca rồi đọc hộp “Codex đã viết trước · chờ bạn xem lại”. Bấm các ảnh dẫn chứng để đối chiếu. Chọn **Tôi đồng ý nhận xét này**, sửa trực tiếp rồi bấm **Lưu nhận xét tôi đã sửa**, hoặc chọn **Tôi chưa chắc / cần xem thêm**. Khi xong, tải tệp nhận xét. Không cần điền lại bước 2–3 nếu bạn chỉ muốn xác nhận đoạn văn.

Có 5 nhận xét cho đúng khung và 9 nhận xét tổng quan đoạn. Đồng ý một nhận xét tổng quan chưa tạo nhãn thời gian cho cả đoạn. [Bản đọc tất cả nhận xét](NHAN_XET_CODEX.md) ghi cả giới hạn quan sát. Bản nháp, nhận xét cũ của bạn vẫn dùng cùng nơi lưu trong trình duyệt.

Mở `XEM_KET_QUA.html` bằng Chrome hoặc Edge; nếu đang mở thì nhấn Ctrl+R. Trang có hướng dẫn và ô nhận xét, không cần mở máy chủ để dùng phần này.

1. Bắt đầu với 5 ca kiểm vùng mắt. Xem video và ảnh gốc. Sau khi xem chuyển động, bấm **Về ảnh cần kiểm của ca này** để quay lại ảnh trọng tâm.
2. Chọn trạng thái mắt và độ nhìn rõ. Nếu bị che hoặc không chắc, chọn **Không xác định được cả hai mắt**.
3. Mở kiểm điểm mí và ảnh cắt. So ảnh phóng to không có/có điểm vàng; trả lời câu hỏi dưới ảnh A, B, C. Chưa xem phần nào thì giữ **Chưa kiểm**.
4. Viết thêm một câu nếu cần: mắt bên nào trên màn hình, thấy gì, ở điểm hay ảnh cắt nào. Trang có ví dụ cách viết; đó không phải đáp án.
5. Bấm **Lưu nhận xét vào danh sách**, rồi **Tải tất cả nhận xét (.json)**. Đặt tệp tải về vào thư mục báo cáo hoặc gửi cho Codex đọc. Bản `.txt` là bản dễ đọc.

Nhận xét lưu trong trình duyệt, chưa tự đưa vào kho nhãn nghiên cứu. Địa chỉ hoặc trình duyệt khác có thể không có bản nháp cũ; hãy giữ tệp tải về. Mỗi lần bấm lưu tạo thêm một bản nhận xét, không ghi đè nhãn cũ.

Sau 5 ca, xem 9 đoạn ngắn để bổ sung khoảng mở/nhắm/không rõ. Trang tự gắn mã khung và giây nguồn. Muốn chọn khoảng, dùng nút đánh dấu bắt đầu/kết thúc và xác nhận đã xem hết. Không nối qua chỗ thiếu khung; nhận xét điểm/ảnh cắt vẫn chỉ áp dụng cho khung đang chọn. Tệp ảnh/video cần còn ở đúng đường dẫn workspace.

## Lưu nhận xét trong công cụ so sánh

Chạy `START_COMPARISON.cmd` trong thư mục này. Trang tại http://127.0.0.1:8768/comparison phục vụ kho workbench hiện tại bằng chế độ chỉ duyệt. Clip sinh đã trích có thanh chọn khung đồng bộ với video, ảnh mặt PFLD và ảnh mắt YuNet. Nhập tên rồi lưu nhận xét, có thể để trống mốc để lưu nháp. Xác nhận đầu vào chỉ áp dụng khung đang hiển thị. Nếu bật dự đoán, công cụ lưu dấu đã xem gợi ý máy.

Hai xác nhận vùng cắt cũ tiếp tục gắn đúng cấu hình và sáu khung lịch sử. Các cấu hình mới trong lượt này chỉ dùng khảo sát, chưa mở xuất tập học. Nếu một cửa sổ khác vừa sửa, tải và đối chiếu bản mới trước khi lưu lại. Lịch sử được giữ trong SQLite.

## Tái hiện kỹ thuật

Tại `D:/test_cam`, dùng Python `ir_eeg_poc/.venv/Scripts/python.exe`. Mã xử lý nằm trong `tools/run_pfld_eye_20261113.py` và `tools/synthetic_video_workbench/pfld_reference.py`. Các pha chuẩn bị và chạy từ chối ghi đè đầu ra đã có. Để làm lượt độc lập tiếp theo, chọn thư mục OUT mới trong bản mã riêng, giữ danh mục và hợp đồng của lượt này.

Thứ tự đã thực hiện là prepare, technical, technical_variants, correct_time_contract, run, integrate, dựng báo cáo, kiểm phần mềm/giao diện rồi apply. `technical_check.json` ghi quan sát máy trước khi mở đo EAR. `frozen_v1_superseded` giữ danh mục thời gian ban đầu đã được sửa. Kiểm hồi quy bằng `python -m pytest ir_eeg_poc/tools/synthetic_video_workbench/tests`.

`frame_results.json` chứa mã khung, thời gian nguồn/phát, hộp mặt chung, ảnh cắt, điểm thô, điểm ảnh gốc, trạng thái thiếu và thời gian xử lý. `sample_manifest.csv` cùng hợp đồng v2 khóa mẫu. `models/pfld.onnx` là bản sao có kiểm mã băm. `live_before_apply.sqlite3` là sao lưu trước cập nhật kho thật.
''','utf-8')
    live=read(OUT/'inventory.json')['live_run']
    cmd=f'@echo off\r\ncd /d D:\\test_cam\r\n"D:\\test_cam\\ir_eeg_poc\\.venv\\Scripts\\python.exe" -X utf8 -m ir_eeg_poc.tools.synthetic_video_workbench.cli --run "{live}" serve --review-only --port 8768 --open\r\n'
    (OUT/'START_COMPARISON.cmd').write_text(cmd,'utf-8')


if __name__=='__main__':main()
