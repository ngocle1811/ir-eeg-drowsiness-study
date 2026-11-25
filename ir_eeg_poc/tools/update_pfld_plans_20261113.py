"""Add dated implementation evidence while retaining historical results."""
import csv
import re

from .run_pfld_eye_20261113 import OUT, ROOT, PREVIOUS
from .synthetic_video_workbench.storage import read,write,sha,now


def main():
    plan=ROOT/'plans/20261110_canh_bao_som'
    path=plan/'TASK_STATUS.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        fields=reader.fieldnames
        rows=list(reader)
    changes={
        '04':('pfld_survey_completed_review_pending','Giữ lô sẵn có, duyệt 9 đoạn chọn trong next_review_queue.csv. Ưu tiên sửa/kiểm vùng cắt trước khi sinh thêm. Ba nhóm bổ sung đã có bằng chứng và điều kiện dừng.'),
        '05':('pfld_desktop_survey_completed_labels_pending','PFLD đã nhận và chạy tham khảo, cùng YuNet trên 1.466 khung. Có 1.460 khung trích được mỗi nhánh. Chờ nhãn độ nhìn rõ, ngưỡng PFLD và đối chiếu ESP. Nhánh ảnh YuNet đúng 1/5 nhắm, nhầm 4/43 mở trên 48 cặp phát triển, thiếu 6 cặp mở. Đã kiểm độ nhạy vùng cắt.'),
        '06':('eye_first_inputs_exported_temporal_training_pending','Đã xuất chuỗi mắt, độ mở và dấu thiếu. Ưu tiên mắt, tư thế chỉ kiểm độ nhìn rõ. Học theo thời gian và thật so với thật+sinh chờ nhãn/nhóm người phù hợp. PFLD tham khảo đã chạy, chưa xác nhận tương đương ESP.'),
        '10':('desktop_reference_measured_esp_equivalence_pending','Đã đo thời gian từng bước trên máy tính, có trung vị và p95. Đối chiếu Phong chờ mã/ảnh/điểm cùng khung và bản ESP. Đo bo/camera và kiểm cuối người độc lập là phần tiếp theo.')}
    evidence='pfld_eye_20261113_run01/summary.json | experiment_contract.json v2 | technical_check.json | verification.json | next_review_queue.csv | crop_sensitivity.json'
    for row in rows:
        if row['task_id'] in changes:
            status,next_action=changes[row['task_id']]
            row.update(status=status,evidence=row['evidence']+' | Cập nhật 13/11/2026 '+evidence,next_action=next_action)
            if row['task_id'] in {'05','06','10'}:
                row['output_directory']='ir_eeg_poc/outputs/pfld_eye_20261113_run01'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)
    changed=[str(path)]
    link='[báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md)'
    for task_id in changes:
        path=next(plan.glob(task_id+'_*.md'))
        text=path.read_text('utf-8')
        row=next(r for r in rows if r['task_id']==task_id)
        first_paragraph=f"Ngày soạn ban đầu 10/11/2026. Cập nhật 13/11/2026. Trạng thái **{row['status']}**. {row['next_action']} Xem {link}. Các số đo ngày 11–12/11 giữ nhãn lịch sử."
        text=re.sub(r'Ngày soạn ban đầu: 10/11/2026\..*?(?=\n\n)',first_paragraph,text,count=1,flags=re.S)
        addition=f"\n\n## PFLD tham khảo đã chạy ngày 13/11/2026\n\n{row['next_action']} Xem {link}, [trạng thái A–F](../../outputs/pfld_eye_20261113_run01/stage_status.json) và [phần cần Phong đối chiếu](../../outputs/pfld_eye_20261113_run01/CAN_PHONG_DOI_CHIEU.md).\n"
        if '## PFLD tham khảo đã chạy ngày 13/11/2026' not in text:text+=addition
        path.write_text(text,'utf-8')
        changed.append(str(path))
    scope=plan/'12_PHAM_VI_MAT_VA_GOC_NHIN.md'
    text=scope.read_text('utf-8')
    if '## Lượt kiểm đã thực hiện ngày 13/11/2026' not in text:
        text+='''

## Lượt kiểm đã thực hiện ngày 13/11/2026

Đã chạy PFLD nhận được và nhánh ảnh trên cùng khung/kết quả YuNet trong [lượt khảo sát](../../outputs/pfld_eye_20261113_run01/KET_QUA.md). Đã giao chuỗi độ mở, dấu thiếu và trang đối chiếu. Các clip quay đầu và nhìn xuống đã có đầu ra kỹ thuật, nhãn trạng thái/độ nhìn rõ theo thời gian còn cần duyệt. Phép so A/B thêm ngữ cảnh tư thế trong tài liệu này tiếp tục chờ nhãn phù hợp. PFLD tham khảo trên máy tính chưa xác nhận tương đương ESP. Gật/rũ và góc/tốc độ đầu tiếp tục được bỏ khỏi đầu vào trực tiếp cảnh báo.
'''
        scope.write_text(text,'utf-8')
    changed.append(str(scope))
    for name in ('KET_QUA.md','CAN_PHONG_CUNG_CAP.md'):
        path=PREVIOUS/name
        text=path.read_text('utf-8')
        if '## Ghi chú tiếp nhận và chạy ngày 13/11/2026' not in text:
            text+='''

## Ghi chú tiếp nhận và chạy ngày 13/11/2026

Đã nhận `D:/pfld.onnx` và chạy cấu hình tham khảo trên máy tính bằng video sẵn có. Xem [báo cáo mới](../pfld_eye_20261113_run01/KET_QUA.md) và [phần chờ đối chiếu Phong](../pfld_eye_20261113_run01/CAN_PHONG_DOI_CHIEU.md). Bản ESP, cấu hình thực tế và ảnh/đầu ra đồng bộ vẫn cần đối chiếu. Các số đo và hợp đồng trong báo cáo ngày 12/11 giữ nguyên như lịch sử.
'''
            path.write_text(text,'utf-8')
        changed.append(str(path))
    write(OUT/'plan_update.json',dict(at=now(),files=changed,task_ids=list(changes),history_policy='only dated notes added to previous reports; previous experiment contract unchanged',previous_contract_sha256=sha(PREVIOUS/'experiment_contract.json')))


if __name__=='__main__':main()
