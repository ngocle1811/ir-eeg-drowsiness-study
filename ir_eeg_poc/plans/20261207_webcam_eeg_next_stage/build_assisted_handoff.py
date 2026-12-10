"""Add the delivered assisted review without rewriting historical evidence."""
from pathlib import Path
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/'assisted_review'


def read(path):return json.loads(path.read_text('utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n','utf-8')


def main():
    ui=read(OUT/'ui_checks.json');media=read(OUT/'real_media_checks.json')
    candidates=read(OUT/'proposal_checks.json');browser=read(OUT/'browser_media.json')
    assert ui['status']==media['status']=='pass'
    assert candidates['contract_ok'] and media['clip_count']==33
    assert candidates['proposals_sha256']==sha(OUT/'proposals.json')==media['proposals_sha256']
    for path,expected in ui['source_sha256'].items():assert sha(Path(path))==expected,path
    note="""DUYỆT NHANH — MÁY ĐÁNH DẤU, BẠN QUYẾT ĐỊNH

Mở http://127.0.0.1:8769/ khi dịch vụ đang chạy.
Nếu trang không mở, nhấp đúp D:/test_cam/MO_DUYET_NHAN_NHANH.cmd.
Trang chạy trên máy này; không cần Internet và không tải video lên mạng.

1. Nhập mã người duyệt, ví dụ NGOC_A.
2. Bấm Phát quanh gợi ý, xem đoạn ngắn rồi chọn:
   Đúng = bạn nhìn thấy hai mắt khép; Sai = không thấy hành vi đó;
   Không rõ = ảnh mờ, bị che hoặc bạn không chắc.
   Có thể dùng phím 1 / 2 / 3 khi không nhập trong ô.
3. Mỗi quyết định tự lưu xuống máy. Chờ chữ Đã lưu trước khi đóng.
   Sau khi lưu, giao diện chuyển đến gợi ý chưa duyệt tiếp theo.
   Có thể đóng và mở lại để tiếp tục; không cần làm hết trong một lần.
4. Nếu mốc lệch rõ, mở Chỉnh mốc. Bấm Đúng mặc định chỉ xác nhận hành vi,
   chưa xác nhận chính xác hai mốc. Chỉ tích xác nhận mốc khi đã xem rõ.
   Dùng số giây dưới trình phát, không dùng chữ thời gian in trong video.
5. Dùng Xem toàn đoạn để tìm phần máy bỏ sót. Có thể thêm khoảng không rõ
   hoặc hành vi bị bỏ qua, xóa nhầm thì dùng Hoàn tác.
   Khi đã xem đủ và xử lý các gợi ý, tích xác nhận, chọn Đã rà toàn đoạn
   rồi bấm Lưu phạm vi đã rà. Video không có gợi ý vẫn cần bước này.
6. Bấm Xuất kết quả JSON khi muốn gửi kết quả. Đây là tệp dữ liệu nhỏ,
   không kèm video. Một bản cũng nằm trong thư mục exports trên máy.

Có 343 gợi ý cho 33 đoạn video, trong đó 8 đoạn không có gợi ý.
Gợi ý có cả lần khép ngắn. Chúng chưa phải nhãn đúng và không chứng minh đã ngủ.
45 gợi ý dài ít nhất 0,5 giây nguồn, 16 dài ít nhất 1 giây nguồn: đây chỉ là
độ dài do thuật toán gợi ý, chưa phải thời lượng người xác nhận.
Chỉ duyệt các gợi ý chưa đủ đo tỷ lệ bỏ sót. Phần chưa xem giữ là chưa biết.
Lượt này có máy hỗ trợ, không gọi là chấm mù độc lập.

Kết quả lưu ở:
D:/test_cam/ir_eeg_poc/outputs/assisted_event_review_20261207/round_A/
Nếu lưu lỗi: giữ nguyên trang, bấm Thử lưu lại. Nếu hai cửa sổ cùng sửa,
trang giữ bản nháp và yêu cầu mở bản đã lưu để tránh ghi đè.
Người khác cần lượt riêng: chạy MO_DUYET_NHAN_NHANH.cmd --round B.
Chấm mù cũ vẫn mở riêng bằng MO_CHAM_SU_KIEN.cmd.
"""
    (OUT/'HUONG_DAN.txt').write_text(note,'utf-8')
    delivery=dict(status='assisted_review_ready_waiting_human_decisions',date='2026-12-07',
                  launcher=str(ROOT/'MO_DUYET_NHAN_NHANH.cmd'),url='http://127.0.0.1:8769/',
                  clip_count=33,proposal_count=candidates['proposal_count'],
                  review_mode='machine_assisted',independent_blind=False,
                  human_decisions_created=0,camera_opened=False,new_accuracy_claims=False,
                  verification=dict(ui_checks=ui['check_count'],proposal_unit_tests=8,
                                    real_media_clips=33,lossless_browser_copies=browser['converted_unique_videos']),
                  source_gaps_separate_from_cache_gaps=True,
                  exact_boundaries_require_human_confirmation=True,
                  proposal_version=sha(OUT/'proposals.json'),
                  limitations=['candidate-only review cannot measure miss rate',
                               'eye closure is not independently confirmed sleep onset',
                               'assisted labels are exported with provenance, not as blind sheets'])
    save(OUT/'delivery.json',delivery)
    for name in ['KE_HOACH_VA_HUONG_DAN.html','execution_status.json','delivery_manifest.json']:
        path=HERE/name
        backup=path.with_name(path.stem+'_before_assisted'+path.suffix)
        if not backup.exists():shutil.copyfile(path,backup)
    report=HERE/'KE_HOACH_VA_HUONG_DAN.html'
    text=report.read_text('utf-8')
    banner="""<!-- assisted-review-current -->
<section class="card"><h2>Đã có bản duyệt nhanh: máy đánh dấu, bạn duyệt</h2>
<p><a href="http://127.0.0.1:8769/">Mở trang duyệt trên máy này</a>.
Nếu chưa mở được, nhấp đúp <b>D:/test_cam/MO_DUYET_NHAN_NHANH.cmd</b>.</p>
<p>Nhập mã → Phát quanh gợi ý → Đúng / Sai / Không rõ. Mỗi lựa chọn tự lưu.
<a href="assisted_review/HUONG_DAN.txt">Hướng dẫn ngắn</a>.</p>
<p>Đã kiểm phát và tua đủ 33 video; 12 bản phát chuyển định dạng nhưng giữ nguyên
mọi khung hình giải mã và mốc thời gian. 48 kiểm tra giao diện/lưu đạt.
Chưa có nhãn bạn duyệt hoặc điểm độ chính xác mới.</p>
<p class="small">Phần hướng dẫn chấm mù bên dưới được giữ để tham khảo.
Bản duyệt nhanh mới là chấm có gợi ý máy, không phải chấm mù độc lập.</p></section>
<!-- /assisted-review-current -->
"""
    if '<!-- assisted-review-current -->' not in text:
        text=text.replace('<div class="grid">',banner+'<div class="grid">',1)
    report.write_text(text,'utf-8')
    status=read(HERE/'execution_status.json')
    status['assisted_event_review']=delivery
    status['next_action']='Open MO_DUYET_NHAN_NHANH.cmd; human reviews machine proposals and full footage. Webcam capture remains separate.'
    status['branches']['event']='Assisted review ready with separate machine/human provenance; blind tools preserved; actual human decisions pending.'
    save(HERE/'execution_status.json',status)
    manifest=read(HERE/'delivery_manifest.json')
    paths={Path(x['path']) for x in manifest['files']}
    paths.update(p for p in OUT.iterdir() if p.is_file())
    paths.update(p for p in (ROOT/'ir_eeg_poc/tools/assisted_event_review').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts)
    paths.update([Path(__file__),ROOT/'MO_DUYET_NHAN_NHANH.cmd'])
    manifest['status']='assisted_review_ready_human_decisions_pending'
    manifest['files']=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths) if p.is_file()]
    save(HERE/'delivery_manifest.json',manifest)
    print(json.dumps(delivery,ensure_ascii=False))


if __name__=='__main__':main()
