"""Package a gallery for reruns; never manufacture visual-review observations."""
import html
from utils import HERE,ROOT,read,save,sha

def build(out,unreviewed=False):
    samples=read(out/'review_samples.json')
    assert unreviewed,'CLI packaging must not manufacture a new visual review; use --unreviewed for reruns'
    assert not (out/'coverage_visual_review.json').exists(),'Keep existing actual observations'
    save(out/'coverage_visual_review.json',dict(reviewer=None,sheets_actually_viewed=[],sample_ids=[],samples=0,subjects=0,sessions=0,
        selection='93 images prepared for future review; no visual review claimed for this rerun',human_confirmed=False,eye_state_labels_used_for_training=False))
    audit=ROOT/'outputs/landmark_audit/20261027_full'
    candidates=[p.relative_to(ROOT).as_posix() for p in audit.glob('*review*') if p.is_file()]
    save(out/'eye_label_inventory.json',dict(scope='Workspace review files and filename search in Downloads; browser-local unpublished reviews not accessible',
      existing_sources=candidates,previous_manual_points=710,previous_AI_reviewed_samples=159,
      located_human_confirmed_open_closed_labels=0,
      conclusion_vi='Không tìm thấy nhãn mở/đóng đã được con người xác nhận trong các tệp kiểm kê. Tọa độ manual và đánh giá chất lượng tọa độ không phải nhãn trạng thái mắt. Không tuyên bố người dùng chưa từng duyệt trong trình duyệt; bản chưa xuất không có trong tệp.',
      EAR_open_closed_accuracy_evaluable=False,training_label='KSS only'))
    cards=''.join(f'<article><h3>{html.escape(r["sample_id"])}</h3><p>{html.escape(r["window_id"])} — khung từ 0: {r["frame_index"]}, thời điểm {r["actual_time_s"]:.3f} giây.</p><a href="{r["image"]}"><img src="{r["image"]}" loading="lazy"></a></article>' for r in samples)
    body='''<!doctype html><html lang="vi"><meta charset="utf-8"><title>E4A — ảnh chờ con người xác nhận</title>
<style>body{font:17px system-ui;max-width:1200px;margin:auto;padding:24px;background:#fafafa;color:#17212a}article{background:white;padding:15px;border:1px solid #ddd;margin:20px 0}img{max-width:100%}p{line-height:1.6}a{color:#075985}</style>
<h1>93 ảnh vùng mắt để con người xác nhận</h1>
<p><b>Chưa có nhãn mắt do người xác nhận trong gói này.</b> Nhận xét AI được lưu riêng và không dùng huấn luyện. Đây là 3 ảnh có chủ đích mỗi phiên; không đại diện toàn bộ video.</p>
<p>Nhìn ảnh gốc và phần phóng, rồi ghi từng mắt trong <a href="human_eye_review_queue.csv">bảng CSV chờ duyệt</a>. Nhấp ảnh để xem đủ kích thước. Phần trái là video thu nhỏ với hộp xanh; giữa là pixel vùng cắt phóng 8 lần; bên phải là đầu vào 32×16 phóng để xem. Phóng không thêm chi tiết.</p>
<p>Cho left_state và right_state, dùng <b>open / closed / indeterminate</b> (mở / đóng / không xác định). Giữ trống khi chưa xem. Ghi riêng blur (mờ), occluded (bị che), wrong_crop (cắt sai), missing_image (thiếu ảnh), glasses (kính), difficult_pose (góc khó), mỗi cột true / false / uncertain. Ghi reviewer, notes và human_review_completed=true sau khi thực sự xác nhận; lưu thành tệp mới. Không dùng KSS hoặc ngưỡng EAR để đoán nhãn mắt.</p>
<p>Không ép ảnh mơ hồ thành mở/đóng. Mắt trái/phải theo người được quay; mắt trái là nhóm điểm 42–47, thường ở bên phải ảnh chính diện. Nhãn này chỉ phục vụ kiểm định về sau.</p>'''+cards+'</html>'
    (out/'review_index.html').write_text(body,encoding='utf-8')

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'artifacts');p.add_argument('--unreviewed',action='store_true')
    a=p.parse_args();build(a.out,a.unreviewed)
