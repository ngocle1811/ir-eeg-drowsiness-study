"""Verify final archives, then produce an evidence-based Vietnamese delivery report."""
import json
import re
import zipfile
from pathlib import Path
from core import atomic_json, file_hash
from verify_delivery import OUT,HERE

def main():
    inv=json.loads((OUT/'package_inventory.json').read_text('utf-8'))
    integrity=[]
    for item in inv:
        path=OUT/'bundles'/(item['bundle']+'.zip')
        assert file_hash(path)==item['zip_sha256']
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            prefix=item['bundle']+'/'
            assert not any(n.startswith(prefix+'work/') for n in z.namelist())
            manifest=json.loads(z.read(prefix+'dataset/manifest.json'))
            assert manifest['dataset_hash']==item['dataset_hash']
            if item['reviewer_id']!='COORD':
                assert not any(n.startswith(prefix+'private/') for n in z.namelist())
                for n in z.namelist():
                    if n.startswith(prefix+'dataset/') and n.endswith('.json'):
                        data=z.read(n).decode('utf-8');assert 'kss_self_report' not in data and 'original_key' not in data
            for name in ['core.py','server.py','launcher.py','stop.py']:
                assert z.read(prefix+'app/'+name)==(HERE/name).read_bytes()
            for name in ['index.html','style.css','app.js']:
                assert z.read(prefix+'app/web/'+name)==(HERE/'web'/name).read_bytes()
            for n in z.namelist():
                if n.startswith(prefix+'app/') and n.endswith(('.py','.js','.html','.css')):
                    source=z.read(n).decode('utf-8')
                    assert not re.search(r'[dD]:[\\/]',source),n
            config=json.loads(z.read(prefix+'reviewer.json'));assert config['reviewer_id']==item['reviewer_id']
        integrity.append(dict(bundle=item['bundle'],crc_all_files=True,sha256_matches_inventory=True,
                              source_matches_release=True,private_isolated=True,no_labels_shipped=True,workspace_id=config['workspace_id']))
    assert len({x['workspace_id'] for x in integrity})==3
    atomic_json(OUT/'verification/archive_integrity.json',integrity)
    audit=json.loads((OUT/'sync_audit.json').read_text('utf-8'))
    media=json.loads((OUT/'verification/media_checks.json').read_text('utf-8'))
    portable=json.loads((OUT/'verification/portable_checks.json').read_text('utf-8'))
    roundtrip=json.loads((OUT/'verification/http_roundtrip.json').read_text('utf-8'))
    assert roundtrip['save_export_restart_restore_exact'] and roundtrip['restore_into_empty_workspace_exact']
    samples=sum(len(x['samples']) for x in media['samples']);max_mae=max(p['luma_mae_0_to_255'] for s in media['samples'] for p in s['samples'])
    rows='\n'.join(f"| {i['bundle']}.zip | {i['zip_bytes']:,} | {i['zip_bytes']/1_000_000:.2f} | {i['bytes_unpacked']/1_000_000:.2f} |" for i in inv)
    syncrows='\n'.join(f"| {s['id']} | {s['original_key']} | {'Luyện tập' if s['role']=='practice' else 'Bộ thử'} | {s['decoded_count']:,} | {s['source_end']:.3f} | {s['missing_gap_count']} | {s['max_gap_seconds']:.3f} |" for s in audit['sessions'])
    hashes='\n'.join(f"- `{i['bundle']}.zip`: `{i['zip_sha256']}`" for i in inv)
    report=f'''# Bàn giao công cụ chấm nhãn cục bộ

Ghi nhận bàn giao: 05/11/2026, múi giờ UTC+7. **Đã có ứng dụng và ba gói portable chạy được qua chương trình phía máy người chấm. Chưa nghiệm thu giao diện thật trong trình duyệt.** Không tuyên bố toàn bộ tiêu chí bàn giao đã đạt.

## Việc làm trước mắt

Giải nén [gói A](bundles/review_A.zip) và [gói B](bundles/review_B.zip) riêng cho từng người; điều phối giữ [gói điều phối](bundles/coordinator.zip). Đọc HUONG_DAN.html trong gói rồi mở BAT_DAU.vbs hoặc BAT_DAU.cmd. Các gói hiện không có nhãn người thật, không có nhãn giả hoàn tất. Gói A/B không có bảng nối nguồn hoặc điểm tự báo đầu phiên. Chưa gửi tệp cho ai và không đăng website.

Trước khi giao người chấm chính thức, cần xác nhận các bước còn trống trong [bảng kiểm giao diện](../../tools/temporal_annotation/KIEM_TRA_GIAO_DIEN_THU_CONG.md). Máy chủ và kho nhãn đã kiểm tự động; việc này không thay cho xem bố cục và thao tác thật.

## Tệp bàn giao và dung lượng

| Tệp | Byte ZIP | MB ZIP (1 MB = 1.000.000 byte) | MB sau giải nén, chưa gồm nhãn |
|---|---:|---:|---:|
{rows}

Cả A/B cùng mã dữ liệu `{inv[0]['dataset_hash']}`, cùng video/hướng dẫn/danh sách việc. Ba workspace_id khác nhau. Python 3.12.10 x64 và PyAV 18.1.0 kèm trong runtime; không cần cài Python/Node trên máy nhận. Đã chạy thử ở cùng máy Windows với PATH trống và PYTHONHOME/PYTHONPATH không trỏ vào Python hệ thống; **chưa thử trên một máy Windows sạch khác**. Chưa kiểm thao tác hai lần bấm VBS/CMD qua giao diện Windows.

Mã nguồn nằm tại [tools/temporal_annotation](../../tools/temporal_annotation/README.md). Hướng dẫn [sử dụng](../../tools/temporal_annotation/HUONG_DAN.md), [protocol_v0](../../tools/temporal_annotation/protocol_v0.md), [từ điển dữ liệu/schema](../../tools/temporal_annotation/TU_DIEN_DU_LIEU.md) cũng có trong gói.

## Bộ được chọn và thời gian

Kiểm kê thực tế: {audit['source_video_count']} video gốc, {audit['source_video_bytes']:,} byte. Sáu phiên của bốn người (1,2,4,6) thuộc phần phát triển của lượt chia người số 0; một phiên luyện tập của người 5 tách riêng. Chọn cố định, có thể tái lập; điểm tự báo dùng chọn bộ thử phủ 2,3,6,7,8,9, gồm 6 vốn bị loại trong bài phân loại cũ. Không dùng cờ usable cũ làm tiêu chí mặc định.

| Mã giả danh | Nguồn (chỉ điều phối) | Vai trò | Khung giải mã | Cuối thời gian nguồn (giây) | Khoảng gián đoạn lớn | Lớn nhất (giây) |
|---|---|---|---:|---:|---:|---:|
{syncrows}

Sáu phiên thử dài tổng 3.599,783 giây (xấp xỉ 60 phút), có **714 đoạn đầy đủ 5 giây/người**, thêm sáu đuôi ngắn tách khỏi mẫu mức chuẩn nhưng vẫn rà sự kiện. Hai người chấm cùng 714 đoạn, không phải hai tập video không giao nhau.

Đã giải mã tất cả khung của bảy phiên, đối chiếu số dòng timestamps, kiểm miền chỉ số interpIndices thực tế bắt đầu 1 (decoded_id trong ứng dụng bắt đầu 0). Kiểm mọi thời điểm khung của bản xem sau mã hóa; không thêm/bớt khung. Ví dụ S01/1-2: MP4 gốc gần 633 giây trong khi mốc nguồn cuối là 599,950 giây; vì vậy không dùng số khung/30 hoặc currentTime như thời gian thí nghiệm.

Bản xem H264 CRF18 dùng thời điểm khung biến thiên (VFR), bằng elapsedtime/1000 trừ mốc nguồn đầu. Đây là bản nén xem, không tuyên bố giống từng điểm ảnh; MP4 gốc giữ nguyên trong gói để giải mã khung đặt biên. Đã kiểm {samples} mẫu đầu/giữa/cuối và hai phía gián đoạn lớn nhất; sai khác độ sáng trung bình lớn nhất {max_mae:.3f}/255 giữa mẫu tương ứng nguồn và bản xem. Đây là phép kiểm ảnh tương ứng, không phải đánh giá nhãn.

missing_ranges ghi khoảng cách khung lớn hơn 1,5 lần trung vị khoảng cách nguồn của phiên. Ngoài ra unobserved_reference_grid_ranges ghi **mọi vị trí phải nội suy trên lưới tham chiếu 30 Hz**, gồm cả lấy mẫu 15 Hz bình thường; không gọi tất cả là lỗi mất khung. Không tạo ảnh nội suy. Phạm vi hợp lệ kết thúc ở dấu thời gian khung cuối, không tự suy thêm hỗ trợ sau khung đó.

[sync_audit.json](sync_audit.json), [kiểm mẫu ảnh](verification/media_checks.json) và [bảng nối/chọn/loại](coordinator_private/selection.json) là bằng chứng chi tiết. Không có phiên đã chọn nào bị loại do lỗi giải mã/ánh xạ. Danh sách không giao trong inventory phân biệt dành riêng theo fold0, không chọn từ phát triển, luyện tập, bộ thử. Sáu ô người/phiên không có video được ghi riêng theo README: 7-1 chưa thực hiện; 9-1,10-2,12-2,12-3,13-3 mất do sự cố sao lưu.

**Giới hạn chia người:** các thí nghiệm cũ dùng chia người luân phiên; chưa xác lập một tập đánh giá cuối chưa từng dùng trên toàn dự án. Đợt này là phát triển. **Giới hạn đồng bộ:** đã kiểm video ↔ dấu thời gian nguồn, chưa kiểm lại với điện não EEG/Cam-Sync.

## Các phép kiểm đã chạy

| Nhóm | Kết quả và bằng chứng |
|---|---|
| Kho nhãn và quy tắc | 25 phép kiểm Python đạt: thang tắt/bật theo giao việc, bản nháp/hoàn thành/unknown, biên sai, xuyên 5 giây, chồng loại, cờ cắt, phạm vi rà, lịch sử/hoàn tác, phiên bản nhiều tab, lỗi ghi chính/lỗi backup, sao lưu phục hồi, nhập lặp/sai bộ/người/hash/schema/protocol/xung đột, đối chiếu giữ nguyên bản độc lập. [Log](unit_test_results.txt) |
| JavaScript | node --check đạt; sáu nhóm logic bằng DOM giả lập đạt, gồm lỗi lưu giữ ghi chú có dấu, không hiện đã lưu khi lỗi, chặn phím trong ô nhập, khóa biên chưa xác nhận, nháp sự kiện dở và thử lưu lại sau lỗi. **Không phải trình duyệt thật** |
| Thời gian và ảnh | Giải mã/kiểm PTS toàn bộ bảy phiên; 35 mẫu ảnh tương ứng; [ảnh nguồn minh họa cần duyệt](verification/source_frames/S01.png), không phải ảnh chụp giao diện hoặc đáp án nhãn |
| Máy chủ | Chỉ nghe 127.0.0.1, HTTP Range trả đúng byte; từ chối đường dẫn private/database/mã nguồn/video gốc; kiểm mã phiên yêu cầu ghi. Không thấy KSS phiên trong API người chấm/manifest |
| Portable | Đổi sang đường dẫn có dấu và khoảng trắng, PATH/Python ngoài bị loại khỏi môi trường; mở đúng runtime, giải mã ảnh gốc, mở launcher lần hai dùng lại kho; cổng chỉ định bận bị từ chối. [Kết quả](verification/portable_checks.json) |
| Lưu/khôi phục thật qua API | Một bản nháp trống có ghi rõ dữ liệu giả, lưu bằng runtime kèm gói → xuất → tắt → mở lại → nhập kho trống → so bản ghi chính xác → nhập lại không nhân đôi; revision cũ HTTP 409. Mọi dữ liệu thử chỉ ở verification. [Kết quả](verification/http_roundtrip.json) |
| ZIP cuối | Kiểm CRC mọi tệp, SHA-256 khớp inventory, app trong ZIP khớp mã nguồn, không có work/nhãn, không có private trong A/B, cùng public manifest, ba kho khác mã. [Kết quả](verification/archive_integrity.json) |

## Phần chưa kiểm được và giới hạn

1. **Giao diện thật, ảnh chụp giao diện, phát/tua/replay/zoom/phím tắt qua trình duyệt, màn 1366×768 và 1920×1080 ở 100%/125%: chưa xác nhận.** Công cụ điều khiển kết thúc với thông báo “could not determine the current browser URL on Windows with enough confidence to enforce policy”. Không dùng ảnh dựng hoặc ảnh nguồn để giả làm bằng chứng giao diện. Mã đã có các chức năng, nhưng chưa đủ căn cứ ghi đã kiểm thao tác thật.
2. Chưa kiểm trên máy vật lý thứ hai hoặc nhiều phiên bản Chrome/Edge. Phép thử portable hiện có giới hạn cùng máy Windows, dù đã cô lập đường tìm Python.
3. Protocol v0 là thử nghiệm, chưa có người duyệt thang ba mức hoặc ảnh đáp án chuẩn. Điểm quan sát 1–9 mặc định tắt; chỉ có cấu hình tập con và kiểm quy tắc dữ liệu, chưa có hướng dẫn phân biệt chín mức để mở rộng chấm.
4. Ghép sự kiện ưu tiên IoU lớn nhất một-một, cùng loại và đúng bên; không tuyên bố tối ưu toàn cục hoặc chuẩn y khoa. Báo riêng ứng viên; không tự lấy trung bình A/B. Kappa có trọng số không chứng minh độ chính xác KSS tự báo; mẫu ít/một mức được báo giới hạn.
5. Không huấn luyện mô hình, không tự tạo bộ học hoặc nhãn tương lai âm tính, không gán nhãn người thật. Không sửa dữ liệu gốc, trọng số hoặc kết quả thí nghiệm cũ.

## Mã nhận biết tệp ZIP

{hashes}
'''
    (OUT/'BAO_CAO_BAN_GIAO.md').write_text(report,encoding='utf-8')
    (OUT/'BAT_DAU_TU_DAY.md').write_text('''# Mở bộ chấm video

Đọc BAO_CAO_BAN_GIAO.md trước: bản chạy đã có, nhưng kiểm trực quan giao diện còn chưa được xác nhận do công cụ trình duyệt dừng.

- Người A: bundles/review_A.zip
- Người B: bundles/review_B.zip
- Người điều phối: bundles/coordinator.zip

Giải nén gói đúng người → đọc HUONG_DAN.html → mở BAT_DAU.vbs (hoặc BAT_DAU.cmd) → đọc hướng dẫn/luyện tập → chấm mức → khóa mức → rà sự kiện và xác nhận khoảng đã rà → xuất JSON. Chỉ chuyển JSON cho điều phối. Không chuyển nhãn thử trong verification cho người chấm.
''',encoding='utf-8')
    print('PASS final archive integrity; wrote BAO_CAO_BAN_GIAO.md',flush=True)

if __name__=='__main__':main()
