from common_runtime import *
from collections import Counter


def main():
    r=read(OUT/'results.json');v=read(OUT/'verification.json');d=load(OUT/'rolling_dataset.npz')
    checks={name:read(OUT/f'{name}.json') for name in (
        'verification','runtime_smoke','scheduler_verification','ui_verification',
        'preview_verification','visual_review')}
    assert all(check['status']=='passed' for check in checks.values()),'Finish current QA before publishing'
    p=load(POC/'outputs/recall_ba_20261206_run02/followup_scores.npz')
    future=rates(p['y'],p['F_MEAN_ba_prediction'].astype(bool),p['subjects'])
    lines=[
        '# Kết quả cửa sổ 120 giây, cập nhật mỗi 30 giây',
        '',
        'Ngày 09/12/2026. Đây là kết quả nghiên cứu trên DROZY, chưa phải hệ thống cảnh báo lái xe đã được kiểm chứng.',
        '',
        '## Việc đã hoàn thiện và cách mở',
        '',
        'Mở D:/test_cam/MO_DEMO_CANH_BAO.cmd. Chọn “Phát lại dữ liệu”, chọn phiên và bấm “Đến giây 120”. Hai thẻ bên phải trình bày KSS và PVT riêng. Chọn “Tiến 30 giây” để xem cách cập nhật; hoặc phát video liên tục. Các mô hình phát lại chưa được học người đang xem, nhưng cả nhóm người này đã từng được sử dụng trong các vòng phát triển trước.',
        '',
        'Nhánh KSS xuất kết quả đầu tiên tại giây 120 nếu đủ dữ liệu; sau đó cập nhật ở 150, 180, 210… Mỗi lần dùng 120 giây gần nhất. Bên trong là trung bình ba bộ số đo 60 giây, lệch nhau 30 giây. Giữ mốc miệng đầu phiên và mốc cá nhân theo đúng quy trình trước; mốc cá nhân không được coi là nhãn tỉnh táo.',
        '',
        'Có tab “Thử webcam”: camera chỉ mở khi người dùng bấm bắt đầu. Bản này dùng mô hình KSS mốc học trên toàn bộ nhóm nghiên cứu; lưu số đo, độ trễ và quyết định cục bộ. Có thể dùng lại mốc cá nhân khi vẫn cùng người, camera và bố trí. Đã kiểm bộ xử lý bằng khung hình có sẵn, chưa chạy kiểm nhận camera thật hay xác nhận độ chính xác trên webcam ánh sáng thường. PVT trực tiếp chưa được tích hợp.',
        '',
        '## Kết quả KSS',
        '',
        'Có 36 phiên của 14 người: 20 phiên KSS cao (≥6), 16 phiên KSS thấp (≤5). KSS là số người tham gia tự báo trước phiên, không phải đáp án cập nhật từng 30 giây. Vì vậy “phiên thấp có báo” chỉ nói rằng có ít nhất một đầu ra cao trong phiên mang nhãn thấp; không xác định chính xác số báo nhầm theo phút.',
        '',
        '| Cách chấm | Mô hình | Phiên cao có báo | Phiên thấp có báo | Thiếu kết quả |',
        '|---|---|---:|---:|---:|']
    for title,field in [('Ngay giây 120','first'),('Có ít nhất một lần báo từ 120 đến 600 giây','any')]:
        for arm,name in [('frozen','Giữ mô hình mốc'),('rolling','Học theo cửa sổ trượt')]:
            z=r[arm]['per_time']['120'] if field=='first' else r[arm]['any_high']
            lines.append(f"| {title} | {name} | {z['tp']}/{z['positive']} | {z['fp']}/{z['negative']} | {z.get('unknown',z.get('unknown_sessions',0))} phiên |")
    available=int(d['available'].sum());total=len(d['available'])
    lines += ['',f'Có kết quả ở {available}/{total} mốc dự kiến ({available/total:.1%}). Mốc thiếu được giữ là chưa đủ dữ liệu, không đổi thành KSS thấp.',
        '',
        'Tại giây 120, chỉ 15/16 phiên thấp đủ dữ liệu; phiên thấp còn lại được giữ là chưa đủ dữ liệu. Vì vậy mẫu số 15 trong bảng không thể đổi thành 16 rồi coi phiên thiếu là dự đoán đúng.',
        '',
        'Con số 16/20 của ứng viên nghĩa là 16 phiên cao có ít nhất một lần báo ở đâu đó trong giây 120–600. Không có nghĩa máy nhận ra 16/20 ở mỗi lần cập nhật: ngay giây 120 chỉ là 4/20; tại từng mốc số phiên cao có báo dao động từ 4 đến 10. Mô hình mốc nhận ra 14/20 ở giây 120, nhưng khi dùng liên tục lại có đầu ra cao ở 14/16 phiên mang nhãn thấp. Đây là đánh đổi quan trọng, không được che bằng số gộp cả phiên.',
        '',
        'Tách ứng viên theo cách lấy mốc cá nhân, vẫn chấm có ít nhất một lần báo trong phiên: nhóm phiên đầu nhận ra 1/2 phiên cao và báo ở 0/12 phiên thấp; nhóm có mốc từ phiên trước nhận ra 15/18 phiên cao và báo ở 1/4 phiên thấp. Chỉ hai phiên cao thuộc nhóm phiên đầu, nên chưa thể khẳng định hoạt động tốt khi một người mới bắt đầu dùng.',
        '',
        '![Số phiên có báo tại từng mốc](ket_qua_theo_thoi_gian.png)',
        '',
        ('Ứng viên đạt các điều kiện nội bộ đã đăng ký. Điều này chỉ đủ để tiếp tục nghiên cứu, chưa chứng minh cảnh báo đúng thời điểm trên người mới.' if r['gate_passed'] else
         'Ứng viên chưa đạt đầy đủ các điều kiện nội bộ đã đăng ký. Không dùng kết quả này để tuyên bố đã có cảnh báo liên tục đáng tin hoặc thay mô hình mốc. Bản phát lại giữ cả hai để xem rõ điểm được và mất.'),
        '',
        'Điều kiện đã đặt trước: trong cả phiên, bắt ít nhất 14/20 phiên cao và báo ở không quá 3/16 phiên thấp; ngay giây 120, bắt ít nhất 12/20 và báo ở không quá 3/16 phiên thấp; có kết quả ở ít nhất 95% mốc. Không sửa ngưỡng theo đáp án của người đang chấm.',
        '',
        f"Chi tiết điều kiện: {json.dumps(r['gate'],ensure_ascii=False)}.",
        '',
        '## PVT vẫn có đáp án để kiểm chứng dự báo tương lai',
        '',
        'PVT là bài kiểm tra phản ứng với tín hiệu. Ví dụ: dùng camera giây 60–120 để dự báo thời gian phản ứng trung bình trong giây 150–180 có ≥450 mili giây hay không, với ít nhất ba phản ứng hợp lệ. Khi phát lại, dự báo xuất ở giây 120; đáp án chỉ được gửi ra giao diện từ giây 180. Khoảng cách 30 giây tới đầu vùng đích không phải bằng chứng báo trước lúc bắt đầu ngủ 30 giây.',
        '',
        f"Giữ nguyên nhánh F_MEAN đã có: {future['tp']}/{future['positive']} khoảng tương lai chậm được dự báo; {future['fp']}/{future['negative']} khoảng dưới ngưỡng bị báo chậm, trên {future['n']} khoảng của {len(np.unique(p['subjects']))} người. Đây là phát lại kết quả cũ, không phải một kết quả huấn luyện mới.",
        '',
        'Nguồn PVT phát lại là followup_scores.npz trong outputs/recall_ba_20261206_run02, gồm 248 khoảng của 29 phiên. Bảng so sánh ghép KSS–PVT ngày 08/12 dùng 235 khoảng và đã học lại F_MEAN để các nhánh có cùng dữ liệu; bảng đó đạt 35/51 và 64/184. Hai bảng khác cả tập học và dự đoán, không dùng chênh lệch giữa chúng làm bằng chứng cải thiện. Bản demo giữ riêng nhánh dự báo đã lưu, không chấm lại phép ghép.',
        '',
        'Không cần thu lại toàn bộ hoặc huấn luyện lại từ đầu chỉ vì chưa có thời điểm bắt đầu buồn ngủ. DROZY tiếp tục dùng được cho hai việc: phân loại KSS theo nhãn phiên và dự báo PVT theo các khoảng có thời gian. Hỏi KSS nhiều lần sẽ cho đáp án tại nhiều mốc hơn, nhưng vẫn không cho một thời điểm sinh học bắt đầu buồn ngủ chính xác. PVT đo hiệu năng phản ứng, cũng không được đổi tên thành nhãn bắt đầu ngủ.',
        '',
        '## Phép kiểm đã thực hiện',
        '',
        'Trích lại tối đa 600 giây mỗi phiên; toàn bộ phần 180 giây đầu khớp chính xác các mảng đã lưu trước. Công thức số đo tại giây 120 được đối chiếu trên cả 36 phiên; điểm mô hình mốc chỉ được xuất và đối chiếu ở mốc đủ chất lượng. Phiên 4-1 có khoảng mất hình khoảng 1,257 giây nên bị giữ là chưa đủ dữ liệu tại giây 120; số liệu này không còn đủ đúng 36 đầu ra như bảng cũ.',
        '',
        'Thử cắt bỏ hoặc làm hỏng dữ liệu sau thời điểm xuất: kết quả trước đó không thay đổi. Mỗi lần chỉ được dùng mốc cá nhân đã sẵn sàng; phiên đầu dùng phần đầu của chính phiên đó, phiên sau có thể dùng mốc của phiên trước.',
        '',
        'Huấn luyện và chọn ngưỡng luôn tách theo người. Mỗi người được giữ ngoài cả bước học và chọn ngưỡng khi chấm họ. Các cửa sổ chồng lấn không được tính là người độc lập: tổng trọng số học bằng số phiên, cân bằng theo lớp/người/phiên. Ngưỡng ứng viên được chọn theo điểm lớn nhất mỗi phiên trong nhóm chọn ngưỡng, nhằm hạn chế phiên thấp có bất kỳ lần báo nào.',
        '',
        f"Hoàn tất {r['completed_fits']} lần học mới; phát lại {v['new_model_replays']} mô hình, kiểm {v['threshold_checks']} ngưỡng, {v['metric_cells']} ô kết quả và {v['pvt_timing_boundaries']} dự báo tại các mốc trước/sau khi có đáp án. {v['protected_files_unchanged']} tệp được bảo vệ giữ nguyên mã kiểm tra nội dung (SHA-256).",
        '',
        f"Độ lệch phương trình tối ưu logistic lớn nhất: {v['max_logistic_gradient']:.3g}; nhỏ hơn 0,00001: {v['gradient_below_1e5']}.",
        '',
        'Kiểm tra ban đầu phát hiện video gốc dùng cách nén trình duyệt Edge không giải mã được, dù chữ trên giao diện vẫn hiện. Đã tạo 36 bản xem H.264 riêng: số khung hình trùng và sai lệch mốc thời gian trong tệp video bằng 0. Video gốc, số đo dùng học và dự đoán cũ được giữ nguyên. Bộ kiểm giao diện nay yêu cầu có hình đã giải mã và video thực sự tiến khi phát, không chỉ kiểm chữ.',
        '',
        'Đã sửa lỗi tua sát đầu khung hình bị trình duyệt làm tròn xuống một khung trước: tua vào bên trong khung được chọn, giữ nguyên phép so thời gian nguồn. Phiên 4-1 nay hiện đúng chưa đủ dữ liệu ở mốc 120, không bị nhầm thành chưa đến mốc. Kiểm cả trước/sau giây 180: đáp án PVT không lộ trước khi khoảng đích kết thúc. Đã xem ảnh giao diện máy tính, màn hình hẹp và chế độ webcam chưa bật.',
        '',
        'Không có agent độc lập tham gia lượt này. Kiểm phần mềm không thay thế việc kiểm chứng mô hình trên người mới. Mô hình mốc trong phát lại giữ nguyên các mô hình theo người của lượt trước; bản xuất để thử webcam được học trên các mốc 120 giây đủ chất lượng trong nhóm phát triển. Không dùng điểm bản xuất này để chấm lại nhóm đã học.',
        '',
        '## Giới hạn và phần nên giữ để hoàn thành trong thời gian còn lại',
        '',
        'Giữ kết quả KSS tại 120 giây như một phân tích trạng thái có phạm vi rõ; giữ PVT làm nhánh dự báo tương lai với thời gian đích cụ thể. Dùng bản phát lại để trình bày khi nào máy có đầu ra, dữ liệu nào được dùng và khi nào có đáp án. Không gộp hai nhánh bằng quy tắc “một trong hai báo thì báo” thành một cải thiện đã được chứng minh.',
        '',
        'Nếu kiểm nhận webcam: mở tab webcam, giữ khung hình ổn định, chạy tối thiểu 3 phút và xem mốc 120/150/180 cùng nhật ký độ trễ, tỷ lệ mẫu đủ chất lượng. Đây là kiểm chương trình chạy được; muốn đo đúng sai cần đáp án phù hợp và người chưa tham gia phát triển.',
        '',
        'Chưa có nhãn KSS thay đổi theo từng phút, chưa có kiểm chứng người ngoài DROZY, chưa có kiểm camera thật trong lượt tự động này. Mốc cá nhân có thể làm giảm khác biệt giữa người nhưng không chứng minh một người đang tỉnh hay buồn ngủ khi lấy mốc. Camera ánh sáng thường cũng khác video hồng ngoại dùng để học.',
        '',
        'Ngưỡng chất lượng: mỗi đoạn 60 giây cần ít nhất 360 mẫu quan sát, ít nhất 50% mẫu có điểm mặt, mẫu đầu/cuối sát biên không quá 0,25 giây và không có khoảng trống giữa mẫu dài hơn 1 giây. Cần đủ cả ba đoạn con. Điều kiện này kiểm sự đầy đủ của dữ liệu, không khẳng định điểm mặt là đúng hoặc mắt luôn nhìn rõ.',
        '',
        '## Tệp để kiểm tra',
        '',
        '- protocol.json / quality_specification.json: phạm vi và quy tắc đặt trước.',
        '- results.json / scores.npz / models_and_folds.json: kết quả, điểm, người học/người chấm.',
        '- rolling_details.json: chất lượng tại từng mốc.',
        '- verification.json / runtime_smoke.json / ui_verification.json: phép kiểm mô hình, phần mềm và giao diện.',
        '- scheduler_verification.json: kiểm lịch 120/150/180 bằng đồng hồ và thiết bị giả lập, không dùng camera thật.',
        '- preview_verification.json / visual_review.json: kiểm bản video tương thích và xem ảnh giao diện.',
        '- ket_qua_theo_thoi_gian.png: kết quả tại từng lần cập nhật; không phải đường thay đổi KSS thật.',
        '- exports/: hai mô hình học trên toàn bộ nhóm để thử nghiệm; không dùng chấm lại nhóm đã học.',
        '- replay/: dự đoán giữ ngoài theo người và đồng hồ khớp từng khung hình.',
        '- webcam_sessions/: chỉ xuất hiện nhật ký mới khi bạn chủ động mở camera.']
    (OUT/'KET_QUA_VA_CACH_DUNG.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(OUT/'summary.json',dict(status='complete_research_scope',candidate_gate_passed=r['gate_passed'],
        first120={a:r[a]['per_time']['120'] for a in ('frozen','rolling')},
        any_high={a:r[a]['any_high'] for a in ('frozen','rolling')},availability=available/total,
        per_time={a:r[a]['per_time'] for a in ('frozen','rolling')},
        reference_strata={a:r[a]['reference_strata'] for a in ('frozen','rolling')},
        registered_gate=r['gate'],qa={name:check['status'] for name,check in checks.items()},
        decision='research_replay_only; candidate_not_promoted',
        any_high_interpretation='At least one high output in 120-600s, not sensitivity at every update',
        future_archived=future,missing_reasons=dict(Counter(d['reason'][~d['available']].tolist())),
        future_prediction_source='outputs/recall_ba_20261206_run02/followup_scores.npz',
        future_combination_235='Separate retraining/evaluation; do not infer improvement from differing counts',
        implemented=['causal120s_stride30_features','heldout_evaluation','model_exports',
                     'video_and_PVT_clock_replay','future_answer_release_gate','opt_in_webcam_KSS_code',
                     'browser_compatible_previews','decoded_frame_and_seek_verification'],
        not_validated=['dynamic_true_KSS','sleep_onset_lead_time','physical_webcam_acceptance','live_PVT','external_people']))
    dump(OUT/'status.json',dict(status='complete',scope='research_replay_and_webcam_code',
                               webcam_hardware_test='not_performed',candidate_gate_passed=r['gate_passed']))
    source_files=list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*.html'))+[POC.parent/'MO_DEMO_CANH_BAO.cmd']
    dump(OUT/'source_snapshot.json',{str(p):sha(p) for p in source_files})
    print('REPORT',OUT/'KET_QUA_VA_CACH_DUNG.md',flush=True)


if __name__=='__main__':main()
