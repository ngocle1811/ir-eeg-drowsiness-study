# Xưởng video IR cục bộ

**Cập nhật giao diện tự động:** mở `http://127.0.0.1:8766` để dùng một màn hình gồm giao việc, tiến độ và việc cần người duyệt. Sáu trang cũ chỉ còn trong mục chi tiết kỹ thuật.

**Sửa theo nhận xét “trông như diễn”:** nhận xét độ tự nhiên được lưu riêng ở mục **Cảm giác khi xem** trên thẻ video. Chọn “Đồng ý dùng nội dung” chỉ xác nhận phần động tác/hình ảnh dùng được, không có nghĩa video đã giống buồn ngủ. Video sinh vẫn không có nhãn O/KSS. Cặp thử sửa có mã riêng và giữ nguyên lịch sử video cũ; mỗi cặp hai video cùng cảnh, chưa tự mở rộng qua cổng A/B. Chỉ đọc chuỗi thật cục bộ để viết mô tả không đồng nghĩa được tải chuỗi thật lên Flow. Chi tiết lần sửa 11/11: `outputs/flow_realism_revision_20261111/DOI_CHIEU_THAT.md`.

Sau khi người dùng đã xem, xác nhận và đánh giá **cả cặp tự nhiên**, thao tác `continue_feedback` có thể dựng lô lặp **bốn video trên hai cảnh**. Tool chép nguyên mô tả hành động, lưu bản chụp hai nhận xét gốc và dùng cùng ảnh trong mỗi cặp. Lô này kiểm xem hướng đã duyệt có lặp lại được; không tự chọn người thắng so sánh phương pháp A, không mở cổng B và không coi đánh giá tự nhiên là nhãn buồn ngủ. Quyền ảnh, nguồn người giữ lại, giữ chỗ ngân sách và đối soát lần gửi vẫn áp dụng. CLI dùng cùng quy tắc qua `action continue_feedback --input <JSON>`; không tự gửi nếu chưa tiếp tục tiến trình ở trang chính.

**Thử đa dạng bằng chữ:** cặp sửa có thể dùng `method=text_only` ở nhóm `TEXT_C/TEXT_D`, không gắn PNG. Hồ sơ cần ghi `requested_persona_id` và `identity_consistency=unverified`; mã ngoại hình yêu cầu không được đếm như người thật mới. Thao tác `activate_feedback` chỉ bật tối đa hai cặp đã chuẩn bị, giữ cùng hồ sơ trong mỗi cặp và vẫn kiểm nguồn giữ lại/ngân sách. Ảnh dùng đo mô tả camera ở máy vẫn nằm trong quan hệ nguồn dù không tải lên Flow. Khi đối chứng chưa được đánh giá tự nhiên, chỉ sửa theo nhận xét; không dùng thao tác lặp nguyên lô như thể mọi đầu ra đã đạt.

**Kiểm giảm chi tiết không dùng credit:** thao tác tự động `local_comparison` nhận `id,parent_clip_ids` (hai clip đã được người thật duyệt vùng mắt) và `scales` (hai tỷ lệ). Tool dùng cùng tỷ lệ cho cả hai clip, tạo bốn bản Q10 trên máy và đưa vào hộp chờ duyệt cùng nút xem bản gốc. Giảm xuống rồi phóng lên chỉ giúp so trong cùng khung phát, không tạo chi tiết mới và không mô phỏng chính xác camera NoIR. Lượt cục bộ không gọi Flow, không tăng số video nhà cung cấp hay số người độc lập. Bản gốc và nhận xét cũ giữ nguyên; mỗi bản biến đổi phải được xem lại mức rõ mắt và không tự kế thừa quyết định người thật. Hộp chờ chỉ nhận biến đổi đã đăng ký trong lô, không tự lôi video thử cũ vào. Ghi đúng hành động quan sát hoặc chưa chắc; không gán Q10 thay cho động tác mắt và không quy đổi thành O/KSS.

Cùng thao tác có thể nhận `variants` thay cho `scales`, gồm đúng hai phép biến đổi Q08 (rung ảnh bằng dịch vị trí), Q10 (giảm chi tiết) hoặc I04 (bỏ khung). Ví dụ `[{"scenario_id":"Q08","parameters":{"max_translation_px":3,"seed":17}},{"scenario_id":"I04","parameters":{"drop_every":6}}]`. `seed` là mã cố định để tạo lại cùng chuỗi dịch vị trí; đây không phải nhãn hành động. Hai clip nguồn dùng cùng tham số. Bản bỏ khung giữ thời gian gốc, có danh sách khung bị bỏ và các khoảng thiếu ảnh; không nội suy và không lưu khoảng nhãn đi qua phần thiếu. Không dùng biến đổi này để tuyên bố đã khớp rung/exposure vật lý của camera NoIR.

**Kết nối tài khoản đang dùng:** đã ngừng đường yêu cầu đăng nhập trong Chrome do Playwright mở. Google đã từ chối cách đăng nhập đó trong phiên thực tế. Dùng tiện ích [Kết nối tab Flow](chrome_extension/CAI_DAT.md) trong đúng hồ sơ Chrome đang có Pro. Bấm **Nối tab Flow đang dùng** trên màn hình chính để lấy mã. Không sao chép cookie/mật khẩu, không chuyển hồ sơ, không dùng cờ che giấu tự động hóa.

**Đã kiểm trên Flow thật ngày 11/11/2026:** tạo video mới bằng chữ và ảnh tham chiếu, chọn Omni 1.2 Flash / 8 giây / 720p / một đầu ra, đọc giá 24 credit, nối mã tài sản, tải kích thước gốc và giải mã video. Dữ liệu thật của lượt này được lưu trong `videos`, khác lần kiểm tải video cũ ở `connection_checks`. Giá được đọc lại trước mỗi lần gửi.

**Quyền và ngân sách hiện tại:** người dùng đã cho phép các PNG của lượt đang mở gửi tới Flow và yêu cầu dùng đến hết số credit hiện có. Đã đọc 1.050 credit và ghi làm trần cả đợt, không mua thêm, không chuyển sang API USD. Quyền này không tự áp dụng video nguồn hoặc tệp mới ngoài phạm vi ảnh đã cho phép. Ảnh thêm viền giữ nguyên nội dung có liên kết về PNG cha và quyền tương ứng.

**Chưa kiểm:** API trả phí; mô hình API tự nhận xét nội dung; ảnh với vai trò khung đầu/khung cuối hoặc động tác. Vai trò ảnh đã kiểm là mẫu bố cục/ánh sáng (`scene_style`). Ảnh có thể được trợ lý chọn làm mẫu cảnh sau khi có quyền dùng; quyết định máy và mã băm được lưu riêng, `human_approved` không tự đổi thành đúng. Khung đầu vẫn cần xác nhận của người thật.

Mục tiêu **Toàn bộ tình huống đủ điều kiện** dựng 72 yêu cầu: A 8, B 12, rồi 52 yêu cầu mở rộng cho 26 tình huống còn lại × hai nhóm tham chiếu. Việc tạo B chờ người duyệt toàn bộ A và chọn cách tạo; phần mở rộng chờ đủ đối chứng B đã duyệt và ảnh đầu vào mô hình đã kiểm. Bảy tình huống cần camera OV5647 thật và hai tình huống để lượt sau không được tự gửi. Ba biến đổi cục bộ có công cụ riêng; chưa tự coi biến đổi là nhãn đã duyệt.

Bạn chỉ cần dùng trang chính:

1. Nối Flow một lần. Trang tự hiện **đã nối**, tự ẩn hướng dẫn cài đặt khi kết nối sẵn sàng.
2. Nhập trần credit cho lô và tên người duyệt, bấm **Bắt đầu tự động**. Tool chuẩn bị, kiểm giá, giữ chỗ chi phí, gửi, nhận tệp và kiểm video. Hết trần thì dừng; không hỏi lại từng yêu cầu trong phạm vi đã cho phép.
3. Chỉ xử lý các thẻ xuất hiện ở **Cần bạn xử lý**: quyền/ảnh mẫu, quyết định về video, hoặc lần gửi cần đối soát. Với video, xem tốc độ gốc, chọn điều thật nhìn thấy và phần dùng được rồi đồng ý, lưu chưa chắc hoặc loại. Chưa biết cách cắt ảnh vào mô hình vẫn lưu được nhận xét; video chưa được xuất làm dữ liệu học.

Khi tool chạy, dành tab Flow đã nối cho tool; không tự tạo/sửa ảnh tham chiếu trong cùng tab cùng lúc. Có thể tách chính tab đó sang cửa sổ Chrome riêng, vẫn giữ tài khoản. Tiện ích mới dùng bộ chờ của tiến trình nền để tránh lỗi giới hạn bộ đếm thời gian ở tab nền. Để cửa sổ mở, không thu nhỏ khi cần hỗ trợ điều khiển giao diện. Nếu trang bị tải lại giữa gửi và mất ánh xạ, tool dừng đối soát thay vì gửi lại. Khi Flow vẽ lại các ô cũ, tool đối chiếu câu lệnh đang tạo và loại các ảnh xem trước đã có để nhận đúng ô mới.

Ảnh trong danh sách Flow và ảnh đã gắn có thể dùng hai URL khác nhau. Tool kiểm tên tệp duy nhất, số ảnh, tỷ lệ và sai khác điểm ảnh nhỏ do nén; giữ PNG gốc cùng kết quả đo trong báo giá. Kiểm này chỉ xác nhận ảnh được gắn, không xác minh chi tiết mắt hay nhãn hành động.

Tải video qua nút **kích thước gốc** của Flow, không chọn tăng độ phân giải. Tool chỉ nhận một tệp mới trong thư mục tải đã cấu hình và dừng nếu có nhiều video tải đồng thời. Không đổi nơi tải mặc định của Chrome trong lúc chạy. Nếu bạn dùng thư mục khác, cấu hình `flow.download_dir` trước khi bắt đầu.

Các mục dưới đây giữ hướng dẫn thao tác/CLI nâng cao từ bản trước. Phần Chrome/CDP cũ không còn là đường kết nối mặc định; dùng hướng dẫn tiện ích ở trên.

Mở từ PowerShell tại `D:\test_cam`:

```powershell
.\ir_eeg_poc\tools\synthetic_video_workbench\START.cmd
```

Ứng dụng ở **http://127.0.0.1:8766**. Giữ cửa sổ lệnh đang chạy; bấm Ctrl+C để đóng máy chủ. Mở lại cùng lệnh sẽ tiếp tục lượt được ghi trong `latest_run.txt`, gồm ảnh, video, nhận xét và lịch sử. Không cần khóa API để dùng các bước cục bộ. Muốn không mở trình duyệt tự động: `START.cmd -NoOpen`. Tiện ích Flow hiện nối cố định cổng 8766. `START.cmd -Port 8767` chỉ dùng phần cục bộ/API, không tự chuyển cổng tiện ích.

## Việc nên làm trước

1. **Nguồn thật:** xem hai nguồn DROZY minh họa hoặc nhập tệp của thư mục đã cho phép. Ghi mã người/phiên/nhóm nguồn và nhóm chia. DROZY là nguồn tham khảo từ Kinect, khác camera đích OV5647 NoIR. Chưa có video OV5647; lens, đèn, bo mạch và các mục chưa biết giữ `unknown`.
2. **Ảnh tham chiếu:** trích ít ảnh, mở PNG gốc và rà video quanh ứng viên ở tốc độ 1×. Khoảng một giây/ảnh chỉ để chọn bố cục; một chớp 0,2 giây có thể nằm hoàn toàn giữa hai ảnh. Duyệt vai trò mỗi ảnh rồi tạo hồ sơ đo. Chỉ nhập quyền tải lên `approved` khi có bằng chứng quyền dùng; quyền xem cục bộ chưa phải quyền gửi lên Google.
3. **Hàng đợi tạo:** ghép hành động với hồ sơ. Lô A có 8 ô: E01/E05 × chỉ chữ/có ảnh × hai lần lặp. Hai vị trí REF_A/REF_B là chỗ chờ điền, không tự là hai nhân vật đã có. Model giữ Omni 1.2 Flash. Xem prompt trước khi xuất gói. Gói chưa được xuất nếu ảnh chưa duyệt/quyền chưa rõ.
4. **Video và nhận xét:** nhập video cục bộ hoặc tải tệp bằng nút chọn. Công cụ giữ bản gốc, chép vào lượt riêng và kiểm giải mã. Nhận xét lưu được dù chưa đặt mốc. Đã lưu, đã xem và đã xác nhận là ba trạng thái riêng. Khung bằng chứng lấy từ bộ giải mã, có PTS; không lấy ảnh chụp cửa sổ.
5. **Nhóm dữ liệu:** khai báo người giữ lại trước khi chọn nguồn. Xuất sáu bảng khi cần bàn giao. Nếu chưa có clip đủ điều kiện thì `dataset_manifest` có 0 dòng là đúng, không tự lấp bằng nhãn chưa duyệt.
6. **Chi phí / tiến độ:** trần mặc định 0 và lô tạm dừng. Chỉ bật lô khi đã có phạm vi cho phép cùng báo giá thật cho đúng model, thời lượng và số đầu ra. Ghi lần gửi trước khi gửi thủ công để giữ chỗ chi phí. Không dùng dự toán 24 credit/clip như hóa đơn thật.

**Đi tiếp khi nào:** đủ E01/E05 hợp lệ của đường chọn, toàn bộ 8 ô A đã được người xem/duyệt, ảnh vào mô hình đã kiểm và có quyết định A thì mới gửi B. Sau B, mỗi REF cần đủ ba cặp mắt/đầu/miệng đã duyệt mới mở rộng. Không đạt thì bổ sung đúng ô thiếu hoặc sửa prompt riêng ô, lưu lý do. Không sinh vô hạn.

## Mức đã chạy thực tế

| Phần | Mức xác minh |
|---|---|
| Local Python + SQLite + sáu màn hình | Kiểm chức năng bằng pytest và HTTP. Có chạy trên video hiện có. |
| Trích DROZY | Đối chiếu 4 ảnh theo từng pixel, chỉ số, PTS, time_base và giây nguồn với bản đồ đã xác minh ở nhiệm vụ 01. |
| Manual import | Kiểm xuất ZIP có prompt/ảnh/ánh xạ trong dữ liệu thử và nhập/giải mã video cục bộ thật. Chưa gửi gói đó cho Flow để sinh mới. |
| Gemini API Omni 1.2 | Đã đọc tài liệu chính thức hiện tại; mã dùng **Interactions API** và giải mã video từ `steps[].content[]` của REST. Kiểm bằng phản hồi giả lập. **Chưa gọi tạo video tính phí, chưa kiểm khóa/tài khoản thật.** |
| Flow qua tiện ích (`flow_managed`) | Đã tạo mới bằng chữ và ảnh mẫu được phép, kiểm báo giá, nối tài sản, tải và giải mã video 720p/8 giây. Đã xử lý thử hai lần cần nối lại kết quả; không gửi trùng. Tiến trình chạy trong máy chủ trang chính. |
| Flow/CDP cũ (`flow_browser`) | Đường thử cũ, chưa xác minh; không phải đường mặc định. Không dùng để đăng nhập lại hoặc coi là thay thế phiên tiện ích đã nối. |
| Review provider | Người dùng duyệt qua UI; tạo gói Codex-assisted và nhập đề xuất máy riêng. **Chưa có mô hình API tự chấm mắt/miệng/đầu**, chưa đo độ đúng của máy chấm. |

Không tìm được connector Google Flow phù hợp trong kết quả tìm plugin phiên này. Điều này không khẳng định toàn bộ danh mục tương lai không có connector. Không tự đổi qua dịch vụ/model khác.

Nguồn hợp đồng API: [Omni chính thức](https://ai.google.dev/gemini-api/docs/omni), [công bố Omni 1.2](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemini-omni-1-2-flash/), [credit Flow](https://support.google.com/flow/answer/16526234?hl=en). Chi tiết tài liệu thu được và giới hạn kiểm ghi trong `connection_verification.json` của lượt bàn giao; nguồn giá có thể thay đổi và phải kiểm khi chạy. Không copy API Veo sang Omni.

## Các lệnh dùng chung với skill

CLI (command-line interface) là cách gọi chương trình bằng lệnh. UI, CLI, worker và skill đều dùng `core.py`, không có một bộ quy tắc riêng cho mỗi đường.

```powershell
# Tạo lượt mới, không ghi đè lượt cũ
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py init

# Đọc trạng thái / khả năng của bộ nối
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py providers

# Gọi thao tác dùng cùng quy tắc với UI
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py --run <thu_muc_luot> action extract --input <tep_JSON>

# Xuất đủ sáu bảng và lịch sử
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py export

# Khôi phục lần gửi gián đoạn; không tự gửi lại
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py recover

# Theo dõi các job đã có, không tạo yêu cầu mới nếu không truyền queue
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py worker --once
```

Các action nhận JSON từ tệp hoặc stdin. Thông số thường dùng:

| Action | Trường cần |
|---|---|
| `source` | path, subject_id, session_id, source_family_id, source_type, purpose, split; upload_permission và permission_evidence nếu có |
| `image_reference` | source_id của ảnh tĩnh, role tùy chọn; không bịa thời gian video |
| `extract` | source_id, index, role (scene_style/identity/motion/first_frame) |
| `candidates` | source_id, start, end, step, limit; thời gian là giây phát |
| `profile` | name, reference_ids, appearance_mode, channel_policy, description; boxes tùy chọn |
| `adapt_reference` | reference_id, size=[1280,720], mode=pad/crop; duyệt lại ảnh mới và kiểm mặt |
| `prompt` | task_id, profile_id, reference_ids, method |
| `revise_prompt` | task_id, version, prompt, reason, author_type |
| `quote` | task_id, verified, per_output_credits, per_output_usd, evidence; live_quote_text cho Flow |
| `reserve` / `run_one` | task_id, provider, quote được tạo trên đúng hash yêu cầu |
| `import_clip` | path, origin; nếu synthetic_provider thì cần task_id, attempt_id, provider_asset_id, mapping_evidence |
| `reconcile` | attempt_id, outcome, reviewer_id, evidence, charged_credits, charged_usd, provider_job_id nếu biết |
| `refund` | attempt_id, version, reviewer_id, evidence, refunded_credits/refunded_usd tích lũy |
| `crop` | clip_id, version, contract có version/method/boxes/channel_policy/output_size |
| `review` | clip_id, version, reviewer_type, reviewer_id, note, decision, viewed, confirmed; thêm evidence, observations, task_eligibility, valid_intervals nếu có |
| `create_review_pack` / `import_proposal` | clip_id; nhập đề xuất cần thêm clip_sha256, reviewer_id, proposal theo schema trong gói |
| `transform` | clip_id, scenario_id=Q08/Q10/I04, parameters; seed, max_translation_px hoặc scale/drop_every |

Ví dụ nhận xét một phần (không bắt buộc người dùng tự viết JSON; UI tạo các trường này):

```json
{
  "clip_id":"clip_...", "version":0,
  "reviewer_type":"human", "reviewer_id":"nguoi_duyet_A",
  "note":"Chỉ thấy chớp ngắn; miệng bị che.",
  "decision":"partial_accept", "viewed":true, "confirmed":true,
  "observed_action":"E02", "prompt_match":"no",
  "evidence":[{"frame_index":12,"pts_ticks":6144}],
  "task_eligibility":{"eyes":"eligible","mouth":"ineligible"},
  "valid_intervals":{"eyes":[{"start":0.5,"end":1.2},{"start":1.5,"end":2.0}]},
  "crop_contract_verified":true,
  "uncertainty":"Bên mắt chưa xác minh; thời gian có bất định một khoảng khung."
}
```

Ví dụ chỉ mô tả cấu trúc. PTS, số khung và khoảng phải khớp video thật; CLI kiểm lại bằng giải mã. Chỉ chọn `crop_contract_verified=true` sau khi đã cấu hình đúng cách cắt của mô hình và xem ảnh cạnh nhau. Cấu hình crop đổi sau duyệt sẽ làm bản duyệt cũ mất điều kiện xuất cho pipeline mới.

## Kết nối ngoài khi đủ điều kiện

Adapter (bộ nối) khai báo khả năng riêng, không ép mọi dịch vụ dùng polling (hỏi trạng thái lặp). `gemini_api` có thể trả video trực tiếp. Nếu có mã interaction nhưng chưa có kết quả, worker hỏi lại mã đó; không tạo request mới.

**API:** đặt khóa trong biến môi trường `GEMINI_API_KEY` bằng cơ chế bảo mật của máy, không điền vào UI, JSON, repo hay log. Cấu hình `external_execution_enabled=true` trong config của đúng lượt, rồi dùng lô được người dùng cho phép và báo giá thật. Tên model cố định `gemini-omni-1.2-flash`; bản này chỉ cho một đầu ra/yêu cầu API, 3–15 giây, tỷ lệ 16:9 hoặc 9:16. Ảnh khác tỷ lệ phải pad/crop có ghi tọa độ và duyệt lại; không kéo giãn. Mặc định 8 giây/720p. Chưa hỗ trợ gửi video tham chiếu hay URI download chưa xác minh; không tự lách bằng hợp đồng Veo.

**Flow:** cần một phiên trình duyệt CDP (Chrome DevTools Protocol, giao thức điều khiển trình duyệt) cục bộ do người dùng tự mở/đăng nhập, địa chỉ qua biến `IR_FLOW_CDP_URL`. Bản cầu chỉ kết nối localhost, không đọc cookie/token. Cần người triển khai quan sát phiên thật và điền selector trong `flow.locators`, rồi xác minh `verified_session`; đây chưa là đường cắm sẵn chạy được trong bản bàn giao. Các trường cần: `model_select,duration_select,resolution_select,outputs_select,prompt,file_input,attached_count,model_value,duration_value,resolution_value,outputs_value,quote,submit,job_id,result_job_id,download`; có thể khai báo `login_required,captcha`. Cầu hiện tại dùng control HTML select đã kiểm; nếu Flow dùng menu tùy biến thì phải viết cầu tương ứng sau khi quan sát. Không điền selector giả vào mẫu. Quote, model, thời lượng và số output được đọc lại trước gửi. Nếu giao diện đổi, mất ánh xạ job, đăng nhập hoặc CAPTCHA thì dừng, giữ lần gửi, nhờ người xử lý; không click mù.

**Review:** generation_provider và review_provider tách riêng. Khóa `IR_REVIEW_API_KEY` dự phòng khác khóa sinh, nhưng bản này chưa có bộ nối API chấm. `create_review_pack` tạo hai tệp: quan sát trước, so yêu cầu sau. `import_proposal` lưu đề xuất riêng, không cấp human-reviewed. Một skill không tự đánh thức chat; worker chỉ gọi chức năng đã triển khai, không giả có Codex chạy nền.

**Sự cố giữa gửi:** `submitting` khi mở lại trở thành `submitted_or_unknown` (chưa biết dịch vụ có tạo chưa), giữ nguyên tiền giữ chỗ. Tìm job/asset ở dịch vụ rồi `reconcile`; chỉ gửi lại sau xác minh không tạo hoặc đã chốt lần cũ. Failed không tự có nghĩa được hoàn tiền. Khoản ghi chi từ quote của direct return là ghi sổ bảo thủ, vẫn cần đối chiếu usage/hóa đơn; nếu thực tế vượt quote phải ghi nhận đủ, báo vượt trần và dừng gửi mới. `refund` chỉ nhận hoàn tiền có bằng chứng.

## Dữ liệu và giới hạn

Lượt mới nằm trong `ir_eeg_poc/outputs/synthetic_workbench_<ngay_gio>_<run_id>/`, thời gian ISO 8601 có `+07:00`. SQLite `workbench.sqlite3` lưu bản hiện tại và mọi phiên bản trước đó trong `history`; migration hiện tại `001_initial.sql`, `PRAGMA user_version=1`. Không xóa tệp DB/WAL khi đang chạy. Để chuyển máy, dừng server/worker rồi chép cả thư mục lượt và giữ các nguồn ngoài đúng đường dẫn hoặc cập nhật cấu hình có kiểm hash. Migration không mở kho nhãn cũ để sửa.

Sáu đầu ra mỗi lần `export` nằm trong thư mục mới: `reference_manifest`, `generation_ledger`, `review_records`, `dataset_manifest`, `coverage_matrix`, `cost_report`. JSON giữ kiểu dữ liệu đầy đủ; CSV có BOM UTF-8 cho Excel. Mọi clip loại vẫn trong sổ chi phí. Chi phí/clip đạt = tổng chi phí mọi lần sinh / số clip được chấp nhận; chi phí/giây đạt dùng hợp các khoảng hợp lệ để không đếm đôi mắt và miệng cùng giây. Số clip và số khung không là số người độc lập.

Nguồn giữ lại cấm chọn prompt/tham chiếu/học; cùng nhóm/nguời hoặc nhiều nguồn kế thừa toàn bộ quan hệ. Các clip sinh không vào kiểm tra cuối người thật. `observer_O` là mức do người quan sát chấm theo quy trình; `self_reported_KSS` là điểm buồn ngủ người tham gia tự báo. Hai trường luôn null ở video sinh; nhắm/ngáp/rũ đầu không tự là O2. Một clip 15 giây không tạo đủ lịch sử 60 giây và đáp án tương lai 30 giây. Không ghép clip độc lập thành chuỗi buồn ngủ sinh lý.

Q08/Q10/I04 là rung/giảm chi tiết/bỏ khung được tạo bằng mã với tham số và nguồn; đánh dấu `synthetic_corruption`, phải duyệt lại độ quan sát. Không giả mô phỏng vật lý NIR chuẩn. Pipeline grayscale là chuyển ảnh xám có cấu hình, không là bằng chứng cảm biến chỉ nhận hồng ngoại. Chưa kiểm độ đúng thuật toán đo/nhận dạng mắt, miệng hay đầu tự động; không tự gán nhãn nội dung bằng kiểm kỹ thuật.

## Kiểm lại và môi trường

```powershell
& ir_eeg_poc/.venv/Scripts/python.exe -m pytest ir_eeg_poc/tools/synthetic_video_workbench/tests -q
node --check ir_eeg_poc/tools/synthetic_video_workbench/static/app.js
# Tạo một lượt minh họa mới, đối chiếu 4 PNG DROZY và nhập video cũ để thử:
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/demo_local.py
```

Môi trường đã có Python 3.12, PyAV 18.1.0, Flask 3.1.3, NumPy 2.5.4, Pillow 12.3.0, OpenCV 5.0.0.93 và Playwright 1.54.0. Không cần cài thêm cho bản local ở máy này. `requirements.txt` ghi gói chạy; `requirements-dev.txt` thêm pytest. Không mặc định trình duyệt Playwright đã cài hay người dùng đã đăng nhập. Các kiểm provider dùng fixture (dữ liệu/phản hồi giả lập) trong thư mục thử riêng, không được báo là lần sinh thật.

Repo có ba skill `.agents/skills/ir-reference-pack`, `ir-generation-batch`, `ir-review-route` nối vào CLI. Chúng không là dịch vụ nền và không được tự ghi quyết định người thật. Kết quả/nhãn lịch sử và `training_ready=false` của nhiệm vụ 01 được giữ nguyên. Chưa có thí nghiệm chứng minh dữ liệu sinh cải thiện mô hình.
