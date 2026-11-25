# Prompt giao Codex xây công cụ

Sao chép toàn bộ khối dưới hoặc yêu cầu Codex đọc và thực hiện tệp này. Đây là yêu cầu triển khai tương lai; gói thiết kế hiện tại chưa triển khai tool.

```text
Bạn làm việc trong D:\test_cam, PowerShell/Windows. Hãy xây công cụ cục bộ hỗ trợ sản xuất và duyệt video tổng hợp cho dự án camera hồng ngoại. Tiếp tục tới khi có bản chạy được với dữ liệu cục bộ, có kiểm chức năng và tài liệu bàn giao; không dừng ở một bản đề xuất kiến trúc.

Người dùng mới học: giao diện và tài liệu tiếng Việt, giải thích thuật ngữ lần đầu. Người dùng đang dùng Gemini Omni 1.2 Flash trong Google Flow. Giữ model này làm lựa chọn mặc định theo tài khoản, không tự chuyển Veo hoặc model khác. Không giả định có API key, camera đích, quyền upload mọi dataset hay phiên đăng nhập trình duyệt đã sẵn sàng.

Camera đích người dùng đã xác nhận là OV5647 NoIR; CHƯA có video camera này. Chưa biết hãng module/lens/đèn/bộ lọc bổ sung. Đừng hỏi lại model camera; ghi thông tin chưa biết thành unknown, tiếp tục phần độc lập. Đọc 00_DOC_TRUOC.md phần cập nhật phần cứng.

A. ĐỌC TRƯỚC VÀ PHẠM VI
1. Đọc AGENTS.md cùng các AGENTS.md áp dụng ở thư mục làm việc.
2. Đọc plans/20261110_tool_sinh_video_ir_v2/00_DOC_TRUOC.md, SCENARIOS_IR_V2.json, QUEUE_PILOT_20.csv và PROMPT_VIDEO_IR_TEMPLATE.txt, dưới ir_eeg_poc.
3. Đọc plans/20261110_canh_bao_som/{01_NHAN_VA_MUC_TIEU,02_CONG_CU_NHAN_XET_VA_DUYET,03_DU_LIEU_THAT_VA_CHAT_LUONG,04_SINH_VIDEO_VA_DUYET,05_MAT_MIENG_DAU_CHAT_LUONG,11_HOP_DONG_NHAN_VA_DANH_GIA}.md.
4. Đọc TASK_STATUS.csv và kết quả mới nhất đã xác minh của 01. Hiện có outputs/early_warning_01_20261110_run03. Không làm lại 01 chỉ vì đầu tài liệu kế hoạch cũ còn ghi planned. Không đọc kho chấm của người khác chưa bàn giao.
5. Kiểm kê tools/temporal_annotation/assisted_review.py và assisted_web để tái dùng cách lưu/nhập/xuất, không ghi vào kho nhãn đang dùng. review_flow_eyes.py là bản thử có hard-code 1280x720, YuNet và vùng mắt 32x16; không lấy đó làm hợp đồng tiền xử lý E4A mặc định.
6. Triển khai dưới ir_eeg_poc/tools/synthetic_video_workbench/; đầu ra mới có run_id và thời gian UTC+7. Giữ bản cũ và kết quả/nhãn lịch sử. Không đổi training_ready của kế hoạch 01 vì tool chạy được.

B. SẢN PHẨM TỐI THIỂU
Ứng dụng web cục bộ bind 127.0.0.1, Python + SQLite + giao diện nhẹ; dùng thư viện tương thích môi trường hiện có. Không cần triển khai cloud. Có launcher Windows và hướng dẫn một lệnh chạy. Lưu đủ dữ liệu để đóng/mở lại tiếp tục được.

Các màn hình cần có: Nguồn thật; Ảnh tham chiếu; Hàng đợi tạo; Video và nhận xét; Nhóm dữ liệu; Chi phí/tiến độ. Hiển thị việc cần làm và lý do, không lộ JSON kỹ thuật trong luồng sử dụng thông thường. Có mục chi tiết cho người cần tra cứu.

C. NGUỒN VÀ TRÍCH ẢNH
1. Nhập danh mục video có subject_id, session_id, source_family_id, loại camera/nguồn, mục đích, nhóm chia dữ liệu hiện hành và quyền dùng. Chỉ quét đường dẫn đã cấu hình; không tự quét ổ đĩa hoặc tải dữ liệu.
2. Có hai nguồn riêng: DROZY tham khảo và camera phần cứng đích. Không coi camera Kinect của DROZY là camera đích. Chưa có camera đích thì UI nói rõ, vẫn triển khai phần độc lập.
   Lưu sensor_model=OV5647, ir_cut_filter=absent_user_reported, target_recording_available=false. NoIR không đồng nghĩa monochrome hoặc chỉ nhận IR. Tách appearance_mode=drozy_nir_proxy|ov5647_noir_measured và channel_policy=preserve_source|pipeline_grayscale. Giữ màu/sắc ám của nguồn OV5647 khi đó là ảnh thật; chỉ chuyển xám theo pipeline đã cấu hình. Không giả định đèn 850/940 nm, có IR-cut tự động hoặc Raspberry Pi/board cụ thể khi chưa xác nhận. Thêm form nhập lens, khoảng cách, đèn, exposure/gain/AWB (cân bằng trắng tự động), codec/fps và crop thực. Cho unknown.
3. Dùng PyAV/FFmpeg giải mã khung trực tiếp ra PNG, không screenshot cửa sổ, không tự tăng sáng/tăng nét/làm đẹp. Giữ bản gốc; ảnh xem trước có thể thu nhỏ nhưng phải ghi rõ. Không áp bộ tăng chi tiết AI lên mắt rồi coi là thông tin quan sát thật.
4. Ghi source_path, source_sha256, decoded_frame_index, pts_ticks, time_base, presentation_seconds, source_seconds và time_map_version. source_seconds có thể null khi không có ánh xạ. Với DROZY dùng bản đồ đã xác minh và kiểm pts/index, không lấy index/fps làm thời gian nguồn. Không nội suy qua khoảng mất ảnh rồi coi là quan sát.
5. Chọn ứng viên bằng lấy mẫu thưa khoảng 1 giây/ảnh, nhóm các ảnh gần giống để giảm trùng; đây chỉ là tìm bố cục, không nhận nhãn chớp mắt. Rà lại ảnh nguồn quanh ứng viên và chuyển động ở tốc độ gốc; lưu cả ca xấu để mô tả chất lượng. Không tải hàng nghìn frame lên AI mặc định.
6. Tạo hồ sơ camera từ phần học/phát triển được phép trong lượt chia: resolution, aspect_ratio, vị trí/kích thước mặt, kích thước mắt, thống kê độ sáng vùng mặt/nền, vùng bão hòa, bóng, kính, độ nhòe, cách cắt mô hình. Lưu phương pháp đo. Không tự suy góc vật lý, bước sóng đèn, trạng thái buồn ngủ, tuổi/giới/sắc tộc từ ảnh. Thông số không đo được để unknown.
7. Tách reference_role=scene_style|identity|motion|first_frame. First-frame cần hình rõ và trạng thái bắt đầu phù hợp hành động, người duyệt xác nhận. Bảng ghép ảnh để xem không tự là ảnh đầu vào sinh; gửi từng asset với vai trò rõ ràng.
8. Quan hệ nguồn truyền sang mọi dẫn xuất. Với từng lượt chia, không dùng ảnh người giữ lại để làm prompt/tham chiếu/học; nhiều nguồn thì áp tập hợp nhóm nguồn. Tệp reference_demo trong gói này là minh họa cục bộ, chưa duyệt quyền upload/đủ điều kiện sinh, không tự gửi.
9. Có trường quyền tải lên nhà cung cấp và bằng chứng nguồn. Thực hiện phần offline ngay khi trường này chưa rõ; chỉ dừng bước gửi asset bị thiếu điều kiện, báo cụ thể để người dùng bổ sung. Không xin xác nhận lại nếu đã có quyền hợp lệ trong phiên/cấu hình.

D. GHÉP PROMPT VÀ THƯ VIỆN TÌNH HUỐNG
1. Đọc 44 tình huống v2, giữ mã E/M/H/Q/C cũ để truy nguồn. Đây là thư viện lựa chọn, không phải lệnh sinh toàn bộ. Đối chiếu danh sách 240 cũ để lưu quyết định keep/revise/defer/local_transform.
2. Chọn hành động + hồ sơ camera + nhóm nhân vật/tham chiếu + kiểu đầu vào + cặp đối chứng + phiên bản prompt. Cùng ảnh nguồn cho hai trạng thái đối chứng khi phù hợp. Không gắn duy nhất một nhân vật/góc/kính với lớp nhắm hoặc ngáp.
3. Thời lượng mặc định đề xuất 8 giây, 720p, một đầu ra/yêu cầu. Kiểm khả năng thực tế trước gửi. Giữ khung tham chiếu; nếu dịch vụ không hỗ trợ tỷ lệ nguồn, pad/crop có ghi tọa độ rồi kiểm vùng mặt, không kéo giãn ảnh. Không hứa có 512x424 đầu ra từ Flow.
4. Với drozy_nir_proxy, prompt mô tả NIR intensity appearance; với ov5647_noir_measured giữ đúng màu/xám và tông sáng của ảnh thật. Cả hai không thermal heatmap, không night-vision màu xanh giả, không ánh sáng điện ảnh. Không ghi bước sóng chưa biết hoặc yêu cầu mặt to hơn tham chiếu chỉ để mô hình dễ nhìn. Prompt ảnh chỉ nhấn hành động, giữ bối cảnh ảnh; không thêm cabin nếu ảnh thực là phòng lab. Chưa có cảnh OV5647 thật thì chặn nhãn target-camera-matched, vẫn cho thử proxy có ghi rõ.
5. Không gửi prompt còn {{biến_chưa_điền}} hoặc reference chưa tồn tại. AI có thể đề xuất chỉnh prompt; lưu diff và lý do, không đổi nhãn/kết quả cũ. Không cho một lỗi dẫn tới sửa tất cả prompt âm thầm.
6. Tạo QUEUE_PILOT_20 thành hai giai đoạn. A: E01/E05 x text-only/image-reference x 2 lần = 8. B: E01/E05/H03/H07/M02/M05 x hai nhóm tham chiếu = 12, đợi quyết định A. Cả hai nhóm tham chiếu là slot, chưa là dữ liệu/nhân vật đã có.
7. Q08/Q10/I04 ưu tiên biến đổi có tham số trên video hợp lệ; ghi rõ synthetic_corruption, giữ nguồn và nhãn gốc nhưng đánh giá lại khả năng quan sát sau biến đổi. Không tự coi giảm độ sáng toàn ảnh là mô phỏng vật lý NIR chính xác.

E. CÁC ĐƯỜNG KẾT NỐI
Thiết kế adapter (bộ nối dịch vụ) có khả năng khai báo: loại ảnh/video tham chiếu, first/last frame, thời lượng, độ phân giải/tỷ lệ, số đầu ra, báo giá, tạo, kiểm trạng thái hoặc trả trực tiếp, tải, hủy nếu có. Không buộc mọi nhà cung cấp phải có job polling hoặc cùng API.

1. manual_import: xuất gói prompt + ảnh + mã, nhập kết quả có ánh xạ rõ. Đây là phương án dự phòng có thể dùng khi kết nối chưa sẵn sàng, không phải lý do bỏ phần tự động.
2. flow_browser: tự điền prompt, gắn đúng ảnh, chọn Omni 1.2 Flash, kiểm thiết lập/báo giá và tải kết quả qua giao diện người dùng. Kiểm capability trong phiên thật; ưu tiên connector chính thức nếu có đủ tính năng, nếu không dùng trình duyệt theo khả năng môi trường. Không bịa endpoint Flow hay reverse-engineer token. Đăng nhập do người dùng thực hiện; không log mật khẩu/token/cookie. CAPTCHA hoặc giao diện thay đổi thì lưu tiến độ và báo bước cần xử lý, không click mù hoặc vượt kiểm soát truy cập. Không mặc định được tự động upload file nếu công cụ hiện có không hỗ trợ. Tách adapter để thay được bằng Playwright/extension hoặc công cụ điều khiển sẵn có sau khi kiểm thực tế; báo rõ nếu chỉ mới có scaffold chưa live-test.
3. gemini_api: tùy chọn cho chạy dài ổn định hơn. Tra tài liệu chính thức đang có của Gemini Omni 1.2 Flash rồi mới cài; không copy API Veo sang Omni. API key lấy biến môi trường hoặc kho bí mật, không lưu vào repo/UI log. Flow credit và API billing là hai đường khác nhau. Thiếu key vẫn hoàn tất bản local và Flow/manual, báo API chưa kiểm thực tế.
4. review_provider: độc lập với generation_provider. Có manual/Codex-assisted và tùy chọn API mô hình đọc ảnh/video được xác minh. Không mặc định khóa gọi sinh cũng có quyền chấm video. Không mặc định API có toàn bộ ngữ cảnh chat. Đưa tiêu chí/bằng chứng và schema rõ ràng vào yêu cầu.

F. HÀNG ĐỢI, KHÔI PHỤC VÀ CHI PHÍ
1. Lưu task ID, attempt ID, provider job/asset ID nếu có, hash prompt+reference+config, thời điểm gửi/nhận, kết quả và nhật ký trạng thái. Gửi lỗi giữa chừng mà chưa biết đã tạo hay chưa thì reconcile trước, không tự gửi lại gây tính phí đôi. Cần thao tác xác nhận ánh xạ thủ công nếu provider không tra được.
2. Trạng thái: draft → blocked_reference/ready → submitting → submitted_or_unknown → running → downloaded → technical_checked → review_pending → reviewed → exported; nhánh lỗi, hủy, loại. Cho API trả video ngay đi thẳng downloaded nếu phù hợp, không ép polling. Không đồng nhất reviewed với accepted.
3. Quyết định duyệt riêng: proposed_useful / needs_review / rejected / accepted_by_human / partial_accept. Ghi reviewer_type, reviewer_id, version và history. Nhãn AI chưa duyệt không được xuất như human-reviewed.
4. Một lô có ngân sách credit và/hoặc USD do người dùng cấu hình, số lần thử tối đa, giới hạn đồng thời mặc định 1 cho trình duyệt. Trừ ngân sách đang giữ chỗ cho job đang chạy; ghi thu hồi credit nếu xác minh, không mặc định failed được hoàn tiền. Cho stop/pause/resume; stop không giả định hủy được job ngoài dịch vụ.
5. Đề xuất tối đa hai lần sinh cho mỗi ô yêu cầu, trong đó lần thứ hai là thử lại; trần tiền luôn ưu tiên. Lô A có hai replicate cố ý: tách replicate khỏi retry để đếm đúng. Người dùng duyệt ngân sách cho cả lô, không hỏi lại từng prompt khi đã được phép. Đợt xây tool này không tự tiêu credit, gọi API tính phí hay upload dữ liệu thật khi chưa có phạm vi cho phép.
6. Tính cost_per_accepted_clip và cost_per_accepted_second; giữ toàn bộ clip loại trong mẫu số. Số clip/khung không phải số người độc lập. Giá hiển thị chỉ tham khảo, kiểm báo giá/usage thật lúc chạy. Một request có nhiều output cần tính đầy đủ.

G. KIỂM VÀ DUYỆT
1. Kiểm giải mã, duration thực theo thời gian khung, pts tăng, kích thước/tỷ lệ, đứt/đứng hình, tệp trùng; cảnh báo không tự kết luận nhãn. Video người ngồi yên không mặc định là video đứng hình hỏng.
2. Xem ảnh nguồn và ảnh cắt đúng pipeline định học cạnh nhau. Không tự lấy crop YuNet 32x16 cũ cho mọi mô hình. Hợp đồng crop/version là đầu vào cấu hình, chưa xác minh thì đánh dấu. Không nâng độ phân giải để gọi là có chi tiết quan sát mới.
3. AI quan sát nội dung trước, sau đó mới so với requested_action để giảm xu hướng đoán theo prompt. Tách proposed_observed_action và prompt_match. Mốc có bằng chứng frame/pts. Ảnh mẫu 1 fps chỉ hỗ trợ bố cục, không xác nhận chớp mắt 0,2 giây; rà đủ chuỗi nguồn ở đoạn sự kiện, báo độ phân giải thời gian và khoảng bất định. Video provider xem thưa cũng không có quyền tự xác nhận mốc chính xác.
4. Đầu ra đánh giá có: observed eye left/right (nếu xác minh được bên), mouth/head, visibility từng vùng, artifacts, khoảng hợp lệ, bằng chứng, uncertainty và lý do. Chưa thấy/không rõ → unknown, không biến thành mắt mở/nhắm. Không suy góc đầu vật lý hay nguyên nhân buồn ngủ từ vài ảnh.
5. Lô A/B: người duyệt toàn bộ, máy đề xuất mốc. Chỉ cần người viết nhận xét/chọn đồng ý, sửa, chưa chắc, loại; không bắt đặt đúng từng khung. Giữ nguyên nhận xét gốc, phân biệt đã lưu/đã xem/đã xác nhận. Lưu xong tải lại vẫn đúng; xử lý xung đột phiên bản, không ghi đè người khác.
6. Một clip dùng được riêng mắt/miệng/đầu/chất lượng: có task_eligibility và valid_intervals riêng. Ví dụ prompt E05 nhưng video chỉ chớp: đề xuất E02 có bằng chứng, yêu cầu E05 vẫn thiếu. Không di chuyển/xóa video gốc; xuất manifest liên kết hoặc bản sao có hash.
7. observer_O và self_reported_KSS của video sinh luôn null. label_origin=synthetic_machine_proposal trước duyệt; synthetic_reviewed chỉ sau người thật duyệt. Không gán O2 từ nhắm mắt/ngáp/rũ đầu. Không ghép clip độc lập thành chuỗi buồn ngủ sinh lý. 15 giây vẫn không tự đủ lịch sử 60 giây và đáp án tương lai 30 giây.
8. Mọi nhóm dữ liệu giữ nguồn sinh/thật riêng, không đưa video sinh vào bộ kiểm tra cuối người thật. Dữ liệu dẫn xuất từ người 4 không được đưa vào học ở lượt giữ người 4. Đánh giá lợi ích cuối bằng thật so với thật+sinh trên cùng người thật giữ lại, cùng quy trình; việc đó thuộc nhiệm vụ nghiên cứu sau, không chạy huấn luyện trong đợt xây tool.

H. SKILL ĐI KÈM
Khi triển khai, dùng skill-creator nếu có và tuân theo hướng dẫn của nó. Tạo skill phạm vi repo, gắn với CLI/API nội bộ đã hoạt động; không chỉ viết SKILL.md rồi coi là đã có công cụ. Có thể chia:
- ir-reference-pack: đọc nguồn cho phép, lấy ảnh/hồ sơ camera và tạo gói tham chiếu; không upload ngầm.
- ir-generation-batch: chọn nhu cầu còn thiếu/cặp đối chứng, dựng hàng đợi và thực thi trong ngân sách qua adapter.
- ir-review-route: đọc lô kết quả/bằng chứng, nhận xét, đề xuất phân nhóm và báo việc người cần duyệt; không tự gán human-reviewed.
Skill không tự đánh thức chat hoặc là dịch vụ chạy nền. Phần mềm hàng đợi là thành phần chạy lâu; Codex đọc gói kết quả khi được gọi, hoặc review API được worker gọi với schema rõ. Cùng một bộ quy tắc phục vụ UI, worker và skill để tránh lệch logic.

I. XÁC MINH CẦN LÀM
Kiểm các hành vi có rủi ro sai thật: thời gian DROZY khác MP4; ảnh decode khớp manifest; nguồn giữ lại bị chặn; prompt còn biến bị chặn; một request nhiều output được tính đúng; phục hồi sau crash không gửi trùng; ngân sách có job đang chạy; lỗi provider ở giữa gửi; nhãn chưa duyệt không xuất; partial intervals; ghi chú tiếng Việt lưu/tải lại; cả nhóm đối chứng chưa đủ không mở rộng lô B; model/capability không khớp không âm thầm fallback.
Mock provider dùng fixture được đánh dấu là dữ liệu thử, không báo là sinh thật. Nếu không có điều kiện live-test thì báo rõ adapter nào chưa kiểm, vẫn hoàn tất các phần độc lập. Dùng thử cục bộ với video hiện có chỉ để xác minh nhập/giải mã/duyệt, không tự tạo nhãn thật cho nó.

J. BÀN GIAO
Mã chạy được; launcher Windows; README tiếng Việt; sample config không secret; schema/DB migration; report kiểm chức năng; log minh họa; 20 yêu cầu lô thử; skill đã nối CLI; danh sách phần đã chạy thật và chưa kiểm; một lệnh để mở tool. Đầu ra gồm reference_manifest, generation_ledger, review_records, dataset_manifest, coverage_matrix và cost_report. Không tuyên bố tool đã giúp mô hình tốt hơn nếu chưa có thí nghiệm.

Bắt đầu bằng kiểm repo và tái dùng thành phần phù hợp, sau đó triển khai local end-to-end. Ưu tiên khả năng nhập ảnh/video, lưu và khôi phục, duyệt, nguồn và chi phí; phần nối Flow/API tách ra để thiếu tài khoản không chặn toàn bộ công việc. Không dừng hỏi những lựa chọn kỹ thuật thông thường đã có thể quyết định; chỉ hỏi đầu vào bắt buộc thiếu cho bước phụ thuộc.
```
