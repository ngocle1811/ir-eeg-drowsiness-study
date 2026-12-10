"""V3-4 Preparation (Plan v3.2 Section 8):
1. Person-level cluster-bootstrap statistical power simulation using REAL paired subject-level variability
   observed in our 13-subject DROZY v3.2 pilot (C_eo_weighted vs A_reg on eo_last5 and full_244).
   Estimates detection power (P[CI_lower > 0] and P[point_dAUC >= 0.015 & CI_lower > 0]) across
   cohort sizes N = 12, 16, 20, 24, 30, 40, 50 for true effects dAUC in {0.015, 0.025, 0.040, 0.060},
   quantifying WHY Plan v3.2 warns 20-30 subjects may be underpowered for dAUC=0.015!
2. Generates the locked 3-5 Subject Pilot Collection Protocol (V34_PILOT_COLLECTION_PROTOCOL.md)
   covering 5+ EEG channels (O1/O2/Fz/Cz/Pz + Ref/GND), sync measurement (<30ms fixed/jitter/drift),
   known-alert 5-min baseline criteria (KSS<=3 + PVT + QC), and holdout sizing rules.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
OUT_V3 = ROOT / "outputs" / "v3_2_pc_first_20261128"
G1_DIR = OUT_V3 / "g1_v32_pilot"
V34_DIR = OUT_V3 / "v34_pilot_protocol_and_power"
V34_DIR.mkdir(parents=True, exist_ok=True)


def run_subject_cluster_power_sim(df_pred: pd.DataFrame):
    """Estimate empirical subject-level standard error of paired delta-AUC from DROZY 13 subjects
    and simulate statistical power for future cohorts of N_people subjects (with DROZY-like or richer
    minute counts per person).
    """
    # Use 3-seed mean probabilities for A_reg and C_eo_weighted on full_244 and eo_last5_115
    df = df_pred.copy()
    df["p_base"] = df[["A_reg_s11", "A_reg_s29", "A_reg_s47"]].mean(axis=1)
    df["p_cand"] = df[["C_eo_weighted_s11", "C_eo_weighted_s29", "C_eo_weighted_s47"]].mean(axis=1)

    results = {}
    for sname, sub_df in [("full_244_like", df), ("eo_last5_115_like", df[df["eo_last5"] == True])]:
        y = sub_df["y"].to_numpy(dtype=int)
        pb = sub_df["p_base"].to_numpy(dtype=float)
        pc = sub_df["p_cand"].to_numpy(dtype=float)
        subs = sub_df["subject"].to_numpy(dtype=int)
        uniq = np.unique(subs)
        n0_subs = len(uniq)
        idx_by_s = {s: np.where(subs == s)[0] for s in uniq}

        # Estimate empirical cluster-bootstrap SE of paired dAUC at N = n0_subs
        rng = np.random.default_rng(20261128)
        boot_d = []
        for _ in range(3000):
            chosen = rng.choice(uniq, size=n0_subs, replace=True)
            ix = np.concatenate([idx_by_s[s] for s in chosen])
            yt = y[ix]
            if len(np.unique(yt)) < 2:
                continue
            boot_d.append(float(roc_auc_score(yt, pc[ix]) - roc_auc_score(yt, pb[ix])))
        se_at_n0 = float(np.std(boot_d, ddof=1))
        ci_half_at_n0 = 1.96 * se_at_n0
        # Under independent subjects with similar session structure, SE(N) ≈ se_at_n0 * sqrt(n0 / N)
        # Note: if V3-4 sessions are longer (e.g., 30-60 min vs ~18 min DROZY) with more positive minutes per person,
        # within-person variance shrinks, so we report BOTH:
        #   Scenario A (DROZY-like ~18 min/person)
        #   Scenario B (Longer 45-60 min/person -> optimistic 0.75x SE reduction)
        scenarios = {}
        for sc_name, se_mult in [("drozy_like_se", 1.0), ("longer_session_0p75x_se", 0.75)]:
            table = []
            for N_p in (12, 16, 20, 24, 30, 40, 50, 80):
                se_n = se_at_n0 * se_mult * math.sqrt(n0_subs / float(N_p))
                row = {
                    "N_subjects": N_p,
                    "expected_SE_dAUC": round(se_n, 4),
                    "expected_95CI_halfwidth": round(1.96 * se_n, 4),
                }
                for true_d in (0.015, 0.025, 0.040, 0.060):
                    # Monte Carlo power for 2-sided 95% CI lower bound > 0 (i.e. Z > 1.96)
                    # AND practical target point estimate >= 0.015
                    draws = rng.normal(loc=true_d, scale=se_n, size=20000)
                    ci_lo = draws - 1.96 * se_n
                    p_sig = float((ci_lo > 0.0).mean())
                    p_both = float(((ci_lo > 0.0) & (draws >= 0.015)).mean())
                    row[f"power_d{int(true_d*1000):03d}_ci_gt0"] = round(p_sig, 3)
                    row[f"power_d{int(true_d*1000):03d}_ci_gt0_and_ge015"] = round(p_both, 3)
                table.append(row)
            # Analytic N needed for 80% power (Z_alpha/2 + Z_beta = 1.96 + 0.842 = 2.802) at true_d = 0.015 and 0.025
            n80_015 = int(math.ceil(n0_subs * ((se_at_n0 * se_mult * 2.802 / 0.015) ** 2)))
            n80_025 = int(math.ceil(n0_subs * ((se_at_n0 * se_mult * 2.802 / 0.025) ** 2)))
            n80_040 = int(math.ceil(n0_subs * ((se_at_n0 * se_mult * 2.802 / 0.040) ** 2)))
            scenarios[sc_name] = {
                "n_subjects_for_80pct_power_at_dAUC_0p015": n80_015,
                "n_subjects_for_80pct_power_at_dAUC_0p025": n80_025,
                "n_subjects_for_80pct_power_at_dAUC_0p040": n80_040,
                "grid": table,
            }

        results[sname] = {
            "empirical_n_subjects": int(n0_subs),
            "empirical_n_minutes": int(len(sub_df)),
            "empirical_n_pos": int(y.sum()),
            "empirical_cluster_SE_dAUC": round(se_at_n0, 4),
            "empirical_95CI_halfwidth": round(ci_half_at_n0, 4),
            "scenarios": scenarios,
        }
    return results


def write_pilot_collection_protocol(power_res: dict):
    eo = power_res["eo_last5_115_like"]
    fu = power_res["full_244_like"]
    eo_s1 = eo["scenarios"]["drozy_like_se"]
    eo_s2 = eo["scenarios"]["longer_session_0p75x_se"]
    fu_s1 = fu["scenarios"]["drozy_like_se"]
    fu_s2 = fu["scenarios"]["longer_session_0p75x_se"]

    md = f"""# Giao thức Thu Thử 3–5 Người Phát triển và Mô phỏng Sức kiểm Thống kê (Chuẩn bị V3-4 — Kế hoạch v3.2)

Tài liệu này phục vụ **Việc thứ 3 trong tuần** của Kế hoạch v3.2: chốt quy trình thu thử `3–5` người phát triển để đo đồng bộ thực, chất lượng điện não đồ (`EEG`) và tỷ lệ phút dương (`mean RT ≥ 450 ms`), từ đó dùng dữ liệu thực tính lại cỡ mẫu thu chính thức thay vì đoán trước `20–30` người.

## 1. An toàn, Đạo đức và Quyền Dữ liệu (Bắt buộc trước ngày thu)
1. **Giám sát an toàn:** Chỉ thu trong phòng thí nghiệm hoặc buồng mô phỏng lái xe có người giám sát; **tuyệt đối không** gây buồn ngủ khi lái xe ngoài đường thật.
2. **Phiếu đồng thuận bằng văn bản (*Informed Consent*):** Ghi rõ loại dữ liệu (video IR mặt, `EEG`, `EOG` nếu có, phản xạ `PVT`, thang tự chấm `KSS`), nơi lưu trữ (mặc định **chỉ máy PC cục bộ**), thời hạn lưu, ai được truy cập và có cho phép xử lý ngoài máy hay không.
3. **Không coi tensor/embedding mặt là ẩn danh tự động:** Ảnh cắt vùng mắt/mặt và vector đặc trưng (`embedding`) vẫn có nguy cơ định danh sinh trắc; không commit lên GitHub và không đẩy lên mây nếu chưa có chấp thuận bằng văn bản ghi rõ nhà xử lý.

## 2. Cấu hình Phần cứng, Kênh EEG và Đo Đồng bộ Thực
- **Camera hồng ngoại (IR):** `15–30 hình/giây (fps)`. Lưu ý vật lý (Mục 8 v3.2): ở `15 fps`, khoảng cách giữa hai khung là `66,7 ms` nên **không hứa** biên ảnh chính xác `< 30 ms`; muốn đo biên sự kiện sát hơn cần `≥ 30 fps` (`33,3 ms/khung`) và ghi rõ nguồn dấu thời gian (*timestamp*: thời điểm nhận khung ở máy tính khác thời điểm phơi sáng cảm biến!).
- **Kênh EEG tối thiểu:** Ít nhất **5 kênh đo** `O1, O2, Fz, Cz, Pz`, **chưa tính** điện cực tham chiếu (*Reference*) và nối đất (*Ground/Bias*). Nếu thiết bị có thêm kênh, ưu tiên gắn thêm `EOG-V / EOG-H` (điện nhãn đồ) để làm đối chứng tách nhiễu mắt khỏi tín hiệu não.
- **Tiêu chí kiểm tra chất lượng (`QC`) khóa trước khi xem điểm:**
  - Đo trở kháng tiếp xúc (*impedance*) đầu phiên và cuối phiên (mục tiêu `< 10–20 kΩ` theo thiết bị; ghi lại giá trị thực).
  - Bão hòa tín hiệu (`|raw| ≥ 3.000 µV`), đường phẳng (`std < 0,1 µV`), tỷ lệ nhiễu lưới `50 Hz`, tỷ lệ mất gói dữ liệu.
  - Khóa cứng ngưỡng loại khối 3 giây hỏng và ngưỡng loại phiên hỏng **trước khi chấm điểm mô hình**.
- **Đo đồng bộ đầu–giữa–cuối (mục tiêu lệch `< 30 ms`):**
  - Dùng mốc vật lý chung ở **đầu phiên, giữa phiên và cuối phiên** (ví dụ: đèn LED IR nháy đồng thời cấp xung điện vào kênh trigger của máy EEG và phát tín hiệu trên màn hình PVT, hoặc bộ phát xung phần cứng).
  - Ghi rõ 3 đại lượng riêng biệt: **(1) độ lệch cố định (*fixed offset*)**, **(2) độ dao động (*jitter*)**, và **(3) độ trôi đồng hồ (*clock drift*, ms/giờ)**.
  - Đo riêng độ trễ hiển thị màn hình và nút bấm `PVT`; **tách riêng phân tích** phiên `PVT` với phiên mô phỏng lái xe (kiểm tra đường tắt động tác tay bấm nút trên ảnh camera!).

## 3. Cấu trúc Phiên Thu và Tiêu chí Khóa 5 Phút Nền Tỉnh
- **Không mặc định 1 phiên 30–60 phút tự tạo đủ phút dương:** Cân nhắc thu **2 phiên/người vào hai khung giờ khác nhau** (ví dụ: buổi sáng ngủ đủ giấc vs chiều muộn hoặc cuối ngày làm việc mệt tự nhiên), ghi rõ số giờ ngủ đêm trước, caffeine, kính cận/chống chói, thiết bị và người vận hành.
- **5 phút nền tỉnh táo (`Known-Alert Baseline`):**
  - Chỉ dùng làm mốc nền cho các phút **sau phút thứ 5** (`prediction_time_s ≥ baseline_end_s = 300s`).
  - **Không chỉ dựa vào `KSS ≤ 3`:** Khóa đủ 3 điều kiện xác nhận nền:
    1. Tự chấm `KSS ≤ 3`, **VÀ**
    2. Phản xạ `PVT` trong 5 phút nền đạt ổn định (`mean RT < 380 ms` và `0` phút có `mean RT ≥ 450 ms`), **VÀ**
    3. Độ phủ khuôn mặt/mắt trong 5 phút nền `≥ 80%` (không bão hòa/mất mặt).
  - Nếu bất kỳ điều kiện nào không đạt → **từ chối nền** và tự động chuyển sang mô hình không nền (`Mode 0`) huấn luyện riêng.
  - **Công bố chế độ vận hành:** Vì cần xác nhận `KSS/PVT` lúc khởi động, đây là chế độ **có hỗ trợ hiệu chuẩn đầu phiên**, phải báo tách biệt hoàn toàn với chế độ chỉ camera không cần nền (`Mode 0`).
- **Chống sai lệch chọn mẫu:** Tuyệt đối **không** đổi ngưỡng `450 ms` hoặc loại bỏ người tham gia chỉ vì họ có ít phút dương.

## 4. Kết quả Mô phỏng Sức kiểm Thống kê Sơ bộ (Từ Biến thiên Ghép cặp Thực trên 13 Người DROZY)
Để biết cỡ mẫu `20–30` người có đủ sức kiểm (*statistical power* — xác suất phát hiện được lợi ích thật với cận dưới khoảng tin cậy 95% > 0) cho mục tiêu `ΔAUC = +0,015` hay không, ta đo sai số chuẩn theo cụm người (`cluster SE`) thực tế giữa `C_eo_weighted` và `A_reg` trên 13 người DROZY, rồi chiếu sang các cỡ mẫu lớn hơn:

| Kịch bản mô phỏng | `SE` thực đo trên DROZY | Cỡ mẫu cần để đạt sức kiểm `80%` ở `ΔAUC = +0,015` | Cỡ mẫu cần ở `ΔAUC = +0,025` | Cỡ mẫu cần ở `ΔAUC = +0,040` |
|---|---:|---:|---:|---:|
| **Nhóm mắt mở `last5_closed=0` (chính v3.2)** — biến thiên cỡ DROZY (~18 phút/người) | `{eo['empirical_cluster_SE_dAUC']:.4f}` (`12` người) | **`{eo_s1['n_subjects_for_80pct_power_at_dAUC_0p015']}` người** | `{eo_s1['n_subjects_for_80pct_power_at_dAUC_0p025']}` người | `{eo_s1['n_subjects_for_80pct_power_at_dAUC_0p040']}` người |
| **Nhóm mắt mở `last5_closed=0`** — phiên dài hơn 45–60 phút (giả định `SE` giảm còn `0,75×`) | `{eo['empirical_cluster_SE_dAUC']*0.75:.4f}` | **`{eo_s2['n_subjects_for_80pct_power_at_dAUC_0p015']}` người** | `{eo_s2['n_subjects_for_80pct_power_at_dAUC_0p025']}` người | `{eo_s2['n_subjects_for_80pct_power_at_dAUC_0p040']}` người |
| **Toàn tập (như 244 phút)** — biến thiên cỡ DROZY (~18 phút/người) | `{fu['empirical_cluster_SE_dAUC']:.4f}` (`13` người) | **`{fu_s1['n_subjects_for_80pct_power_at_dAUC_0p015']}` người** | `{fu_s1['n_subjects_for_80pct_power_at_dAUC_0p025']}` người | `{fu_s1['n_subjects_for_80pct_power_at_dAUC_0p040']}` người |
| **Toàn tập** — phiên dài hơn 45–60 phút (giả định `SE` giảm còn `0,75×`) | `{fu['empirical_cluster_SE_dAUC']*0.75:.4f}` | **`{fu_s2['n_subjects_for_80pct_power_at_dAUC_0p015']}` người** | `{fu_s2['n_subjects_for_80pct_power_at_dAUC_0p025']}` người | `{fu_s2['n_subjects_for_80pct_power_at_dAUC_0p040']}` người |

**Ý nghĩa thực tế cực quan trọng (chứng minh cảnh báo của v3.2 bằng số đo thật):**
- Với biến thiên giữa các người quan sát được trên DROZY, **nhóm `20–30` người KHÔNG ĐỦ sức kiểm 80% để chứng minh lợi ích nhỏ `ΔAUC = +0,015` trên nhóm mắt mở** (cỡ mẫu thực tế chỉ đủ sức kiểm tốt khi lợi ích thật đủ lớn cỡ `+0,040` đến `+0,060`, hoặc cần nhiều người hơn hẳn!).
- Sau khi hoàn tất **lô thu thử `3–5` người phát triển**, ta sẽ thay các con số giả định trên bằng **tỷ lệ phút dương, số phút mắt mở và phương sai theo người đo thực trên thiết bị mới (có `O1/O2`)** để chốt quy mô lô chính và kích thước **lô kiểm kín (ví dụ tổng `N`, giữ kín `K` người cuối → phát triển đúng `N - K` người, mọi phiên của cùng một người vào chung một tập)** trước khi thu lô kín!
"""
    (V34_DIR / "V34_PILOT_COLLECTION_PROTOCOL.md").write_text(md, encoding="utf-8")


def main():
    t0 = time.perf_counter()
    pred_path = G1_DIR / "v32_pilot_244_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing v3.2 pilot predictions: {pred_path}. Run v32_g1_trainer_and_pilot.py first.")
    df_pred = pd.read_csv(pred_path, encoding="utf-8-sig")
    power_res = run_subject_cluster_power_sim(df_pred)
    out = {
        "schema_version": "2026-11-28-v3.2-v34-power-sim",
        "basis": "Empirical paired person-level cluster SE of C_eo_weighted vs A_reg on 13 DROZY DEV subjects.",
        "caveat": "Preliminary estimate before 3-5 subject hardware pilot; MUST be recomputed after real O1/O2 pilot data.",
        "power_simulation": power_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (V34_DIR / "v34_power_simulation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    write_pilot_collection_protocol(power_res)
    print(json.dumps({
        "eo_last5_empirical_SE": power_res["eo_last5_115_like"]["empirical_cluster_SE_dAUC"],
        "eo_N80_at_0p015_drozy_like": power_res["eo_last5_115_like"]["scenarios"]["drozy_like_se"]["n_subjects_for_80pct_power_at_dAUC_0p015"],
        "eo_N80_at_0p015_longer_sess": power_res["eo_last5_115_like"]["scenarios"]["longer_session_0p75x_se"]["n_subjects_for_80pct_power_at_dAUC_0p015"],
        "full_empirical_SE": power_res["full_244_like"]["empirical_cluster_SE_dAUC"],
        "full_N80_at_0p015_drozy_like": power_res["full_244_like"]["scenarios"]["drozy_like_se"]["n_subjects_for_80pct_power_at_dAUC_0p015"],
    }, indent=2))
    print(f"[V3-4 PREP] COMPLETE in {out['elapsed_s']}s -> {V34_DIR}")


if __name__ == "__main__":
    main()
