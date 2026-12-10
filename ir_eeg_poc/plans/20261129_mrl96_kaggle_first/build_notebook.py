"""Build the standalone runnable Kaggle GPU notebook `mrl96_kaggle_train.ipynb`
by embedding the verified shared trainer code (`train_mrl96.py`) and locked `run_config.json`.
Zero permanent Kaggle Dataset upload required: notebook downloads official mrlEyes_2018_01.zip
directly into `/kaggle/tmp/`, verifies SHA-256, deduplicates raw-byte + decoded-pixel groups,
hard-excludes 5 TEST subjects, runs smoke test, trains CNN64 v3 (64x64) + ResNet18-IR (96x96)
on locked seeds, saves atomic checkpoints, and writes a complete report + output manifest.
"""
import json
import pprint
from pathlib import Path

PLAN_DIR = Path(__file__).resolve().parent
TRAIN_PY = PLAN_DIR / "train_mrl96.py"
CONFIG_JSON = PLAN_DIR / "run_config.json"
OUT_IPYNB = PLAN_DIR / "mrl96_kaggle_train.ipynb"


def md_cell(text: str, cid: str) -> dict:
    lines = [ln + "\n" for ln in text.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": lines}


def code_cell(code: str, cid: str) -> dict:
    lines = [ln + "\n" for ln in code.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def main():
    train_src = TRAIN_PY.read_text(encoding="utf-8")
    cfg = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    # Strip the `if __name__ == "__main__":` CLI runner tail so cells can call functions directly cleanly
    marker = 'if __name__ == "__main__":'
    train_lib_src = train_src.split(marker)[0].rstrip()

    cells = []

    cells.append(md_cell(
        "# MRL Eye 96×96 — Huấn luyện Bộ Đọc Mắt IR & Embedding Chuẩn PC trên Kaggle GPU\n\n"
        "- **Mục tiêu (F2 / V3-1):** Đọ sức công bằng **`CNN64 v3` (64×64)** và **`ResNet18-IR` (96×96, 1 kênh IR + 128-dim embedding)** trên tập **MRL Eye sạch** (đã lọc 33 cặp trùng mâu thuẫn nhãn và 5 bản trùng cùng nhãn).\n"
        "- **Nguồn dữ liệu (không cần tạo Kaggle Dataset lâu dài):** Tự động tải `mrlEyes_2018_01.zip` từ trang chính thức VSB-TUO vào `/kaggle/tmp/`, đối chiếu `SHA-256`, **loại cứng 5 người `TEST` (`s0031, s0033, s0029, s0027, s0024`)** khỏi toàn bộ phiên Kaggle.\n"
        "- **Trích dẫn bắt buộc:** Radovan Fusek, *\"Pupil Localization Using Geodesic Distance\"*, ISVC 2018 (MRL Eye Dataset, VSB-TUO).\n"
        "- **Mốc đối chiếu `CNN64 v2` đo lại trên đúng `19.875` ảnh `VAL` sạch:** ở ngưỡng `0,50` đạt `6,74%` bỏ sót / `4,28%` FPR; ở ngưỡng chọn `0,49` đạt **`6,58%` bỏ sót / `4,36%` FPR** (`macro-F1 = 0,9374`, `AUC = 0,9868`).",
        "mrl96-000",
    ))

    # Cell 1: Hardware & Config check (Fail fast if GPU missing when REQUIRE_GPU=True)
    cell_1 = f'''# ==============================================================================
# CELL 1 — KIỂM TRA MÔI TRƯỜNG GPU, Ổ ĐĨA & KHÓA CẤU HÌNH CHẠY
# ==============================================================================
import json, os, platform, shutil, time
from pathlib import Path
import torch

RUN_START_TS = time.time()
IS_KAGGLE = Path("/kaggle/working").exists()
WORK_ROOT = Path("/kaggle/working/mrl96_outputs") if IS_KAGGLE else Path("./mrl96_outputs_local")
TMP_ROOT = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else WORK_ROOT / "_tmp"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
TMP_ROOT.mkdir(parents=True, exist_ok=True)

# --- Cấu hình lượt chạy (chỉ đổi SEEDS_TO_RUN = [29, 47] cho lượt 2 sau khi seed 11 đạt!) ---
SEEDS_TO_RUN = {cfg["round1_experiment"]["seeds_round1"]}
ARCHS_TO_RUN = {cfg["round1_experiment"]["archs"]}
MAX_EPOCHS = {cfg["round1_experiment"]["max_epochs"]}
BATCH_SIZE = {cfg["round1_experiment"]["batch_size_start"]}
MAX_MINUTES_PER_RUN = {cfg["round1_experiment"]["max_minutes_per_run"]}
SMOKE_BATCHES = {cfg["round1_experiment"]["smoke_batches"]}
MAX_FPR_GATE = {cfg["round1_experiment"]["val_selection_rule"].split("<= ")[1].split(" ")[0]}
CNN64_V2_CLEAN_VAL_MISS = {cfg["baseline_cnn64_v2_on_exact_clean_val"]["at_val_selected_thr_0p49"]["closed_miss_rate"]}
REQUIRE_GPU = True if IS_KAGGLE else False

LOCKED_RUN_CONFIG = {pprint.pformat(cfg, indent=2, width=100, sort_dicts=False)}
(WORK_ROOT / "run_config.json").write_text(json.dumps(LOCKED_RUN_CONFIG, indent=2, ensure_ascii=False), encoding="utf-8")

n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"Host: {{'Kaggle' if IS_KAGGLE else 'Local'}} | Python {{platform.python_version()}} | PyTorch {{torch.__version__}} | CUDA={{torch.cuda.is_available()}} | GPUs={{n_gpu}}")
for i in range(n_gpu):
    props = torch.cuda.get_device_properties(i)
    print(f"  cuda:{{i}} -> {{props.name}} | VRAM={{props.total_memory / (1024**3):.1f}} GB")

if REQUIRE_GPU and n_gpu == 0:
    raise RuntimeError("DỪNG: Chưa bật GPU trên Kaggle! Bật Settings -> Accelerator -> GPU (hoặc enable_gpu=true) trước khi chạy.")

disk_w = shutil.disk_usage(str(WORK_ROOT))
disk_t = shutil.disk_usage(str(TMP_ROOT))
print(f"Working dir ({{WORK_ROOT}}): free {{disk_w.free / (1024**3):.2f}} GB")
print(f"Temp dir    ({{TMP_ROOT}}): free {{disk_t.free / (1024**3):.2f}} GB")
print(f"Planned runs: archs={{ARCHS_TO_RUN}} | seeds={{SEEDS_TO_RUN}} | max_epochs={{MAX_EPOCHS}} | max_min/run={{MAX_MINUTES_PER_RUN}}")
'''
    cells.append(code_cell(cell_1, "mrl96-001"))

    # Cell 2: Embedded shared training library (exact copy of train_mrl96.py)
    cells.append(md_cell("## Thư viện tải dữ liệu sạch, mô hình, huấn luyện và checkpoint (dùng chung với PC)", "mrl96-002"))
    cells.append(code_cell(train_lib_src, "mrl96-003"))

    # Cell 3: Direct download to /kaggle/tmp/ + SHA-256 + byte+pixel dedup + hard TEST exclusion + visual montage
    cell_3 = r'''# ==============================================================================
# CELL 3 — TẢI THẲNG MRL ZIP VÀO /kaggle/tmp/, KIỂM SHA-256, LỌC TRÙNG & LOẠI CỨNG 5 NGƯỜI TEST
# ==============================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

zip_path = TMP_ROOT / "mrlEyes_2018_01.zip"
zip_path = download_mrl_zip_with_verify(zip_path)
mrl_data = load_clean_mrl_dev_from_zip(zip_path, exclude_test=True)

# Assert exact expected clean counts matching PC M1 audit!
assert mrl_data["audit"]["n_train"] == 59725, f"Unexpected clean TRAIN count: {mrl_data['audit']['n_train']}"
assert mrl_data["audit"]["n_val"] == 19875, f"Unexpected clean VAL count: {mrl_data['audit']['n_val']}"
assert mrl_data["audit"]["total_excluded_duplicates"] == 71

(WORK_ROOT / "data_audit_clean_dev.json").write_text(
    json.dumps(mrl_data["audit"], indent=2, ensure_ascii=False), encoding="utf-8"
)

# Save a 96x96 visual sanity montage from clean VAL (16 open + 16 closed) to inspect labels/orientation
va_m = mrl_data["splits"] == "validation"
X96_va = mrl_data["X96"][va_m]
y_va_all = mrl_data["y_closed"][va_m]
s_va_all = mrl_data["subjects"][va_m]
open_idx = np.where(y_va_all == 0)[0][:: max(1, (y_va_all == 0).sum() // 16)][:16]
clos_idx = np.where(y_va_all == 1)[0][:: max(1, (y_va_all == 1).sum() // 16)][:16]

fig, axes = plt.subplots(4, 8, figsize=(12, 6.2))
for k, ix in enumerate(open_idx):
    ax = axes[k // 8, k % 8]
    ax.imshow(X96_va[ix], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"OPEN(0) {s_va_all[ix]}", fontsize=7, color="green")
    ax.axis("off")
for k, ix in enumerate(clos_idx):
    ax = axes[2 + k // 8, k % 8]
    ax.imshow(X96_va[ix], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"CLOSED(1) {s_va_all[ix]}", fontsize=7, color="red")
    ax.axis("off")
fig.suptitle("Kaggle Clean VAL 96x96 Sanity Check (y_closed: 0=OPEN, 1=CLOSED)", fontsize=11)
fig.tight_layout()
fig.savefig(WORK_ROOT / "sanity_montage_96x96.png", dpi=110)
plt.close(fig)
print("[OK] Saved sanity_montage_96x96.png and verified exact clean counts (TRAIN=59725, VAL=19875, TEST excluded).")
'''
    cells.append(code_cell(cell_3, "mrl96-004"))

    # Cell 4: 50-batch smoke test + Main training loop with auto-resume from /kaggle/input/ if attached
    cell_4 = r'''# ==============================================================================
# CELL 4 — KIỂM THỬ NGẮN (50 LÔ) & HUẤN LUYỆN CHÍNH (CÓ LƯU & TỰ TIẾP TỤC CHECKPOINT)
# ==============================================================================
tr_m = mrl_data["splits"] == "train"
va_m = mrl_data["splits"] == "validation"
y_tr = mrl_data["y_closed"][tr_m]
y_va = mrl_data["y_closed"][va_m]
val_meta_df = mrl_data["meta_df"].loc[va_m].reset_index(drop=True)

def find_resume_checkpoint(run_tag: str) -> Path | None:
    """Check current working dir first, then any attached previous notebook output under /kaggle/input/."""
    local_ck = WORK_ROOT / run_tag / "last.pt"
    if local_ck.exists():
        return local_ck
    in_root = Path("/kaggle/input")
    if in_root.exists():
        matches = sorted(in_root.rglob(f"{run_tag}/last.pt"))
        if matches:
            return matches[-1]
    return None

all_results = {}
for arch in ARCHS_TO_RUN:
    X_arr = mrl_data["X96"] if "96" in arch else mrl_data["X64"]
    X_tr, X_va = X_arr[tr_m], X_arr[va_m]

    # 1) Mandatory 50-batch smoke test before full epochs
    smoke_dir = WORK_ROOT / f"_smoke_{arch}"
    print(f"\n[SMOKE] Running {SMOKE_BATCHES}-batch verification for {arch}...", flush=True)
    sm = run_single_training(
        arch, SEEDS_TO_RUN[0], X_tr, y_tr, X_va, y_va, val_meta_df, smoke_dir,
        pretrained=("resnet18" in arch), max_epochs=1, min_epochs=1, patience=5,
        batch_size=BATCH_SIZE, max_train_batches=SMOKE_BATCHES,
        max_fpr_gate=MAX_FPR_GATE, cnn64_v2_ref_miss=CNN64_V2_CLEAN_VAL_MISS,
        data_sha256=mrl_data["audit"]["mrl_zip_sha256"],
    )
    assert sm["metrics_val"]["weight_update_max_delta"] > 1e-5, f"Smoke test weights did not update for {arch}!"
    shutil.rmtree(smoke_dir, ignore_errors=True)
    print(f"[SMOKE] {arch} PASSED | weight_delta={sm['metrics_val']['weight_update_max_delta']:.5f} | "
          f"bn_inv={sm['metrics_val']['bn_eval_single_vs_batch_max_diff']:.2e} | time={sm['timing']['total_wall_s']}s", flush=True)

    # 2) Full training per seed with atomic checkpointing & resume
    for seed in SEEDS_TO_RUN:
        run_tag = f"{arch}_seed{seed}"
        run_dir = WORK_ROOT / run_tag
        res_ck = find_resume_checkpoint(run_tag)
        print(f"\n================ TRAINING {run_tag} (resume={res_ck}) ================", flush=True)
        res = run_single_training(
            arch, seed, X_tr, y_tr, X_va, y_va, val_meta_df, run_dir,
            pretrained=("resnet18" in arch), max_epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE, max_minutes=MAX_MINUTES_PER_RUN,
            max_fpr_gate=MAX_FPR_GATE, cnn64_v2_ref_miss=CNN64_V2_CLEAN_VAL_MISS,
            resume_from=res_ck, data_sha256=mrl_data["audit"]["mrl_zip_sha256"],
        )
        all_results[run_tag] = res
'''
    cells.append(code_cell(cell_4, "mrl96-005"))

    # Cell 5: Summary report, cleanup temp ZIP, and SHA-256 output manifest
    cell_5 = r'''# ==============================================================================
# CELL 5 — XUẤT BÁO CÁO TỔNG HỢP, XÓA ZIP TẠM & TẠO MANIFEST SHA-256 ĐỂ KÉO VỀ PC
# ==============================================================================
summary_rows = []
md_lines = [
    "# Báo cáo Huấn luyện MRL Eye 96×96 trên Kaggle GPU",
    "",
    f"- **Nguồn dữ liệu:** MRL Eye (`SHA-256`: `{mrl_data['audit']['mrl_zip_sha256']}`), tải tạm vào `/kaggle/tmp/`.",
    f"- **Dữ liệu sạch:** TRAIN=`{mrl_data['audit']['n_train']}`, VAL=`{mrl_data['audit']['n_val']}` (`5` người TEST loại cứng khỏi Kaggle).",
    f"- **Mốc đối chiếu CNN64 v2 trên đúng VAL sạch (`19.875` ảnh):** ngưỡng `0,50` → bỏ sót `6,74%`, FPR `4,28%`; ngưỡng chọn `0,49` → bỏ sót `6,58%`, FPR `4,36%`.",
    "- **Trích dẫn:** Radovan Fusek, *Pupil Localization Using Geodesic Distance*, ISVC 2018.",
    "",
    "| Lượt chạy | Best Ep | VAL@0.50 (Miss / FPR / F1) | VAL@chọn (Thr / Miss / FPR / F1) | AUC / Brier (thô → sau T) | Vượt mốc sạch CNN64 v2? | Thời gian (s) |",
    "|---|---:|---|---|---|---|---:|",
]

for run_tag, res in all_results.items():
    mv = res["metrics_val"]
    tm = res["timing"]
    m05 = mv["val_at_fixed_thr_0p50"]
    msel = mv["val_at_selected_thr_raw"]
    mcal = mv["val_at_selected_thr_calibrated"]
    gate = mv["candidate_gate_vs_cnn64_v2"]
    md_lines.append(
        f"| `{run_tag}` | {mv['best_epoch']} | "
        f"{m05['closed_miss_rate']*100:.2f}% / {m05['open_fpr']*100:.2f}% / {m05['macro_f1']:.4f} | "
        f"`{msel['threshold']:.2f}` / **{msel['closed_miss_rate']*100:.2f}%** / {msel['open_fpr']*100:.2f}% / {msel['macro_f1']:.4f} | "
        f"{m05['roc_auc']:.4f} / {m05['brier']:.4f} → {mcal['brier']:.4f} (T={mv['temperature_scaling']['temperature_T_fitted_on_val']:.2f}) | "
        f"**{'ĐẠT' if gate['beats_cnn64_v2_on_val'] else 'CHƯA'}** | {tm['total_wall_s']} |"
    )
    summary_rows.append({
        "run_tag": run_tag,
        "best_epoch": mv["best_epoch"],
        "val_thr05_miss": m05["closed_miss_rate"],
        "val_thr05_fpr": m05["open_fpr"],
        "val_sel_thr": msel["threshold"],
        "val_sel_miss": msel["closed_miss_rate"],
        "val_sel_fpr": msel["open_fpr"],
        "val_sel_f1": msel["macro_f1"],
        "val_auc": m05["roc_auc"],
        "val_brier_raw": m05["brier"],
        "val_brier_cal": mcal["brier"],
        "beats_cnn64_v2_clean_val": gate["beats_cnn64_v2_on_val"],
        "total_wall_s": tm["total_wall_s"],
    })

md_lines.extend([
    "",
    "> **Giới hạn bắt buộc:** Đây là kết quả phát triển trên 6 người `VAL` của MRL (nhãn mở/nhắm mắt, không phải nhãn buồn ngủ). Quyết định thay bộ đọc mắt trong hệ camera vẫn phải kiểm nạp lại trên PC và đánh giá sự kiện video ở M6.",
])
(WORK_ROOT / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
(WORK_ROOT / "summary_all_runs.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")

# Delete temporary ZIP from /kaggle/tmp/ cleanly after training finishes
if IS_KAGGLE and zip_path.exists():
    zip_path.unlink()
    print(f"[CLEANUP] Removed temporary ZIP from {zip_path}.")

elapsed_min = round((time.time() - RUN_START_TS) / 60.0, 2)
artifacts = []
for p in sorted(WORK_ROOT.rglob("*")):
    if p.is_file() and p.name != "output_manifest.json":
        artifacts.append({
            "file": str(p.relative_to(WORK_ROOT)).replace("\\", "/"),
            "size_mb": round(p.stat().st_size / (1024**2), 3),
            "sha256": sha256_file(p),
        })

manifest = {
    "plan_version": "2026-11-29-mrl96-kaggle-first",
    "training_executed": True,
    "seeds_executed": SEEDS_TO_RUN,
    "archs_executed": ARCHS_TO_RUN,
    "elapsed_session_wall_minutes": elapsed_min,
    "total_output_mb": round(sum(a["size_mb"] for a in artifacts), 2),
    "artifacts": artifacts,
}
(WORK_ROOT / "output_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n" + (WORK_ROOT / "report.md").read_text(encoding="utf-8"))
print(f"[DONE] Total elapsed: {elapsed_min} min | Output size: {manifest['total_output_mb']} MB | Files: {len(artifacts)}")
'''
    cells.append(code_cell(cell_5, "mrl96-006"))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_IPYNB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built {OUT_IPYNB} ({len(cells)} cells, {OUT_IPYNB.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
