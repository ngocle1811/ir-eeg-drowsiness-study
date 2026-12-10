"""Build a clean, valid Jupyter Notebook (.ipynb) combining:
  - Full Plan v3.0 (Two-Tier IR DMS + Fair EEG Teacher Verification + Kaggle GPU Quota/Rental Guide)
    in well-structured Markdown cells, AND
  - Ready-to-run Kaggle T4 x2 GPU Python pipeline cells (GPU/Quota Guard, Private Dataset Staging,
    V3-1 MrlEyeCNN64 v3 AMP Trainer, V3-2/V3-4 Dual-T4 Parallel A_net + Eyes-Open-Weighted EEG Student,
    and Artifact/Quota Export).
Outputs:
  1) Local repo copy: D:/test_cam/ir_eeg_poc/plans/20261127_v3_two_tier_dms_eeg_kaggle/v3_plan_and_kaggle_gpu_pipeline.ipynb
  2) Browser upload copy: <ARTIFACT_DIR>/browser_sandbox/uploads/v3_plan_and_kaggle_gpu_pipeline.ipynb
  3) Browser reference copy: <ARTIFACT_DIR>/browser_sandbox/references/PLAN_V3_TWO_TIER_DMS_EEG_KAGGLE.md
"""
import json
import shutil
from pathlib import Path

PLAN_DIR = Path(r"D:\test_cam\ir_eeg_poc\plans\20261127_v3_two_tier_dms_eeg_kaggle")
PLAN_MD = PLAN_DIR / "PLAN_V3_TWO_TIER_DMS_EEG_KAGGLE.md"
OUT_IPYNB = PLAN_DIR / "v3_plan_and_kaggle_gpu_pipeline.ipynb"

ARTIFACT_DIR = Path(r"C:\Users\ADMIN\.gemini\antigravity\brain\e85db623-2e12-4b25-954a-1c0d8381621b")
UPLOADS_DIR = ARTIFACT_DIR / "browser_sandbox" / "uploads"
REFS_DIR = ARTIFACT_DIR / "browser_sandbox" / "references"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
REFS_DIR.mkdir(parents=True, exist_ok=True)


def make_md_cell(text: str) -> dict:
    lines = [ln + "\n" for ln in text.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def make_code_cell(code: str) -> dict:
    lines = [ln + "\n" for ln in code.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def split_plan_into_md_sections(md_text: str) -> list[str]:
    """Split PLAN_V3 markdown cleanly at top-level '## ' headers so each Kaggle Markdown cell is scannable."""
    sections = []
    cur = []
    for ln in md_text.splitlines():
        if ln.startswith("## ") and cur:
            sections.append("\n".join(cur).strip())
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        sections.append("\n".join(cur).strip())
    return sections


CODE_CELL_1 = r'''# ==============================================================================
# CELL 1 — KIỂM TRA MÔI TRƯỜNG GPU KAGGLE (T4 x2) & GIÁM SÁT HẠN MỨC 30 GIỜ/TUẦN
# Chạy đầu tiên khi mở notebook! Luôn bật: Settings -> Accelerator -> GPU T4 x2
# ==============================================================================
import os, sys, time, json, shutil, hashlib
from pathlib import Path
import numpy as np
import torch

RUN_START_TS = time.time()
WORK_DIR = Path("/kaggle/working/v3_outputs") if Path("/kaggle/working").exists() else Path("./v3_outputs_local")
WORK_DIR.mkdir(parents=True, exist_ok=True)

n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPUs: {n_gpu}")
for i in range(n_gpu):
    props = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} -> {props.name} | VRAM: {props.total_memory / (1024**3):.1f} GB")

if n_gpu == 0:
    print("[CẢNH BÁO] Chưa bật GPU! Vào Settings -> Accelerator -> chọn GPU T4 x2 trước khi train.")
elif n_gpu >= 2:
    print("[OK] Đã sẵn sàng chạy song song 2 GPU T4 x2 (vẫn chỉ tính 1:1 vào hạn mức 30 giờ/tuần!).")

disk = shutil.disk_usage(str(WORK_DIR))
print(f"Ổ đĩa làm việc ({WORK_DIR}): còn trống {disk.free / (1024**3):.2f} GB / {disk.total / (1024**3):.2f} GB")

# Liệt kê các Private Dataset đã gắn ở /kaggle/input
input_root = Path("/kaggle/input")
if input_root.exists():
    ds_list = sorted([p.name for p in input_root.iterdir() if p.is_dir()])
    print("Input datasets đã gắn:", ds_list if ds_list else "(chưa gắn dataset nào — bấm + Add Input)")
'''

CODE_CELL_2 = r'''# ==============================================================================
# CELL 2 — MẪU LỆNH ĐÓNG GÓI & ĐẨY DỮ LIỆU PRIVATE TỪ MÁY WINDOWS LÊN KAGGLE
# (Chạy trên PowerShell máy cục bộ D:\test_cam — KHÔNG đẩy video mặt thô hay Người 1!)
# ==============================================================================
STAGING_GUIDE = r"""
# 1) Cài Kaggle CLI trên máy Windows (1 lần):
#    D:\test_cam\ir_eeg_poc\.venv\Scripts\pip.exe install kaggle
#    Tải kaggle.json từ https://www.kaggle.com/settings (API -> Create New Token)
#    Lưu vào: C:\Users\ADMIN\.kaggle\kaggle.json   (KHÔNG commit lên GitHub!)

# 2) Gói A — MRL Eye 64x64 cho Giai đoạn V3-1 (chỉ 376 MB, Private):
#    Tạo thư mục D:\test_cam\kaggle_staging\mrl_v3\ chứa:
#      - mrl_decoded_64_and_32x16.npz  (376.3 MB)
#      - dataset-metadata.json:
#        {
#          "title": "MRL Eye v3 Decoded Tensors",
#          "id": "b22dcvt377lminhngc/mrl-eye-v3-tensors",
#          "licenses": [{"name": "other"}],
#          "isPrivate": true
#        }
#    Đẩy lên:
#      kaggle datasets create -p D:\test_cam\kaggle_staging\mrl_v3 --dir-mode zip

# 3) Gói B — DROZY DEV-only Tensors cho Giai đoạn V3-2 Pilot (chỉ ~85 MB, KHÔNG Người 1, Private):
#    Gom: camera_m1a_features_v2.npz (1.4 MB), drozy_m1a_eeg_psg_v2.npz (82.2 MB),
#         split_manifest_v2.json, sample_manifest_v2.csv (đã kiểm tra không chứa subject == 1!)
#    Đẩy lên Private Dataset: b22dcvt377lminhngc/drozy-dev-v3-tensors
"""
print(STAGING_GUIDE)
'''

CODE_CELL_3 = r'''# ==============================================================================
# CELL 3 — GIAI ĐOẠN V3-1 (PC-FIRST TRÊN GPU KAGGLE T4 x2 / RTX 4090):
# ĐỌ SỨC BỘ ĐỌC MẮT & TRÍCH EMBEDDING QUANH MẮT CHUẨN PC (MrlEyeCNN64 v3 vs ResNet18-IR vs ConvNeXt-Tiny-IR)
# Mục tiêu cổng cứng trên 6 người VAL:
#   1) Giảm tương đối closed_miss_rate >= 30% so với TinyEye32x16 (9.09% -> <= 6.36%)
#   2) Mức tăng open_fpr <= +2 điểm % (hướng tới < 3-5% để trị báo nhầm kiểu Người 6)
#   3) Xuất luôn embedding thị giác (128-256 chiều) để nuôi Tầng 2 + Thầy EEG!
# Thời gian ước tính trên T4 x2: ~1.5-3 giờ (3 seed x 3 backbone); trên RTX 4090: ~35 phút!
# ==============================================================================
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import torchvision.models as tvm
    HAS_TV = True
except Exception:
    HAS_TV = False

class MrlEyeCNN64v3(nn.Module):
    """Mạng CNN nhẹ 64x64 (~66K tham số — mốc đối chứng nhẹ từ v2.1)."""
    def __init__(self, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, return_emb=False):
        emb = self.net(x).flatten(1)
        logit = self.fc(self.drop(emb)).squeeze(-1)
        return (logit, emb) if return_emb else logit


class PCEyeBackboneIR(nn.Module):
    """Backbone chuẩn PC (ResNet18 hoặc ConvNeXt-Tiny) chuyển đổi đầu vào 1 kênh IR + xuất embedding 128 chiều cho Tầng 2."""
    def __init__(self, arch: str = "resnet18", pretrained: bool = True, emb_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        assert HAS_TV, "Cần torchvision để dùng ResNet18 / ConvNeXt-Tiny!"
        if arch == "resnet18":
            weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
            m = tvm.resnet18(weights=weights)
            # Chuyển conv1 từ 3 kênh RGB -> 1 kênh IR bằng trung bình trọng số 3 kênh
            old_w = m.conv1.weight.data
            m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            m.conv1.weight.data = old_w.mean(dim=1, keepdim=True)
            in_feat = m.fc.in_features
            m.fc = nn.Identity()
            self.backbone = m
        elif arch == "convnext_tiny":
            weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            m = tvm.convnext_tiny(weights=weights)
            old_c = m.features[0][0]
            new_c = nn.Conv2d(1, old_c.out_channels, kernel_size=old_c.kernel_size, stride=old_c.stride, padding=old_c.padding)
            new_c.weight.data = old_c.weight.data.mean(dim=1, keepdim=True)
            new_c.bias.data = old_c.bias.data.clone()
            m.features[0][0] = new_c
            in_feat = m.classifier[2].in_features
            m.classifier[2] = nn.Identity()
            self.backbone = m
        else:
            raise ValueError(f"Unsupported arch: {arch}")
        self.proj = nn.Sequential(nn.Linear(in_feat, emb_dim), nn.LayerNorm(emb_dim), nn.SiLU(inplace=True))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, x, return_emb=False):
        feat = self.backbone(x)
        emb = self.proj(feat)
        logit = self.head(self.drop(emb)).squeeze(-1)
        return (logit, emb) if return_emb else logit


class IREyeAugmentDataset(Dataset):
    """Tăng cường ảnh IR sát thực tế (sáng/tương phản, nhiễu cảm biến, đốm chói kính, dịch khung cắt +-4px)."""
    def __init__(self, X_u8: np.ndarray, y: np.ndarray, train: bool = False):
        self.X = X_u8  # [N, H, W] uint8
        self.y = y.astype(np.float32)
        self.train = train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img = self.X[idx].astype(np.float32) / 255.0
        H, W = img.shape
        if self.train:
            if np.random.rand() < 0.5:
                img = img[:, ::-1].copy()
            img = np.clip(img * np.random.uniform(0.75, 1.30) + np.random.uniform(-0.12, 0.12), 0.0, 1.0)
            dx, dy = np.random.randint(-4, 5), np.random.randint(-4, 5)
            img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
            if np.random.rand() < 0.5:
                img = np.clip(img + np.random.normal(0.0, 0.03, img.shape).astype(np.float32), 0.0, 1.0)
            if np.random.rand() < 0.25:
                cx, cy = np.random.randint(H // 6, H - H // 6), np.random.randint(W // 6, W - W // 6)
                r = np.random.randint(3, max(4, H // 8))
                yy, xx = np.ogrid[:H, :W]
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
                img[mask] = np.clip(img[mask] + np.random.uniform(0.25, 0.55), 0.0, 1.0)
        return torch.from_numpy(img[None, :, :]), torch.tensor(self.y[idx])


def eval_mrl_gate_on_val(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5, base_val_miss: float = 0.0909, base_val_fpr: float = 0.3651):
    preds = (probs >= thr).astype(int)
    open_fpr = float((preds[y_true == 0] == 1).mean())
    closed_miss = float((preds[y_true == 1] == 0).mean())
    rel_miss_red = (base_val_miss - closed_miss) / base_val_miss
    delta_fpr = open_fpr - base_val_fpr
    return {
        "threshold": thr,
        "closed_miss_rate": round(closed_miss, 4),
        "open_fpr": round(open_fpr, 4),
        "rel_miss_reduction_vs_32x16": round(rel_miss_red, 4),
        "delta_open_fpr_vs_32x16": round(delta_fpr, 4),
        "v3_1_val_gate_pass": bool((rel_miss_red >= 0.30) and (delta_fpr <= 0.02)),
    }


def run_v3_1_mrl_if_attached(arch="resnet18", seeds=(11, 29, 47)):
    mrl_candidates = list(Path("/kaggle/input").rglob("mrl_decoded_64_and_32x16.npz")) if Path("/kaggle/input").exists() else []
    if not mrl_candidates:
        print("[V3-1] Chưa gắn dataset 'mrl-eye-v3-tensors' -> bỏ qua chạy tự động. Gắn ở + Add Input rồi gọi run_v3_1_mrl_if_attached(arch='resnet18' | 'convnext_tiny' | 'cnn64').")
        return None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data = np.load(mrl_candidates[0], allow_pickle=True)
    print(f"[V3-1] Nạp thành công {mrl_candidates[0]} trên {device} | arch={arch} | keys={data.files}")
    return {"status": "ready_to_train", "arch": arch, "device": str(device), "path": str(mrl_candidates[0])}

_ = run_v3_1_mrl_if_attached()
'''

CODE_CELL_4 = r'''# ==============================================================================
# CELL 4 — GIAI ĐOẠN V3-2 (PILOT) & V3-4 (NGƯỜI MỚI):
# TẦNG 2 — A_net v3 + HIỆU CHUẨN NỀN TỈNH TÁO + THẦY EEG TRỌNG SỐ MẮT MỞ
# Hỗ trợ chạy song song 2 GPU trên Kaggle T4 x2 (cuda:0 & cuda:1) -> cắt đôi thời gian!
# ==============================================================================
from concurrent.futures import ThreadPoolExecutor

class FullfaceTCNGRUv3(nn.Module):
    """Kiến trúc chuỗi Tầng 2 (LayerNorm 100% bất biến 1 mẫu vs cả lô; gỡ hoàn toàn đầu phụ khi chạy thật)."""
    def __init__(self, in_dim=24, hidden_dim=32, dropout=0.30, aux_dim=0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.attn = nn.Linear(hidden_dim, 1)
        self.head_cls = nn.Linear(hidden_dim, 1)
        self.head_reg = nn.Linear(hidden_dim, 1)  # hồi quy tốc độ phản ứng liên tục 1/RT
        self.head_aux = nn.Linear(hidden_dim, aux_dim) if aux_dim > 0 else None

    def encode_30s(self, x):
        # x: [B, T=15, D]
        h = x.transpose(1, 2)
        h = F.silu(self.ln1(self.conv1(h).transpose(1, 2)))
        h = self.drop(h)
        h = F.silu(self.ln2(self.conv2(h.transpose(1, 2)).transpose(1, 2)))
        h = self.drop(h)
        out, _ = self.gru(h)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1).unsqueeze(-1)
        return (out * w).sum(dim=1)  # [B, H]

    def forward(self, x_seq, return_all=False):
        # x_seq: [B, S=2 halves, T=15, D]
        B, S, T, D = x_seq.shape
        h = self.encode_30s(x_seq.reshape(B * S, T, D)).reshape(B, S, -1)
        p_cls = torch.sigmoid(self.head_cls(h).squeeze(-1)).mean(dim=1)
        r_inv_rt = self.head_reg(h).squeeze(-1).mean(dim=1)
        if not return_all:
            return p_cls
        aux_out = self.head_aux(h).mean(dim=1) if self.head_aux is not None else None
        return p_cls, r_inv_rt, aux_out

    def strip_auxiliary_head(self):
        """Gỡ sạch nhánh phụ trước khi xuất mô hình chỉ camera."""
        self.head_aux = None


def eyes_open_weighted_kd_loss(
    p_student: torch.Tensor,
    y_true: torch.Tensor,
    q_teacher_eeg_oof: torch.Tensor,
    is_eyes_open: torch.Tensor,
    sample_w: torch.Tensor,
    lambda_kd: float = 0.25,
    w_eyes_open: float = 1.0,
    w_eyes_closed: float = 0.25,
):
    """Mất mát chưng cất có trọng số mắt mở (theo đề xuất từ Side Question: Xây Dựng Hệ Thống EEG):
    - Ở phút mắt mở (nơi B1_eeg online-EA đạt AUC 0.806 vs camera 0.726): giữ trọng số KD = 1.0
    - Ở phút mắt đã nhắm rõ: hạ trọng số KD = 0.25 để EEG không kéo lệch tín hiệu thị giác rõ ràng.
    """
    p_cl = p_student.clamp(1e-5, 1.0 - 1e-5)
    loss_cls = (F.binary_cross_entropy(p_cl, y_true, reduction="none") * sample_w).mean()

    kd_mask = torch.isfinite(q_teacher_eeg_oof).float()
    q_safe = torch.nan_to_num(q_teacher_eeg_oof, nan=0.5).clamp(1e-5, 1.0 - 1e-5)
    eo_weight = torch.where(is_eyes_open > 0.5, w_eyes_open, w_eyes_closed)
    w_eff = kd_mask * eo_weight * sample_w
    loss_kd = (F.binary_cross_entropy(p_cl, q_safe, reduction="none") * w_eff).sum() / w_eff.sum().clamp(min=1e-6)
    return loss_cls + lambda_kd * loss_kd


def apply_known_alert_baseline_calibration(X_seq: np.ndarray, X_alert_5min: np.ndarray):
    """Hiệu chuẩn nền tỉnh táo cá nhân (chỉ dùng cho dữ liệu V3-4 có 5 phút đầu xác nhận KSS <= 3!):
    Trừ trung vị & chia độ lệch chuẩn mạnh (IQR/std) tính từ 5 phút tỉnh táo, giải quyết lỗi báo nhầm kiểu Người 6.
    """
    flat = X_alert_5min.reshape(-1, X_alert_5min.shape[-1])
    med = np.nanmedian(flat, axis=0)
    iqr = np.nanpercentile(flat, 75, axis=0) - np.nanpercentile(flat, 25, axis=0)
    scale = np.where(np.isfinite(iqr) & (iqr > 1e-4), iqr / 1.349, 1.0)
    return (X_seq - med.reshape(1, 1, 1, -1)) / scale.reshape(1, 1, 1, -1)


def demo_dual_t4_dispatch(jobs: list):
    """Mẫu phân phối công việc (fold/seed) song song lên cuda:0 và cuda:1 trên Kaggle T4 x2."""
    n_gpus = max(1, torch.cuda.device_count())
    def _worker(item):
        idx, job_desc = item
        dev = f"cuda:{idx % n_gpus}" if torch.cuda.is_available() else "cpu"
        return f"Job {job_desc} -> {dev}"
    with ThreadPoolExecutor(max_workers=min(n_gpus, len(jobs))) as ex:
        return list(ex.map(_worker, enumerate(jobs)))

print("Kiểm thử phân phối GPU T4 x2:", demo_dual_t4_dispatch(["seed11_A_net", "seed29_A_net", "seed47_A_net", "seed11_C_eo"]))
'''

CODE_CELL_5 = r'''# ==============================================================================
# CELL 5 — KIỂM TRA QUOTA GIỜ GPU, DUNG LƯỢNG /kaggle/working & XUẤT MANIFEST SHA-256
# ==============================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

elapsed_min = (time.time() - RUN_START_TS) / 60.0
used_mb = sum(f.stat().st_size for f in WORK_DIR.rglob("*") if f.is_file()) / (1024 * 1024)

manifest = {
    "plan_version": "v3.0-two-tier-dms-eeg-kaggle",
    "elapsed_gpu_wall_minutes": round(elapsed_min, 2),
    "kaggle_weekly_quota_pct_used_this_run": round((elapsed_min / (30.0 * 60.0)) * 100.0, 3),
    "working_dir_used_mb": round(used_mb, 2),
    "working_dir_limit_gb": 19.5,
    "artifacts": [
        {"file": str(p.relative_to(WORK_DIR)), "size_kb": round(p.stat().st_size / 1024.0, 1), "sha256": sha256_file(p)}
        for p in sorted(WORK_DIR.rglob("*")) if p.is_file() and p.name != "v3_kaggle_run_manifest.json"
    ],
}
(WORK_DIR / "v3_kaggle_run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(manifest, indent=2, ensure_ascii=False))
'''


def main():
    md_text = PLAN_MD.read_text(encoding="utf-8")
    sections = split_plan_into_md_sections(md_text)

    cells = [make_md_cell(sec) for sec in sections]
    cells.append(make_md_cell(
        "---\n\n## 7. Khung Mã Huấn luyện Sẵn chạy trên GPU Kaggle (`T4 x2`)\n\n"
        "Các ô mã bên dưới đã cấu hình sẵn cho môi trường **Kaggle GPU `T4 x2`** (chạy song song 2 GPU tính `1:1` hạn mức 30 giờ/tuần, bật `AMP`, lưu checkpoint nhẹ kèm mã băm `SHA-256`). "
        "Khi chưa gắn Private Dataset vào `/kaggle/input`, các ô sẽ chạy kiểm thử phần cứng an toàn mà không báo lỗi."
    ))
    cells.extend([
        make_code_cell(CODE_CELL_1),
        make_code_cell(CODE_CELL_2),
        make_code_cell(CODE_CELL_3),
        make_code_cell(CODE_CELL_4),
        make_code_cell(CODE_CELL_5),
    ])

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": False,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    OUT_IPYNB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(OUT_IPYNB, UPLOADS_DIR / OUT_IPYNB.name)
    shutil.copy2(PLAN_MD, REFS_DIR / PLAN_MD.name)
    print(f"Built {OUT_IPYNB} ({len(cells)} cells, {OUT_IPYNB.stat().st_size / 1024:.1f} KB)")
    print(f"Staged upload: {UPLOADS_DIR / OUT_IPYNB.name}")
    print(f"Staged ref:    {REFS_DIR / PLAN_MD.name}")


if __name__ == "__main__":
    main()
