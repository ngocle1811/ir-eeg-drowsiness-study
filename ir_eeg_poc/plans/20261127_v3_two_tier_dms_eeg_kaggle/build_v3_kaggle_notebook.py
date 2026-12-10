"""Build v3.2 notebook from the plan and support-code templates.
No training, cloud staging, uploads or paid jobs are performed by this builder.
"""
import json
import shutil
from pathlib import Path

PLAN_DIR = Path(__file__).resolve().parent
PLAN_MD = PLAN_DIR / "PLAN_V3_TWO_TIER_DMS_EEG_KAGGLE.md"
OUT_IPYNB = PLAN_DIR / "v3_plan_and_kaggle_gpu_pipeline.ipynb"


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
# CELL 1 — KIỂM MÔI TRƯỜNG; KHÔNG ĐỌC QUOTA TÀI KHOẢN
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
    print("[OK] Có nhiều GPU; cần bộ chạy tiến trình riêng. Kiểm quota trong tài khoản.")

disk = shutil.disk_usage(str(WORK_DIR))
print(f"Ổ đĩa làm việc ({WORK_DIR}): còn trống {disk.free / (1024**3):.2f} GB / {disk.total / (1024**3):.2f} GB")

# Liệt kê các Private Dataset đã gắn ở /kaggle/input
input_root = Path("/kaggle/input")
if input_root.exists():
    ds_list = sorted([p.name for p in input_root.iterdir() if p.is_dir()])
    print("Input datasets đã gắn:", ds_list if ds_list else "(chưa gắn dataset nào — bấm + Add Input)")
'''

CODE_CELL_2 = r'''# CELL 2 — HỢP ĐỒNG DỮ LIỆU, KHÔNG UPLOAD
STAGING_GUIDE = """
Chưa upload tự động. Trước đưa dữ liệu lên mây, kiểm giấy phép/đồng ý,
nhà xử lý và quyền với dẫn xuất; Private không thay quyền sử dụng.
MRL cache v2: X64, X32, y_closed (1=nhắm), subjects.
DROZY v3 phải có embedding mới, thời gian và danh sách người;
gói đặc trưng v2 không tự trở thành v3. Chặn Người 1 ở phát triển.
Lưu manifest người/lượt, nguồn trọng số, hợp đồng nhãn và mã băm.
Khung này chưa có trainer, OOF hay checkpoint tiếp tục học.
"""
print(STAGING_GUIDE)
'''

CODE_CELL_3 = r'''# ==============================================================================
# CELL 3 — GIAI ĐOẠN V3-1 (PC-FIRST TRÊN GPU KAGGLE T4 x2 / RTX 4090):
# ĐỌ SỨC BỘ ĐỌC MẮT & TRÍCH EMBEDDING QUANH MẮT CHUẨN PC (MrlEyeCNN64 v3 vs ResNet18-IR vs ConvNeXt-Tiny-IR)
# Khai báo mô hình, không tự huấn luyện. CNN64 v2 vẫn là đối chứng.
# Cổng mới so cùng giao thức với CNN64; kiểm thêm sự kiện trên video.
# Trọng số pretrained phải có cache khi Internet tắt; ghi nguồn/mã băm.
# BatchNorm: dùng eval() khi trích embedding, không cập nhật bằng VAL/TEST.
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
            img = np.pad(img, ((4, 4), (4, 4)), mode="edge")[4-dy:4-dy+H, 4-dx:4-dx+W].copy()
            if np.random.rand() < 0.5:
                img = np.clip(img + np.random.normal(0.0, 0.03, img.shape).astype(np.float32), 0.0, 1.0)
            if np.random.rand() < 0.25:
                cx, cy = np.random.randint(W // 6, W - W // 6), np.random.randint(H // 6, H - H // 6)
                r = np.random.randint(3, max(4, H // 8))
                yy, xx = np.ogrid[:H, :W]
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
                img[mask] = np.clip(img[mask] + np.random.uniform(0.25, 0.55), 0.0, 1.0)
        return torch.from_numpy(img[None, :, :]), torch.tensor(self.y[idx])


def eval_mrl_gate_on_val(y_true, probs, thr=0.5, cnn64_miss=0.0685, cnn64_fpr=0.0442):
    """Screening only; reference rates must be rechecked on the same split."""
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    if y_true.ndim != 1 or y_true.shape != probs.shape or set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Cần hai lớp y_closed và xác suất cùng kích thước")
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("Xác suất không hợp lệ")
    preds = probs >= thr
    fpr = float(preds[y_true == 0].mean())
    miss = float((~preds[y_true == 1]).mean())
    return {"threshold": thr, "closed_miss_rate": miss, "open_fpr": fpr,
            "legacy_gate_pass": bool(miss <= 0.0909 * 0.7 and fpr <= 0.3851),
            "cnn64_candidate_gate_pass": bool(miss < cnn64_miss and fpr <= cnn64_fpr),
            "deployment_gate_pass": None, "requires_human_event_evaluation": True}


def inspect_v3_1_mrl_if_attached(arch="resnet18", seeds=(11, 29, 47)):
    mrl_candidates = list(Path("/kaggle/input").rglob("mrl_decoded_64_and_32x16.npz")) if Path("/kaggle/input").exists() else []
    if not mrl_candidates:
        print("[V3-1] Chưa gắn dataset 'mrl-eye-v3-tensors' -> bỏ qua chạy tự động. Gắn ở + Add Input rồi gọi inspect_v3_1_mrl_if_attached(arch='resnet18' | 'convnext_tiny' | 'cnn64').")
        return None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data = np.load(mrl_candidates[0], allow_pickle=False)
    required = {"X64", "X32", "y_closed", "subjects"}
    if not required.issubset(data.files):
        raise ValueError(f"Thiếu khóa cache: {required - set(data.files)}")
    y, subjects = data["y_closed"], data["subjects"]
    if len(y) != len(subjects) or len(y) != len(data["X64"]) or not np.isin(y, [0, 1]).all():
        raise ValueError("Sai schema hoặc quy ước nhãn")
    print(f"[V3-1] Nạp thành công {mrl_candidates[0]} trên {device} | arch={arch} | keys={data.files}")
    return {"status": "schema_checked_not_trained", "arch": arch, "device": str(device), "path": str(mrl_candidates[0])}

_ = inspect_v3_1_mrl_if_attached()
'''

CODE_CELL_4 = r'''# ==============================================================================
# CELL 4 — GIAI ĐOẠN V3-2 (PILOT) & V3-4 (NGƯỜI MỚI):
# TẦNG 2 — A_net v3 + HIỆU CHUẨN NỀN TỈNH TÁO + THẦY EEG TRỌNG SỐ MẮT MỞ
# Chỉ khai báo hàm: chưa tạo OOF/nested CV và chưa chạy GPU song song.
# ==============================================================================

class CausalConv1d(nn.Module):
    """Tích chập 1D nhân quả đệm trái: bước t chỉ phụ thuộc các bước <= t (không nhìn tương lai)."""
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x):
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class FullfaceTCNGRUv3(nn.Module):
    """Mốc hai nửa v2 đã vá nhân quả đệm trái (CausalConv1d). Kiểm ở eval(), không train()."""
    def __init__(self, in_dim=24, hidden_dim=32, dropout=0.30, aux_dim=0):
        super().__init__()
        self.conv1 = CausalConv1d(in_dim, hidden_dim, kernel_size=3, dilation=1)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.conv2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.attn = nn.Linear(hidden_dim, 1)
        self.head_cls = nn.Linear(hidden_dim, 1)
        self.head_reg = nn.Linear(hidden_dim, 1)  # hồi quy tốc độ phản ứng liên tục 1/RT
        self.head_aux = nn.Linear(hidden_dim, aux_dim) if aux_dim > 0 else None

    def encode_30s_steps(self, x):
        # x: [B, T=15, D] -> [B, T, H] nhân quả từng bước (bước <= t không phụ thuộc > t)
        h = x.transpose(1, 2)
        h = F.silu(self.ln1(self.conv1(h).transpose(1, 2)))
        h = self.drop(h)
        h = F.silu(self.ln2(self.conv2(h.transpose(1, 2)).transpose(1, 2)))
        h = self.drop(h)
        out, _ = self.gru(h)
        return out

    def encode_30s(self, x):
        out = self.encode_30s_steps(x)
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


def eyes_open_weighted_kd_loss(p_student, y_true, q_teacher_eeg_oof,
                               is_eyes_open, sample_w, lambda_kd=0.25,
                               w_eyes_open=1.0, w_eyes_closed=0.25):
    """Missing eye state => no KD. sample_w is NOT a class weight.
    OOF generation is not implemented here: enforce the plan's nested boundaries.
    """
    tensors = [p_student, y_true, q_teacher_eeg_oof, is_eyes_open, sample_w]
    if any(x.shape != p_student.shape for x in tensors):
        raise ValueError("Các tensor phải cùng hình dạng, không broadcast ngầm")
    if lambda_kd < 0 or min(w_eyes_open, w_eyes_closed) < 0:
        raise ValueError("Trọng số không âm")
    if not torch.isfinite(sample_w).all() or (sample_w < 0).any() or sample_w.sum() <= 0:
        raise ValueError("Trọng số mẫu phải hữu hạn, không âm và có tổng dương")
    if not torch.isfinite(p_student).all() or ((p_student < 0) | (p_student > 1)).any():
        raise ValueError("Xác suất Trò không hợp lệ")
    if not torch.isfinite(y_true).all() or ((y_true != 0) & (y_true != 1)).any():
        raise ValueError("Nhãn thật phải là 0/1")
    finite_q = torch.isfinite(q_teacher_eeg_oof)
    if (((q_teacher_eeg_oof < 0) | (q_teacher_eeg_oof > 1)) & finite_q).any():
        raise ValueError("Xác suất Thầy ngoài [0,1]")
    # BCE on probabilities explicitly outside autocast, in float32.
    with torch.autocast(device_type=p_student.device.type, enabled=False):
        p = p_student.float().clamp(1e-5, 1 - 1e-5)
        sw = sample_w.float()
        cls = (F.binary_cross_entropy(p, y_true.float(), reduction="none") * sw).sum() / sw.sum()
        valid_eye = (is_eyes_open == 0) | (is_eyes_open == 1)
        valid = finite_q & valid_eye
        q = torch.nan_to_num(q_teacher_eeg_oof.detach().float(), nan=0.5, posinf=0.5, neginf=0.5)
        ew = torch.where(is_eyes_open == 1, w_eyes_open, w_eyes_closed)
        base_w = valid.float() * sw
        kd = (F.binary_cross_entropy(p, q, reduction="none") * base_w * ew).sum()
        kd = kd / base_w.sum().clamp(min=1e-6)
    return cls + lambda_kd * kd


def apply_known_alert_baseline_calibration(X_seq, X_alert_5min, *,
        baseline_confirmed, baseline_end_s, prediction_time_s, scale_floor,
        min_valid_fraction=0.8):
    """Return absolute + delta features and finite mask, or reject the baseline.
    Caller routes rejection to a separately trained no-baseline model.
    scale_floor is a positive per-feature vector fitted on training data only.
    This helper cannot verify KSS/PVT or timestamp provenance by itself.
    """
    if not baseline_confirmed or prediction_time_s < baseline_end_s:
        raise ValueError("Nền chưa xác nhận hoặc chưa kết thúc trước dự đoán")
    if not (0 < min_valid_fraction <= 1):
        raise ValueError("Sai mức phủ tối thiểu")
    x = np.asarray(X_seq, dtype=np.float32)
    a = np.asarray(X_alert_5min, dtype=np.float32)
    if x.ndim != 4 or a.ndim < 2 or a.shape[-1] != x.shape[-1]:
        raise ValueError("Sai kích thước đặc trưng")
    flat = a.reshape(-1, a.shape[-1])
    if not len(flat) or (np.isfinite(flat).mean(axis=0) < min_valid_fraction).any():
        raise ValueError("Nền thiếu dữ liệu: dùng mô hình không nền")
    floor = np.asarray(scale_floor, dtype=np.float32)
    if floor.shape != (x.shape[-1],) or not np.isfinite(floor).all() or (floor <= 0).any():
        raise ValueError("Cần sàn dương theo từng đặc trưng từ tập học")
    flat = np.where(np.isfinite(flat), flat, np.nan)
    med = np.nanmedian(flat, axis=0)
    iqr = np.nanpercentile(flat, 75, axis=0) - np.nanpercentile(flat, 25, axis=0)
    scale = np.maximum(iqr / 1.349, floor)
    features = np.concatenate([x, (x - med) / scale], axis=-1)
    return features, np.isfinite(features)  # downstream imputer fitted on training only


def preview_device_assignment(jobs):
    """Preview only. No work dispatched; real runner must use separate processes."""
    n = torch.cuda.device_count()
    return [{"job": j, "device": f"cuda:{i % n}" if n else "cpu", "executed": False}
            for i, j in enumerate(jobs)]

print("Xem trước, CHƯA chạy công việc:", preview_device_assignment(["seed11_A", "seed29_A"]))

'''

CODE_CELL_5 = r'''# ==============================================================================
# CELL 5 — THỜI GIAN PHIÊN & MANIFEST; KHÔNG ĐỌC QUOTA, KHÔNG LƯU CHECKPOINT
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
    "plan_version": "v3.2-two-tier-dms-eeg-kaggle",
    "elapsed_session_wall_minutes": round(elapsed_min, 2),
    "kaggle_quota_remaining": None,
    "training_executed": False,
    "checkpoint_resume_implemented": False,
    "working_dir_used_mb": round(used_mb, 2),
    "disk_free_gb": round(shutil.disk_usage(str(WORK_DIR)).free / (1024**3), 3),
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
        "## Khung mã hỗ trợ v3.2 — chưa phải trainer hoàn chỉnh\n\n"
        "Năm ô dưới kiểm môi trường, schema, khai báo mô hình/loss và xuất manifest. "
        "Chưa có nested CV, tạo OOF, huấn luyện, đa seed hay checkpoint tiếp tục. "
        "Không upload hoặc thuê GPU. Chỉ chạy lớn sau cổng G1 của kế hoạch."
    ))
    cells.extend([
        make_code_cell(CODE_CELL_1),
        make_code_cell(CODE_CELL_2),
        make_code_cell(CODE_CELL_3),
        make_code_cell(CODE_CELL_4),
        make_code_cell(CODE_CELL_5),
    ])

    for i, cell in enumerate(cells):
        cell["id"] = f"v32-{i:03d}"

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
    print(f"Built {OUT_IPYNB} ({len(cells)} cells)")



if __name__ == "__main__":
    main()
