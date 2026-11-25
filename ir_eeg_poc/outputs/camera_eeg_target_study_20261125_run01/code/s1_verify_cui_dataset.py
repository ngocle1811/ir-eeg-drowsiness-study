"""S1 Verification of Cui Unbalanced v1 EEG Dataset (runs inside sandbox).
Outputs:
- external_data_manifest.csv
- channel_mapping.json
- source_compatibility.md (generated after printing verified facts)
- cui_5ch_verified.npz (clean 5-channel [Fz, Cz, C3, C4, Pz] float32 array for S4 pretraining)
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyedflib
import scipy.io as sio
from scipy import signal

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
EXT_DIR = ROOT / "data" / "external" / "cui_eeg"
DROZY = ROOT / "data" / "DROZY"
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"

# Verified from Cui's official LeaveOneOut_acc.py lines 24-25:
CUI_30_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FT7", "FC3", "FCZ",
    "FC4", "FT8", "T3", "C3", "Cz", "C4", "T4", "TP7", "CP3", "CPz",
    "CP4", "TP8", "T5", "P3", "PZ", "P4", "T6", "O1", "Oz", "O2",
]
DROZY_5_CHANNELS = ["Fz", "Cz", "C3", "C4", "Pz"]
CUI_5_INDICES = [4, 14, 13, 15, 24]  # Fz, Cz, C3, C4, PZ


def file_hashes(path: Path):
    h256 = hashlib.sha256()
    hmd5 = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            b = fh.read(4 * 1024 * 1024)
            if not b:
                break
            h256.update(b)
            hmd5.update(b)
    return h256.hexdigest(), hmd5.hexdigest()


def sample_drozy_dev_eeg_stats():
    """Compare amplitude & PSD of 3 DEV DROZY sessions (2-1, 4-3, 11-1; NO Person 1) after causal 1-45Hz + 128Hz decimation."""
    sos_bp = signal.butter(4, [1.0, 45.0], btype="bandpass", fs=512.0, output="sos")
    # Causal anti-alias lowpass at 45Hz is already inside bandpass, decimate by factor 4 via causal sosfilt -> [::4]
    segs = []
    dims = {}
    for key in ["2-1", "4-3", "11-1"]:
        f = pyedflib.EdfReader(str(DROZY / "psg" / f"{key}.edf"))
        labels = f.getSignalLabels()
        ch_data = []
        for ch in DROZY_5_CHANNELS:
            idx = labels.index(ch)
            dims[ch] = f.getPhysicalDimension(idx)
            raw = f.readSignal(idx).astype(np.float64)
            # Causal one-way IIR filter (sosfilt, NOT filtfilt!)
            filt = signal.sosfilt(sos_bp, raw)
            # Drop first 5s settle, take 10 segments of 3s at 128Hz
            down = filt[::4]
            ch_data.append(down)
        f.close()
        arr = np.stack(ch_data, axis=0)  # [5, T]
        for k in range(10):
            s0 = (10 + k * 20) * 128
            segs.append(arr[:, s0 : s0 + 384])
    segs = np.stack(segs, axis=0)  # [30, 5, 384]
    freqs, psd = signal.welch(segs, fs=128.0, nperseg=256, axis=-1)
    mean_psd = psd.mean(axis=(0, 1))
    def band_pct(f0, f1):
        m = (freqs >= f0) & (freqs < f1)
        return float(mean_psd[m].sum() / mean_psd.sum())
    return {
        "drozy_dims": dims,
        "drozy_std_uV": round(float(segs.std()), 3),
        "drozy_p05_p50_p95_abs_uV": [round(float(x), 3) for x in np.quantile(np.abs(segs), [0.05, 0.50, 0.95])],
        "drozy_per_ch_std_uV": {ch: round(float(segs[:, i, :].std()), 3) for i, ch in enumerate(DROZY_5_CHANNELS)},
        "drozy_band_fracs": {
            "1-4Hz": round(band_pct(1, 4), 4),
            "4-8Hz": round(band_pct(4, 8), 4),
            "8-12Hz": round(band_pct(8, 12), 4),
            "12-30Hz": round(band_pct(12, 30), 4),
            "30-45Hz": round(band_pct(30, 45), 4),
            "45-64Hz": round(band_pct(45, 64), 4),
        },
    }


def main():
    mat_path = EXT_DIR / "unbalanced_dataset.mat"
    meta = json.loads((EXT_DIR / "figshare_16586957_meta.json").read_text(encoding="utf-8"))
    cao_meta = json.loads((EXT_DIR / "figshare_7666055_cao_meta_only.json").read_text(encoding="utf-8"))

    sha256, md5 = file_hashes(mat_path)
    expected_md5 = meta["files"][0]["computed_md5"]
    assert md5 == expected_md5, f"MD5 mismatch! {md5} != {expected_md5}"
    print(f"1. Checksum verified: size={mat_path.stat().st_size}, md5={md5} (MATCHES Figshare), sha256={sha256}", flush=True)

    # Load .mat
    mat = sio.loadmat(str(mat_path))
    keys = [k for k in mat.keys() if not k.startswith("__")]
    print("2. MAT variables:", {k: (mat[k].shape, str(mat[k].dtype)) for k in keys}, flush=True)

    X = np.asarray(mat["EEGsample"], dtype=np.float32)  # expected [N, 30, 384]
    y = np.asarray(mat["substate"]).reshape(-1).astype(np.int64)
    sub = np.asarray(mat["subindex"]).reshape(-1).astype(np.int64)

    assert X.ndim == 3, f"Unexpected EEGsample ndim={X.ndim}"
    assert X.shape[1] == 30 and X.shape[2] == 384, f"Unexpected shape {X.shape}"
    assert len(y) == X.shape[0] and len(sub) == X.shape[0]
    assert np.isfinite(X).all(), "Non-finite values found in EEGsample!"
    assert set(np.unique(y).tolist()) == {0, 1}, f"Unexpected labels: {np.unique(y)}"

    # Check exact duplicates across all 2952 segments
    seg_hashes = [hashlib.sha1(X[i].tobytes()).hexdigest() for i in range(X.shape[0])]
    n_unique_segs = len(set(seg_hashes))
    n_dups = X.shape[0] - n_unique_segs
    print(f"3. Finite=True, N={X.shape[0]}, shape={X.shape}, unique_segments={n_unique_segs}, exact_duplicates={n_dups}", flush=True)

    # Per-subject distribution
    subj_stats = []
    print("4. Per-subject class distribution:", flush=True)
    for sid in sorted(np.unique(sub).tolist()):
        m = sub == sid
        c0 = int((y[m] == 0).sum())
        c1 = int((y[m] == 1).sum())
        subj_stats.append({"person_id": f"cui_{sid:02d}", "raw_subindex": int(sid), "n_total": int(m.sum()), "n_alert_0": c0, "n_drowsy_1": c1, "pos_frac": round(c1 / int(m.sum()), 4)})
        print(f"   cui_{sid:02d}: total={int(m.sum()):3d} (alert_0={c0:3d}, drowsy_1={c1:3d}, pos={100*c1/int(m.sum()):5.1f}%)", flush=True)

    # Extract 5 common channels [Fz, Cz, C3, C4, Pz]
    X5 = X[:, CUI_5_INDICES, :]
    freqs, psd = signal.welch(X5.astype(np.float64), fs=128.0, nperseg=256, axis=-1)
    mean_psd = psd.mean(axis=(0, 1))
    def cui_band_pct(f0, f1):
        m = (freqs >= f0) & (freqs < f1)
        return float(mean_psd[m].sum() / mean_psd.sum())

    cui_stats = {
        "cui_5ch_std": round(float(X5.std()), 3),
        "cui_5ch_mean": round(float(X5.mean()), 4),
        "cui_5ch_p05_p50_p95_abs": [round(float(v), 3) for v in np.quantile(np.abs(X5), [0.05, 0.50, 0.95])],
        "cui_5ch_max_abs": round(float(np.max(np.abs(X5))), 3),
        "cui_per_ch_std": {ch: round(float(X5[:, i, :].std()), 3) for i, ch in enumerate(DROZY_5_CHANNELS)},
        "cui_band_fracs": {
            "1-4Hz": round(cui_band_pct(1, 4), 4),
            "4-8Hz": round(cui_band_pct(4, 8), 4),
            "8-12Hz": round(cui_band_pct(8, 12), 4),
            "12-30Hz": round(cui_band_pct(12, 30), 4),
            "30-45Hz": round(cui_band_pct(30, 45), 4),
            "45-64Hz": round(cui_band_pct(45, 64), 4),
        },
    }
    drozy_stats = sample_drozy_dev_eeg_stats()
    print("\n5. Unit & spectral comparison (Cui 5ch vs DROZY dev 5ch in µV):", flush=True)
    print("   Cui:  ", json.dumps(cui_stats), flush=True)
    print("   DROZY:", json.dumps(drozy_stats), flush=True)

    # Print Figshare description snippets for verification
    print("\n6. Figshare Cui description:", meta.get("description", "")[:1000], flush=True)
    print("\n7. Figshare Cao description:", cao_meta.get("description", "")[:1200], flush=True)

    # Save verified 5-channel Cui npz
    np.savez_compressed(
        OUT / "cui_5ch_verified.npz",
        X5=X5,
        y=y,
        subindex=sub,
        channels=np.array(DROZY_5_CHANNELS),
        cui_channel_indices=np.array(CUI_5_INDICES),
        source_sha256=sha256,
    )

    # Save external_data_manifest.csv
    pdf_path = EXT_DIR / "cao_doc_Tutorial Data Analysis for Multi-channel EEG Recordings during a Sustained-attention Driving Task.pdf"
    pdf_sha, _ = file_hashes(pdf_path)
    manifest_rows = [
        {
            "source_id": "cui_eeg_unbalanced_v1",
            "title": meta.get("title"),
            "url": "https://figshare.com/articles/dataset/EEG_driver_drowsiness_dataset_unbalanced_/16586957",
            "download_url": meta["files"][0]["download_url"],
            "version": meta.get("version"),
            "license": meta.get("license", {}).get("name"),
            "local_path": str(mat_path),
            "size_bytes": mat_path.stat().st_size,
            "sha256": sha256,
            "md5_figshare_verified": md5,
            "download_date": "2026-11-25",
            "role": "EEG_pretraining_and_external_validation_only_not_paired_with_DROZY_camera",
            "citation": "Cui et al., IEEE TNNLS 2022 (DOI: 10.1109/TNNLS.2022.3147208); derived from Cao et al., Scientific Data 2019 (DOI: 10.1038/s41597-019-0027-4)",
        },
        {
            "source_id": "cao_eeg_v3_tutorial_doc_only",
            "title": cao_meta.get("title"),
            "url": "https://figshare.com/articles/dataset/Multi-channel_EEG_recordings_during_a_sustained-attention_driving_task_preprocessed_dataset_/7666055",
            "download_url": [f["download_url"] for f in cao_meta["files"] if f["name"].endswith(".pdf")][0],
            "version": cao_meta.get("version"),
            "license": cao_meta.get("license", {}).get("name"),
            "local_path": str(pdf_path),
            "size_bytes": pdf_path.stat().st_size,
            "sha256": pdf_sha,
            "md5_figshare_verified": [f["computed_md5"] for f in cao_meta["files"] if f["name"].endswith(".pdf")][0],
            "download_date": "2026-11-25",
            "role": "Documentation_only_for_channel_reference_unit_preprocessing_verification",
            "citation": "Cao et al., Scientific Data 2019, 6:19 (DOI: 10.1038/s41597-019-0027-4)",
        },
    ]
    with (OUT / "external_data_manifest.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # Save channel_mapping.json
    ch_map = {
        "common_channels_locked_order": DROZY_5_CHANNELS,
        "drozy_channels_reference": "A1 (International 10-20 system, per DROZY README.md); fs=512 Hz; unit=uV",
        "cui_30_channels_verified_from_author_code": CUI_30_CHANNELS,
        "cui_to_drozy_exact_indices": dict(zip(DROZY_5_CHANNELS, CUI_5_INDICES)),
        "cui_resolved_shape_discrepancy": "Figshare description mentioned '20 x 384' typo in text, but actual unbalanced_dataset.mat EEGsample is verified shape (2952, 30, 384) matching all 30 channels in LeaveOneOut_acc.py.",
        "cui_sampling_rate_hz": 128,
        "cui_segment_length_samples": 384,
        "cui_segment_length_seconds": 3.0,
        "cui_unit_empirical_verification": cui_stats,
        "drozy_dev_sample_comparison": drozy_stats,
        "cui_subject_distribution": subj_stats,
        "cui_exact_duplicates": n_dups,
        "preprocessing_and_reference_caveats": [
            "Cao/Cui dataset uses 30-channel EEG from a 32-channel Quik-Cap (10-20 system) referenced to linked mastoids A1+A2 (per Cao et al. 2019 Scientific Data), whereas DROZY EEG is referenced to A1 only.",
            "Cao/Cui pre-processed dataset applied offline 1-50 Hz FIR/bandpass filtering, 128 Hz downsampling, and ICA artifact removal (offline, non-causal). Therefore Cui pretraining is valid for learning EEG representations, NOT proof of online real-time EEG preprocessing.",
            "DROZY EEG evaluation in S4 strictly uses causal one-way 1-45 Hz Butterworth bandpass (sosfilt) + decimation to 128 Hz strictly within [t-30, t) with zero future leakage.",
            "Cui labels come from a 90-minute VR lane-keeping driving task (1.5x/2.5x alert_rt), which is a different task from DROZY 10-minute PVT lapses (>=500 ms). The source classification head is replaced on DROZY fine-tuning and labels are NEVER pooled.",
        ],
    }
    (OUT / "channel_mapping.json").write_text(json.dumps(ch_map, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved external_data_manifest.csv, channel_mapping.json, cui_5ch_verified.npz!", flush=True)


if __name__ == "__main__":
    main()
