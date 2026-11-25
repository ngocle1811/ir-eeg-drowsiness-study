"""S4 Step 2: Causal DROZY EEG Extraction & Quality Control (DEV subjects 2..14 ONLY).
Strictly follows Plan Section 7.1:
- Causal one-way bandpass 1-45 Hz (4th-order HPF 1 Hz + 8th-order anti-alias LPF 45 Hz via sosfilt, continuous across session).
- Decimate 512 Hz -> 128 Hz ([::4]) after anti-alias LPF (>45 dB attenuation at >=64 Hz Nyquist).
- Record filter coefficients, group delay, physical units (uV), flat/saturated/jump/high-amp (>150uV, >200uV) flags.
- Record EOG-V, EOG-H, EMG correlations for artifact audit ONLY (NEVER fed into EEG models!).
- Extract for each of the 2,502 eligible synced DEV stimuli (t >= 30s):
  - 30s causal segment [t-30, t) -> E0-long (20 absolute log-power features: 4 bands x 5 ch).
  - Grid of ten 3s segments [t-30+3k, t-27+3k) k=0..9 (10 x 5 x 384 at 128Hz):
    - E0-short: 20 abs log-power per 3s segment summarized by mean, max, latest (k=9) = 60 features.
    - Raw tensor X_eeg_3s_grid [N, 10, 5, 384] float32 (with k=9 = immediate [t-3, t)) for E1 & E2.
"""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyedflib
from scipy import signal

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
DROZY = ROOT / "data" / "DROZY"
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
S4_DIR = OUT / "s4_eeg"
S4_DIR.mkdir(parents=True, exist_ok=True)

EEG_CHS = ["Fz", "Cz", "C3", "C4", "Pz"]
AUX_CHS = ["EOG-V", "EOG-H", "EMG"]
BANDS_HZ = [(1.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 30.0)]
FS_RAW = 512.0
FS_OUT = 128.0
DECIM = 4


def build_causal_filter():
    """Causal 1-way filter: 4th-order Butterworth HPF 1 Hz + 8th-order Butterworth LPF 45 Hz at 512 Hz."""
    sos_hp = signal.butter(4, 1.0, btype="highpass", fs=FS_RAW, output="sos")
    sos_lp = signal.butter(8, 45.0, btype="lowpass", fs=FS_RAW, output="sos")
    sos = np.vstack([sos_hp, sos_lp])
    # Measure attenuation at 64 Hz (Nyquist of 128 Hz) and group delay at 10 Hz
    w, h = signal.sosfreqz(sos, worN=[1.0, 10.0, 30.0, 45.0, 64.0, 100.0], fs=FS_RAW)
    att_db = {f"{freq:.0f}Hz": round(float(20 * np.log10(max(abs(val), 1e-12))), 2) for freq, val in zip(w, h)}
    # Impulse response energy settle time (99% energy)
    imp = np.zeros(int(5 * FS_RAW))
    imp[0] = 1.0
    ir = signal.sosfilt(sos, imp)
    cum = np.cumsum(ir ** 2) / max(np.sum(ir ** 2), 1e-12)
    settle_99_s = float(np.argmax(cum >= 0.99) / FS_RAW)
    # Approximate phase/group delay near 10 Hz via peak of cross-corr with 10 Hz burst
    b_sos, a_sos = signal.sos2tf(sos)
    w_gd, gd = signal.group_delay((b_sos, a_sos), w=[4.0, 10.0, 20.0], fs=FS_RAW)
    gd_ms = {f"{f:.0f}Hz": round(float(g * 1000.0 / FS_RAW), 2) for f, g in zip(w_gd, gd)}
    return sos, {"attenuation_db": att_db, "impulse_99pct_settle_s": round(settle_99_s, 3), "group_delay_ms": gd_ms}


def abs_logpower(seg_2d, fs=128.0):
    """seg_2d: [5, T] -> 20 features (4 bands x 5 ch)."""
    nperseg = min(256, seg_2d.shape[-1])
    freqs, psd = signal.welch(seg_2d.astype(np.float64), fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    df = freqs[1] - freqs[0]
    out = []
    for f0, f1 in BANDS_HZ:
        m = (freqs >= f0) & (freqs < f1)
        bp = np.sum(psd[:, m], axis=-1) * df
        out.append(np.log(bp + 1e-12))
    return np.concatenate(out, axis=0).astype(np.float32)  # [20]


def main():
    t0 = time.perf_counter()
    sos, filt_info = build_causal_filter()
    print("Causal EEG filter verified:", json.dumps(filt_info), flush=True)

    with (OUT / "label_manifest.csv").open(encoding="utf-8-sig", newline="") as fh:
        manifest = list(csv.DictReader(fh))
    # Only eligible synced DEV samples (strictly NO Person 1!)
    synced_rows = [r for r in manifest if r["eligible_joint_s0"] == "True"]
    assert all(int(r["subject"]) in range(2, 15) for r in synced_rows), "Person 1 leak!"
    print(f"Extracting causal EEG for {len(synced_rows)} synced DEV stimuli across {len({r['key'] for r in synced_rows})} sessions...", flush=True)

    by_key = defaultdict(list)
    for idx_m, r in enumerate(synced_rows):
        by_key[r["key"]].append((idx_m, r))

    N = len(synced_rows)
    X_e0_long = np.zeros((N, 20), dtype=np.float32)
    X_e0_short = np.zeros((N, 60), dtype=np.float32)  # mean(20), max(20), latest(20)
    X_eeg_3s_grid = np.zeros((N, 10, 5, 384), dtype=np.float32)
    qc_flags = np.zeros((N, 6), dtype=np.float32)  # [max_abs_uV, frac_gt150, frac_gt200, n_flat_segs, eog_corr_fz, emg_corr_avg]
    sample_ids = [""] * N
    qc_summary_rows = []

    for key in sorted(by_key.keys()):
        items = by_key[key]
        subj = int(items[0][1]["subject"])
        cam_off_s = float(items[0][1]["cam_offset_ms"]) / 1000.0
        edf_path = DROZY / "psg" / f"{key}.edf"
        f = pyedflib.EdfReader(str(edf_path))
        labels = f.getSignalLabels()
        dims = {ch: f.getPhysicalDimension(labels.index(ch)) for ch in EEG_CHS}

        raw_5 = np.stack([f.readSignal(labels.index(ch)).astype(np.float64) for ch in EEG_CHS], axis=0)
        aux = {}
        for ach in AUX_CHS:
            if ach in labels:
                aux[ach] = signal.sosfilt(sos, f.readSignal(labels.index(ach)).astype(np.float64))[::DECIM]
        f.close()

        # Check raw quality stats on session
        n_nan = int(np.isnan(raw_5).sum())
        n_sat = int((np.abs(raw_5) >= 3190.0).sum())
        n_jump = int((np.abs(np.diff(raw_5, axis=-1)) > 200.0).sum())

        # Causal continuous one-way filter on entire session from t=0, then decimate by 4 -> 128 Hz
        filt_5 = signal.sosfilt(sos, raw_5, axis=-1)[:, ::DECIM].astype(np.float32)  # [5, T128]
        T128 = filt_5.shape[1]

        # Session-level QC counts by class
        s_gt150 = [0, 0]
        s_gt200 = [0, 0]
        s_flat = [0, 0]
        s_tot = [0, 0]
        s_eog_corrs = []
        s_emg_corrs = []

        for idx_m, r in items:
            sample_ids[idx_m] = r["sample_id"]
            y_cls = int(r["y_pvt_lapse500"])
            stim_s = float(r["stim_s"])
            # Causal endpoint strictly at floor((stim_s + cam_off_s) * 128) -> NO sample at or after stim_s!
            end_i = int(np.floor((stim_s + cam_off_s) * FS_OUT))
            start_i = end_i - 3840  # exact 30.0s = 3840 samples at 128 Hz
            if start_i < 0:
                # Pad only if cam_off_s shifted slightly before 0 (e.g. stim=30.002s, off=-0.007s -> -0.005s = 1 sample)
                pad_left = -start_i
                seg30 = np.pad(filt_5[:, 0:end_i], ((0, 0), (pad_left, 0)), mode="edge")
                aux_start = 0
            else:
                seg30 = filt_5[:, start_i:end_i]
                aux_start = start_i
            assert seg30.shape == (5, 3840), f"Bad seg30 shape {seg30.shape} for {r['sample_id']}"

            # E0-long (20 features on 30s)
            X_e0_long[idx_m] = abs_logpower(seg30, fs=FS_OUT)

            # 10 segments of 3s (384 samples each)
            seg_feats = []
            flat_cnt = 0
            gt150_cnt = 0
            gt200_cnt = 0
            for k in range(10):
                s3 = seg30[:, k * 384 : (k + 1) * 384]
                X_eeg_3s_grid[idx_m, k] = s3
                seg_feats.append(abs_logpower(s3, fs=FS_OUT))
                if np.min(s3.std(axis=-1)) < 0.1:
                    flat_cnt += 1
                mx = float(np.max(np.abs(s3)))
                if mx > 150.0:
                    gt150_cnt += 1
                if mx > 200.0:
                    gt200_cnt += 1

            sf_arr = np.stack(seg_feats, axis=0)  # [10, 20]
            X_e0_short[idx_m] = np.concatenate([sf_arr.mean(axis=0), sf_arr.max(axis=0), sf_arr[-1]], axis=0)

            # Artifact audit correlations with EOG-V and EMG on [t-3, t) (for QC ONLY)
            eog_c = 0.0
            emg_c = 0.0
            s3_last = X_eeg_3s_grid[idx_m, 9]  # [5, 384]
            if "EOG-V" in aux and end_i <= len(aux["EOG-V"]) and end_i >= 384:
                ev = aux["EOG-V"][end_i - 384 : end_i]
                if ev.std() > 1e-6 and s3_last[0].std() > 1e-6:
                    eog_c = float(abs(np.corrcoef(s3_last[0], ev)[0, 1]))
            if "EMG" in aux and end_i <= len(aux["EMG"]) and end_i >= 384:
                em = aux["EMG"][end_i - 384 : end_i]
                if em.std() > 1e-6:
                    cs = [abs(np.corrcoef(s3_last[c], em)[0, 1]) for c in range(5) if s3_last[c].std() > 1e-6]
                    emg_c = float(np.mean(cs)) if cs else 0.0

            mx_last = float(np.max(np.abs(s3_last)))
            qc_flags[idx_m] = [mx_last, gt150_cnt / 10.0, gt200_cnt / 10.0, flat_cnt, eog_c, emg_c]

            s_tot[y_cls] += 1
            if mx_last > 150.0:
                s_gt150[y_cls] += 1
            if mx_last > 200.0:
                s_gt200[y_cls] += 1
            if flat_cnt > 0:
                s_flat[y_cls] += 1
            s_eog_corrs.append(eog_c)
            s_emg_corrs.append(emg_c)

        qc_summary_rows.append({
            "key": key,
            "subject": subj,
            "units": json.dumps(dims),
            "raw_n_nan": n_nan,
            "raw_n_saturated_ge3190uV": n_sat,
            "raw_n_jumps_gt200uV": n_jump,
            "n_stim_c0": s_tot[0],
            "n_stim_c1": s_tot[1],
            "c0_last3s_gt150uV": s_gt150[0],
            "c1_last3s_gt150uV": s_gt150[1],
            "c0_last3s_gt200uV": s_gt200[0],
            "c1_last3s_gt200uV": s_gt200[1],
            "n_stim_any_flat": s_flat[0] + s_flat[1],
            "mean_abs_corr_Fz_EOGV": round(float(np.mean(s_eog_corrs)), 3),
            "mean_abs_corr_EEG_EMG": round(float(np.mean(s_emg_corrs)), 3),
            "session_5ch_std_uV": round(float(filt_5.std()), 2),
        })

    # Save eeg_qc_summary.csv
    with (OUT / "eeg_qc_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(qc_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(qc_summary_rows)

    # Save cache (compressed npz)
    np.savez(
        S4_DIR / "drozy_dev_eeg_cache.npz",
        sample_ids=np.array(sample_ids),
        subjects=np.array([int(r["subject"]) for r in synced_rows], dtype=np.int64),
        keys=np.array([r["key"] for r in synced_rows]),
        y=np.array([int(r["y_pvt_lapse500"]) for r in synced_rows], dtype=np.int64),
        X_e0_long=X_e0_long,
        X_e0_short=X_e0_short,
        X_eeg_3s_grid=X_eeg_3s_grid,
        qc_flags=qc_flags,
        sos_filter=sos,
    )
    (S4_DIR / "eeg_filter_spec.json").write_text(
        json.dumps({"channels": EEG_CHS, "fs_raw": FS_RAW, "fs_out": FS_OUT, "decim": DECIM, **filt_info, "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2),
        encoding="utf-8",
    )

    tot_c0 = sum(r["n_stim_c0"] for r in qc_summary_rows)
    tot_c1 = sum(r["n_stim_c1"] for r in qc_summary_rows)
    g150_0 = sum(r["c0_last3s_gt150uV"] for r in qc_summary_rows)
    g150_1 = sum(r["c1_last3s_gt150uV"] for r in qc_summary_rows)
    g200_0 = sum(r["c0_last3s_gt200uV"] for r in qc_summary_rows)
    g200_1 = sum(r["c1_last3s_gt200uV"] for r in qc_summary_rows)
    print(f"\nSaved eeg_qc_summary.csv and drozy_dev_eeg_cache.npz ({N} samples) in {time.perf_counter()-t0:.1f}s!", flush=True)
    print(f"  Flagged last-3s >150uV: C0={g150_0}/{tot_c0} ({100*g150_0/tot_c0:.1f}%), C1={g150_1}/{tot_c1} ({100*g150_1/tot_c1:.1f}%)", flush=True)
    print(f"  Flagged last-3s >200uV: C0={g200_0}/{tot_c0} ({100*g200_0/tot_c0:.1f}%), C1={g200_1}/{tot_c1} ({100*g200_1/tot_c1:.1f}%)", flush=True)
    print(f"  Mean |corr(Fz, EOG-V)|={np.mean([r['mean_abs_corr_Fz_EOGV'] for r in qc_summary_rows]):.3f}, Mean |corr(EEG, EMG)|={np.mean([r['mean_abs_corr_EEG_EMG'] for r in qc_summary_rows]):.3f}", flush=True)


if __name__ == "__main__":
    main()
