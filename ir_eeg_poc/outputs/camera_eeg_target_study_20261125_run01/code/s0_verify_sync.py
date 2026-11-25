"""Verify exact Cam-Sync AND PVT stimulus (+2000 uV rising) / response (0 uV falling) EDF sync on DEV sessions (2..14)."""
import csv
from pathlib import Path
import numpy as np
import pyedflib
from s0_run_audit import parse_pvt_file, nearest_indices

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
DATA = ROOT / "data" / "DROZY"
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"


def find_rising_crossings(sig, fs, thresh, min_gap_s=0.5):
    above = sig > thresh
    idx = np.flatnonzero((~above[:-1]) & above[1:]) + 1
    if len(idx) == 0:
        return np.array([])
    min_gap = int(min_gap_s * fs)
    kept = [idx[0]]
    for i in idx[1:]:
        if i - kept[-1] >= min_gap:
            kept.append(i)
    return np.array(kept, dtype=float) / fs


def find_falling_crossings(sig, fs, thresh, min_gap_s=0.5):
    above = sig > thresh
    idx = np.flatnonzero(above[:-1] & (~above[1:])) + 1
    if len(idx) == 0:
        return np.array([])
    min_gap = int(min_gap_s * fs)
    kept = [idx[0]]
    for i in idx[1:]:
        if i - kept[-1] >= min_gap:
            kept.append(i)
    return np.array(kept, dtype=float) / fs


def main():
    rows = []
    for s in range(2, 15):
        for sess in range(1, 4):
            key = f"{s}-{sess}"
            p_pvt = DATA / "pvt-rt" / f"{key}.csv"
            p_edf = DATA / "psg" / f"{key}.edf"
            p_ts = DATA / "timestamps" / f"{key}.txt"
            if not (p_pvt.exists() and p_edf.exists() and p_ts.exists()):
                continue
            _, events, _ = parse_pvt_file(p_pvt)
            stims = np.array([e["stim_s"] for e in events if e["valid"]])
            resps = np.array([e["resp_s"] for e in events if e["valid"]])
            vid_s = np.loadtxt(p_ts)[:, -1] / 1000.0

            f = pyedflib.EdfReader(str(p_edf))
            labels = f.getSignalLabels()

            # Cam-Sync
            cs = f.readSignal(labels.index("Cam-Sync"))
            cs_fs = f.getSampleFrequency(labels.index("Cam-Sync"))
            cs_edges = (np.flatnonzero(np.diff(cs > 0) != 0) + 1) / cs_fs
            cix = nearest_indices(cs_edges, vid_s)
            cdelta = (cs_edges[cix] - vid_s) * 1000.0
            c_t3 = [round(float(np.median(cdelta[(vid_s >= a) & (vid_s < b)])), 2) for a, b in [(0,200),(200,400),(400,650)]]
            cam_med = float(np.median(cdelta))
            cam_p95 = float(np.quantile(np.abs(cdelta), 0.95))
            cam_uniq = float(len(np.unique(cix)) / len(vid_s))
            cam_drift = round(max(c_t3) - min(c_t3), 2)

            # PVT channel: stimulus onset crosses +2000 uV upward; response click crosses -1000 uV downward
            ps = f.readSignal(labels.index("PVT"))
            ps_fs = f.getSampleFrequency(labels.index("PVT"))
            stim_edges = find_rising_crossings(ps, ps_fs, 2000.0, min_gap_s=0.5)
            resp_edges = find_falling_crossings(ps, ps_fs, -1000.0, min_gap_s=0.5)

            six = nearest_indices(stim_edges, stims)
            sdelta = (stim_edges[six] - stims) * 1000.0
            rix = nearest_indices(resp_edges, resps)
            rdelta = (resp_edges[rix] - resps) * 1000.0

            s_t3 = [round(float(np.median(sdelta[(stims >= a) & (stims < b)])), 2) for a, b in [(0,200),(200,400),(400,650)]]
            r_t3 = [round(float(np.median(rdelta[(resps >= a) & (resps < b)])), 2) for a, b in [(0,200),(200,400),(400,650)]]

            cam_ok = bool(abs(cam_med) <= 20.0 and cam_p95 <= 30.0 and cam_uniq >= 0.95)
            stim_med = float(np.median(sdelta))
            stim_p95 = float(np.quantile(np.abs(sdelta), 0.95))
            stim_uniq = float(len(np.unique(six)) / len(stims))
            resp_med = float(np.median(rdelta))
            resp_p95 = float(np.quantile(np.abs(rdelta), 0.95))
            resp_uniq = float(len(np.unique(rix)) / len(resps))
            pvt_ok = bool(
                abs(stim_med) <= 20.0 and stim_p95 <= 30.0 and stim_uniq >= 0.95
                and abs(resp_med) <= 20.0 and resp_p95 <= 30.0 and resp_uniq >= 0.95
            )
            cam_pvt_diff = round(cam_med - stim_med, 2)
            joint_ok = bool(cam_ok and pvt_ok and abs(cam_pvt_diff) <= 10.0)

            row = {
                "key": key,
                "cam_med_ms": round(cam_med, 2),
                "cam_p95_ms": round(cam_p95, 2),
                "cam_uniq": round(cam_uniq, 4),
                "cam_thirds_ms": str(c_t3),
                "cam_drift_ms": cam_drift,
                "cam_ok": cam_ok,
                "n_csv_stims": len(stims),
                "n_edf_stim_edges": len(stim_edges),
                "n_edf_resp_edges": len(resp_edges),
                "stim_med_ms": round(stim_med, 2),
                "stim_p95_ms": round(stim_p95, 2),
                "stim_uniq": round(stim_uniq, 4),
                "stim_thirds_ms": str(s_t3),
                "stim_drift_ms": round(max(s_t3) - min(s_t3), 2),
                "resp_med_ms": round(resp_med, 2),
                "resp_p95_ms": round(resp_p95, 2),
                "resp_uniq": round(resp_uniq, 4),
                "resp_thirds_ms": str(r_t3),
                "pvt_ok": pvt_ok,
                "cam_minus_stim_ms": cam_pvt_diff,
                "joint_sync_ok": joint_ok,
            }
            rows.append(row)
            print(
                f"{key:4s} | Cam={row['cam_med_ms']:+6.2f}ms(p95={row['cam_p95_ms']:6.1f},d={row['cam_drift_ms']:4.1f},ok={str(cam_ok):5s}) | "
                f"Stim={row['stim_med_ms']:+6.2f}ms(p95={row['stim_p95_ms']:5.1f},u={row['stim_uniq']:.3f}) | "
                f"Resp={row['resp_med_ms']:+6.2f}ms(p95={row['resp_p95_ms']:5.1f},u={row['resp_uniq']:.3f}) | "
                f"diff={cam_pvt_diff:+5.2f}ms | JOINT={joint_ok}",
                flush=True
            )
            f.close()

    with (OUT / "sync_audit.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSummary: total={len(rows)}, cam_ok={sum(r['cam_ok'] for r in rows)}, pvt_ok={sum(r['pvt_ok'] for r in rows)}, joint_ok={sum(r['joint_sync_ok'] for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
