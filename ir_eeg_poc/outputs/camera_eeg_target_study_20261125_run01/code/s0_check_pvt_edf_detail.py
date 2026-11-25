"""Inspect EDF PVT channel waveform, edge alignment, and pvt-rt anomalies on DEV sessions (2..14)."""
import csv
import json
from pathlib import Path
import numpy as np
import pyedflib

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
DATA = ROOT / "data" / "DROZY"
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"

from s0_run_audit import parse_pvt_file, nearest_indices

def inspect_pvt_channel():
    print("=== Checking PVT channel polarity, transitions, and matching on DEV sessions (2..14) ===", flush=True)
    # First inspect raw signal values on 2-1, 3-3, 5-1, 4-2, 8-2
    for key in ["2-1", "3-3", "5-1", "4-2", "8-2", "7-3"]:
        f = pyedflib.EdfReader(str(DATA / "psg" / f"{key}.edf"))
        labels = f.getSignalLabels()
        idx = labels.index("PVT")
        sig = f.readSignal(idx)
        fs = f.getSampleFrequency(idx)
        dim = f.getPhysicalDimension(idx)
        q = np.quantile(sig, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
        _, events, anom = parse_pvt_file(DATA / "pvt-rt" / f"{key}.csv")
        stims = np.array([e["stim_s"] for e in events if e["valid"]])
        resps = np.array([e["resp_s"] for e in events if e["valid"]])
        # Inspect transitions of PVT signal: look at large jumps or threshold crossings
        pos = sig > 0
        rising = (np.flatnonzero((~pos[:-1]) & pos[1:]) + 1) / fs
        falling = (np.flatnonzero(pos[:-1] & (~pos[1:])) + 1) / fs
        # Check sig values right around first 5 stimuli!
        print(f"\n--- Session {key} (dim={dim}, fs={fs}, quantiles={np.round(q,3)}) ---", flush=True)
        print(f"  CSV valid stims={len(stims)}, rising(>0)={len(rising)}, falling(<=0)={len(falling)}, anom={anom}", flush=True)
        print(f"  First 5 CSV stims: {np.round(stims[:5], 3)}", flush=True)
        print(f"  First 5 CSV resps: {np.round(resps[:5], 3)}", flush=True)
        print(f"  First 8 rising(>0):  {np.round(rising[:8], 3)}", flush=True)
        print(f"  First 8 falling(<=0):{np.round(falling[:8], 3)}", flush=True)
        # Also check mid-value threshold (min+max)/2
        mid = 0.5 * (sig.min() + sig.max())
        hi = sig > mid
        r_mid = (np.flatnonzero((~hi[:-1]) & hi[1:]) + 1) / fs
        f_mid = (np.flatnonzero(hi[:-1] & (~hi[1:])) + 1) / fs
        print(f"  mid={mid:.3f}: n_r_mid={len(r_mid)}, n_f_mid={len(f_mid)}, first 5 r_mid={np.round(r_mid[:5],3)}, f_mid={np.round(f_mid[:5],3)}", flush=True)
        # Check where edges match stims vs resps (BOTH rising and falling!)
        all_edges = np.sort(np.concatenate([r_mid, f_mid]))
        if len(all_edges) > 0:
            ix_s = nearest_indices(all_edges, stims)
            d_s = (all_edges[ix_s] - stims) * 1000
            ix_r = nearest_indices(all_edges, resps)
            d_r = (all_edges[ix_r] - resps) * 1000
            print(f"  ANY edge -> stim: med={np.median(d_s):+.2f}ms, p95={np.quantile(np.abs(d_s),0.95):.2f}ms, max={np.max(np.abs(d_s)):.2f}ms", flush=True)
            print(f"  ANY edge -> resp: med={np.median(d_r):+.2f}ms, p95={np.quantile(np.abs(d_r),0.95):.2f}ms, max={np.max(np.abs(d_r)):.2f}ms", flush=True)
        f.close()

    # Check ALL 33 dev sessions for PVT anomalies and ANY-edge match
    print("\n=== ALL 33 DEV SESSIONS: PVT anomalies, RT distribution, and ANY-edge sync ===", flush=True)
    all_rts = []
    all_anoms = {}
    for s in range(2, 15):
        for sess in range(1, 4):
            key = f"{s}-{sess}"
            p_pvt = DATA / "pvt-rt" / f"{key}.csv"
            p_edf = DATA / "psg" / f"{key}.edf"
            if not (p_pvt.exists() and p_edf.exists()):
                continue
            _, events, anom = parse_pvt_file(p_pvt)
            if anom:
                all_anoms[key] = anom
            stims = np.array([e["stim_s"] for e in events if e["valid"]])
            resps = np.array([e["resp_s"] for e in events if e["valid"]])
            rts = np.array([e["rt_s"] for e in events if e["valid"]])
            all_rts.extend(rts.tolist())

            f = pyedflib.EdfReader(str(p_edf))
            labels = f.getSignalLabels()
            idx = labels.index("PVT")
            sig = f.readSignal(idx)
            fs = f.getSampleFrequency(idx)
            mid = 0.5 * (sig.min() + sig.max())
            hi = sig > mid
            # Also check toggle edges (any transition!)
            edges = (np.flatnonzero(np.diff(hi) != 0) + 1) / fs
            # Check pulses: rising vs falling
            r_mid = (np.flatnonzero((~hi[:-1]) & hi[1:]) + 1) / fs
            f_mid = (np.flatnonzero(hi[:-1] & (~hi[1:])) + 1) / fs

            ix_s = nearest_indices(edges, stims)
            d_s = (edges[ix_s] - stims) * 1000
            ix_r = nearest_indices(edges, resps)
            d_r = (edges[ix_r] - resps) * 1000
            # Check thirds drift of stim_edges
            t3 = []
            for lo, hi_t in [(0, 200), (200, 400), (400, 650)]:
                m = (stims >= lo) & (stims < hi_t)
                t3.append(round(float(np.median(d_s[m])), 2) if m.sum() else None)
            print(
                f"{key:4s} | n_stims={len(stims):2d} n_edges={len(edges):3d} (r={len(r_mid):2d},f={len(f_mid):2d}) | "
                f"stim->edge med={np.median(d_s):+6.2f}ms p95={np.quantile(np.abs(d_s),0.95):6.2f}ms max={np.max(np.abs(d_s)):6.1f}ms thirds={t3} | "
                f"resp->edge med={np.median(d_r):+6.2f}ms p95={np.quantile(np.abs(d_r),0.95):6.2f}ms | anom={anom}",
                flush=True
            )
            f.close()

    arr = np.array(all_rts)
    print(f"\nAll dev valid RTs (n={len(arr)}): min={arr.min():.3f}s, p05={np.percentile(arr,5):.3f}s, p50={np.percentile(arr,50):.3f}s, p75={np.percentile(arr,75):.3f}s, p90={np.percentile(arr,90):.3f}s, max={arr.max():.3f}s", flush=True)
    print(f"Anomalies across all 33 dev sessions: {all_anoms}", flush=True)

    # Check kss_aux_20261118 source_audit.json for Person 1 details
    p_ka = ROOT / "outputs" / "improvement_routes_20261118_run01" / "kss" / "source_audit.json"
    if p_ka.exists():
        ka = json.loads(p_ka.read_text(encoding="utf-8"))
        p1_ka = [x for x in ka if str(x.get("subject")) == "1" or str(x.get("key", "")).startswith("1-")]
        print(f"\nkss_aux_20261118 Person 1 entries: {json.dumps(p1_ka, ensure_ascii=False)}", flush=True)

if __name__ == "__main__":
    inspect_pvt_channel()
