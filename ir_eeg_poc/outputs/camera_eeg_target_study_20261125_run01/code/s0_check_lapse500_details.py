"""Check detailed S0 feasibility stats for PVT Lapse (>= 500 ms, t >= 30s) on DEV subjects (2..14)."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

OUT = Path(r"D:\test_cam\ir_eeg_poc\outputs\camera_eeg_target_study_20261125_run01")

def main():
    with (OUT / "s0_dev_rt_events.csv").open(encoding="utf-8-sig", newline="") as fh:
        events = list(csv.DictReader(fh))
    with (OUT / "sync_audit.csv").open(encoding="utf-8-sig", newline="") as fh:
        sync_map = {r["key"]: r for r in csv.DictReader(fh)}

    # Filter t >= 30s (lapse_500ms in {0, 1})
    all_t30 = [e for e in events if int(e["lapse_500ms"]) >= 0]
    cam80_t30 = [e for e in all_t30 if float(e["cam_cov_30s"]) >= 0.80]
    # Note: joint_sync = cam_ok AND resp_p95 <= 30ms AND resp_uniq >= 0.95 (exact clock verified via Cam-Sync + PVT Resp)
    sync_ok_keys = {
        k for k, r in sync_map.items()
        if r["cam_ok"] == "True" and float(r["resp_p95_ms"]) <= 30.0 and float(r["resp_uniq"]) >= 0.95
    }
    print(f"Verified Cam-Sync + PVT-Resp synchronized DEV sessions: {len(sync_ok_keys)}/33", flush=True)
    print(f"Excluded sync_uncertain DEV sessions: {sorted(set(sync_map.keys()) - sync_ok_keys)}", flush=True)

    synced_t30 = [e for e in cam80_t30 if e["key"] in sync_ok_keys and e["eeg_in_bounds_30s"] == "True"]

    print(f"\nAll DEV stimuli: {len(events)}", flush=True)
    print(f"  t < 30s (excluded insufficient 30s history): {len(events) - len(all_t30)}", flush=True)
    print(f"  t >= 30s total: {len(all_t30)} (cam_cov >= 80%: {len(cam80_t30)})", flush=True)
    print(f"  t >= 30s + cam_cov>=80% + sync_ok + eeg_in_bounds: {len(synced_t30)}", flush=True)

    # Breakdown by FPS and KSS on synced_t30
    by_fps = Counter((int(round(float(e["nominal_fps"]))), int(e["lapse_500ms"])) for e in synced_t30)
    print(f"\nSynced (fps, lapse500): {dict(sorted(by_fps.items()))}", flush=True)
    for fps in [15, 30]:
        c0 = by_fps[(fps, 0)]
        c1 = by_fps[(fps, 1)]
        print(f"  fps={fps}: C0={c0}, C1={c1} ({100*c1/max(1,c0+c1):.1f}% lapse)", flush=True)

    # Breakdown by KSS on synced_t30
    by_kss = defaultdict(lambda: [0, 0])
    for e in synced_t30:
        by_kss[int(e["kss_raw"])][int(e["lapse_500ms"])] += 1
    print("\nSynced Lapse rate by session KSS:", flush=True)
    for k in sorted(by_kss):
        c0, c1 = by_kss[k]
        print(f"  KSS={k}: C0={c0:3d}, C1={c1:3d} ({100*c1/max(1,c0+c1):5.1f}% lapse)", flush=True)

    # Breakdown by RT bins on synced_t30
    rts = np.array([float(e["local_rt"]) for e in synced_t30])
    for lo, hi in [(0, 0.35), (0.35, 0.45), (0.45, 0.50), (0.50, 0.65), (0.65, 1.0), (1.0, 99.0)]:
        n = int(((rts >= lo) & (rts < hi)).sum())
        print(f"  RT [{lo:.2f}, {hi:.2f})s: {n:4d} ({100*n/len(rts):.1f}%)", flush=True)

    # Check consecutive stimulus spacing (inter-stimulus interval) so we know overlap degree of 30s windows!
    isis = []
    by_key = defaultdict(list)
    for e in synced_t30:
        by_key[e["key"]].append(float(e["stim_s"]))
    for k, ts in by_key.items():
        ts = sorted(ts)
        isis.extend(np.diff(ts).tolist())
    isis = np.array(isis)
    print(f"\nInter-stimulus interval (ISI): min={isis.min():.2f}s, med={np.median(isis):.2f}s, max={isis.max():.2f}s", flush=True)

    # Per-subject table on synced_t30 and cam80_t30
    print("\nPer-subject (all cam80_t30 vs synced_t30):", flush=True)
    for s in range(2, 15):
        a0 = sum(1 for e in cam80_t30 if int(e["subject"]) == s and int(e["lapse_500ms"]) == 0)
        a1 = sum(1 for e in cam80_t30 if int(e["subject"]) == s and int(e["lapse_500ms"]) == 1)
        b0 = sum(1 for e in synced_t30 if int(e["subject"]) == s and int(e["lapse_500ms"]) == 0)
        b1 = sum(1 for e in synced_t30 if int(e["subject"]) == s and int(e["lapse_500ms"]) == 1)
        print(f"  Subj {s:2d}: cam_all={a0:3d}/{a1:3d} ({100*a1/max(1,a0+a1):4.1f}%) | synced={b0:3d}/{b1:3d} ({100*b1/max(1,b0+b1):4.1f}%)", flush=True)

if __name__ == "__main__":
    main()
