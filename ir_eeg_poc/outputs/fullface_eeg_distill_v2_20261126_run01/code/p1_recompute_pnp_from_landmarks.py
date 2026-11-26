"""Recompute solvePnP head pose (with corrected OpenCV +Z 3D facial model & EPNP+ITERATIVE)
directly from saved PFLD 68-point landmarks in P1 traces without re-decoding video.
Strictly DEV subjects 2..14 ONLY.
"""
import concurrent.futures
import json
import time
import cv2
import numpy as np

from p0_data_guard import OUT_DIR, assert_key_allowed
from p1_extract_fullface_ir import KINECT_CAM_MAT, KINECT_DIST, MODEL_3D_6PTS, PNP_LM_IDX

P1_DIR = OUT_DIR / "p1_fullface"
TRACES_DIR = P1_DIR / "traces"


def _fix_one(path):
    key = path.stem
    assert_key_allowed(key, allow_person1_p6=False)
    d = np.load(path)
    data = {k: d[k] for k in d.files}
    d.close()

    lm = data["landmarks_68"].astype(np.float64)
    st = data["status_code"]
    N = len(st)
    pnp_p = np.full(N, np.nan, dtype=np.float32)
    pnp_y = np.full(N, np.nan, dtype=np.float32)
    pnp_r = np.full(N, np.nan, dtype=np.float32)
    pnp_err = np.full(N, np.nan, dtype=np.float32)
    pnp_ok = np.zeros(N, dtype=bool)

    for i in range(N):
        if st[i] != 0:
            continue
        img_pts = lm[i, PNP_LM_IDX]
        if not np.isfinite(img_pts).all():
            continue
        ok, rvec, tvec = cv2.solvePnP(MODEL_3D_6PTS, img_pts, KINECT_CAM_MAT, KINECT_DIST, flags=cv2.SOLVEPNP_EPNP)
        if ok and np.isfinite(rvec).all() and np.isfinite(tvec).all() and float(tvec[2, 0]) > 50.0:
            ok2, rvec2, tvec2 = cv2.solvePnP(
                MODEL_3D_6PTS, img_pts, KINECT_CAM_MAT, KINECT_DIST,
                rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok2 and np.isfinite(rvec2).all() and np.isfinite(tvec2).all() and float(tvec2[2, 0]) > 50.0:
                rvec, tvec = rvec2, tvec2
            proj, _ = cv2.projectPoints(MODEL_3D_6PTS, rvec, tvec, KINECT_CAM_MAT, KINECT_DIST)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
            rmat, _ = cv2.Rodrigues(rvec)
            angs, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
            pnp_p[i], pnp_y[i], pnp_r[i] = float(angs[0]), float(angs[1]), float(angs[2])
            pnp_err[i] = err
            pnp_ok[i] = bool(np.isfinite(err) and err < 15.0)

    data["pnp_pitch"] = pnp_p
    data["pnp_yaw"] = pnp_y
    data["pnp_roll"] = pnp_r
    data["pnp_reproj_err"] = pnp_err
    data["pnp_ok"] = pnp_ok
    np.savez_compressed(path, **data)
    return key, int(pnp_ok.sum()), N, round(float(np.nanmedian(pnp_err[pnp_ok])), 2) if pnp_ok.any() else None


def main():
    t0 = time.perf_counter()
    paths = sorted(TRACES_DIR.glob("*.npz"))
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_fix_one, paths))
    tot_ok = sum(r[1] for r in res)
    tot_n = sum(r[2] for r in res)
    print(f"[P1 PnP Fix] Updated {len(res)} sessions in {time.perf_counter()-t0:.1f}s: pnp_ok={tot_ok}/{tot_n} ({100*tot_ok/tot_n:.2f}%)", flush=True)
    for k, ok, n, med in res[:6]:
        print(f"  sample {k}: pnp_ok={ok}/{n}, med_reproj_px={med}", flush=True)


if __name__ == "__main__":
    main()
