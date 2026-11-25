import json
import os
import glob
import sys

def main():
    print("Python:", sys.version)
    print("\n=== Installed packages ===")
    for pkg in [
        "numpy", "scipy", "pandas", "sklearn", "torch",
        "cv2", "onnxruntime", "pyedflib", "matplotlib", "joblib", "h5py"
    ]:
        try:
            m = __import__(pkg)
            print(f"  {pkg}: {getattr(m, '__version__', 'ok')}")
        except Exception as e:
            print(f"  {pkg}: MISSING ({e})")

    import torch
    print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}, threads={torch.get_num_threads()}")

    root = r"D:\test_cam\ir_eeg_poc"
    pvt_dir = os.path.join(root, "data", "DROZY", "pvt-rt")
    print(f"\n=== pvt-rt files ({len(os.listdir(pvt_dir))}) ===")
    for f in sorted(os.listdir(pvt_dir)):
        print(f"  {f}: {os.path.getsize(os.path.join(pvt_dir, f))} bytes")

    print("\n=== Key historical files ===")
    candidates = [
        r"outputs\training\summary.json",
        r"outputs\training\splits.json",
        r"outputs\sequence_extension\summary.json",
        r"outputs\eye_learning_20261117_run02\current_O_final\manifest.json",
        r"outputs\improvement_routes_20261118_run01\main\baselines.json",
        r"outputs\improvement_routes_20261118_run01\kss\REPORT.md",
        r"outputs\post_review_20261118_run01\data\manifest.json",
        r"outputs\teacher_student_current_O_20261118_run01\astra\ASTRA_KET_QUA_B.md",
        r"outputs\real_data_03_20261111_run01\manifest.json",
        r"outputs\early_warning_01_20261111_run01\manifest.json",
        r"outputs\research_execution_20261105",
    ]
    for rel in candidates:
        p = os.path.join(root, rel)
        print(f"  exists={os.path.exists(p)}: {rel}")

    # Find all split/holdout mentions in reports and outputs json/md
    print("\n=== Historical training splits ===")
    for sp in [
        os.path.join(root, "outputs", "training", "summary.json"),
        os.path.join(root, "outputs", "training", "splits.json"),
        os.path.join(root, "outputs", "sequence_extension", "summary.json"),
        os.path.join(root, "outputs", "sequence_extension", "splits.json"),
    ]:
        if os.path.exists(sp):
            with open(sp, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            print(f"  --- {os.path.relpath(sp, root)} ---")
            if isinstance(data, list):
                for f in data:
                    if isinstance(f, dict):
                        print("   fold:", {k: f.get(k) for k in ["fold", "train_subjects", "validation_subjects", "val_subjects", "test_subjects"] if k in f})
            elif "folds" in data:
                for f in data["folds"]:
                    print("   fold:", {k: f.get(k) for k in ["fold", "train_subjects", "validation_subjects", "val_subjects", "test_subjects"] if k in f})
            elif "splits" in data:
                print("   splits:", data["splits"])
            else:
                print("   keys:", list(data.keys())[:20])

    # Search for mentions of person 1 / holdout / heldout / subject 1 across historical reports & outputs
    print("\n=== Audit person 1 usage across outputs/*/ ===")
    out_dir = os.path.join(root, "outputs")
    exp_dir = os.path.join(root, "experiments")
    summary_hits = []
    for base in [out_dir, exp_dir]:
        for entry in sorted(os.listdir(base)):
            ep = os.path.join(base, entry)
            if not os.path.isdir(ep) or entry == "camera_eeg_target_study_20261125_run01":
                continue
            # Look for json/md files up to depth 2
            found_p1 = []
            for dp, dns, fns in os.walk(ep):
                depth = os.path.relpath(dp, ep).count(os.sep)
                if depth > 2:
                    dns[:] = []
                    continue
                for fn in fns:
                    if not (fn.endswith(".json") or fn.endswith(".md")):
                        continue
                    fp = os.path.join(dp, fn)
                    if os.path.getsize(fp) > 500_000:
                        continue
                    try:
                        txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                    except Exception:
                        continue
                    low = txt.lower()
                    if any(k in low for k in ["1-1", "1-2", "1-3", "người 1", "nguoi 1", "subject 1", "\"1\"", "holdout", "held_out", "giữ riêng"]):
                        found_p1.append(os.path.relpath(fp, root))
            if found_p1:
                summary_hits.append((os.path.relpath(ep, root), len(found_p1), found_p1[:3]))
    for folder, cnt, samples in summary_hits:
        print(f"  {folder}: {cnt} files (e.g. {samples})")

if __name__ == "__main__":
    main()
