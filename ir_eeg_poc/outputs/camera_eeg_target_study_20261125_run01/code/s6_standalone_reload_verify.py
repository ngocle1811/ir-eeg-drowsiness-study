"""Standalone independent reload verifier for the locked camera-only model.
Imports ONLY standard libraries + numpy/joblib/scipy/torch (NO EEG, NO pyedflib, NO label/metadata files!).
"""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.special import expit

OUT = Path(__file__).resolve().parent.parent
S6 = OUT / "s6_final"


def main():
    ref = json.loads((S6 / "reference_io_examples.json").read_text(encoding="utf-8"))
    model_path = Path(ref["model_path"])
    actual_sha = hashlib.file_digest(model_path.open("rb"), "sha256").hexdigest()
    assert actual_sha == ref["model_sha256"], f"SHA mismatch: {actual_sha}"

    max_diff = 0.0
    all_pred_match = True
    if model_path.suffix == ".joblib":
        obj = joblib.load(model_path)
        assert obj.get("camera_only_inference") is True
        med = obj["median"]
        sc = obj["scaler"]
        thr = float(obj["threshold"])
        for ex in ref["examples"]:
            arr = np.array([np.nan if v is None else float(v) for v in ex["camera_input_array"]], dtype=np.float64)[None, :]
            arr_imp = np.where(np.isfinite(arr), arr, med[None, :])
            arr_s = sc.transform(arr_imp)
            if "soft_lr" in obj:
                sm = obj["soft_lr"]
                prob = float(expit(arr_s @ sm["beta"] + sm["intercept"])[0])
            else:
                prob = float(obj["clf"].predict_proba(arr_s)[0, 1])
            pred = int(prob >= thr)
            diff = abs(prob - float(ex["expected_prob"]))
            max_diff = max(max_diff, diff)
            all_pred_match = all_pred_match and (pred == int(ex["expected_pred"]))
            print(f"  {ex['sample_id']}: reloaded_prob={prob:.6f} vs expected={ex['expected_prob']:.6f} (diff={diff:.2e}), pred_match={pred == ex['expected_pred']}")
    else:
        import torch
        from torch import nn
        class _A4(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Conv1d(7, 8, 3, padding=1), nn.ReLU(), nn.Conv1d(8, 8, 3, padding=1), nn.ReLU())
                self.fc = nn.Linear(8, 2)
            def forward(self, x):
                return self.fc(self.net(x).mean(dim=-1))
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        assert ck.get("camera_only_inference") is True
        mod = _A4(); mod.load_state_dict(ck["state_dict"]); mod.eval()
        mn, sd, thr = ck["ch_mean"], ck["ch_std"], float(ck["threshold"])
        for ex in ref["examples"]:
            arr = np.array([[np.nan if v is None else float(v) for v in row] for row in ex["camera_input_array"]], dtype=np.float32)[None, :, :]
            xn = np.where(np.isfinite((arr - mn) / sd), (arr - mn) / sd, 0.0).astype(np.float32)
            with torch.no_grad():
                prob = float(torch.softmax(mod(torch.from_numpy(xn)), dim=-1)[0, 1])
            pred = int(prob >= thr)
            diff = abs(prob - float(ex["expected_prob"]))
            max_diff = max(max_diff, diff)
            all_pred_match = all_pred_match and (pred == int(ex["expected_pred"]))
            print(f"  {ex['sample_id']}: reloaded_prob={prob:.6f} vs expected={ex['expected_prob']:.6f} (diff={diff:.2e}), pred_match={pred == ex['expected_pred']}")

    assert max_diff < 1e-5 and all_pred_match, f"Reload verification failed: max_diff={max_diff}, match={all_pred_match}"
    res = {
        "status": "PASSED",
        "model_path": str(model_path),
        "sha256_verified": actual_sha,
        "n_examples_verified": len(ref["examples"]),
        "max_abs_prob_diff": max_diff,
        "all_decisions_exact_match": all_pred_match,
        "depends_on_eeg_or_labels": False,
    }
    (S6 / "reload_verification.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("STANDALONE RELOAD VERIFICATION PASSED:", json.dumps(res))


if __name__ == "__main__":
    main()
