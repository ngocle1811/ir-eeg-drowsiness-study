"""CPU checks for the scientific failure cases fixed in the support notebook.
No real data, downloads, training or GPU rental. Notebook outputs use a temp dir.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


def expect_rejection(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected rejection")


def main():
    path = Path(__file__).with_name("v3_plan_and_kaggle_gpu_pipeline.ipynb")
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 5
    scope = {}
    old = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                for i, source in enumerate(code):
                    exec(compile(source, f"cell_{i + 1}", "exec"), scope)
            kd = scope["eyes_open_weighted_kd_loss"]
            p, y, q, w = map(torch.tensor, ([0.8], [1.], [0.3], [1.]))
            base = kd(p, y, q, torch.ones(1), w, lambda_kd=0)
            opened = kd(p, y, q, torch.ones(1), w) - base
            closed = kd(p, y, q, torch.zeros(1), w) - base
            torch.testing.assert_close(closed, opened * 0.25)
            torch.testing.assert_close(kd(p, y, torch.tensor([float("nan")]), torch.ones(1), w), base)
            torch.testing.assert_close(kd(p, y, q, torch.tensor([float("nan")]), w), base)
            expect_rejection(lambda: kd(p, y, q, torch.ones(1), -w))
            expect_rejection(lambda: kd(p, y, torch.tensor([1.1]), torch.ones(1), w))
            grad_p = p.clone().requires_grad_()
            kd(grad_p, y, q, torch.ones(1), w).backward()
            assert torch.isfinite(grad_p.grad).all()

            gate = scope["eval_mrl_gate_on_val"]
            # Old gate admitted 30% false positives; the candidate gate must not.
            yt = np.array([0] * 100 + [1] * 100)
            probs = np.array([1.] * 30 + [0.] * 70 + [1.] * 100)
            result = gate(yt, probs)
            assert result["legacy_gate_pass"] and not result["cnn64_candidate_gate_pass"]
            expect_rejection(lambda: gate(np.ones(2), np.ones(2)))

            calibrate = scope["apply_known_alert_baseline_calibration"]
            x = np.ones((2, 2, 15, 3), dtype=np.float32)
            alert = np.ones((150, 3), dtype=np.float32)
            kwargs = dict(baseline_confirmed=True, baseline_end_s=300,
                          prediction_time_s=360, scale_floor=np.full(3, 0.1))
            features, mask = calibrate(x, alert, **kwargs)
            assert features.shape == (2, 2, 15, 6) and mask.all()
            np.testing.assert_array_equal(features[..., :3], x)
            np.testing.assert_array_equal(features[..., 3:], 0)
            expect_rejection(lambda: calibrate(x, alert, **dict(kwargs, prediction_time_s=299)))
            expect_rejection(lambda: calibrate(x, alert, **dict(kwargs, baseline_confirmed=False)))
            expect_rejection(lambda: calibrate(x, np.full_like(alert, np.nan), **kwargs))
            assert scope["preview_device_assignment"]([]) == []
            assert not any(j["executed"] for j in scope["preview_device_assignment"]([1, 2]))

            # Extraction mode must not update BatchNorm using evaluation images.
            model = scope["MrlEyeCNN64v3"]().eval()
            image = torch.randn(3, 1, 64, 64)
            before = {k: v.clone() for k, v in model.state_dict().items()}
            with torch.inference_mode():
                batch = model(image)
                single = torch.cat([model(z[None]) for z in image])
            torch.testing.assert_close(single, batch, atol=1e-6, rtol=1e-5)
            for k, value in before.items():
                torch.testing.assert_close(value, model.state_dict()[k])
            # Step-level causality test on FullfaceTCNGRUv3: perturbing steps > t must not change steps <= t.
            tcn = scope["FullfaceTCNGRUv3"]().eval()
            seq = torch.randn(2, 15, 24)
            seq_fut = seq.clone()
            seq_fut[:, 8:, :] = 999.0
            with torch.inference_mode():
                torch.testing.assert_close(tcn.encode_30s_steps(seq)[:, :8, :], tcn.encode_30s_steps(seq_fut)[:, :8, :], atol=1e-6, rtol=0)

            dataset = scope["IREyeAugmentDataset"](
                np.zeros((2, 32, 64), dtype=np.uint8), np.array([0, 1]), train=True)
            for _ in range(20):
                value, _ = dataset[0]
                assert value.shape == (1, 32, 64) and torch.isfinite(value).all()
        finally:
            os.chdir(old)
    print("PASS: five cells; KD scaling/missing/gradient; MRL gate; calibration guards; eval BatchNorm; step causality; rectangular crops.")
    print("Not validated: CUDA/AMP training, data OOF generation, checkpoint resume, real-world model quality.")


if __name__ == "__main__":
    main()
