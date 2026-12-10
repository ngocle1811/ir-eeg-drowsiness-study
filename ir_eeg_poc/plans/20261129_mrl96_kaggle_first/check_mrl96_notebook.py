"""M2 Local Verification Gate for mrl96_kaggle_train.ipynb & kernel-metadata.json.
Verifies:
1. Valid JSON, unique cell IDs, valid Python compilation of EVERY code cell in the notebook.
2. Executes embedded notebook trainer library directly from .ipynb and passes synthetic CPU
   smoke test + weight update + eval BatchNorm invariance + EXACT stop->resume checkpointing (<1e-6).
3. Verifies kernel-metadata.json has private=true, gpu=true, internet=true and points to existing .ipynb.
"""
import json
import os
import tempfile
from pathlib import Path

PLAN_DIR = Path(__file__).resolve().parent
NB_PATH = PLAN_DIR / "mrl96_kaggle_train.ipynb"
META_PATH = PLAN_DIR / "kernel-metadata.json"


def main():
    assert NB_PATH.exists(), f"Missing notebook: {NB_PATH}"
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cells = nb["cells"]
    ids = [c["id"] for c in cells]
    assert len(set(ids)) == len(ids), "Duplicate cell IDs!"

    code_cells = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 5, f"Expected 5 code cells, got {len(code_cells)}"
    for i, src in enumerate(code_cells, start=1):
        compile(src, f"mrl96_cell_{i}", "exec")

    # Execute Cell 1 (config & hardware check) AND Cell 2 (embedded library) straight from .ipynb!
    scope = {}
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        try:
            os.chdir(td)
            exec(compile(code_cells[0], "mrl96_cell_1_cfg", "exec"), scope)
        finally:
            os.chdir(orig_cwd)
    assert isinstance(scope.get("LOCKED_RUN_CONFIG"), dict), "Cell 1 failed to define LOCKED_RUN_CONFIG dict!"
    assert scope["LOCKED_RUN_CONFIG"]["data_contract"]["test_excluded_on_kaggle"] is True
    assert scope["SEEDS_TO_RUN"] == [11]
    assert scope["ARCHS_TO_RUN"] == ["cnn64_v3", "resnet18_ir96"]

    exec(compile(code_cells[1], "mrl96_cell_2_lib", "exec"), scope)
    res = scope["run_local_synthetic_self_test"]()
    assert res["passed"] is True
    assert res["stop_resume_max_weight_diff"] < 1e-6
    assert res["stop_resume_max_prob_diff"] < 1e-6

    # Check kernel-metadata.json
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert str(meta["is_private"]).lower() == "true", "Notebook MUST be private!"
    assert str(meta["enable_gpu"]).lower() == "true", "GPU MUST be enabled!"
    assert str(meta["enable_internet"]).lower() == "true", "Internet MUST be enabled for direct MRL download!"
    assert (PLAN_DIR / meta["code_file"]).exists(), f"code_file missing: {meta['code_file']}"

    print("PASS: notebook syntax (5 code cells), embedded trainer self-test, weight update, eval BN invariance, stop-resume <1e-6, kernel-metadata.json!")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
