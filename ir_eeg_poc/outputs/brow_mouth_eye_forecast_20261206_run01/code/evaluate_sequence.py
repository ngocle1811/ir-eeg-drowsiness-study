"""R2 camera-only sequence evaluator for the locked future-PVT target.

Run --check for synthetic probes. Full fitting requires explicit --run.
Each outer fold holds out one person. Only inner out-of-fold ensemble scores
select that fold's threshold; each fit ends at epoch 30.
"""

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from evaluate_tabular import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    FPR_CAP,
    PEOPLE,
    choose_threshold,
    load_splits,
    person_class_weights,
    score_predictions,
)

RUN_DIR = Path(__file__).resolve().parents[1]
V32_DIR = RUN_DIR.parent / "v3_2_pc_first_20261128"
ARCH_PATH = V32_DIR / "code" / "v32_g1_trainer_and_pilot.py"
V2_SNAPSHOT = V32_DIR / "v2_ref_snapshot"
V2_SPLIT = V2_SNAPSHOT / "split_manifest_v2.json"
SEEDS = (11, 29, 47)
EPOCHS = 30
CONFIG = {"dropout": 0.15, "lr": 0.0015, "weight_decay": 0.001, "batch_size": 32}


def extract_definitions(path, names, namespace):
    """Compile just the named top-level definitions, without running the old runner."""
    parsed = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    definitions = [
        node for node in parsed.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    if {node.name for node in definitions} != set(names):
        raise RuntimeError(f"Missing requested definitions in {path}: {names}")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    return [namespace[name] for name in names]


_, SequenceModel, fit_seq_scaler, apply_seq_scaler = extract_definitions(
    ARCH_PATH,
    ("CausalConv1d", "FullfaceTCNGRUCausal", "fit_seq_scaler", "apply_seq_scaler"),
    {"torch": torch, "nn": nn, "F": F, "np": np},
)


def new_model():
    # The existing ordered head preserves which 15 steps came first.
    return SequenceModel(in_dim=10, hidden_dim=32, dropout=CONFIG["dropout"], ordered_halves=True)


def sequence_tensor(values, mean, std):
    halves = np.asarray(values).reshape(-1, 2, 15, 10)
    return torch.from_numpy(apply_seq_scaler(halves, mean, std))


def fit_predict(x_train, y_train, people_train, x_eval, seed, *, epochs=EPOCHS, soft_targets=None):
    mean, std = fit_seq_scaler(x_train)
    x_train = sequence_tensor(x_train, mean, std)
    x_eval = sequence_tensor(x_eval, mean, std)
    targets = y_train
    if soft_targets is not None:
        targets = np.asarray(soft_targets)
        if targets.shape != y_train.shape or not np.all((0 <= targets) & (targets <= 1)):
            raise ValueError("soft targets must be finite probabilities, one per training row")
    y_tensor = torch.from_numpy(targets.astype(np.float32))
    weights = person_class_weights(y_train, people_train)
    weight_tensor = torch.from_numpy(weights.astype(np.float32))

    torch.manual_seed(seed)
    order_generator = torch.Generator().manual_seed(seed)
    model = new_model()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"],
    )
    losses = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        order = torch.randperm(len(x_train), generator=order_generator)
        for indices in order.split(CONFIG["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            probability = model(x_train[indices]).clamp(1e-5, 1.0 - 1e-5)
            losses_by_row = F.binary_cross_entropy(probability, y_tensor[indices], reduction="none")
            weighted_losses = losses_by_row * weight_tensor[indices]
            loss = weighted_losses.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss for seed {seed}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            epoch_loss += weighted_losses.detach().sum().item()
        losses.append(epoch_loss / weights.sum())

    model.eval()
    with torch.inference_mode():
        probability = torch.cat([model(batch) for batch in x_eval.split(CONFIG["batch_size"])])
    if not torch.isfinite(probability).all():
        raise FloatingPointError(f"Non-finite evaluation probability for seed {seed}")
    return probability.numpy(), {
        "seed": seed,
        "n_train": len(x_train),
        "n_eval": len(x_eval),
        "epoch_weighted_bce": losses,
        "train_scaler_mean": mean.tolist(),
        "train_scaler_std": std.tolist(),
    }


def load_data(path):
    required = ("Xseq", "y", "subjects", "sample_ids", "keys")
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in required}
    x = arrays["Xseq"]
    y = arrays["y"]
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("y must be a one-dimensional binary vector containing both classes")
    n = len(y)
    if x.shape != (n, 30, 10) or x.dtype.kind not in "fiu" or np.isinf(x).any():
        raise ValueError("Xseq must be numeric with shape (N, 30, 10) and no infinities")
    subjects = arrays["subjects"]
    if subjects.shape != (n,) or subjects.dtype.kind not in "iu" or tuple(np.unique(subjects)) != PEOPLE:
        raise ValueError("subjects must be integer IDs for the common 13-person development cohort")
    for name in ("keys", "sample_ids"):
        if arrays[name].shape != (n,) or arrays[name].dtype.kind != "U":
            raise ValueError(f"{name} must be an aligned Unicode vector")
    sample_ids = arrays["sample_ids"]
    if len(np.unique(sample_ids)) != n or (sample_ids == "").any():
        raise ValueError("sample_ids must be nonempty and unique")
    arrays["Xseq"] = x.astype(np.float32, copy=False)
    arrays["y"] = y.astype(np.int8)
    return arrays


def bootstrap_people(y, probability, subjects, people, *, n_boot=BOOTSTRAP_DRAWS):
    """Sample whole people with replacement, preserving their already locked decisions."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    _, inverse = np.unique(subjects, return_inverse=True)
    recall = np.array([person["recall"] for person in people], dtype=float)
    fpr = np.array([person["fpr"] for person in people], dtype=float)
    draws = rng.integers(len(people), size=(n_boot, len(people)))
    valid = np.isfinite(recall[draws]).any(axis=1) & np.isfinite(fpr[draws]).any(axis=1)
    draws = draws[valid]
    sensitivity = np.nanmean(recall[draws], axis=1)
    false_positive_rate = np.nanmean(fpr[draws], axis=1)
    auc = []
    for draw in draws:
        multiplicity = np.bincount(draw, minlength=len(people))
        auc.append(roc_auc_score(y, probability, sample_weight=multiplicity[inverse]))
    outcomes = {
        "person_recall": sensitivity,
        "person_fpr": false_positive_rate,
        "person_ba": (sensitivity + 1.0 - false_positive_rate) / 2.0,
        "pooled_auc": auc,
    }
    return {
        "unit": "person", "seed": BOOTSTRAP_SEED, "requested_draws": n_boot,
        "valid_draws": int(valid.sum()), "dropped_single_class_draws": int((~valid).sum()),
        "ci95": {
            metric: np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None
            for metric, values in outcomes.items()
        },
    }


def fit_seed_group(x, y, subjects, train, test):
    predictions = []
    probes = []
    for seed in SEEDS:
        probability, probe = fit_predict(x[train], y[train], subjects[train], x[test], seed)
        predictions.append(probability)
        probes.append(probe)
    return np.column_stack(predictions).astype(np.float64), probes


def evaluate(data, outer_folds):
    x, y, subjects = (data[name] for name in ("Xseq", "y", "subjects"))
    n = len(y)
    outer_probability = np.full((n, len(SEEDS)), np.nan)
    outer_threshold = np.full(n, np.nan)
    outer_fold_ids = np.full(n, -1, dtype=int)
    inner_records = []
    fold_reports = []
    for fold in outer_folds:
        fold_id = fold["outer_fold"]
        heldout = fold["heldout_subject"]
        development = np.isin(subjects, fold["dev_pool_subjects"])
        test = subjects == heldout
        oof_probabilities = np.full((n, len(SEEDS)), np.nan)
        inner_fold_ids = np.full(n, -1, dtype=int)
        inner_reports = []
        for inner in fold["inner_val_folds"]:
            train = np.isin(subjects, inner["inner_train_subjects"])
            validation = np.isin(subjects, inner["inner_val_subjects"])
            oof_probabilities[validation], probes = fit_seed_group(x, y, subjects, train, validation)
            inner_fold_ids[validation] = inner["inner_fold"]
            inner_reports.append({"inner_fold": inner["inner_fold"], "fits": probes})

        inner_prob_by_seed = oof_probabilities[development]
        inner_ensemble = inner_prob_by_seed.mean(axis=1)
        operating_point = choose_threshold(y[development], inner_ensemble, subjects[development])
        threshold = operating_point["threshold"]
        inner_decisions = inner_ensemble >= threshold
        inner_records.append({
            "inner_source_row": np.flatnonzero(development),
            "inner_outer_fold": np.full(development.sum(), fold_id, dtype=int),
            "inner_fold": inner_fold_ids[development],
            "inner_probabilities_by_seed": inner_prob_by_seed,
            "inner_probability": inner_ensemble,
            "inner_prediction": inner_decisions,
        })
        outer_probability[test], outer_probes = fit_seed_group(x, y, subjects, development, test)
        outer_threshold[test] = threshold
        outer_fold_ids[test] = fold_id
        fold_reports.append({
            "outer_fold": fold_id, "heldout_subject": heldout, "threshold": threshold,
            "inner_operating_point": operating_point,
            "inner_metrics": score_predictions(
                y[development], inner_ensemble, inner_decisions, subjects[development],
            ),
            "inner_folds": inner_reports, "outer_fits": outer_probes,
        })
        print(f"R2 outer fold {fold_id} complete (held-out person {heldout})", flush=True)

    test_rows = np.flatnonzero(outer_fold_ids >= 0)
    eval_y = y[test_rows]
    eval_people = subjects[test_rows]
    seed_probs = outer_probability[test_rows]
    thresholds = outer_threshold[test_rows]
    ensemble = seed_probs.mean(axis=1)
    decisions = ensemble >= thresholds
    metrics = score_predictions(eval_y, ensemble, decisions, eval_people)
    seed_reports = []
    for i, seed in enumerate(SEEDS):
        probability = seed_probs[:, i]
        seed_metrics = score_predictions(eval_y, probability, probability >= thresholds, eval_people)
        seed_reports.append({"seed": seed, **seed_metrics})

    report = {
        "status": "complete", "model": "R2", "head": "ordered_halves", "epochs": EPOCHS,
        "config": CONFIG, "seed_order": list(SEEDS),
        "threshold": {"max_inner_macro_fpr": FPR_CAP, "selection": "max_inner_ensemble_macro_recall"},
        "metrics": metrics,
        "bootstrap_by_person": bootstrap_people(eval_y, ensemble, eval_people, metrics["per_person"]),
        "per_seed_at_ensemble_threshold": seed_reports, "folds": fold_reports,
    }
    predictions = {
        "seed_order": np.asarray(SEEDS),
        "outer_source_row": test_rows,
        "outer_fold": outer_fold_ids[test_rows],
        "outer_threshold": thresholds,
        "outer_probabilities_by_seed": seed_probs,
        "outer_probability": ensemble,
        "outer_prediction": decisions,
        **{f"outer_{name}": data[name][test_rows] for name in ("y", "subjects", "sample_ids", "keys")},
        **{key: np.concatenate([rows[key] for rows in inner_records]) for key in inner_records[0]},
    }
    return report, predictions


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_checks():
    torch.manual_seed(SEEDS[0])
    model = new_model().eval()
    sequence = torch.randn(4, 2, 15, 10)
    max_prefix_delta = 0.0
    with torch.inference_mode():
        steps = model.encode_30s_steps(sequence[:, 0])
        for end in (1, 7, 14):
            changed = sequence[:, 0].clone()
            changed[:, end:] += 50.0
            prefix = model.encode_30s_steps(changed[:, :end])
            changed_steps = model.encode_30s_steps(changed)
            max_prefix_delta = max(
                max_prefix_delta,
                float((steps[:, :end] - prefix).abs().max()),
                float((steps[:, :end] - changed_steps[:, :end]).abs().max()),
            )
        scores = model(sequence)
        single_scores = torch.cat([model(row[None]) for row in sequence])
        max_batch_delta = float((scores - single_scores).abs().max())
    if max_prefix_delta > 1e-6 or max_batch_delta > 1e-6:
        raise AssertionError("The ordered TCN-GRU failed prefix or batch invariance")

    rng = np.random.default_rng(SEEDS[0])
    x = rng.normal(size=(14, 30, 10)).astype(np.float32)
    x[0, 0, 0] = np.nan
    y = np.tile([0, 1], 7)
    subjects = np.repeat([2, 3, 4, 5, 6, 7, 8], 2)
    probability, probe = fit_predict(x[:12], y[:12], subjects[:12], x[12:], SEEDS[0], epochs=1)
    mean, std = fit_seq_scaler(x[:12])
    tensor = sequence_tensor(x[:12], mean, std)
    if not torch.isfinite(tensor).all() or tensor[0, 0, 0, 0] != 0:
        raise AssertionError("Missing training values were not safely imputed")

    threshold_probabilities = np.asarray([0.2, 0.8, 0.9, 0.95], dtype=np.float64)
    threshold_y = np.asarray([0, 1, 0, 1])
    threshold_people = np.repeat([2, 3], 2)
    threshold = choose_threshold(threshold_y, threshold_probabilities, threshold_people)["threshold"]
    if threshold != 0.95:
        raise AssertionError("Threshold selection violated macro FPR or did not maximize recall")
    load_splits(V2_SPLIT, np.asarray(PEOPLE))
    threshold_metrics = score_predictions(
        threshold_y, threshold_probabilities, threshold_probabilities >= threshold, threshold_people,
    )
    bootstrap = bootstrap_people(
        threshold_y, threshold_probabilities, threshold_people, threshold_metrics["per_person"], n_boot=12,
    )
    if bootstrap["valid_draws"] != 12:
        raise AssertionError("The person bootstrap did not keep the complete person clusters")
    return {
        "status": "passed", "scope": "synthetic check only; no R2 full fit",
        "torch_version": torch.__version__, "torch_num_threads": torch.get_num_threads(),
        "architecture_source": str(ARCH_PATH),
        "architecture_sha256": hashlib.sha256(ARCH_PATH.read_bytes()).hexdigest(),
        "input_shape": [30, 10], "ordered_halves": True,
        "prefix_causality_max_abs_delta": max_prefix_delta,
        "batch_invariance_max_abs_delta": max_batch_delta,
        "tiny_train": probe, "tiny_eval_probabilities": probability.tolist(),
        "train_scaler_nan_check": "passed", "threshold_check": threshold,
        "shared_metrics_bootstrap_check": bootstrap,
        "v2_split_check": "13 disjoint outer holdouts and 3 disjoint inner folds per holdout",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Run only small synthetic checks (default)")
    mode.add_argument("--run", action="store_true", help="Run full R2 after R1 qualification is confirmed")
    parser.add_argument("--dataset", type=Path, default=RUN_DIR / "dataset.npz")
    parser.add_argument("--split", type=Path, default=RUN_DIR / "split.json")
    parser.add_argument("--out-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not args.run:
        write_json(RUN_DIR / "sequence_checks.json", run_checks())
        print("R2 synthetic checks passed.", flush=True)
        return

    data = load_data(args.dataset)
    split_bytes = args.split.read_bytes()
    outer_folds = load_splits(args.split, data["subjects"])
    report, predictions = evaluate(data, outer_folds)
    report["dataset_sha256"] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    report["split_sha256"] = hashlib.sha256(split_bytes).hexdigest()
    report["architecture_sha256"] = hashlib.sha256(ARCH_PATH.read_bytes()).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "sequence_predictions.npz", **predictions)
    write_json(args.out_dir / "sequence_metrics.json", report)


if __name__ == "__main__":
    main()
