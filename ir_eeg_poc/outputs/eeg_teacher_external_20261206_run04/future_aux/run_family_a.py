"""Run only the frozen family A on the original 248 camera rows."""

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import scipy
import sklearn
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from torch import nn


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
OUT = RUN.parent
BROW = OUT / "brow_mouth_eye_forecast_20261206_run01"
RECALL = OUT / "recall_ba_20261206_run02"
BOOTSTRAP_CODE = OUT / "early_warning_recall_20261206_run03/report/consolidate_results.py"
PARENT = RUN / "staged_protocol.json"
PARENT_SHA = "9204d39c7b537c44853735afda50ae30a52061fa5b8edf79d102d838f3331f47"
SNAPSHOT = HERE / "protocol.json"
SCORES = HERE / "scores.npz"
RESULT = HERE / "result.json"
TARGETS = HERE / "targets.npz"
TARGET_AUDIT = HERE / "target_audit.json"
CAMERA = RECALL / "context_dataset.npz"
SPLIT = BROW / "split.json"
IDENTITY = ("sample_ids", "subjects", "keys", "t", "y")
ARMS = ("A_HARD", "A_SMOOTH30", "A_FUTURE_EEG24", "A_FUTURE_EOG17", "A_FUTURE_EEG24_SHUFFLED")
AUX_ARMS = ARMS[2:]
POLICIES = ("ba", "recall_near_ba")
SEED = 2026
EPOCHS = 400
AUX_WEIGHT = 0.10
LR = 0.003
WEIGHT_DECAY = 0.01
CLIP = 5

sys.path.insert(0, str(RECALL / "code"))
from run_new_candidates import group_class_weights, load_splits, policy_result


@dataclass
class Scope:
    ordinal: int
    outer_slot: int
    outer_fold: int
    outer_heldout_subject: int
    inner_fold: int
    train: np.ndarray
    heldout: np.ndarray
    aux_rows: np.ndarray
    donor: np.ndarray
    strata_report: list


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_npz(path, fields):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in fields}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source_hashes():
    sources = (PARENT, Path(__file__), TARGETS, TARGET_AUDIT, HERE / "prepare_targets.py", CAMERA, SPLIT,
               BROW / "dataset.npz", BROW / "code/evaluate_tabular.py", RECALL / "code/run_new_candidates.py",
               RECALL / "code/threshold_rules.py", BOOTSTRAP_CODE)
    return {p.relative_to(OUT).as_posix(): sha(p) for p in sources}


def load_data():
    assert sha(PARENT) == PARENT_SHA, "Parent lock changed"
    parent = read_json(PARENT)
    family = parent["family_A"]
    assert parent["status"] == "registered_before_new_candidate_fits"
    assert tuple(family["arms"]) == ARMS
    assert family["optimization"] == {
        "seed": SEED, "epochs": EPOCHS, "batch": "all training rows", "optimizer": "AdamW",
        "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "gradient_norm_clip": CLIP,
        "torch_threads": 1, "early_stopping": False,
    }
    audit = read_json(TARGET_AUDIT)
    assert audit["hashes_sha256"]["artifacts"]["targets.npz"] == sha(TARGETS)
    assert audit["hashes_sha256"]["artifacts"]["prepare_targets.py"] == sha(HERE / "prepare_targets.py")
    original = read_npz(BROW / "dataset.npz", IDENTITY)
    camera = read_npz(CAMERA, IDENTITY + ("Xcontext40", "context_feature_names"))
    targets = read_npz(TARGETS, IDENTITY + ("outer_fold", "source_row", "future_target_mask",
                                          "future_eeg24", "future_eog17", "future_eeg24_names",
                                          "future_eog17_names", "target_start_s", "target_end_s"))
    for name in IDENTITY:
        np.testing.assert_array_equal(camera[name], original[name])
        np.testing.assert_array_equal(targets[name], original[name])
    data = camera | targets
    n = len(data["y"])
    assert n == 248 and sum(data["y"]) == 51 and len(np.unique(data["subjects"])) == 13
    assert data["Xcontext40"].shape == (n, 40) and np.isfinite(data["Xcontext40"]).all()
    assert len(data["context_feature_names"]) == 40
    assert all("head" not in name for name in data["context_feature_names"])
    mask = data["future_target_mask"]
    assert mask.dtype == np.bool_ and mask.shape == (n,) and mask.sum() == 243
    for name, width in (("future_eeg24", 24), ("future_eog17", 17)):
        assert data[name].shape == (n, width)
        assert np.isfinite(data[name][mask]).all() and np.isnan(data[name][~mask]).all()
    np.testing.assert_array_equal(data["target_start_s"], data["t"] + 30)
    np.testing.assert_array_equal(data["target_end_s"], data["t"] + 60)
    np.testing.assert_array_equal(data["source_row"], np.arange(n))
    return parent, data, load_splits(SPLIT, data["subjects"])


def make_scopes(data, folds):
    people = data["subjects"]
    session_order = np.array([int(key.rsplit("-", 1)[1]) for key in data["keys"]])
    scopes = []
    for slot, fold in enumerate(folds):
        outer_id, hold = fold["outer_fold"], fold["heldout_subject"]
        stages = [(-1, fold["dev_pool_subjects"], [hold])]
        stages.extend((s["inner_fold"], s["inner_train_subjects"], s["inner_val_subjects"])
                      for s in fold["inner_val_folds"])
        for inner, fit_people, eval_people in stages:
            train = np.flatnonzero(np.isin(people, fit_people))
            heldout = np.flatnonzero(np.isin(people, eval_people))
            available = train[data["future_target_mask"][train]]
            assert set(people[train]).isdisjoint(people[heldout]) and hold not in people[train]
            if inner < 0:
                assert np.all(data["outer_fold"][heldout] == outer_id)
            else:
                assert hold not in people[heldout]
            donor = np.full(len(people), -1, dtype=int)
            strata = []
            rng = np.random.default_rng(np.random.SeedSequence([SEED, outer_id, inner + 1]))
            for suffix in np.unique(session_order[available]):
                rows = available[session_order[available] == suffix]
                group = people[rows]
                cost = np.where(group[:, None] != group, rng.random((len(rows), len(rows))), np.inf)
                try:
                    recipient, source = linear_sum_assignment(cost)
                except ValueError as error:
                    raise ValueError(f"No perfect derangement, outer={outer_id}, inner={inner}, suffix={suffix}") from error
                assert len(recipient) == len(rows) and np.isfinite(cost[recipient, source]).all()
                donor[rows[recipient]] = rows[source]
                maximum_person_rows = int(np.unique(group, return_counts=True)[1].max())
                strata.append({"session_suffix": int(suffix), "rows": len(rows),
                               "largest_person_rows": maximum_person_rows})
            np.testing.assert_array_equal(np.sort(donor[available]), available)
            np.testing.assert_array_equal(session_order[donor[available]], session_order[available])
            assert np.all(people[donor[available]] != people[available])
            assert np.count_nonzero(donor >= 0) == len(available)
            scopes.append(Scope(len(scopes), slot, outer_id, hold, inner, train, heldout, available, donor, strata))
    assert len(scopes) == 52
    return scopes


def shuffle_hash(scopes):
    matrix = np.stack([s.donor for s in scopes]).astype("<i8")
    return hashlib.sha256(matrix.tobytes()).hexdigest()


def environment():
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "device": "cpu"}


def preflight(parent, scopes):
    if any(p.exists() for p in (SNAPSHOT, SCORES, RESULT)):
        raise FileExistsError("Family A snapshot or outputs already exist")
    report = {
        "status": "snapshot_before_any_family_a_fit",
        "created_utc": timestamp(),
        "registered_protocol_sha256": PARENT_SHA,
        "registered_protocol": parent,
        "source_hashes_sha256_relative_to_outputs": source_hashes(),
        "environment": environment(),
        "fixed_implementation": {
            "camera_preprocessing": "Run02 unweighted median and person/class weighted population standardization; training rows only.",
            "auxiliary_standardization": "Ordinary unweighted mean and population SD over available training rows. The same multiset/scaler is used for aligned and shuffled EEG. Per-person averaging weights apply to auxiliary loss.",
            "initialization": "Reset torch seed 2026 immediately before building the separate camera core in every fit; construct auxiliary head after core initialization.",
            "auxiliary_evaluation": "After camera probabilities are produced, evaluate the held-out auxiliary head against true aligned targets in training-standardized units, even for the shuffled control. A training-mean (zero standardized) reference is also scored.",
            "shuffle": "One exact bipartite assignment per training scope and session suffix with seeded random edge costs, forbidden same-person edges, and preserved entire target vectors.",
            "screen": "Apply registered outcome criteria to primary ba; report recall_near_ba and all controls. Fixed whole-person bootstrap code from run03.",
        },
        "shuffle_preflight": {
            "n_scopes": len(scopes), "n_strata": sum(len(s.strata_report) for s in scopes),
            "all_perfect": True, "fallback_count": 0, "donor_matrix_sha256_le_int64_c_order": shuffle_hash(scopes),
        },
    }
    dump(SNAPSHOT, report)
    print("Locked protocol and sources. Perfect cross-person shuffle in 52 scopes. No fit performed.", flush=True)


class CameraCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(40, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
        self.classifier = nn.Linear(8, 1)

    def forward(self, camera):
        return self.classifier(self.encoder(camera)).squeeze(-1)


def state_hash(core):
    digest = hashlib.sha256()
    for name, value in core.state_dict().items():
        digest.update(name.encode("ascii"))
        digest.update(value.detach().numpy().astype("<f4").tobytes())
    return digest.hexdigest()


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32, device="cpu")


def fit_core(train_camera, train_labels, label_weights, aux_index, aux_values, aux_weights):
    """No evaluation rows are accepted by this training function."""
    torch.manual_seed(SEED)
    core = CameraCore()
    initial_hash = state_hash(core)
    head = None if aux_values is None else nn.Linear(8, aux_values.shape[1])
    params = list(core.parameters())
    if head is not None:
        params.extend(head.parameters())
        aux_index = torch.as_tensor(aux_index, dtype=torch.long)
        aux_values, aux_weights = tensor(aux_values), tensor(aux_weights)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    x, y, w = map(tensor, (train_camera, train_labels, label_weights))
    measure = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        hidden = core.encoder(x)
        logit = core.classifier(hidden).squeeze(-1)
        error = (measure(logit, y) * w).mean()
        if head is not None:
            aux_error = (head(hidden[aux_index]) - aux_values).square().mean(dim=1)
            error = error + AUX_WEIGHT * (aux_error * aux_weights).sum()
        error.backward()
        nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
        optimizer.step()
    core.eval()
    if head is not None:
        head.eval()
    return core, head, initial_hash


def person_weights(people):
    _, inverse, counts = np.unique(people, return_counts=True, return_inverse=True)
    return 1 / (len(counts) * counts[inverse])


def error_summary(learned, reference, people):
    n = len(people)
    if n == 0:
        return {"n_rows": 0, "n_people": 0, "person_mean_mse": None, "person_mean_reference_mse": None}
    weight = person_weights(people)
    return {"n_rows": n, "n_people": len(np.unique(people)), "person_mean_mse": float(weight @ learned),
            "person_mean_reference_mse": float(weight @ reference)}


def scope_setup(scope, data):
    train, available, heldout = scope.train, scope.aux_rows, scope.heldout
    x, y, people = (data[k] for k in ("Xcontext40", "y", "subjects"))
    train_camera = x[train].astype(np.float64)
    medians = np.median(train_camera, axis=0)
    train_camera = np.where(np.isfinite(train_camera), train_camera, medians)
    class_weights = group_class_weights(y[train], people[train])
    camera_scaler = StandardScaler().fit(train_camera, sample_weight=class_weights)
    train_camera = camera_scaler.transform(train_camera)
    test_camera = camera_scaler.transform(np.where(np.isfinite(x[heldout]), x[heldout], medians))
    assert np.all(train[np.searchsorted(train, available)] == available)
    aux_local_index = np.searchsorted(train, available)
    available_eval = heldout[data["future_target_mask"][heldout]]
    eval_local_index = np.searchsorted(heldout, available_eval)
    eeg, eog = data["future_eeg24"], data["future_eog17"]
    scaler_eeg = StandardScaler().fit(eeg[available].astype(np.float64))
    scaler_eog = StandardScaler().fit(eog[available].astype(np.float64))
    aux = {
        ARMS[2]: (eeg, available, scaler_eeg),
        ARMS[3]: (eog, available, scaler_eog),
        ARMS[4]: (eeg, scope.donor[available], scaler_eeg),
    }
    return (train_camera, test_camera, class_weights, aux_local_index, available_eval, eval_local_index, aux,
            camera_scaler, medians)


def fit_scope(scope, data):
    train, heldout = scope.train, scope.heldout
    y, people = data["y"], data["subjects"]
    (train_x, eval_x, class_w, aux_local, eval_aux, eval_aux_local, aux,
     camera_scaler, medians) = scope_setup(scope, data)
    auxiliary_weights = person_weights(people[scope.aux_rows])
    record = {
        "scope_index": scope.ordinal, "outer_fold": scope.outer_fold, "inner_fold": scope.inner_fold,
        "outer_heldout_subject": scope.outer_heldout_subject,
        "train_people": np.unique(people[train]).tolist(), "eval_people": np.unique(people[heldout]).tolist(),
        "n_train_rows": len(train), "n_train_positive": int(y[train].sum()), "n_eval_rows": len(heldout),
        "n_train_aux_rows": len(scope.aux_rows), "n_train_missing_aux": len(train) - len(scope.aux_rows),
        "n_eval_aux_rows": len(eval_aux), "epochs_each_arm": EPOCHS,
        "camera_preprocessing": {"median": medians.tolist(), "mean": camera_scaler.mean_.tolist(),
                                 "scale": camera_scaler.scale_.tolist()},
        "label_weights_total": float(class_w.sum()), "auxiliary_weights_total": float(auxiliary_weights.sum()),
        "shuffle_strata": scope.strata_report, "arms": {},
    }
    predictors, initial_hashes, errors = {}, set(), {}
    for arm in ARMS:
        train_labels = y[train] if arm != ARMS[1] else 0.7 * y[train] + 0.3 * 0.5
        train_aux = None
        if arm in aux:
            targets, target_rows, scaler = aux[arm]
            train_aux = scaler.transform(targets[target_rows].astype(np.float64))
        core, head, initial_hash = fit_core(train_x, train_labels, class_w, aux_local, train_aux, auxiliary_weights)
        initial_hashes.add(initial_hash)
        # The production path only calls the detached camera core.
        with torch.inference_mode():
            eval_camera = tensor(eval_x)
            probability = torch.sigmoid(core(eval_camera)).numpy().astype(np.float64)
        assert probability.shape == (len(heldout),) and np.isfinite(probability).all()
        predictors[arm] = probability
        record["arms"][arm] = {"core_initialization_sha256": initial_hash, "auxiliary_features": 0}
        if head is not None:
            observed = scaler.transform(targets[eval_aux].astype(np.float64))
            with torch.inference_mode():
                estimated = head(core.encoder(eval_camera[eval_aux_local])).numpy()
            per_row_mse = np.mean((estimated - observed) ** 2, axis=1)
            mean_reference_mse = np.mean(observed ** 2, axis=1)
            assert np.isfinite(per_row_mse).all() and np.isfinite(mean_reference_mse).all()
            errors[arm] = (eval_aux, per_row_mse, mean_reference_mse)
            record["arms"][arm].update(auxiliary_features=targets.shape[1],
                                      auxiliary_scaler_mean=scaler.mean_.tolist(),
                                      auxiliary_scaler_scale=scaler.scale_.tolist(),
                                      heldout_auxiliary_error=error_summary(per_row_mse, mean_reference_mse,
                                                                           people[eval_aux]))
    assert len(initial_hashes) == 1
    true, permuted = (data["future_eeg24"][idx].astype(np.float64)
                      for idx in (scope.aux_rows, scope.donor[scope.aux_rows]))
    corr = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(true.T, permuted.T, strict=True)]
    assert np.isfinite(corr).all()
    record["shuffle_correlations_by_feature"] = corr
    record["shuffle_mean_abs_correlation"] = float(np.mean(np.abs(corr)))
    return predictors, errors, record


def paired_diagnosis(y, people, decisions, summaries):
    spec = importlib.util.spec_from_file_location("family_a_fixed_bootstrap", BOOTSTRAP_CODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pairs = [(arm, ARMS[0]) for arm in ARMS[1:]] + [(ARMS[2], arm) for arm in (ARMS[1], ARMS[3], ARMS[4])]
    changes = {}
    for candidate, baseline in pairs:
        before, after = decisions[baseline], decisions[candidate]
        by_person = []
        for person in np.unique(people):
            subset = people == person
            fn = (y == 1) & subset
            fp = (y == 0) & subset
            by_person.append({
                "subject": int(person), "fn_recovered": int(np.sum(fn & (before == 0) & (after == 1))),
                "tp_lost": int(np.sum(fn & (before == 1) & (after == 0))),
                "fp_added": int(np.sum(fp & (before == 0) & (after == 1))),
                "fp_removed": int(np.sum(fp & (before == 1) & (after == 0))),
            })
        changes[f"{candidate}_minus_{baseline}"] = by_person
    bootstrap = module.bootstrap(y, people, decisions, pairs)
    assert bootstrap["seed"] == SEED and bootstrap["draws"] == 2000
    return {"per_participant_decision_changes": changes, "paired_bootstrap": bootstrap}


def primary_screen(summaries):
    hard = summaries[ARMS[0]]
    results = {}
    for arm, current in summaries.items():
        ba, fpr, fn = current["person_ba"], current["person_fpr"], current["pooled"]["fn"]
        delta_ba = ba - hard["person_ba"]
        delta_fn = fn - hard["pooled"]["fn"]
        absolute = ba >= 0.65 and fpr <= 0.45 and fn <= 18
        matched = (delta_ba >= 0.02 - 1e-12 and delta_fn <= 0) or (delta_fn <= -3 and delta_ba >= -1e-12)
        results[arm] = {"absolute": absolute, "matched_to_hard": matched, "delta_person_ba": delta_ba,
                        "delta_fn": delta_fn}
    eeg = summaries[ARMS[2]]
    relative = {}
    for arm in (ARMS[1], ARMS[3], ARMS[4]):
        control = summaries[arm]
        relative[arm] = {"delta_person_ba": eeg["person_ba"] - control["person_ba"],
                         "delta_fn": eeg["pooled"]["fn"] - control["pooled"]["fn"]}
    eeg_specificity = all(relative[arm]["delta_person_ba"] >= -1e-12 and relative[arm]["delta_fn"] <= 0
                          for arm in (ARMS[1], ARMS[4]))
    eeg_screen = results[ARMS[2]]
    return {"policy": "ba", "all_arms": results, "EEG_vs_controls": relative,
            "EEG_specificity_pass": eeg_specificity,
            "EEG_passes_registered_screen": eeg_screen["absolute"] and eeg_screen["matched_to_hard"] and eeg_specificity,
            "development_only": True}


def run(data, folds, scopes):
    if SCORES.exists() or RESULT.exists():
        raise FileExistsError("Family A already has a results artifact")
    lock = read_json(SNAPSHOT)
    assert lock["status"] == "snapshot_before_any_family_a_fit"
    assert source_hashes() == lock["source_hashes_sha256_relative_to_outputs"]
    assert environment() == lock["environment"]
    assert shuffle_hash(scopes) == lock["shuffle_preflight"]["donor_matrix_sha256_le_int64_c_order"]
    start = timestamp()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads() == 1
    y, people = data["y"], data["subjects"]
    n = len(y)
    payload = {key: data[key] for key in (*IDENTITY, "outer_fold", "source_row", "future_target_mask",
                                         "context_feature_names", "future_eeg24_names", "future_eog17_names")}
    payload.update(fold_ids=np.array([f["outer_fold"] for f in folds]),
                   shuffle_scope_outer_fold=np.array([s.outer_fold for s in scopes]),
                   shuffle_scope_inner_fold=np.array([s.inner_fold for s in scopes]),
                   shuffle_donor_source_row=np.stack([s.donor for s in scopes]))
    outer = {arm: np.full(n, np.nan) for arm in ARMS}
    inner = {arm: np.full((len(folds), n), np.nan) for arm in ARMS}
    mse = {(arm, split, metric): np.full(n if split == "outer" else (len(folds), n), np.nan)
           for arm in AUX_ARMS for split in ("outer", "inner") for metric in ("mse", "mean_reference_mse")}
    records = []
    for scope in scopes:
        probs, errors, record = fit_scope(scope, data)
        records.append(record)
        is_outer = scope.inner_fold == -1
        split = "outer" if is_outer else "inner"
        idx = scope.heldout if is_outer else (scope.outer_slot, scope.heldout)
        for arm, probability in probs.items():
            arr = outer[arm] if is_outer else inner[arm]
            assert np.isnan(arr[idx]).all()
            arr[idx] = probability
        for arm, (eval_rows, err, ref) in errors.items():
            ix = eval_rows if is_outer else (scope.outer_slot, eval_rows)
            mse[arm, split, "mse"][ix] = err
            mse[arm, split, "mean_reference_mse"][ix] = ref
        if scope.inner_fold == 2:
            print(f"Family A {scope.outer_slot + 1}/13 outer folds completed", flush=True)

    evals = {arm: {} for arm in ARMS}
    decision = {policy: {} for policy in POLICIES}
    for arm in ARMS:
        assert ((0 <= outer[arm]) & (outer[arm] <= 1)).all()
        payload[arm + "_probability"] = outer[arm]
        payload[arm + "_inner_probability"] = inner[arm]
        for policy in POLICIES:
            evaluated, dec, threshold = policy_result(y, people, outer[arm], inner[arm], folds, policy)
            evals[arm][policy] = evaluated
            decision[policy][arm] = dec
            payload[f"{arm}_{policy}_prediction"] = dec
            payload[f"{arm}_{policy}_threshold"] = threshold
    mask = data["future_target_mask"]
    inner_mask = np.stack([(people != f["heldout_subject"]) & mask for f in folds])
    for (arm, split, metric), errors in mse.items():
        np.testing.assert_array_equal(np.isfinite(errors), mask if split == "outer" else inner_mask)
        payload[f"{arm}_{split}_aux_{metric}"] = errors
    aggregate_errors = {
        arm: error_summary(mse[arm, "outer", "mse"][mask], mse[arm, "outer", "mean_reference_mse"][mask], people[mask])
        for arm in AUX_ARMS
    }
    diagnostics = {
        policy: paired_diagnosis(y, people, decision[policy],
                                 {arm: evals[arm][policy]["metrics"] for arm in ARMS})
        for policy in POLICIES
    }
    init = {item["core_initialization_sha256"] for r in records for item in r["arms"].values()}
    assert len(init) == 1 and len(records) == 52
    assert source_hashes() == lock["source_hashes_sha256_relative_to_outputs"]
    np.savez_compressed(SCORES, **payload)
    report = {
        "status": "complete", "started_utc": start, "completed_utc": timestamp(),
        "locked_protocol_sha256": sha(SNAPSHOT), "scores_sha256": sha(SCORES),
        "evaluations": evals, "primary_screen": primary_screen({arm: evals[arm]["ba"]["metrics"] for arm in ARMS}),
        "paired_diagnostics": diagnostics, "heldout_auxiliary_error": aggregate_errors, "fit_scopes": records,
        "qa": {
            "n_rows": n, "n_people": len(np.unique(people)), "n_fits_per_arm": len(records),
            "n_fits_total": len(ARMS) * len(records), "epochs_per_fit": EPOCHS, "shared_core_initialization_sha256": init.pop(),
            "boundary_check": "Each fit excludes its evaluation people and the outer person. A fit receives only training camera, labels, train weights and eligible training auxiliary targets.",
            "inference": "CameraCore.forward accepts only Context40 and executes without an auxiliary head.",
            "auxiliary_error": "Unweighted mean across features per row after applying the training-only target scaler; person-macro means reported. Predictions are computed before these diagnostics.",
            "shuffle_mapping": "At each scope, the global donor row for each available training recipient. -1 elsewhere; scope inner=-1 means outer refit.",
            "timing": "Future EEG/EOG [t+30,t+60) for training only. Comparison to past EEG refers to actual [t-30,t) features. EEG24 means 4 unipolar channels × 6 bands.",
            "inference_and_thresholds": "All 248 outer rows scored by camera only. Every outer operating threshold chosen by existing run02 rule using three inner subject-separated predictions.",
            "past_camera_only": True, "future_pvt_inputs": 0, "heldout_aux_used_in_fit": False, "seed_sensitivity_run": False,
        },
        "score_schema": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in payload.items()},
    }
    dump(RESULT, report)
    for arm in ARMS:
        print(arm, [(p, round(evals[arm][p]["metrics"]["person_ba"], 4),
                     evals[arm][p]["metrics"]["pooled"]["fn"], evals[arm][p]["metrics"]["pooled"]["fp"])
                    for p in POLICIES], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--preflight", action="store_true")
    stage.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    parent, data, folds = load_data()
    scopes = make_scopes(data, folds)
    if args.preflight:
        preflight(parent, scopes)
    else:
        run(data, folds, scopes)


if __name__ == "__main__":
    main()
