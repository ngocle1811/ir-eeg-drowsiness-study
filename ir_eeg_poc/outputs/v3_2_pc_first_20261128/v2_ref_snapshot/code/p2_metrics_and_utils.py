"""Shared evaluation metrics, threshold selection, paired person-level bootstrap CI (5,000 resamples),
30% temporal camera-loss masking, and causality/BN-invariance unit tests for Plan v2.1 (P2-P6).
"""
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def compute_person_class_weights(y: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Balance total weight equally per subject, then equally across class 0 and class 1."""
    y = np.asarray(y, dtype=int)
    subjects = np.asarray(subjects)
    w = np.zeros(len(y), dtype=np.float64)
    for s in np.unique(subjects):
        m = subjects == s
        w[m] = 1.0 / max(int(m.sum()), 1)
    for c in (0, 1):
        mc = y == c
        if mc.sum() > 0 and w[mc].sum() > 0:
            w[mc] *= 0.5 / w[mc].sum()
    if w.sum() > 0:
        w *= len(y) / w.sum()
    return w


def compute_all_metrics(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray, subjects: np.ndarray) -> dict:
    """Compute Plan v2.1 locked metrics:
    - Primary: pooled_auc (minute-level OOF ROC-AUC)
    - Secondary: person_ba, person_recall, person_fpr, person_brier, pooled_ba, pooled_brier
    - Within-person AUC: ONLY on subjects having BOTH classes (NEVER assign 0.5 to single-class subjects!)
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    pr = np.asarray(preds, dtype=int)
    subs = np.asarray(subjects)

    pooled_auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    pooled_ba = float(balanced_accuracy_score(y, pr)) if len(np.unique(y)) == 2 else float("nan")
    pooled_brier = float(np.mean((p - y) ** 2))
    pooled_acc = float(np.mean(pr == y))

    recs, specs, briers, wp_aucs = [], [], [], []
    per_person = []
    for s in sorted(np.unique(subs).tolist()):
        m = subs == s
        yt, pb, pd_ = y[m], p[m], pr[m]
        n0 = int((yt == 0).sum())
        n1 = int((yt == 1).sum())
        br = float(np.mean((pb - yt) ** 2))
        briers.append(br)
        rec = float((pd_[yt == 1] == 1).mean()) if n1 > 0 else float("nan")
        spec = float((pd_[yt == 0] == 0).mean()) if n0 > 0 else float("nan")
        fpr = (1.0 - spec) if np.isfinite(spec) else float("nan")
        if n1 > 0:
            recs.append(rec)
        if n0 > 0:
            specs.append(spec)
        if n0 > 0 and n1 > 0:
            auc_s = float(roc_auc_score(yt, pb))
            wp_aucs.append(auc_s)
            ba_s = 0.5 * (rec + spec)
        else:
            auc_s = float("nan")
            ba_s = float("nan")
        per_person.append({
            "subject": int(s),
            "n": int(m.sum()),
            "n0": n0,
            "n1": n1,
            "auc": None if not np.isfinite(auc_s) else round(auc_s, 4),
            "ba": None if not np.isfinite(ba_s) else round(ba_s, 4),
            "recall": None if not np.isfinite(rec) else round(rec, 4),
            "fpr": None if not np.isfinite(fpr) else round(fpr, 4),
            "brier": round(br, 4),
        })

    mean_rec = float(np.mean(recs)) if recs else float("nan")
    mean_spec = float(np.mean(specs)) if specs else float("nan")
    person_ba = 0.5 * (mean_rec + mean_spec) if (np.isfinite(mean_rec) and np.isfinite(mean_spec)) else float("nan")
    person_fpr = (1.0 - mean_spec) if np.isfinite(mean_spec) else float("nan")
    person_brier = float(np.mean(briers)) if briers else float("nan")
    wp_auc_mean = float(np.mean(wp_aucs)) if wp_aucs else float("nan")

    return {
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "pooled_auc": None if not np.isfinite(pooled_auc) else round(pooled_auc, 4),
        "pooled_ba": None if not np.isfinite(pooled_ba) else round(pooled_ba, 4),
        "pooled_brier": round(pooled_brier, 4),
        "pooled_acc": round(pooled_acc, 4),
        "person_ba": None if not np.isfinite(person_ba) else round(person_ba, 4),
        "person_recall": None if not np.isfinite(mean_rec) else round(mean_rec, 4),
        "person_fpr": None if not np.isfinite(person_fpr) else round(person_fpr, 4),
        "person_brier": None if not np.isfinite(person_brier) else round(person_brier, 4),
        "within_person_auc_mean": None if not np.isfinite(wp_auc_mean) else round(wp_auc_mean, 4),
        "n_subjects_auc_defined": len(wp_aucs),
        "n_subjects_total": len(per_person),
        "per_person": per_person,
    }


def select_threshold_v2(y_val: np.ndarray, p_val: np.ndarray, sub_val: np.ndarray) -> tuple[float, dict]:
    """Plan v2.1 Section 3.3 #4:
    Maximize BA (person_BA) on inner OOF predictions;
    tie-breakers: lower person_FPR, then |thr - 0.5| smaller.
    """
    y = np.asarray(y_val, dtype=int)
    p = np.asarray(p_val, dtype=np.float64)
    subs = np.asarray(sub_val)
    grid = [round(0.05 + 0.02 * i, 2) for i in range(46)]  # 0.05 .. 0.95
    best_key = None
    best_thr = 0.5
    best_m = None
    for thr in grid:
        pr = (p >= thr).astype(int)
        m = compute_all_metrics(y, p, pr, subs)
        ba = m["person_ba"] if m["person_ba"] is not None else (m["pooled_ba"] or 0.0)
        fpr = m["person_fpr"] if m["person_fpr"] is not None else 1.0
        # Round BA to 6 decimals so tiny float noise doesn't break exact ties
        key = (round(ba, 6), -round(fpr, 6), -abs(thr - 0.5))
        if best_key is None or key > best_key:
            best_key = key
            best_thr = thr
            best_m = m
    return float(best_thr), best_m


def multi_seed_paired_bootstrap_ci(
    y_true: np.ndarray,
    cand_probs_by_seed: list[np.ndarray],
    cand_preds_by_seed: list[np.ndarray],
    base_probs_by_seed: list[np.ndarray],
    base_preds_by_seed: list[np.ndarray],
    subjects: np.ndarray,
    n_boot: int = 5000,
    seed: int = 2026,
) -> dict:
    """Plan v2.1 Section 3.4 exact paired person-level bootstrap CI (5,000 resamples).
    Uses IDENTICAL person resamples across both models and all seeds.
    Drops resamples without both classes and explicitly reports dropped fraction.
    """
    y = np.asarray(y_true, dtype=int)
    subs = np.asarray(subjects)
    uniq_subs = np.unique(subs)
    n_s = len(uniq_subs)
    idx_by_sub = {s: np.where(subs == s)[0] for s in uniq_subs}

    n_seeds_c = len(cand_probs_by_seed)
    n_seeds_b = len(base_probs_by_seed)

    def _mean_seed_stats(idx_cat, sub_cat):
        yt = y[idx_cat]
        if len(np.unique(yt)) < 2:
            return None
        def _eval_list(p_list, pr_list):
            aucs, bas, fprs, briers = [], [], [], []
            for p_arr, pr_arr in zip(p_list, pr_list):
                p_sub = p_arr[idx_cat]
                pr_sub = pr_arr[idx_cat]
                aucs.append(float(roc_auc_score(yt, p_sub)))
                # Person-level BA/FPR/Brier computed over resampled subject draws
                recs, specs, brs = [], [], []
                for draw_i, s_id in enumerate(sub_cat):
                    # sub_cat tracks slice boundaries
                    a0, a1 = s_id
                    ys = yt[a0:a1]
                    ps = p_sub[a0:a1]
                    prs = pr_sub[a0:a1]
                    brs.append(float(np.mean((ps - ys) ** 2)))
                    if (ys == 1).sum() > 0:
                        recs.append(float((prs[ys == 1] == 1).mean()))
                    if (ys == 0).sum() > 0:
                        specs.append(float((prs[ys == 0] == 0).mean()))
                if recs and specs:
                    bas.append(0.5 * (float(np.mean(recs)) + float(np.mean(specs))))
                    fprs.append(1.0 - float(np.mean(specs)))
                else:
                    return None
                briers.append(float(np.mean(brs)))
            return float(np.mean(aucs)), float(np.mean(bas)), float(np.mean(fprs)), float(np.mean(briers))

        sc = _eval_list(cand_probs_by_seed, cand_preds_by_seed)
        sb = _eval_list(base_probs_by_seed, base_preds_by_seed)
        if sc is None or sb is None:
            return None
        return (sc[0] - sb[0], sc[1] - sb[1], sc[2] - sb[2], sc[3] - sb[3])

    rng = np.random.default_rng(seed)
    d_auc, d_ba, d_fpr, d_brier = [], [], [], []
    dropped = 0
    for _ in range(n_boot):
        chosen = rng.choice(uniq_subs, size=n_s, replace=True)
        idx_parts = []
        slices = []
        cur = 0
        for s in chosen:
            ix = idx_by_sub[s]
            idx_parts.append(ix)
            slices.append((cur, cur + len(ix)))
            cur += len(ix)
        idx_cat = np.concatenate(idx_parts)
        res = _mean_seed_stats(idx_cat, slices)
        if res is None:
            dropped += 1
            continue
        d_auc.append(res[0])
        d_ba.append(res[1])
        d_fpr.append(res[2])
        d_brier.append(res[3])

    # Point estimate on original sample
    orig_slices = []
    orig_idx = []
    cur = 0
    for s in uniq_subs:
        ix = idx_by_sub[s]
        orig_idx.append(ix)
        orig_slices.append((cur, cur + len(ix)))
        cur += len(ix)
    pt = _mean_seed_stats(np.concatenate(orig_idx), orig_slices)

    def _ci(arr):
        if len(arr) < 10:
            return [None, None]
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    ci_auc = _ci(d_auc)
    return {
        "n_boot_requested": n_boot,
        "n_boot_valid": len(d_auc),
        "dropped_boot_frac": round(dropped / max(n_boot, 1), 4),
        "delta_auc_point": round(pt[0], 4) if pt else None,
        "delta_auc_ci95": ci_auc,
        "delta_auc_ci_lower_gt_0": bool(ci_auc[0] is not None and ci_auc[0] > 0.0),
        "delta_person_ba_point": round(pt[1], 4) if pt else None,
        "delta_person_ba_ci95": _ci(d_ba),
        "delta_person_fpr_point": round(pt[2], 4) if pt else None,
        "delta_person_fpr_ci95": _ci(d_fpr),
        "delta_person_brier_point": round(pt[3], 4) if pt else None,
        "delta_person_brier_ci95": _ci(d_brier),
    }


def apply_camera_30pct_loss_mask(trace: dict, loss_seed: int) -> dict:
    """Plan v2.1 Section 3.5 exact 30% temporal camera loss:
    On full session trace BEFORE windowing, inside every 10.0s segment drop one continuous 3.0s block.
    Position chosen by loss_seed in [101, 202, 303] independent of labels. No future fill.
    """
    t = trace["source_s"]
    if len(t) == 0:
        return trace
    t_max = float(t[-1])
    n_seg = int(np.ceil((t_max + 1.0) / 10.0))
    rng = np.random.default_rng(loss_seed + abs(hash(str(trace["key"]))) % 100000)
    drop_mask = np.zeros(len(t), dtype=bool)
    for k in range(n_seg):
        u = float(rng.uniform(0.0, 7.0))
        d0 = k * 10.0 + u
        d1 = d0 + 3.0
        drop_mask |= (t >= d0) & (t < d1)

    masked = {}
    for k, v in trace.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(t) and k not in ("frame_index", "source_s"):
            arr = v.copy()
            if k == "status_code":
                arr[drop_mask] = 2  # no_face / dropped frame
            elif arr.dtype == bool:
                arr[drop_mask] = False
            elif np.issubdtype(arr.dtype, np.floating):
                arr[drop_mask] = np.nan
            elif k == "face_count":
                arr[drop_mask] = 0
            masked[k] = arr
        else:
            masked[k] = v
    masked["camera_loss_seed"] = loss_seed
    masked["camera_loss_dropped_frac"] = float(drop_mask.mean())
    return masked


def verify_torch_single_vs_batch_invariance(model: torch.nn.Module, sample_input: torch.Tensor) -> float:
    """Plan v2.1 Section 2.1: Verify eval() output for single sample equals output inside a batch (<1e-5)."""
    model.eval()
    with torch.no_grad():
        out_batch = model(sample_input)
        if isinstance(out_batch, (tuple, list)):
            out_batch = out_batch[0]
        diffs = []
        for i in range(sample_input.shape[0]):
            o_s = model(sample_input[i : i + 1])
            if isinstance(o_s, (tuple, list)):
                o_s = o_s[0]
            diffs.append(float((out_batch[i : i + 1] - o_s).abs().max()))
    max_diff = max(diffs)
    assert max_diff < 1e-5, f"Single-vs-batch eval invariance FAILED: max_diff={max_diff}"
    return max_diff
