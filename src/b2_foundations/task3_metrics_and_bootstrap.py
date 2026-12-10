"""Task 3 (Buổi 3 · Metrics và đọc paper): Hand-worked B2 metrics, paired scene bootstrap, and GO/NO-GO evaluator.

Implements all metrics and statistical decision tools from Proposal B2 (pages 6-7):
  - Balanced Accuracy (0-100 scale) with explicit confusion counts
  - Predictive gap G, Gap recovery (%), Utility interaction Difference-in-Differences (DiD)
  - Paired swap gain Delta_i = BCE(prob_p, y) - BCE(prob_r, y)
  - Cue-flip consistency (high-utility flip rate vs low-utility invariance rate)
  - Paired scene-level bootstrap across confirmatory training seeds 17 and 43
  - Automated GO / PIVOT / INCONCLUSIVE / NO-GO decision evaluator
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Core Metrics (0-100 scale for accuracies/gaps/recovery)
# ---------------------------------------------------------------------------


def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    """Return TP, FN, TN, FP for binary targets {0, 1}."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp}


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute Balanced Accuracy on the 0-100 scale: 50 * (TPR + TNR)."""
    c = confusion_counts(y_true, y_pred)
    pos = c["tp"] + c["fn"]
    neg = c["tn"] + c["fp"]
    if pos == 0 or neg == 0:
        raise ValueError("Both positive and negative examples are required for Balanced Accuracy.")
    tpr = c["tp"] / pos
    tnr = c["tn"] / neg
    return 50.0 * (tpr + tnr)


def predictive_gap(ba_pred_high: float, ba_pred_low: float) -> float:
    """G = BA(predictive-only, high_pred, high_util) - BA(predictive-only, low_pred, high_util)."""
    return float(ba_pred_high - ba_pred_low)


def gap_recovery(ba_method_low: float, ba_pred_low: float, gap: float) -> float:
    """Gap recovery (%) = 100 * (BA_method - BA_predictive) / G when G > 0."""
    if gap <= 0.0:
        return 0.0
    return 100.0 * float(ba_method_low - ba_pred_low) / float(gap)


def utility_interaction_did(
    ba_method_hi_util: float,
    ba_pred_hi_util: float,
    ba_method_lo_util: float,
    ba_pred_lo_util: float,
) -> float:
    """Difference-in-Differences utility interaction: gain on high-utility minus gain on low-utility."""
    return float((ba_method_hi_util - ba_pred_hi_util) - (ba_method_lo_util - ba_pred_lo_util))


def paired_swap_gain_bce(prob_with_p: float, prob_with_r: float, y_true: int, eps: float = 1e-12) -> float:
    """Compute Delta_i = BCE(prob_with_p, y) - BCE(prob_with_r, y)."""
    p_p = min(max(float(prob_with_p), eps), 1.0 - eps)
    p_r = min(max(float(prob_with_r), eps), 1.0 - eps)
    if y_true not in (0, 1):
        raise ValueError(f"y_true must be 0 or 1, got {y_true}")
    bce_p = -math.log(p_p) if y_true == 1 else -math.log(1.0 - p_p)
    bce_r = -math.log(p_r) if y_true == 1 else -math.log(1.0 - p_r)
    return bce_p - bce_r


def cue_flip_consistency(
    preds_orig: Sequence[int],
    preds_flipped: Sequence[int],
    utility: str,
) -> float:
    """Cue-flip consistency on exact cue-flip pairs (0-100%).

    - high utility (query b): fraction of pairs where flipping marker flips prediction.
    - low utility (query c): fraction of pairs where flipping marker keeps prediction unchanged.
    """
    a = np.asarray(preds_orig, dtype=np.int64)
    b = np.asarray(preds_flipped, dtype=np.int64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("Invalid prediction arrays for cue_flip_consistency.")
    if utility == "high":
        return 100.0 * float(np.mean(a != b))
    if utility == "low":
        return 100.0 * float(np.mean(a == b))
    raise ValueError(f"utility must be 'high' or 'low', got {utility}")


# ---------------------------------------------------------------------------
# 2. Hand-Worked Examples Verification
# ---------------------------------------------------------------------------


def run_hand_worked_metrics_verification() -> Dict[str, Any]:
    """Verify hand-worked arithmetic for Example A (20-scene toy), Example B (Page 4), Example C (Page 7)."""
    # Example A: 20 scenes (10 y=1, 10 y=0) on high_util, plus an imbalanced illustration (16 y=1, 4 y=0)
    # High-pred Predictive-only: TP=9, FN=1, TN=9, FP=1 -> BA = 90.0
    y_hp_hu = [1] * 10 + [0] * 10
    pred_p_hp_hu = [1] * 9 + [0] * 1 + [0] * 9 + [1] * 1

    # Low-pred Predictive-only: TP=5, FN=5, TN=5, FP=5 -> BA = 50.0
    y_lp_hu = [1] * 10 + [0] * 10
    pred_p_lp_hu = [1] * 5 + [0] * 5 + [0] * 5 + [1] * 5

    # Low-pred Strongest Control: TP=7, FN=3, TN=6, FP=4 -> TPR=0.70, TNR=0.60 -> BA = 65.0
    pred_c_lp_hu = [1] * 7 + [0] * 3 + [0] * 6 + [1] * 4

    # Low-pred B2: TP=8, FN=2, TN=8, FP=2 -> TPR=0.80, TNR=0.80 -> BA = 80.0
    pred_b2_lp_hu = [1] * 8 + [0] * 2 + [0] * 8 + [1] * 2

    # Low-utility cell (all high accuracy; B2 drops <= 1 pt? Actually 95 vs 95 -> 0 drop)
    y_lp_lu = [1] * 10 + [0] * 10
    pred_p_lp_lu = [1] * 10 + [0] * 9 + [1] * 1  # TPR=1.0, TNR=0.9 -> BA = 95.0
    pred_b2_lp_lu = [1] * 9 + [0] * 1 + [0] * 10  # TPR=0.9, TNR=1.0 -> BA = 95.0

    # Imbalanced toy example showing why BA != accuracy: 16 positives (all predicted 1), 4 negatives (all predicted 1)
    y_imb = [1] * 16 + [0] * 4
    pred_imb = [1] * 20
    raw_acc_imb = 100.0 * sum(int(a == b) for a, b in zip(y_imb, pred_imb)) / len(y_imb)
    ba_imb = balanced_accuracy(y_imb, pred_imb)

    ba_p_hi = balanced_accuracy(y_hp_hu, pred_p_hp_hu)
    ba_p_lo = balanced_accuracy(y_lp_hu, pred_p_lp_hu)
    ba_c_lo = balanced_accuracy(y_lp_hu, pred_c_lp_hu)
    ba_b2_lo = balanced_accuracy(y_lp_hu, pred_b2_lp_hu)
    ba_p_lu = balanced_accuracy(y_lp_lu, pred_p_lp_lu)
    ba_b2_lu = balanced_accuracy(y_lp_lu, pred_b2_lp_lu)

    gap_a = predictive_gap(ba_p_hi, ba_p_lo)
    rec_b2_a = gap_recovery(ba_b2_lo, ba_p_lo, gap_a)
    rec_ctrl_a = gap_recovery(ba_c_lo, ba_p_lo, gap_a)
    did_a = utility_interaction_did(ba_b2_lo, ba_p_lo, ba_b2_lu, ba_p_lu)

    # Cue-flip consistency toy (10 pairs)
    orig_hi = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    flip_hi = [1, 0, 1, 0, 1, 0, 1, 0, 0, 1]  # 8/10 flipped -> 80%
    orig_lo = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    flip_lo = [0, 1, 0, 1, 0, 1, 0, 1, 0, 0]  # 9/10 unchanged -> 90%

    # Example B: Proposal Page 4 swap gain
    delta_page4 = paired_swap_gain_bce(0.30, 0.65, y_true=1)

    # Example C: Proposal Page 7 Mock-up (Figure 5)
    gap_p7 = predictive_gap(78.0, 70.0)
    rec_b2_p7 = gap_recovery(74.8, 70.0, gap_p7)
    rec_ctrl_p7 = gap_recovery(72.8, 70.0, gap_p7)
    margin_p7 = 74.8 - 72.8

    return {
        "example_a_toy20": {
            "ba_pred_high_high": ba_p_hi,
            "ba_pred_low_high": ba_p_lo,
            "ba_ctrl_low_high": ba_c_lo,
            "ba_b2_low_high": ba_b2_lo,
            "ba_pred_low_low": ba_p_lu,
            "ba_b2_low_low": ba_b2_lu,
            "gap_G": gap_a,
            "recovery_b2_pct": rec_b2_a,
            "recovery_ctrl_pct": rec_ctrl_a,
            "b2_minus_ctrl": ba_b2_lo - ba_c_lo,
            "utility_did": did_a,
            "cue_flip_high_util_pct": cue_flip_consistency(orig_hi, flip_hi, "high"),
            "cue_flip_low_util_pct": cue_flip_consistency(orig_lo, flip_lo, "low"),
            "imbalanced_raw_acc_pct": raw_acc_imb,
            "imbalanced_balanced_acc_pct": ba_imb,
        },
        "example_b_page4": {
            "prob_p": 0.30,
            "prob_r": 0.65,
            "y": 1,
            "delta_i": delta_page4,
            "expected_log_ratio": math.log(0.65 / 0.30),
        },
        "example_c_page7_mockup": {
            "gap_G": gap_p7,
            "recovery_b2_pct": rec_b2_p7,
            "recovery_ctrl_pct": rec_ctrl_p7,
            "b2_minus_ctrl": margin_p7,
        },
    }


# ---------------------------------------------------------------------------
# 3. Paired Scene-Level Bootstrap on CPU (Joint across Seeds 17 & 43)
# ---------------------------------------------------------------------------


def generate_toy_bootstrap_records(
    n_scenes: int = 300,
    seed: int = 2027,
    scenario: str = "go",
) -> Dict[int, Dict[str, Dict[str, np.ndarray]]]:
    """Generate synthetic scene-aligned predictions across confirmatory training seeds 17 and 43.

    Supports scenarios: 'go', 'pivot', 'inconclusive', 'no_go'.
    Structure per seed s in {17, 43}:
      records[s] = {
        'scene_ids': np.ndarray(n_scenes),
        'y_hi': np.ndarray(n_scenes),   # high-utility label b
        'y_lo': np.ndarray(n_scenes),   # low-utility label c
        'pred_hp_hu': ...,              # predictive-only on (high_pred, high_util)
        'pred_lp_hu': ...,              # predictive-only on (low_pred, high_util)
        'ctrl_lp_hu': ...,              # strongest control on (low_pred, high_util)
        'b2_lp_hu': ...,                # B2 on (low_pred, high_util)
        'pred_lp_lu': ...,              # predictive-only on (low_pred, low_util)
        'b2_lp_lu': ...,                # B2 on (low_pred, low_util)
      }
    """
    rng = np.random.default_rng(seed)
    scene_ids = np.array([f"scene_{i:04d}" for i in range(n_scenes)])
    # Scene-level difficulty factor induces realistic positive correlation across methods & seeds
    scene_easy = rng.normal(0.0, 1.0, size=n_scenes)

    # Scenario target accuracies (BA approx)
    params = {
        "go": {"p_hi": 0.80, "p_lo": 0.50, "c_lo": 0.65, "b2_lo": 0.76, "p_lu": 0.94, "b2_lu": 0.94},
        "pivot": {"p_hi": 0.80, "p_lo": 0.50, "c_lo": 0.80, "b2_lo": 0.72, "p_lu": 0.94, "b2_lu": 0.94},
        "inconclusive": {"p_hi": 0.76, "p_lo": 0.50, "c_lo": 0.64, "b2_lo": 0.66, "p_lu": 0.92, "b2_lu": 0.92},
        "no_go": {"p_hi": 0.53, "p_lo": 0.50, "c_lo": 0.52, "b2_lo": 0.52, "p_lu": 0.92, "b2_lu": 0.92},
    }[scenario]

    y_hi = np.array([i % 2 for i in range(n_scenes)], dtype=np.int64)
    y_lo = np.array([(i // 2) % 2 for i in range(n_scenes)], dtype=np.int64)

    def _norm_ppf(p: float) -> float:
        lo, hi = -6.0, 6.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _draw_preds(y_true: np.ndarray, target_acc: float, train_seed_rng: np.random.Generator, shared_corr: np.ndarray) -> np.ndarray:
        # Calibrate logit threshold so mean correctness ~= target_acc while sharing scene_easy correlation
        # P(correct) = P(z_score > 0), z_score = shift + 0.85 * scene_easy + noise
        sigma = math.sqrt(0.85 ** 2 + 0.5 ** 2)
        t = min(max(target_acc, 0.01), 0.99)
        z_q = _norm_ppf(t)
        shift = z_q * sigma
        score = shift + 0.85 * shared_corr + train_seed_rng.normal(0.0, 0.5, size=len(y_true))
        correct = score > 0.0
        return np.where(correct, y_true, 1 - y_true)

    out: Dict[int, Dict[str, np.ndarray]] = {}
    for train_seed in (17, 43):
        srng = np.random.default_rng(seed + train_seed * 101)
        # In inconclusive scenario, inject higher noise & smaller n effect by weakening correlation/shift
        out[train_seed] = {
            "scene_ids": scene_ids,
            "y_hi": y_hi,
            "y_lo": y_lo,
            "pred_hp_hu": _draw_preds(y_hi, params["p_hi"], srng, scene_easy),
            "pred_lp_hu": _draw_preds(y_hi, params["p_lo"], srng, scene_easy),
            "ctrl_lp_hu": _draw_preds(y_hi, params["c_lo"], srng, scene_easy),
            "b2_lp_hu": _draw_preds(y_hi, params["b2_lo"], srng, scene_easy),
            "pred_lp_lu": _draw_preds(y_lo, params["p_lu"], srng, scene_easy),
            "b2_lp_lu": _draw_preds(y_lo, params["b2_lu"], srng, scene_easy),
        }
    return out


def _ba_fast(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = ~pos
    tpr = float(np.mean(y_pred[pos] == 1)) if np.any(pos) else 0.5
    tnr = float(np.mean(y_pred[neg] == 0)) if np.any(neg) else 0.5
    return 50.0 * (tpr + tnr)


def _compute_seed_metrics(rec: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, float]:
    y_hi = rec["y_hi"][idx]
    y_lo = rec["y_lo"][idx]

    ba_p_hi = _ba_fast(y_hi, rec["pred_hp_hu"][idx])
    ba_p_lo = _ba_fast(y_hi, rec["pred_lp_hu"][idx])
    ba_c_lo = _ba_fast(y_hi, rec["ctrl_lp_hu"][idx])
    ba_b2_lo = _ba_fast(y_hi, rec["b2_lp_hu"][idx])
    ba_p_lu = _ba_fast(y_lo, rec["pred_lp_lu"][idx])
    ba_b2_lu = _ba_fast(y_lo, rec["b2_lp_lu"][idx])

    g = ba_p_hi - ba_p_lo
    rec_pct = 100.0 * (ba_b2_lo - ba_p_lo) / g if g > 0.0 else 0.0
    margin = ba_b2_lo - ba_c_lo
    low_drop = ba_p_lu - ba_b2_lu
    did = (ba_b2_lo - ba_p_lo) - (ba_b2_lu - ba_p_lu)
    return {
        "ba_pred_high": ba_p_hi,
        "ba_pred_low": ba_p_lo,
        "ba_ctrl_low": ba_c_lo,
        "ba_b2_low": ba_b2_lo,
        "ba_pred_low_util": ba_p_lu,
        "ba_b2_low_util": ba_b2_lu,
        "gap": g,
        "recovery_pct": rec_pct,
        "b2_minus_ctrl": margin,
        "low_util_drop": low_drop,
        "utility_did": did,
    }


def _summarize_samples(point: float, samples: np.ndarray) -> Dict[str, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {
        "point": round(float(point), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "ci_width": round(float(hi - lo), 4),
        "std": round(float(np.std(samples, ddof=1)), 4),
    }


def paired_scene_bootstrap(
    records_by_seed: Dict[int, Dict[str, np.ndarray]],
    n_resamples: int = 2000,
    seed: int = 17,
) -> Dict[str, Any]:
    """Paired bootstrap by scene_id jointly across confirmatory seeds 17 and 43."""
    if 17 not in records_by_seed or 43 not in records_by_seed:
        raise ValueError("records_by_seed must include confirmatory seeds 17 and 43.")
    if not np.array_equal(records_by_seed[17]["scene_ids"], records_by_seed[43]["scene_ids"]):
        raise ValueError("scene_ids must be aligned between seed 17 and seed 43 for paired resampling.")

    n_scenes = len(records_by_seed[17]["scene_ids"])
    full_idx = np.arange(n_scenes)

    pt_17 = _compute_seed_metrics(records_by_seed[17], full_idx)
    pt_43 = _compute_seed_metrics(records_by_seed[43], full_idx)
    pt_pooled = {
        k: 0.5 * (pt_17[k] + pt_43[k])
        for k in pt_17
    }

    rng = np.random.default_rng(seed)
    keys = ["gap", "recovery_pct", "b2_minus_ctrl", "low_util_drop", "utility_did"]
    samples_17 = {k: np.empty(n_resamples, dtype=np.float64) for k in keys}
    samples_43 = {k: np.empty(n_resamples, dtype=np.float64) for k in keys}
    samples_pooled = {k: np.empty(n_resamples, dtype=np.float64) for k in keys}

    for b in range(n_resamples):
        # Resample the SAME scene indices for all methods and both training seeds
        idx = rng.integers(0, n_scenes, size=n_scenes)
        m17 = _compute_seed_metrics(records_by_seed[17], idx)
        m43 = _compute_seed_metrics(records_by_seed[43], idx)
        for k in keys:
            samples_17[k][b] = m17[k]
            samples_43[k][b] = m43[k]
            samples_pooled[k][b] = 0.5 * (m17[k] + m43[k])

    return {
        "n_scenes": n_scenes,
        "n_resamples": n_resamples,
        "seed_17": {k: _summarize_samples(pt_17[k], samples_17[k]) for k in keys},
        "seed_43": {k: _summarize_samples(pt_43[k], samples_43[k]) for k in keys},
        "pooled": {k: _summarize_samples(pt_pooled[k], samples_pooled[k]) for k in keys},
        "point_cells": {
            "seed_17": {k: round(pt_17[k], 4) for k in ["ba_pred_high", "ba_pred_low", "ba_ctrl_low", "ba_b2_low", "ba_pred_low_util", "ba_b2_low_util"]},
            "seed_43": {k: round(pt_43[k], 4) for k in ["ba_pred_high", "ba_pred_low", "ba_ctrl_low", "ba_b2_low", "ba_pred_low_util", "ba_b2_low_util"]},
            "pooled": {k: round(pt_pooled[k], 4) for k in ["ba_pred_high", "ba_pred_low", "ba_ctrl_low", "ba_b2_low", "ba_pred_low_util", "ba_b2_low_util"]},
        },
    }


def compare_paired_vs_unpaired_bootstrap(
    records_by_seed: Dict[int, Dict[str, np.ndarray]],
    n_resamples: int = 2000,
    seed: int = 17,
) -> Dict[str, Any]:
    """Contrast paired scene resampling vs independent method/seed resampling on pooled B2 - control."""
    paired = paired_scene_bootstrap(records_by_seed, n_resamples=n_resamples, seed=seed)

    n_scenes = len(records_by_seed[17]["scene_ids"])
    rng = np.random.default_rng(seed + 99)
    unpaired_margins = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx_b2_17 = rng.integers(0, n_scenes, size=n_scenes)
        idx_ct_17 = rng.integers(0, n_scenes, size=n_scenes)
        idx_b2_43 = rng.integers(0, n_scenes, size=n_scenes)
        idx_ct_43 = rng.integers(0, n_scenes, size=n_scenes)

        ba_b2_17 = _ba_fast(records_by_seed[17]["y_hi"][idx_b2_17], records_by_seed[17]["b2_lp_hu"][idx_b2_17])
        ba_ct_17 = _ba_fast(records_by_seed[17]["y_hi"][idx_ct_17], records_by_seed[17]["ctrl_lp_hu"][idx_ct_17])
        ba_b2_43 = _ba_fast(records_by_seed[43]["y_hi"][idx_b2_43], records_by_seed[43]["b2_lp_hu"][idx_b2_43])
        ba_ct_43 = _ba_fast(records_by_seed[43]["y_hi"][idx_ct_43], records_by_seed[43]["ctrl_lp_hu"][idx_ct_43])
        unpaired_margins[b] = 0.5 * ((ba_b2_17 - ba_ct_17) + (ba_b2_43 - ba_ct_43))

    pt = paired["pooled"]["b2_minus_ctrl"]["point"]
    unpaired_summary = _summarize_samples(pt, unpaired_margins)
    return {
        "paired_b2_minus_ctrl": paired["pooled"]["b2_minus_ctrl"],
        "unpaired_b2_minus_ctrl": unpaired_summary,
        "width_reduction_pct": round(
            100.0 * (1.0 - paired["pooled"]["b2_minus_ctrl"]["ci_width"] / unpaired_summary["ci_width"]),
            2,
        ),
    }


# ---------------------------------------------------------------------------
# 4. Automated GO / PIVOT / INCONCLUSIVE / NO-GO Evaluator (Page 7 & Sheet)
# ---------------------------------------------------------------------------


def evaluate_go_no_go(
    bootstrap_summary: Dict[str, Any],
    payload_audit_passed: bool = True,
    oracle_headroom_present: bool = True,
    sanity_checks_passed: bool = True,
) -> Dict[str, Any]:
    """Evaluate Proposal B2 Page 7 decision criteria across confirmatory seeds 17 and 43."""
    s17 = bootstrap_summary["seed_17"]
    s43 = bootstrap_summary["seed_43"]
    pooled = bootstrap_summary["pooled"]

    gap_ok = (s17["gap"]["point"] >= 5.0) and (s43["gap"]["point"] >= 5.0)
    recovery_ok = (s17["recovery_pct"]["point"] >= 30.0) and (s43["recovery_pct"]["point"] >= 30.0)
    margin_ok = (s17["b2_minus_ctrl"]["point"] >= 1.0) and (s43["b2_minus_ctrl"]["point"] >= 1.0)
    pooled_ci_ok = pooled["b2_minus_ctrl"]["ci_low"] > 0.0
    low_util_ok = (s17["low_util_drop"]["point"] <= 1.0) and (s43["low_util_drop"]["point"] <= 1.0)

    checks = {
        "sanity_checks_passed": sanity_checks_passed,
        "oracle_headroom_present": oracle_headroom_present,
        "predictive_gap_ge_5_both_seeds": gap_ok,
        "gap_recovery_ge_30_both_seeds": recovery_ok,
        "b2_beats_control_ge_1_both_seeds": margin_ok,
        "pooled_95_ci_lower_gt_0": pooled_ci_ok,
        "low_util_drop_le_1_both_seeds": low_util_ok,
        "payload_audit_passed": payload_audit_passed,
    }

    if not sanity_checks_passed or not oracle_headroom_present or not gap_ok:
        verdict = "NO-GO"
        reason = "Sanity checks failed, oracle headroom vanished, or predictive gap G < 5 pts."
    elif not payload_audit_passed:
        verdict = "PIVOT"
        reason = "Payload audit failed (bitmap leakage suspected): must hide type bit and re-audit before claiming B2."
    elif pooled["b2_minus_ctrl"]["ci_high"] < 0.0:
        verdict = "PIVOT"
        reason = "Predictive gap exists, but strongest matched control decisively outperforms B2 (pooled 95% CI < 0)."
    elif not pooled_ci_ok:
        verdict = "INCONCLUSIVE"
        reason = "Pooled paired 95% CI of (B2 - strongest control) crosses 0; cannot distinguish methods reliably."
    elif not recovery_ok or not margin_ok or not low_util_ok:
        verdict = "PIVOT"
        reason = "Predictive gap exists, but B2 did not clear >=30% recovery, >=1 pt over strongest control, or low-utility guardrail."
    else:
        verdict = "GO"
        reason = "All GO criteria met across both confirmatory seeds (17, 43) and payload audit."

    return {
        "verdict": verdict,
        "reason": reason,
        "checks": checks,
        "metrics_snapshot": {
            "gap_seed17": s17["gap"]["point"],
            "gap_seed43": s43["gap"]["point"],
            "recovery_seed17": s17["recovery_pct"]["point"],
            "recovery_seed43": s43["recovery_pct"]["point"],
            "margin_seed17": s17["b2_minus_ctrl"]["point"],
            "margin_seed43": s43["b2_minus_ctrl"]["point"],
            "pooled_margin_ci": [pooled["b2_minus_ctrl"]["ci_low"], pooled["b2_minus_ctrl"]["ci_high"]],
            "low_util_drop_max": max(s17["low_util_drop"]["point"], s43["low_util_drop"]["point"]),
        },
    }


if __name__ == "__main__":
    hw = run_hand_worked_metrics_verification()
    print("Hand-worked verification:")
    print("  Example A (20-scene toy):", hw["example_a_toy20"])
    print("  Example B (Page 4 Delta):", hw["example_b_page4"])
    print("  Example C (Page 7 mockup):", hw["example_c_page7_mockup"])

    for scen in ("go", "pivot", "inconclusive", "no_go"):
        recs = generate_toy_bootstrap_records(n_scenes=300, seed=2027, scenario=scen)
        boot = paired_scene_bootstrap(recs, n_resamples=1000, seed=17)
        ev = evaluate_go_no_go(boot)
        print(f"Scenario={scen:<12} -> Verdict={ev['verdict']:<12} | pooled CI={ev['metrics_snapshot']['pooled_margin_ci']}")
