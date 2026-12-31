"""Task 20 (Ngày 11–12 · Chạy 2 seed 17 & 43 trên held-out test): Confirmatory evaluation & GO/NO-GO.

Reuses:
  - `verify_protocol_lock` from `b2_pilot.protocol_lock` (requires untampered SHA-256 lock from Task 19)
  - `paired_scene_bootstrap` & `evaluate_go_no_go` from `b2_foundations.task3_metrics_and_bootstrap`
  - All 9 methods + Payload Audit (`bitmap_only`, `permuted_residual`, `exact_k`, `hide_type_bit`)
    from `b2_pilot.learned_controls`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from b2_foundations.task3_metrics_and_bootstrap import (
    _ba_fast,
    _summarize_samples,
    evaluate_go_no_go,
)
from b2_pilot.io_contracts import (
    PilotSplitData,
    align_split_dataset,
    assert_zero_scene_overlap,
    compute_cross_fitted_deltas,
    load_manifest_rows,
    load_split_features,
    load_swap_delta_table,
    make_pilot_block3_synthetic_bundle,
)
from b2_pilot.learned_controls import (
    ALL_METHOD_NAMES,
    DeltaAllocatedMethod,
    PilotTrainConfig,
    PredictionOutput,
    evaluate_four_cells,
    train_all_nine_methods,
)
from b2_pilot.protocol_lock import run_dev_protocol_lock, verify_protocol_lock


def _build_scene_aligned_records(
    test_data: PilotSplitData,
    pred_out: PredictionOutput,
    ctrl_out: PredictionOutput,
    b2_out: PredictionOutput,
) -> Dict[str, np.ndarray]:
    """Align `(high/low pred) × (high/low util)` predictions & separate labels by `scene_id`."""
    y_np = test_data.y.cpu().numpy().astype(np.int64)
    idx_map: Dict[Tuple[str, str, str], int] = {}
    for i, (sid, pr, ut) in enumerate(zip(test_data.scene_id, test_data.predictability, test_data.utility)):
        idx_map[(sid, pr, ut)] = i

    scenes = sorted(set(test_data.scene_id))
    complete_scenes = [
        s for s in scenes
        if all((s, pr, ut) in idx_map for pr in ("high", "low") for ut in ("high", "low"))
    ]
    if not complete_scenes:
        raise ValueError("No complete 4-cell scenes found in test_data for paired scene bootstrap.")

    i_hh = np.array([idx_map[(s, "high", "high")] for s in complete_scenes], dtype=np.int64)
    i_lh = np.array([idx_map[(s, "low", "high")] for s in complete_scenes], dtype=np.int64)
    i_ll = np.array([idx_map[(s, "low", "low")] for s in complete_scenes], dtype=np.int64)

    return {
        "scene_ids": np.array(complete_scenes),
        "y_hp_hu": y_np[i_hh],
        "y_lp_hu": y_np[i_lh],
        "y_lp_lu": y_np[i_ll],
        "pred_hp_hu": pred_out.preds[i_hh],
        "pred_lp_hu": pred_out.preds[i_lh],
        "ctrl_lp_hu": ctrl_out.preds[i_lh],
        "b2_lp_hu": b2_out.preds[i_lh],
        "pred_lp_lu": pred_out.preds[i_ll],
        "b2_lp_lu": b2_out.preds[i_ll],
    }


def _compute_seed_metrics_4cell(rec: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, float]:
    ba_p_hi = _ba_fast(rec["y_hp_hu"][idx], rec["pred_hp_hu"][idx])
    ba_p_lo = _ba_fast(rec["y_lp_hu"][idx], rec["pred_lp_hu"][idx])
    ba_c_lo = _ba_fast(rec["y_lp_hu"][idx], rec["ctrl_lp_hu"][idx])
    ba_b2_lo = _ba_fast(rec["y_lp_hu"][idx], rec["b2_lp_hu"][idx])
    ba_p_lu = _ba_fast(rec["y_lp_lu"][idx], rec["pred_lp_lu"][idx])
    ba_b2_lu = _ba_fast(rec["y_lp_lu"][idx], rec["b2_lp_lu"][idx])
    g = ba_p_hi - ba_p_lo
    return {
        "ba_pred_high": ba_p_hi,
        "ba_pred_low": ba_p_lo,
        "ba_ctrl_low": ba_c_lo,
        "ba_b2_low": ba_b2_lo,
        "ba_pred_low_util": ba_p_lu,
        "ba_b2_low_util": ba_b2_lu,
        "gap": g,
        "recovery_pct": 100.0 * (ba_b2_lo - ba_p_lo) / g if g > 0.0 else 0.0,
        "b2_minus_ctrl": ba_b2_lo - ba_c_lo,
        "low_util_drop": ba_p_lu - ba_b2_lu,
        "utility_did": (ba_b2_lo - ba_p_lo) - (ba_b2_lu - ba_p_lu),
    }


def _paired_scene_bootstrap_4cell(
    records_by_seed: Dict[int, Dict[str, np.ndarray]],
    n_resamples: int = 2000,
    seed: int = 17,
) -> Dict[str, Any]:
    """Paired scene bootstrap supporting distinct `b_high` (`y_hp_hu`) vs `b_low` (`y_lp_hu`) labels."""
    n_scenes = len(records_by_seed[17]["scene_ids"])
    full_idx = np.arange(n_scenes)
    pt_17 = _compute_seed_metrics_4cell(records_by_seed[17], full_idx)
    pt_43 = _compute_seed_metrics_4cell(records_by_seed[43], full_idx)
    pt_pooled = {k: 0.5 * (pt_17[k] + pt_43[k]) for k in pt_17}

    rng = np.random.default_rng(seed)
    keys = ["gap", "recovery_pct", "b2_minus_ctrl", "low_util_drop", "utility_did"]
    s17 = {k: np.empty(n_resamples, dtype=np.float64) for k in keys}
    s43 = {k: np.empty(n_resamples, dtype=np.float64) for k in keys}
    sp = {k: np.empty(n_resamples, dtype=np.float64) for k in keys}
    for b in range(n_resamples):
        idx = rng.integers(0, n_scenes, size=n_scenes)
        m17 = _compute_seed_metrics_4cell(records_by_seed[17], idx)
        m43 = _compute_seed_metrics_4cell(records_by_seed[43], idx)
        for k in keys:
            s17[k][b] = m17[k]
            s43[k][b] = m43[k]
            sp[k][b] = 0.5 * (m17[k] + m43[k])

    return {
        "n_scenes": n_scenes,
        "n_resamples": n_resamples,
        "seed_17": {k: _summarize_samples(pt_17[k], s17[k]) for k in keys},
        "seed_43": {k: _summarize_samples(pt_43[k], s43[k]) for k in keys},
        "pooled": {k: _summarize_samples(pt_pooled[k], sp[k]) for k in keys},
        "point_cells": {
            "seed_17": {k: round(pt_17[k], 4) for k in ["ba_pred_high", "ba_pred_low", "ba_ctrl_low", "ba_b2_low", "ba_pred_low_util", "ba_b2_low_util"]},
            "seed_43": {k: round(pt_43[k], 4) for k in ["ba_pred_high", "ba_pred_low", "ba_ctrl_low", "ba_b2_low", "ba_pred_low_util", "ba_b2_low_util"]},
            "pooled": {k: round(pt_pooled[k], 4) for k in ["ba_pred_high", "ba_pred_low", "ba_ctrl_low", "ba_b2_low", "ba_pred_low_util", "ba_b2_low_util"]},
        },
    }


def _cfg_from_lock(lock: Dict[str, Any]) -> PilotTrainConfig:
    c = dict(lock["config"])
    c["exact_k"] = lock.get("b2_variant") == "exact_k"
    return PilotTrainConfig(**c)


def _eval_subset_ba(data: PilotSplitData, out: PredictionOutput, pred_v: str, util_v: str) -> float:
    y_np = data.y.cpu().numpy().astype(np.int64)
    m = (np.asarray(data.predictability) == pred_v) & (np.asarray(data.utility) == util_v)
    return round(float(_ba_fast(y_np[m], out.preds[m])), 4) if np.any(m) else float("nan")


def render_heldout_summary_markdown(results: Dict[str, Any]) -> str:
    ev = results["go_no_go"]
    boot = results["bootstrap"]
    pa = results["payload_audit"]
    strongest = results["strongest_matched_control"]

    lines = [
        f"# Task 20 · Kết quả Held-Out Test (Seeds 17 & 43) — Verdict: `{ev['verdict']}`",
        "",
        f"- **Strongest Matched Control (locked trên `dev`):** `{strongest}`",
        f"- **B2 Variant:** `{results['b2_variant']}` | **Byte Budget:** `{results['byte_budget_per_clip']:,} B/clip`",
        f"- **Protocol Lock SHA-256:** `{results['lock_sha256'][:16]}...`",
        f"- **Lý do quyết định:** {ev['reason']}",
        "",
        "## 1. Bảng 9 phương pháp trên Held-Out Test (Trung bình seeds `17 & 43`)",
        "",
        "| Phương pháp | HiP/HiU | **LoP/HiU (Mục tiêu)** | HiP/LoU | LoP/LoU (Guardrail) | Gap `G` | Mean `K` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in results["mean_test_table"].items():
        tag = " ★" if name == strongest else (" ►" if name == "B2 Paired-Swap" else "")
        lines.append(
            f"| `{name}`{tag} | `{m['HiP_HiU']:.2f}` | **`{m['LoP_HiU']:.2f}`** | "
            f"`{m['HiP_LoU']:.2f}` | `{m['LoP_LoU']:.2f}` | `{m['gap_G']:+.2f}` | `{m['mean_active_k']:.2f}` |"
        )

    pm = boot["pooled"]["b2_minus_ctrl"]
    pg = boot["pooled"]["gap"]
    pr = boot["pooled"]["recovery_pct"]
    pl = boot["pooled"]["low_util_drop"]
    lines += [
        "",
        f"## 2. Paired Scene Bootstrap (`B = {boot['n_resamples']:,}`, `{boot['n_scenes']}` scenes)",
        "",
        f"- **`Predictive Gap G` (pooled):** `{pg['point']:+.2f}` (`95% CI [{pg['ci_low']:+.2f}, {pg['ci_high']:+.2f}]`)",
        f"- **`Gap Recovery B2` (pooled):** `{pr['point']:.1f}%` (`95% CI [{pr['ci_low']:.1f}%, {pr['ci_high']:.1f}%]`)",
        f"- **`B2 − {strongest}` (pooled):** **`{pm['point']:+.2f}`** (`95% CI [{pm['ci_low']:+.2f}, {pm['ci_high']:+.2f}]`)",
        f"- **`Low-Utility Drop` (pooled):** `{pl['point']:+.2f}` (ngưỡng `≤ +1.0`)",
        "",
        "## 3. Payload Audit (`LoP/HiU` trên Test)",
        "",
        f"- `B2 normal`: **`{pa['b2_normal']:.2f}`**",
        f"- `B2 exact-K`: `{pa['b2_exact_k']:.2f}`",
        f"- `B2 bitmap-only (r=0)`: `{pa['bitmap_only']:.2f}` (drop `{pa['drop_bitmap_only']:+.2f}` pts)",
        f"- `B2 permuted residual`: `{pa['permuted_residual']:.2f}` (drop `{pa['drop_permuted']:+.2f}` pts)",
        f"- `B2 hide type-bit`: `{pa['hide_type_bit']:.2f}`",
        f"- **Payload Audit Passed:** **`{pa['passed']}`**",
        "",
    ]
    return "\n".join(lines)


def run_heldout_confirmatory_eval(
    lock_or_path: Union[str, Path, Dict[str, Any]],
    train_data: PilotSplitData,
    dev_data: PilotSplitData,
    test_data: PilotSplitData,
    seeds: Tuple[int, int] = (17, 43),
    n_bootstrap: int = 2000,
    delta_res: Optional[Dict[str, torch.Tensor]] = None,
    delta_raw: Optional[Dict[str, torch.Tensor]] = None,
    out_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Execute locked confirmatory evaluation across seeds `(17, 43)` with Payload Audit & GO/NO-GO."""
    lock = verify_protocol_lock(lock_or_path)
    if tuple(seeds) != (17, 43):
        raise ValueError(f"Confirmatory seeds must be (17, 43), got {seeds}")
    assert_zero_scene_overlap(train_data, dev_data, test_data)
    if test_data.split != "test":
        raise ValueError(f"Expected test_data.split == 'test', got {test_data.split!r}")

    cfg = _cfg_from_lock(lock)
    strongest = str(lock["strongest_matched_control"])
    device_str = "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)

    per_seed_tables: Dict[str, Dict[str, Dict[str, float]]] = {}
    records_by_seed: Dict[int, Dict[str, np.ndarray]] = {}
    audit_acc: Dict[str, List[float]] = {
        "b2_normal": [],
        "b2_exact_k": [],
        "bitmap_only": [],
        "permuted_residual": [],
        "hide_type_bit": [],
        "pred_only": [],
    }

    for sd in seeds:
        d_res = delta_res if delta_res is not None else compute_cross_fitted_deltas(
            train_data, dev_data, target_mode="residual", k_max=cfg.k_max, calibrate=True, seed=sd, device=device_str
        )
        d_raw = delta_raw if delta_raw is not None else compute_cross_fitted_deltas(
            train_data, dev_data, target_mode="raw", k_max=cfg.k_max, calibrate=True, seed=sd, device=device_str
        )
        models = train_all_nine_methods(train_data, dev_data, d_res, d_raw, cfg, seed=sd)
        outputs = {name: mdl.predict(test_data, audit_mode="normal", seed=sd) for name, mdl in models.items()}

        per_seed_tables[str(sd)] = {name: evaluate_four_cells(test_data, out) for name, out in outputs.items()}
        records_by_seed[sd] = _build_scene_aligned_records(
            test_data, outputs["Predictive-only"], outputs[strongest], outputs["B2 Paired-Swap"]
        )

        b2_mdl = models["B2 Paired-Swap"]
        audit_acc["b2_normal"].append(_eval_subset_ba(test_data, outputs["B2 Paired-Swap"], "low", "high"))
        audit_acc["pred_only"].append(_eval_subset_ba(test_data, outputs["Predictive-only"], "low", "high"))
        audit_acc["bitmap_only"].append(
            _eval_subset_ba(test_data, b2_mdl.predict(test_data, audit_mode="bitmap_only", seed=sd), "low", "high")
        )
        audit_acc["permuted_residual"].append(
            _eval_subset_ba(test_data, b2_mdl.predict(test_data, audit_mode="permuted_residual", seed=sd), "low", "high")
        )
        audit_acc["hide_type_bit"].append(
            _eval_subset_ba(test_data, b2_mdl.predict(test_data, audit_mode="hide_type_bit", seed=sd), "low", "high")
        )

        cfg_ex = replace(cfg, exact_k=True)
        b2_ex = DeltaAllocatedMethod("B2 Paired-Swap (exact-K)", cfg_ex, use_raw=False).fit(
            train_data, dev_data, d_res, seed=sd
        )
        audit_acc["b2_exact_k"].append(_eval_subset_ba(test_data, b2_ex.predict(test_data, seed=sd), "low", "high"))

    # Average 9-method table across confirmatory seeds
    mean_table: Dict[str, Dict[str, float]] = {}
    for name in ALL_METHOD_NAMES:
        keys = ("HiP_HiU", "LoP_HiU", "HiP_LoU", "LoP_LoU", "gap_G", "mean_active_k", "mean_k_hiu", "mean_k_lou", "byte_budget")
        mean_table[name] = {
            k: round(float(np.mean([per_seed_tables[str(sd)][name].get(k, 0.0) for sd in seeds])), 4) for k in keys
        }

    pa_b2 = float(np.mean(audit_acc["b2_normal"]))
    pa_bm = float(np.mean(audit_acc["bitmap_only"]))
    pa_pm = float(np.mean(audit_acc["permuted_residual"]))
    pa_ex = float(np.mean(audit_acc["b2_exact_k"]))
    pa_ht = float(np.mean(audit_acc["hide_type_bit"]))
    pa_pr = float(np.mean(audit_acc["pred_only"]))

    # Payload is clean if zeroing or permuting r destroys at least 5 pts (or drops near predictive-only)
    gain_over_pred = pa_b2 - pa_pr
    if gain_over_pred >= 5.0:
        payload_clean = (pa_b2 - pa_bm >= 5.0) and (pa_b2 - pa_pm >= 5.0)
    else:
        payload_clean = True

    payload_audit = {
        "b2_normal": round(pa_b2, 4),
        "b2_exact_k": round(pa_ex, 4),
        "bitmap_only": round(pa_bm, 4),
        "permuted_residual": round(pa_pm, 4),
        "hide_type_bit": round(pa_ht, 4),
        "drop_bitmap_only": round(pa_b2 - pa_bm, 4),
        "drop_permuted": round(pa_b2 - pa_pm, 4),
        "passed": bool(payload_clean),
    }

    bootstrap = _paired_scene_bootstrap_4cell(records_by_seed, n_resamples=n_bootstrap, seed=17)
    oracle_headroom_present = (mean_table["Raw-only (all z)"]["LoP_HiU"] - mean_table["Predictive-only"]["LoP_HiU"]) >= 5.0
    verdict = evaluate_go_no_go(
        bootstrap_summary=bootstrap,
        payload_audit_passed=payload_audit["passed"],
        oracle_headroom_present=oracle_headroom_present,
        sanity_checks_passed=True,
    )

    results: Dict[str, Any] = {
        "schema_version": "b2_heldout_eval_v1",
        "lock_sha256": lock["lock_sha256"],
        "strongest_matched_control": strongest,
        "b2_variant": lock.get("b2_variant", "dynamic_k"),
        "byte_budget_per_clip": cfg.byte_budget_bytes(),
        "seeds": list(seeds),
        "per_seed_tables": per_seed_tables,
        "mean_test_table": mean_table,
        "bootstrap": bootstrap,
        "payload_audit": payload_audit,
        "go_no_go": verdict,
    }

    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "heldout_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (d / "heldout_summary.md").write_text(render_heldout_summary_markdown(results), encoding="utf-8")

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 20: Held-out confirmatory evaluation (seeds 17 & 43).")
    ap.add_argument("--lock", default=None, help="Path to Task 19 protocol_lock.json")
    ap.add_argument("--manifest", default=None, help="Path to split manifest JSON")
    ap.add_argument("--train-features", default=None, help="Path to Task 12 train features (.pt/.npz)")
    ap.add_argument("--dev-features", default=None, help="Path to Task 12 dev features (.pt/.npz)")
    ap.add_argument("--test-features", default=None, help="Path to Task 12 test features (.pt/.npz)")
    ap.add_argument("--delta-res", default=None, help="Optional Task 15 residual swap delta (.pt/.csv)")
    ap.add_argument("--delta-raw", default=None, help="Optional Task 15 raw swap delta (.pt/.csv)")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--out-dir", default="outputs/heldout_eval", help="Output directory")
    ap.add_argument("--toy", action="store_true", help="Run full ID 18 -> 19 -> 20 dry-run on Block 3 + 5 distractor toy bundle")
    args = ap.parse_args()

    if args.toy:
        bundle = make_pilot_block3_synthetic_bundle(n_train_scenes=120, n_dev_scenes=60, n_test_scenes=60)
        tr_d, dv_d, te_d = bundle["train"], bundle["dev"], bundle["test"]
        cfg = PilotTrainConfig(max_epochs=15, patience=4)
        lock = run_dev_protocol_lock(tr_d, dv_d, cfg=cfg, seed=17, manifest_sha256=bundle["manifest_sha256"])
        res = run_heldout_confirmatory_eval(
            lock, tr_d, dv_d, te_d, seeds=(17, 43), n_bootstrap=min(args.n_bootstrap, 1000), out_dir=args.out_dir
        )
    else:
        if not (args.lock and args.manifest and args.train_features and args.dev_features and args.test_features):
            raise SystemExit("Provide --lock, --manifest, --train-features, --dev-features, and --test-features (or pass --toy).")
        rows, _ = load_manifest_rows(args.manifest)
        tr_d = align_split_dataset(load_split_features(args.train_features), rows, "train")
        dv_d = align_split_dataset(load_split_features(args.dev_features), rows, "dev")
        te_d = align_split_dataset(load_split_features(args.test_features), rows, "test")
        d_res = load_swap_delta_table(args.delta_res, tr_d.row_id) if args.delta_res else None
        d_raw = load_swap_delta_table(args.delta_raw, tr_d.row_id) if args.delta_raw else None
        res = run_heldout_confirmatory_eval(
            args.lock, tr_d, dv_d, te_d, seeds=(17, 43), n_bootstrap=args.n_bootstrap,
            delta_res=d_res, delta_raw=d_raw, out_dir=args.out_dir,
        )

    print(render_heldout_summary_markdown(res))


if __name__ == "__main__":
    main()
