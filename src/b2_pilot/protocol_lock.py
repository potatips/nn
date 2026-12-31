"""Task 19 (Ngày 10 · Khóa protocol trên dev): Select strongest matched control & lock SHA-256 config.

Enforces strict anti-leakage guarantees:
  - Accepts ONLY `split == 'train'` and `split == 'dev'`; explicitly rejects `'test'`.
  - Verifies zero `scene_id` overlap between `train` and `dev`.
  - Evaluates all 9 methods (including both `B2 dynamic-K` and `B2 exact-K`) on `dev`.
  - Picks `strongest_matched_control` among the 6 matched controls by max `dev` `LoP/HiU` BA
    (tie-breaker: highest `LoP/LoU`, then deterministic priority preferring decisive learned controls).
  - Writes an immutable JSON lockfile protected by canonical SHA-256 (`lock_sha256`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch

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
    MATCHED_CONTROL_NAMES,
    DeltaAllocatedMethod,
    PilotTrainConfig,
    evaluate_four_cells,
    sweep_b2_score_threshold,
    train_all_nine_methods,
)


_CONTROL_TIE_PRIORITY: Dict[str, int] = {
    "Task-only selector": 6,
    "Learned raw repl.": 5,
    "Learned bottleneck": 4,
    "Residual-norm Top-K": 3,
    "Fixed Top-K": 2,
    "Random Top-K": 1,
}


def compute_lock_sha256(lock_body: Dict[str, Any]) -> str:
    payload = {k: v for k, v in lock_body.items() if k != "lock_sha256"}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_protocol_lock(lock_or_path: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load and cryptographically verify `lock_sha256` before opening held-out test."""
    if isinstance(lock_or_path, dict):
        lock = lock_or_path
    else:
        lock = json.loads(Path(lock_or_path).read_text(encoding="utf-8"))
    if "lock_sha256" not in lock:
        raise ValueError("Protocol lock missing 'lock_sha256'.")
    expected = compute_lock_sha256(lock)
    if lock["lock_sha256"] != expected:
        raise ValueError(f"Protocol lock tampered: expected sha256 {expected}, got {lock['lock_sha256']}")
    if lock.get("strongest_matched_control") not in MATCHED_CONTROL_NAMES:
        raise ValueError(f"Invalid strongest_matched_control: {lock.get('strongest_matched_control')}")
    return lock


def run_dev_protocol_lock(
    train_data: PilotSplitData,
    dev_data: PilotSplitData,
    cfg: PilotTrainConfig = PilotTrainConfig(),
    seed: int = 17,
    delta_res: Optional[Dict[str, torch.Tensor]] = None,
    delta_raw: Optional[Dict[str, torch.Tensor]] = None,
    manifest_sha256: str = "",
    out_path: Optional[Union[str, Path]] = None,
    threshold_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Evaluate all 9 methods on `dev`, lock strongest matched control & config, optionally save JSON."""
    if train_data.split != "train" or dev_data.split != "dev":
        raise ValueError(
            f"Protocol lock strictly requires ('train', 'dev'), got ({train_data.split!r}, {dev_data.split!r}). "
            "Held-out 'test' is forbidden at Task 19!"
        )
    assert_zero_scene_overlap(train_data, dev_data)

    device_str = "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)
    if delta_res is None:
        delta_res = compute_cross_fitted_deltas(
            train_data, dev_data, target_mode="residual", k_max=cfg.k_max, calibrate=True, seed=seed, device=device_str
        )
    if delta_raw is None:
        delta_raw = compute_cross_fitted_deltas(
            train_data, dev_data, target_mode="raw", k_max=cfg.k_max, calibrate=True, seed=seed, device=device_str
        )

    threshold_sweep: Optional[list] = None
    if threshold_grid:
        chosen_thr, threshold_sweep = sweep_b2_score_threshold(
            train_data, dev_data, delta_res, cfg, thresholds=threshold_grid, seed=seed
        )
        cfg = replace(cfg, score_threshold=chosen_thr)

    models = train_all_nine_methods(train_data, dev_data, delta_res, delta_raw, cfg, seed=seed)
    dev_metrics: Dict[str, Dict[str, float]] = {}
    for name, mdl in models.items():
        out = mdl.predict(dev_data, audit_mode="normal", seed=seed)
        dev_metrics[name] = evaluate_four_cells(dev_data, out)

    # Also evaluate B2 exact-K variant on dev
    cfg_exact = replace(cfg, exact_k=True)
    b2_exact = DeltaAllocatedMethod("B2 Paired-Swap (exact-K)", cfg_exact, use_raw=False).fit(
        train_data, dev_data, delta_res, seed=seed
    )
    out_exact = b2_exact.predict(dev_data, audit_mode="normal", seed=seed)
    dev_metrics["B2 Paired-Swap (exact-K)"] = evaluate_four_cells(dev_data, out_exact)

    strongest = max(
        MATCHED_CONTROL_NAMES,
        key=lambda n: (
            dev_metrics[n]["LoP_HiU"],
            dev_metrics[n]["LoP_LoU"],
            _CONTROL_TIE_PRIORITY.get(n, 0),
        ),
    )

    b2_dyn_score = dev_metrics["B2 Paired-Swap"]["LoP_HiU"]
    b2_ex_score = dev_metrics["B2 Paired-Swap (exact-K)"]["LoP_HiU"]
    b2_variant = "dynamic_k" if b2_dyn_score >= b2_ex_score else "exact_k"

    lock_body: Dict[str, Any] = {
        "schema_version": "b2_protocol_lock_v1",
        "dev_seed": int(seed),
        "confirmatory_seeds": [17, 43],
        "manifest_sha256": str(manifest_sha256),
        "locked_backbone": {
            "model_name": "vjepa2_1_vit_base_384",
            "checkpoint_key": "ema_encoder",
            "extract_block": 3,
            "renderer": "MinorityDistractorB2Renderer",
            "n_distractors": 5,
        },
        "byte_budget_per_clip": cfg.byte_budget_bytes(),
        "strongest_matched_control": strongest,
        "b2_variant": b2_variant,
        "score_threshold": float(cfg.score_threshold),
        "config": cfg.to_dict(),
        "dev_metrics_table": dev_metrics,
    }
    if threshold_sweep is not None:
        lock_body["threshold_sweep"] = threshold_sweep
    lock_body["lock_sha256"] = compute_lock_sha256(lock_body)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(lock_body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return lock_body


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 19: Lock strongest matched control & config on dev.")
    ap.add_argument("--manifest", default=None, help="Path to split manifest JSON")
    ap.add_argument("--train-features", default=None, help="Path to Task 12 train features (.pt/.npz)")
    ap.add_argument("--dev-features", default=None, help="Path to Task 12 dev features (.pt/.npz)")
    ap.add_argument("--delta-res", default=None, help="Optional Task 15 residual swap delta (.pt/.csv)")
    ap.add_argument("--delta-raw", default=None, help="Optional Task 15 raw swap delta (.pt/.csv)")
    ap.add_argument("--out", default="outputs/protocol_lock.json", help="Output lock JSON path")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--toy", action="store_true", help="Run fast self-check on Block 3 + 5 distractor toy bundle")
    args = ap.parse_args()

    cfg = PilotTrainConfig(max_epochs=args.max_epochs)
    if args.toy:
        bundle = make_pilot_block3_synthetic_bundle(n_train_scenes=80, n_dev_scenes=40, n_test_scenes=40)
        tr_d, dv_d = bundle["train"], bundle["dev"]
        m_sha = bundle["manifest_sha256"]
        d_res = d_raw = None
    else:
        if not (args.manifest and args.train_features and args.dev_features):
            raise SystemExit("Provide --manifest, --train-features, and --dev-features (or pass --toy).")
        rows, m_sha = load_manifest_rows(args.manifest)
        tr_d = align_split_dataset(load_split_features(args.train_features), rows, "train")
        dv_d = align_split_dataset(load_split_features(args.dev_features), rows, "dev")
        d_res = load_swap_delta_table(args.delta_res, tr_d.row_id) if args.delta_res else None
        d_raw = load_swap_delta_table(args.delta_raw, tr_d.row_id) if args.delta_raw else None

    lock = run_dev_protocol_lock(
        tr_d, dv_d, cfg=cfg, seed=args.seed, delta_res=d_res, delta_raw=d_raw, manifest_sha256=m_sha, out_path=args.out
    )
    print(f"Locked protocol -> {args.out} (sha256={lock['lock_sha256'][:12]}...)")
    print(f"Strongest matched control (dev): {lock['strongest_matched_control']} | B2 variant: {lock['b2_variant']}")
    for name, m in lock["dev_metrics_table"].items():
        print(f"  {name:<26} | HiP/HiU={m['HiP_HiU']:5.1f} | LoP/HiU={m['LoP_HiU']:5.1f} | LoP/LoU={m['LoP_LoU']:5.1f} | k={m['mean_active_k']:.2f}")


if __name__ == "__main__":
    main()
