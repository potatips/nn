"""Phase 1 diagnostics on cached Block 3 features (0 re-encoding, train+dev only)."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from b2_foundations.task1_toy_pipeline import B2TaskDecoder
from b2_foundations.task3_metrics_and_bootstrap import _ba_fast
from b2_pilot.io_contracts import (
    PilotSplitData,
    align_split_dataset,
    assert_zero_scene_overlap,
    load_manifest_rows,
    load_split_features,
    load_swap_delta_table,
)
from b2_pilot.learned_controls import (
    ALL_METHOD_NAMES,
    DeltaAllocatedMethod,
    LearnedBottleneckModel,
    PilotTrainConfig,
    _StaticOrHeuristicMethod,
    evaluate_four_cells,
    resolve_device,
)
from b2_pilot.protocol_lock import run_dev_protocol_lock


def run_slot_decoder_z_probe(
    train_data: PilotSplitData,
    dev_data: PilotSplitData,
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = 64,
    n_boot: int = 1000,
    seed: int = 17,
    device: str = "auto",
) -> Dict[str, Any]:
    """Position-invariant `B2TaskDecoder` sanity probe (`z -> b` on LoP/HiU) without peeking at dev."""
    dev = resolve_device(device)
    tr_mask = (np.asarray(train_data.predictability) == "low") & (np.asarray(train_data.utility) == "high")
    dv_mask = (np.asarray(dev_data.predictability) == "low") & (np.asarray(dev_data.utility) == "high")

    tr_z = train_data.z[tr_mask]
    tr_q = train_data.task_id[tr_mask]
    tr_y = train_data.y[tr_mask]
    dv_z = dev_data.z[dv_mask].to(dev)
    dv_q = dev_data.task_id[dv_mask].to(dev)
    dv_y_np = dev_data.y[dv_mask].cpu().numpy().astype(np.int64)

    n_tr = tr_z.shape[0]
    rng_perm = np.random.default_rng(seed + 101)
    perm = rng_perm.permutation(n_tr)
    n_val = max(1, int(round(0.15 * n_tr)))
    val_idx = torch.from_numpy(perm[:n_val]).long()
    sub_idx = torch.from_numpy(perm[n_val:]).long()

    sub_z, sub_q, sub_y = tr_z[sub_idx].to(dev), tr_q[sub_idx].to(dev), tr_y[sub_idx].to(dev)
    val_z, val_q, val_y = tr_z[val_idx].to(dev), tr_q[val_idx].to(dev), tr_y[val_idx].to(dev)

    torch.manual_seed(seed)
    dec = B2TaskDecoder(
        num_slots=train_data.num_slots,
        d_model=train_data.dim,
        nhead=4,
        dim_feedforward=256,
        num_layers=2,
        num_tasks=2,
    ).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=3e-4, weight_decay=1e-2)

    zero_sub = torch.zeros((sub_z.shape[0], train_data.num_slots), device=dev)
    zero_val = torch.zeros((val_z.shape[0], train_data.num_slots), device=dev)
    zero_dv = torch.zeros((dv_z.shape[0], dev_data.num_slots), device=dev)

    gen = torch.Generator().manual_seed(seed)
    best_val, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        dec.train()
        order = torch.randperm(sub_z.shape[0], generator=gen).to(dev)
        for s in range(0, sub_z.shape[0], batch_size):
            idx = order[s : s + batch_size]
            logits = dec(sub_z[idx], zero_sub[: idx.numel()], sub_q[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, sub_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        dec.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(dec(val_z, zero_val, val_q).squeeze(-1), val_y).item()
        if vl < best_val - 1e-4:
            best_val, best_state, bad = vl, copy.deepcopy(dec.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        dec.load_state_dict(best_state)
    dec.eval()
    with torch.no_grad():
        dv_logits = dec(dv_z, zero_dv, dv_q).squeeze(-1).cpu().numpy()
    pred_dv = (dv_logits >= 0.0).astype(np.int64)

    ba_pt = float(_ba_fast(dv_y_np, pred_dv))
    rng_bs = np.random.default_rng(seed)
    n_dv = len(dv_y_np)
    bs = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng_bs.integers(0, n_dv, size=n_dv)
        bs[bi] = _ba_fast(dv_y_np[idx], pred_dv[idx])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "ba": round(ba_pt, 2),
        "ci_low": round(float(lo), 2),
        "ci_high": round(float(hi), 2),
        "passed": bool(ba_pt >= 80.0),
    }


def run_k_budget_sweep(
    train_data: PilotSplitData,
    dev_data: PilotSplitData,
    delta_res: Dict[str, torch.Tensor],
    delta_raw: Dict[str, torch.Tensor],
    k_values: Sequence[int],
    chosen_threshold: float,
    max_epochs: int = 30,
    patience: int = 5,
    seed: int = 17,
    device: str = "auto",
) -> List[Dict[str, Any]]:
    """Sweep slot budget `K` on cached tensors without re-encoding to test separation below `K=8`."""
    rows: List[Dict[str, Any]] = []
    for k in k_values:
        cfg_dyn = PilotTrainConfig(
            k_max=int(k),
            max_epochs=max_epochs,
            patience=patience,
            score_threshold=chosen_threshold,
            exact_k=False,
            bottleneck_mode="delta_budget",
            device=device,
        )
        cfg_ex = replace(cfg_dyn, exact_k=True, score_threshold=0.0)
        cfg_raw = replace(cfg_dyn, score_threshold=0.0)

        b2_dyn = DeltaAllocatedMethod("B2 (dyn-K)", cfg_dyn, use_raw=False).fit(train_data, dev_data, delta_res, seed=seed)
        b2_ex = DeltaAllocatedMethod("B2 (exact-K)", cfg_ex, use_raw=False).fit(train_data, dev_data, delta_res, seed=seed)
        raw_r = DeltaAllocatedMethod("Learned raw repl.", cfg_raw, use_raw=True).fit(train_data, dev_data, delta_raw, seed=seed)
        btl_d = LearnedBottleneckModel(cfg_raw).fit(train_data, dev_data, seed=seed)
        rn_m = _StaticOrHeuristicMethod("Residual-norm Top-K", cfg_raw, mask_kind="residual_norm").fit(train_data, dev_data, seed=seed)

        m_dyn = evaluate_four_cells(dev_data, b2_dyn.predict(dev_data, seed=seed))
        m_ex = evaluate_four_cells(dev_data, b2_ex.predict(dev_data, seed=seed))
        m_raw = evaluate_four_cells(dev_data, raw_r.predict(dev_data, seed=seed))
        m_btl = evaluate_four_cells(dev_data, btl_d.predict(dev_data, seed=seed))
        m_rn = evaluate_four_cells(dev_data, rn_m.predict(dev_data, seed=seed))

        b2_best = max(m_dyn["LoP_HiU"], m_ex["LoP_HiU"])
        ctrl_best = max(m_raw["LoP_HiU"], m_btl["LoP_HiU"])
        rows.append(
            {
                "k": int(k),
                "b2_dyn": m_dyn,
                "b2_ex": m_ex,
                "raw_repl": m_raw,
                "bottleneck_delta": m_btl,
                "resnorm": m_rn,
                "margin_vs_best_ctrl": round(b2_best - ctrl_best, 2),
            }
        )
    return rows


def run_phase1_diagnostics(
    cache_dir: Path,
    manifest_path: Path,
    seed: int = 17,
    max_epochs: int = 30,
    patience: int = 5,
    k_values: Sequence[int] = (1, 2, 4, 8),
    thresholds: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20),
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Execute all Phase 1 diagnostics (Gate 13 slot probe, threshold sweep, delta_budget, K sweep)."""
    t0 = time.perf_counter()
    tr_path = cache_dir / "train_block3_5dist.pt"
    dv_path = cache_dir / "dev_block3_5dist.pt"
    dr_res_path = cache_dir / "delta_res_train.pt"
    dr_raw_path = cache_dir / "delta_raw_train.pt"
    for p in (tr_path, dv_path, dr_res_path, dr_raw_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing cached artifact: {p}")

    manifest_rows, manifest_sha = load_manifest_rows(manifest_path)
    test_scene_ids = {r["scene_id"] for r in manifest_rows if r["split"] == "test"}

    train_data = align_split_dataset(load_split_features(tr_path), manifest_rows, "train")
    dev_data = align_split_dataset(load_split_features(dv_path), manifest_rows, "dev")
    assert train_data.split == "train" and dev_data.split == "dev"
    assert not (set(train_data.scene_id) & test_scene_ids), "Test scene leaked into train!"
    assert not (set(dev_data.scene_id) & test_scene_ids), "Test scene leaked into dev!"
    assert_zero_scene_overlap(train_data, dev_data)

    delta_res = load_swap_delta_table(dr_res_path, train_data.row_id)
    delta_raw = load_swap_delta_table(dr_raw_path, train_data.row_id)
    m_hiu = train_data.task_id == 0
    m_lou = train_data.task_id == 1
    max_res_hiu = float(delta_res["delta"][m_hiu].max(dim=1).values.mean().item())
    max_res_lou = float(delta_res["delta"][m_lou].max(dim=1).values.mean().item())
    dev_str = str(resolve_device("auto"))

    print(f"[Phase 1] Loaded cache from {cache_dir} on {dev_str} | train={len(train_data)} rows, dev={len(dev_data)} rows (test LOCKED)")
    print(f"[Phase 1] Delta_res alignment check: mean_max(HiU)={max_res_hiu:+.4f} | mean_max(LoU)={max_res_lou:+.4f}")

    # 1) Gate 13 position-invariant slot-decoder probe
    z_probe = run_slot_decoder_z_probe(
        train_data,
        dev_data,
        max_epochs=max_epochs,
        patience=patience,
        n_boot=n_boot,
        seed=seed,
        device=dev_str,
    )
    print(
        f"\n[Check 1 · Gate 13 Slot-Decoder (z → b, LoP)] "
        f"BA={z_probe['ba']:5.2f}% [{z_probe['ci_low']:5.2f}, {z_probe['ci_high']:5.2f}] | "
        f"{'✔ PASS' if z_probe['passed'] else '✘ FAIL'} (ngưỡng ≥ 80.0%)"
    )

    # 2) Threshold sweep + protocol lock with bottleneck_mode='delta_budget'
    cfg_k8 = PilotTrainConfig(
        k_max=8,
        max_epochs=max_epochs,
        patience=patience,
        bottleneck_mode="delta_budget",
        device=dev_str,
    )
    lock_path = cache_dir / "protocol_lock_phase1.json"
    lock = run_dev_protocol_lock(
        train_data=train_data,
        dev_data=dev_data,
        cfg=cfg_k8,
        seed=seed,
        delta_res=delta_res,
        delta_raw=delta_raw,
        manifest_sha256=manifest_sha,
        out_path=lock_path,
        threshold_grid=thresholds,
    )
    chosen_thr = float(lock["score_threshold"])
    print("\n[Check 2a · Score-Threshold Sweep (B2 dynamic-K @ K=8)]")
    print("   thr | LoP/HiU | LoP/LoU | Mean K | K(HiU) | K(LoU)")
    print("  " + "-" * 54)
    for row in lock.get("threshold_sweep", []):
        mark = " <- CHOSEN" if abs(row["threshold"] - chosen_thr) < 1e-9 else ""
        print(
            f"  {row['threshold']:4.2f} | {row['LoP_HiU']:7.2f} | {row['LoP_LoU']:7.2f} | "
            f"{row['mean_active_k']:6.2f} | {row['mean_k_hiu']:6.2f} | {row['mean_k_lou']:6.2f}{mark}"
        )

    # Legacy full_slots bottleneck for transparent comparison
    cfg_full = replace(cfg_k8, bottleneck_mode="full_slots")
    btl_full = LearnedBottleneckModel(cfg_full).fit(train_data, dev_data, seed=seed)
    m_btl_full = evaluate_four_cells(dev_data, btl_full.predict(dev_data, seed=seed))

    strongest = str(lock["strongest_matched_control"])
    b2_variant = str(lock["b2_variant"])
    dev_tbl = lock["dev_metrics_table"]

    print("\n[Check 2b · Bảng 9 phương pháp trên dev (bottleneck = delta_budget @ 2,048 B)]")
    print(f"{'Phương pháp':<28} | {'HiP/HiU':>7} {'LoP/HiU*':>8} {'HiP/LoU':>7} {'LoP/LoU':>7} | {'Gap G':>6} {'MeanK':>5} {'K(Hi)':>5} {'K(Lo)':>5} {'Bytes':>5}")
    print("-" * 102)
    for name in list(ALL_METHOD_NAMES) + ["B2 Paired-Swap (exact-K)"]:
        m = dev_tbl[name]
        tag = " ★" if name == strongest else (" ►" if name == "B2 Paired-Swap" else "")
        print(
            f"{name + tag:<28} | {m['HiP_HiU']:7.2f} {m['LoP_HiU']:8.2f} {m['HiP_LoU']:7.2f} {m['LoP_LoU']:7.2f} | "
            f"{m['gap_G']:+6.2f} {m['mean_active_k']:5.2f} {m['mean_k_hiu']:5.2f} {m['mean_k_lou']:5.2f} {int(m['byte_budget']):5d}"
        )
    print(
        f"{'Bottleneck (full 8,192 B)':<28} | {m_btl_full['HiP_HiU']:7.2f} {m_btl_full['LoP_HiU']:8.2f} "
        f"{m_btl_full['HiP_LoU']:7.2f} {m_btl_full['LoP_LoU']:7.2f} | "
        f"{m_btl_full['gap_G']:+6.2f} {m_btl_full['mean_active_k']:5.2f} {m_btl_full['mean_k_hiu']:5.2f} {m_btl_full['mean_k_lou']:5.2f} {int(m_btl_full['byte_budget']):5d}"
    )

    cfg_audit = replace(cfg_k8, score_threshold=chosen_thr, exact_k=(b2_variant == "exact_k"))
    b2_audit = DeltaAllocatedMethod("B2 Paired-Swap", cfg_audit, use_raw=False).fit(train_data, dev_data, delta_res, seed=seed)
    audit = {
        mode: evaluate_four_cells(dev_data, b2_audit.predict(dev_data, audit_mode=mode, seed=seed))["LoP_HiU"]
        for mode in ("normal", "bitmap_only", "permuted_residual", "hide_type_bit")
    }
    audit["drop_bitmap"] = round(audit["normal"] - audit["bitmap_only"], 2)
    audit["drop_perm"] = round(audit["normal"] - audit["permuted_residual"], 2)
    audit["clean"] = bool(
        (audit["normal"] - dev_tbl["Predictive-only"]["LoP_HiU"] < 5.0)
        or (audit["drop_bitmap"] >= 5.0 and audit["drop_perm"] >= 5.0)
    )
    print(
        f"\nPayload Audit (dev, thr={chosen_thr:.2f}): normal={audit['normal']:.2f} | "
        f"bitmap={audit['bitmap_only']:.2f} ({audit['drop_bitmap']:+.2f}) | "
        f"perm={audit['permuted_residual']:.2f} ({audit['drop_perm']:+.2f}) | "
        f"hide_bit={audit['hide_type_bit']:.2f} | clean={audit['clean']}"
    )

    # 3) Budget sweep K in {1, 2, 4, 8}
    k_rows = run_k_budget_sweep(
        train_data,
        dev_data,
        delta_res,
        delta_raw,
        k_values=k_values,
        chosen_threshold=chosen_thr,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=dev_str,
    )
    print("\n[Check 3 · Quét ngân sách K ∈ {1, 2, 4, 8} trên cache Block 3]")
    print("   K | B2(dyn) MeanK | B2(ex) | RawRepl | Btl(delta) Bytes | ResNorm | Margin")
    print("  " + "-" * 76)
    for r in k_rows:
        print(
            f"  {r['k']:2d} | {r['b2_dyn']['LoP_HiU']:7.2f} {r['b2_dyn']['mean_active_k']:5.2f} | "
            f"{r['b2_ex']['LoP_HiU']:6.2f} | {r['raw_repl']['LoP_HiU']:7.2f} | "
            f"{r['bottleneck_delta']['LoP_HiU']:10.2f} {int(r['bottleneck_delta']['byte_budget']):5d} | "
            f"{r['resnorm']['LoP_HiU']:7.2f} | {r['margin_vs_best_ctrl']:+6.2f}"
        )

    best_row = max(k_rows, key=lambda x: (x["margin_vs_best_ctrl"], -x["k"]))
    skip_phase2 = best_row["margin_vs_best_ctrl"] >= 2.0
    decision = (
        f"SKIP PHASE 2: đạt margin {best_row['margin_vs_best_ctrl']:+.2f} ≥ +2.0 tại K={best_row['k']}"
        if skip_phase2
        else f"CẦN GIAI ĐOẠN 2: margin cao nhất mới đạt {best_row['margin_vs_best_ctrl']:+.2f} (tại K={best_row['k']}), vẫn hòa trần giữa r và z"
    )
    print(f"\n==> KẾT LUẬN GIAI ĐOẠN 1 ({time.perf_counter() - t0:.1f}s): {decision}")

    out_summary = {
        "gate13_slot_decoder_z_probe": z_probe,
        "chosen_score_threshold": chosen_thr,
        "strongest_matched_control": strongest,
        "b2_variant": b2_variant,
        "lock_sha256": lock["lock_sha256"],
        "bottleneck_full_slots_k8": m_btl_full,
        "payload_audit_dev": audit,
        "k_sweep": k_rows,
        "best_k_margin": {"k": best_row["k"], "margin": best_row["margin_vs_best_ctrl"]},
        "skip_phase2": bool(skip_phase2),
        "decision": decision,
    }
    (cache_dir / "phase1_diagnostics.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase 1 diagnostics on cached Block 3 features.")
    ap.add_argument("--cache-dir", required=True, help="Directory with train/dev/delta .pt caches")
    ap.add_argument("--manifest", default="manifests/b2_grouped_split_1200_300_400.json")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--k-sweep", default="1,2,4,8")
    ap.add_argument("--thresholds", default="0.0,0.05,0.10,0.15,0.20")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    k_vals = tuple(int(x.strip()) for x in args.k_sweep.split(",") if x.strip())
    thr_vals = tuple(float(x.strip()) for x in args.thresholds.split(",") if x.strip())
    run_phase1_diagnostics(
        cache_dir=Path(args.cache_dir),
        manifest_path=Path(args.manifest),
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        k_values=k_vals,
        thresholds=thr_vals,
        n_boot=args.bootstrap,
    )


if __name__ == "__main__":
    main()
