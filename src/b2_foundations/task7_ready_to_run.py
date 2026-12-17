"""Task 7 (Ready-to-run check với thầy): Formal pre-GPU verification gate for ICCV 2027 B2.

Consolidates all 7 required deliverables from `Research-ICCV2027` (`Tasks` ID 7 & `Mốc nộp nội bộ` ID 3)
before booking any GPU slot:
  1. Problem statement in 2 sentences (VI & EN)
  2. Inference architecture & shapes (32 x 128 FP16 + 32 type bits = 8,196 bytes/clip)
  3. Train-only inputs & zero-leakage firewall
  4. Executable CPU worked example with verified answers (reusing Tasks 1-6 modules)
  5. Page 4 distractor failure case & pilot anti-shortcut traps (incl. D_ref calibration question)
  6. Locked pilot configuration plan, 3-member ownership & 100 GPU-hour stage caps
  7. Quantitative GO / PIVOT / INCONCLUSIVE / NO-GO criteria & pre-pilot hard-stop gates
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from b2_foundations.task1_toy_pipeline import b2_full_vitb16_shape_spec, compute_byte_budget
from b2_foundations.task2_controlled_experiments import get_stopping_criteria_matrix, get_strongest_alternatives_table
from b2_foundations.task4_vjepa21_arch import trace_vjepa21_8frame_feature_map
from b2_foundations.task6_cpu_readiness import (
    run_byte_budget_calculator_table,
    run_dummy_scoring_and_bootstrap,
    run_exact_cue_flip_check,
    run_four_cell_readiness_table,
    run_hand_worked_swap_and_dummy_decoder,
)


# ---------------------------------------------------------------------------
# 1. Problem Statement in Exactly 2 Sentences (VI & EN)
# ---------------------------------------------------------------------------

PROBLEM_STATEMENT_VI: str = (
    "Khi một dấu hiệu bất ngờ nằm trong vùng bị che của video quyết định đáp án, bộ dự báo thuần túy bỏ sót tín hiệu đó, "
    "còn cách chọn các ô có sai số dự báo lớn nhất lại bị chuyển động nền vô ích đánh lừa nên tiêu tốn hạn mức biểu diễn cố định. "
    "B2 giải quyết bằng cách học chọn tối đa K = 8 ô phần dư r_i = z_i - p_i dựa trên mức giảm loss thực tế của từng tác vụ "
    "qua hoán đổi ghép cặp (Delta_i) trong đúng ngân sách 8,196 bytes mỗi clip."
)

PROBLEM_STATEMENT_EN: str = (
    "When an unexpected masked cue determines the downstream answer, predictive-only representations miss it while "
    "error-norm Top-K heuristics waste a fixed token budget on high-residual background distractors. "
    "B2 learns a lightweight slot allocator via paired swap supervision (Delta_i) to replace at most K = 8 slots "
    "with task-useful residuals r_i = z_i - p_i inside a strict 8,196-byte-per-clip bottleneck."
)


def count_sentences(text: str) -> int:
    """Count sentences terminated by '.', '!', or '?' (excluding numeric decimals)."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return 0
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    return len(parts)


# ---------------------------------------------------------------------------
# 2. Train-Only vs Inference Boundary (Zero-Leakage Firewall)
# ---------------------------------------------------------------------------

TRAIN_ONLY_VS_INFERENCE_BOUNDARY: Dict[str, List[str]] = {
    "inference_legal_inputs": [
        "clip_frames_tchw",
        "masked_clip_frames_tchw",
        "frozen_vjepa21_z",
        "frozen_vjepa21_p",
        "residual_r_on_the_fly",
        "task_id",
        "selected_slot_type_bitmap",
    ],
    "train_only_artifacts": [
        "ground_truth_label_y",
        "scene_grouped_fold_id",
        "frozen_pca_128_fit",
        "frozen_ridge_p_fit",
        "two_fold_reference_decoders_d_ref",
        "paired_swap_targets_delta_p_to_r",
        "paired_swap_targets_delta_p_to_z",
        "allocator_huber_targets",
        "optional_dev_temperature_T",
    ],
    "metadata_never_model_visible": [
        "scene_id",
        "predictability_factor",
        "utility_factor",
        "context_hint_h",
        "marker_bit_b",
        "independent_signal_c",
        "cue_patch_local",
        "marker_bbox",
        "distractor_slots_rc",
    ],
}


def verify_zero_leakage_boundary(
    boundary: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Verify strict separation across inference-legal inputs, train-only supervision, and hidden metadata."""
    spec = boundary if boundary is not None else TRAIN_ONLY_VS_INFERENCE_BOUNDARY
    inf_set = set(spec.get("inference_legal_inputs", []))
    trn_set = set(spec.get("train_only_artifacts", []))
    meta_set = set(spec.get("metadata_never_model_visible", []))

    violations: List[str] = []
    inf_trn = sorted(inf_set & trn_set)
    inf_meta = sorted(inf_set & meta_set)
    trn_meta = sorted(trn_set & meta_set)
    if inf_trn:
        violations.append(f"train_only leaked into inference_legal_inputs: {inf_trn}")
    if inf_meta:
        violations.append(f"metadata_never_model_visible leaked into inference_legal_inputs: {inf_meta}")
    if trn_meta:
        violations.append(f"metadata_never_model_visible leaked into train_only_artifacts: {trn_meta}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "counts": {
            "inference_legal_inputs": len(inf_set),
            "train_only_artifacts": len(trn_set),
            "metadata_never_model_visible": len(meta_set),
        },
        "inference_train_overlap": inf_trn,
        "inference_metadata_overlap": inf_meta,
        "train_metadata_overlap": trn_meta,
    }


# ---------------------------------------------------------------------------
# 3. Locked Pilot Configuration, Team Ownership & 100 GPU-Hour Stage Caps
# ---------------------------------------------------------------------------

LOCKED_PILOT_CONFIG: Dict[str, Any] = {
    "backbone": {
        "model_name": "vjepa2_1_vit_base_384",
        "checkpoint_key": "ema_encoder",
        "total_params": 86_833_152,
        "trainable_params": 0,
        "embed_dim": 768,
        "default_frames": 8,
        "fallback_frames_if_required": 16,
        "resolution": (384, 384),
        "patch_size": 16,
        "tubelet_size": 2,
    },
    "mask_and_pool": {
        "masked_frames": (4, 5, 6, 7),
        "masked_temporal_slices": (2, 3),
        "mask_patch_bounds": (4, 20, 4, 20),
        "mask_pixel_bounds": (64, 320),
        "safe_marker_pixel_bounds": (80, 304),
        "min_marker_margin_px": 16,
        "pool_grid": (4, 4),
        "num_slots_M": 32,
        "pca_dim_D": 128,
        "max_residual_slots_K": 8,
        "standard_byte_budget": 8196,
        "stress_test_config": {"M": 16, "K": 4, "D": 128, "byte_budget": 4098},
    },
    "splits_and_manifest": {
        "manifest_path": "manifests/b2_grouped_split_1200_300_400.json",
        "train_scenes": 1200,
        "train_fold0_scenes": 600,
        "train_fold1_scenes": 600,
        "dev_scenes": 300,
        "test_scenes": 400,
        "floor_scenes_if_gpu_tight": (800, 200, 300),
        "high_pred_match_rate": 0.90,
        "low_pred_match_rate": 0.50,
        "test_set_lock_until_task_id": 19,
    },
    "optimization": {
        "optimizer": "AdamW",
        "lr_decoder": 3e-4,
        "lr_allocator": 1e-3,
        "weight_decay": 1e-2,
        "batch_size": 64,
        "max_epochs": 30,
        "early_stop_patience": 5,
        "allocator_loss": "HuberLoss(delta=1.0)",
        "decoder_loss": "BCEWithLogitsLoss",
        "swap_candidates_per_row": 8,
        "swap_candidate_mix": "4 residual-norm + 4 uniform (deduped)",
        "background_residual_slots": 7,
        "confirmatory_seeds": (17, 43),
        "bootstrap_resamples": 2000,
    },
    "team_ownership": {
        "Thanh Toàn": {
            "question": "Dữ liệu có đúng, và vấn đề có thật không?",
            "task_ids": [8, 9, 11, 12, 16, 21],
            "shared_code": "Đọc dữ liệu, z và p",
        },
        "Minh Tuấn": {
            "question": "Allocator B2 có chọn đúng slot có ích không?",
            "task_ids": [13, 14, 15, 17, 22],
            "shared_code": "Decoder & paired swap Delta",
        },
        "Hoàng Khang": {
            "question": "B2 có thật sự hơn các cách khác không?",
            "task_ids": [10, 18, 19, 20],
            "shared_code": "Tính điểm, controls & paired bootstrap",
        },
    },
}

GPU_BUDGET_STAGES: List[Dict[str, Any]] = [
    {"stage": "Ngày 1–2", "label": "Checkpoint & Smoke Test 128 clips", "task_ids": [8, 9, 10], "cap_gpu_hours": 8.0},
    {"stage": "Ngày 3–4", "label": "Renderer, Cache z/p, PCA, Ridge, Probes", "task_ids": [11, 12, 13], "cap_gpu_hours": 14.0},
    {"stage": "Ngày 5–7", "label": "2-Fold D_ref, Delta Targets, Simple Baselines", "task_ids": [14, 15, 16], "cap_gpu_hours": 16.0},
    {"stage": "Ngày 8–10", "label": "B2 Allocator/Decoder & Learned Controls", "task_ids": [17, 18, 19], "cap_gpu_hours": 22.0},
    {"stage": "Ngày 11–12", "label": "2-Seed Held-Out (17, 43) & Payload Audit", "task_ids": [20, 21], "cap_gpu_hours": 20.0},
    {"stage": "Ngày 13–14", "label": "Stress Test (M=16, K=4) / Native Predictor", "task_ids": [22, 23], "cap_gpu_hours": 8.0},
    {"stage": "Dự phòng", "label": "Buffer Rerun / Sửa Lỗi / Re-check", "task_ids": [], "cap_gpu_hours": 12.0},
]

GO_NO_GO_CRITERIA: Dict[str, Any] = {
    "thresholds": {
        "predictive_gap_G_min": 5.0,
        "gap_recovery_pct_min": 30.0,
        "b2_minus_strongest_control_min": 1.0,
        "pooled_95_ci_lower_gt": 0.0,
        "low_util_drop_max": 1.0,
        "payload_audit_passed": True,
    },
    "pre_pilot_hard_stops": [
        {"task_id": 8, "gate": "Shape & Checkpoint Check", "trigger": "Không khớp lưới 4x24x24 hoặc OOM trên 1 GPU -> chỉnh frame=16 cho mọi baseline."},
        {"task_id": 9, "gate": "Smoke Test 128 Clips", "trigger": "Cue-flip rò rỉ ngoài mask (diff > 0) hoặc Peak VRAM >= 22 GB -> DỪNG để sửa."},
        {"task_id": 10, "gate": "GPU Cost Forecast", "trigger": "Ước tính vượt trần 100 GPU-hours -> cắt giảm về sàn 800/200/300 trước khi chạy lớn."},
        {"task_id": 13, "gate": "Sanity Probes", "trigger": "Full-observed probe < 80% BA ở low predictability hoặc masked != chance -> NO-GO ngay."},
    ],
    "verdicts": [
        {
            "verdict": "GO",
            "condition": "Cả 2 seed (17, 43): G >= 5.0, Recovery >= 30%, B2 - strongest control >= 1.0, pooled 95% CI > 0.0, low-util drop <= 1.0, payload audit = Có.",
            "action": "Chuyển sang P5: TAP-Vid-DAVIS, native V-JEPA predictor, backbone thứ 2.",
        },
        {
            "verdict": "PIVOT",
            "condition": "G >= 5.0 nhưng Task-only selector / Learned raw / Learned bottleneck ngang hoặc thắng B2, hoặc gain do bitmap.",
            "action": "Thu hẹp claim về learned allocation hoặc chuyển thành paper diagnostic.",
        },
        {
            "verdict": "INCONCLUSIVE",
            "condition": "Điểm trung bình dương nhưng pooled paired 95% CI cắt qua 0.0.",
            "action": "Không được claim GO; mở rộng quy mô từ sàn 800/200/300 lên 1200/300/400.",
        },
        {
            "verdict": "NO-GO",
            "condition": "G < 5.0, full-observed probe < 80%, mask rò rỉ khi cue-flip, hoặc oracle headroom biến mất.",
            "action": "DỪNG đề tài B2 ngay trước khi tiêu tốn thêm GPU.",
        },
    ],
}

TEACHER_SIGN_OFF_ITEMS: List[Dict[str, str]] = [
    {
        "item": "Open Question · D_ref Calibration (--calibrate, MinhTuan commit b244fdc)",
        "detail": (
            "Minh Tuấn phát hiện D_ref dừng sớm theo recipe mặc định có xu hướng bỏ qua task_id (acc câu hỏi 65–71%), "
            "còn train đủ 30 epoch lại quá tự tin (Delta lệch -0.713 ở off-target query c). Thêm temperature scaling "
            "trên dev (T ≈ 3.7) đưa Delta(c) về -0.040 và độ chính xác câu hỏi lên 97.5%. Xin thầy chốt giữ early-stop mặc định "
            "hay cho phép bật --calibrate cho D_ref ở Task 14."
        ),
    },
    {
        "item": "Pre-GPU Gate · Ready-to-run 7 hạng mục",
        "detail": "Xác nhận problem 2 câu, inference diagram (8,196 B/clip), ranh giới train-only, CPU example, failure case, config 100h & bảng GO/NO-GO.",
    },
]


# ---------------------------------------------------------------------------
# 4. Worked CPU Example (Reuses Tasks 1-6 Modules)
# ---------------------------------------------------------------------------


def run_worked_cpu_example(
    seed: int = 17,
    n_cue_pairs: int = 16,
    n_four_cell_scenes: int = 240,
    n_bootstrap_scenes: int = 300,
    n_bootstrap_resamples: int = 1000,
) -> Dict[str, Any]:
    """Execute a complete end-to-end deterministic CPU worked example for the teacher check."""
    boundary_check = verify_zero_leakage_boundary()
    if not boundary_check["passed"]:
        raise AssertionError(f"Zero-leakage boundary failed: {boundary_check['violations']}")

    cue_flip = run_exact_cue_flip_check(n_pairs=n_cue_pairs, seed=seed, run_vjepa21_check=True)
    n_dev_aligned = max(40, ((n_four_cell_scenes // 3) // 20) * 20)
    four_cell = run_four_cell_readiness_table(
        n_train=n_four_cell_scenes,
        n_dev=n_dev_aligned,
        n_test=n_four_cell_scenes,
        K=8,
        seed=seed,
    )
    swap_dec = run_hand_worked_swap_and_dummy_decoder(n_clips=64, seed=seed)
    budgets = run_byte_budget_calculator_table()
    scoring = run_dummy_scoring_and_bootstrap(
        n_scenes=n_bootstrap_scenes,
        n_resamples=n_bootstrap_resamples,
        seed=2027,
    )
    vjepa_trace = trace_vjepa21_8frame_feature_map(seed=seed, include_16frame_comparison=False)

    budget_by_cfg = {row["config"]: row["total_bytes_per_clip"] for row in budgets}
    std_budget = compute_byte_budget(M=32, D=128, dtype_bytes=2)["total_bytes_per_clip"]
    stress_budget = compute_byte_budget(M=16, D=128, dtype_bytes=2)["total_bytes_per_clip"]

    total_gpu_cap = sum(float(s["cap_gpu_hours"]) for s in GPU_BUDGET_STAGES)

    return {
        "problem_sentences": {
            "vi": count_sentences(PROBLEM_STATEMENT_VI),
            "en": count_sentences(PROBLEM_STATEMENT_EN),
        },
        "boundary_check": boundary_check,
        "vjepa21_trace": {
            "model_name": vjepa_trace["model_name"],
            "param_count": vjepa_trace["param_count"],
            "trainable_params": vjepa_trace["param_breakdown"]["trainable"],
            "supports_8_frames": vjepa_trace["supports_8_frames"],
            "stage_shapes": [(name, tuple(shape)) for name, shape, _ in vjepa_trace["stage_shapes"]],
            "cpu_latency_ms_8f": round(float(vjepa_trace["cpu_latency_ms_8f"]), 2),
        },
        "exact_cue_flip": cue_flip,
        "four_cell_summary": {
            "predictive_gap_G": four_cell["predictive_gap_G"],
            "b2_gap_recovery_pct": four_cell["b2_gap_recovery_pct"],
            "rows": four_cell["rows"],
        },
        "hand_worked_swap_and_dummy": swap_dec,
        "byte_budget": {
            "standard_fp16_bytes": std_budget,
            "stress_fp16_bytes": stress_budget,
            "table": budgets,
            "matches_table": budget_by_cfg.get("B2 Standard (FP16)") == std_budget == 8196,
        },
        "bootstrap_verdicts": {
            name: {
                "verdict": sc["verdict"],
                "n_scenes": sc["n_scenes"],
                "pooled_margin_point": sc["pooled_margin_point"],
                "pooled_margin_ci": sc["pooled_margin_ci"],
                "width_reduction_pct": sc["paired_vs_unpaired_width_reduction_pct"],
            }
            for name, sc in scoring["scenarios"].items()
        },
        "hand_worked_metrics": scoring["hand_worked"],
        "gpu_budget_total_hours": total_gpu_cap,
        "strongest_controls_count": len(get_strongest_alternatives_table()),
        "stopping_rules_count": len(get_stopping_criteria_matrix()),
        "vitb16_shape_spec": b2_full_vitb16_shape_spec(batch_size=2),
    }


# ---------------------------------------------------------------------------
# 5. Publication-Grade Diagrams (Matplotlib + DejaVu Sans)
# ---------------------------------------------------------------------------


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    lw: float = 1.6,
    title_fs: float = 9.6,
    body_fs: float = 8.2,
) -> patches.FancyBboxPatch:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h * 0.69,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    if body:
        ax.text(
            x + w / 2.0,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=body_fs,
            color="#334155",
            linespacing=1.28,
            zorder=3,
        )
    return patch


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334155",
    ls: str = "-",
    lw: float = 1.8,
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.032),
) -> None:
    arr = patches.FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_width=4.5,head_length=6.5",
        color=color,
        linestyle=ls,
        linewidth=lw,
        mutation_scale=1.0,
        shrinkA=2,
        shrinkB=2,
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p0[0] + p1[0]) + label_offset[0]
        my = 0.5 * (p0[1] + p1[1]) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.1,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=6,
        )


def plot_inference_and_train_only_diagram(output_path: Union[str, Path]) -> Path:
    """Save clean 2-panel diagram separating Inference Pipeline (8,196 B/clip) and Train-Only Firewall."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.8, 9.0), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.12)

    # ---- Panel A: Inference Pipeline ----
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")

    panel_a_bg = patches.FancyBboxPatch(
        (0.01, 0.04),
        0.98,
        0.92,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#F8FAFC",
        edgecolor="#0F766E",
        linewidth=1.6,
        zorder=1,
    )
    ax_a.add_patch(panel_a_bg)
    ax_a.text(
        0.025,
        0.91,
        "A. INFERENCE PIPELINE (Runtime / Held-Out Legal — Zero Label & Zero Metadata Access)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F766E",
        va="center",
        zorder=3,
    )

    # Observed branch (top)
    _draw_box(
        ax_a, 0.025, 0.58, 0.135, 0.23,
        "1a. Clip Gốc", "(B, 3, 8, 384, 384)\nFrames 0..7 RGB",
        fc="#E0F2FE", ec="#0284C7",
    )
    _draw_box(
        ax_a, 0.205, 0.58, 0.175, 0.23,
        "2a. Frozen V-JEPA 2.1", "ViT-B/16 (86.83M, 0 train)\n-> (B, 4, 24, 24, 768)",
        fc="#E0F2FE", ec="#0284C7",
    )
    _draw_box(
        ax_a, 0.425, 0.58, 0.150, 0.23,
        "3a. Pool + PCA-128", "Last 2 slices, 4x4 pool\nz_i in (B, 32, 128)",
        fc="#E0F2FE", ec="#0284C7",
    )

    # Predictive branch (bottom)
    _draw_box(
        ax_a, 0.025, 0.10, 0.135, 0.25,
        "1b. Center Mask", "Frames 4..7, [64,320)^2\nMean-fill -> 0 cue bits",
        fc="#EDE9FE", ec="#6366F1",
    )
    _draw_box(
        ax_a, 0.205, 0.10, 0.175, 0.25,
        "2b. Same V-JEPA 2.1", "Shared frozen weights\n-> Pool + PCA-128 (c_i)",
        fc="#EDE9FE", ec="#6366F1",
    )
    _draw_box(
        ax_a, 0.425, 0.10, 0.150, 0.25,
        "3b. Frozen Ridge P", "p_i = W c_i + b\n(B, 32, 128)",
        fc="#EDE9FE", ec="#6366F1",
    )

    # Residual + Allocator + Payload + Decoder (right side)
    _draw_box(
        ax_a, 0.625, 0.58, 0.135, 0.23,
        "4. Residual r_i", "r_i = z_i - p_i\n(on-the-fly, no store)",
        fc="#FEF3C7", ec="#D97706",
    )
    _draw_box(
        ax_a, 0.625, 0.10, 0.135, 0.25,
        "5. SlotAllocator", "MLP 272->128->1\n[p_i, r_i, e_q] -> K<=8",
        fc="#FEF3C7", ec="#D97706",
    )
    _draw_box(
        ax_a, 0.818, 0.50, 0.154, 0.31,
        "6. Budgeted Payload", "M=32 slots x 128 FP16\n+ 32 slot-type bits\n= 8,196 bytes / clip",
        fc="#DCFCE7", ec="#15803D", title_color="#14532D",
    )
    _draw_box(
        ax_a, 0.818, 0.10, 0.154, 0.25,
        "7. Task Decoder", "2-layer Transformer\n(33, 128) -> logit (B, 1)",
        fc="#CCFBF1", ec="#0F766E", title_color="#134E4A",
    )

    # Arrows Panel A
    _draw_arrow(ax_a, (0.163, 0.695), (0.202, 0.695), "#0284C7")
    _draw_arrow(ax_a, (0.383, 0.695), (0.422, 0.695), "#0284C7")
    _draw_arrow(ax_a, (0.578, 0.695), (0.622, 0.695), "#D97706", label="z_i", label_offset=(0.0, 0.036))

    _draw_arrow(ax_a, (0.163, 0.225), (0.202, 0.225), "#6366F1")
    _draw_arrow(ax_a, (0.383, 0.225), (0.422, 0.225), "#6366F1")
    _draw_arrow(ax_a, (0.578, 0.225), (0.622, 0.225), "#D97706", label="p_i", label_offset=(0.0, 0.036))
    _draw_arrow(ax_a, (0.550, 0.355), (0.640, 0.575), "#6366F1", ls="--", label="- p_i", label_offset=(-0.022, 0.015))
    _draw_arrow(ax_a, (0.692, 0.575), (0.692, 0.355), "#D97706", label="r_i", label_offset=(0.024, 0.0))
    _draw_arrow(ax_a, (0.764, 0.250), (0.814, 0.600), "#15803D", label="<=8 slots", label_offset=(-0.004, 0.055))
    _draw_arrow(ax_a, (0.895, 0.495), (0.895, 0.355), "#0F766E", label="8,196 B", label_offset=(0.042, 0.0))

    # ---- Panel B: Train-Only Supervision & Anti-Leakage Firewall ----
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    panel_b_bg = patches.FancyBboxPatch(
        (0.01, 0.04),
        0.98,
        0.92,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#FFFBEB",
        edgecolor="#D97706",
        linewidth=1.6,
        zorder=1,
    )
    ax_b.add_patch(panel_b_bg)
    ax_b.text(
        0.025,
        0.905,
        "B. TRAIN-ONLY SUPERVISION & ZERO-LEAKAGE FIREWALL (Strictly Excluded at Test / Held-Out)",
        fontsize=11.0,
        fontweight="bold",
        color="#B45309",
        va="center",
        zorder=3,
    )

    _draw_box(
        ax_b, 0.025, 0.49, 0.200, 0.32,
        "T1. Scene-Grouped Splits", "1,200 train (Fold 0/1: 600/600)\n300 dev / 400 test (0 scene leak)",
        fc="#FEF3C7", ec="#D97706",
    )
    _draw_box(
        ax_b, 0.270, 0.49, 0.205, 0.32,
        "T2. Cross-Fold D_ref", "Train Fold 0 -> score Fold 1\n(Pred + Raw + Random K=1..8)",
        fc="#FEF3C7", ec="#D97706",
    )
    _draw_box(
        ax_b, 0.525, 0.49, 0.215, 0.32,
        "T3. Paired Swap Delta_i", "Delta_i = BCE(S_-i,p_i) - BCE(S_-i,r_i)\n8 candidates/row, K-1=7 bg slots",
        fc="#FFEDD5", ec="#EA580C",
    )
    _draw_box(
        ax_b, 0.785, 0.49, 0.185, 0.32,
        "T4. Freeze Alloc + Dec", "Fit Allocator (Huber on Delta_i)\nFreeze -> train final Decoder",
        fc="#DCFCE7", ec="#15803D",
    )

    _draw_box(
        ax_b, 0.025, 0.09, 0.200, 0.28,
        "T0. Train-Fit PCA & Ridge", "PCA-128 & Ridge P fit on train only\nShared across Fold 0 / Fold 1",
        fc="#FFFFFF", ec="#94A3B8",
    )
    _draw_box(
        ax_b, 0.270, 0.09, 0.700, 0.28,
        "STRICT FIREWALL: Metadata NEVER Visible to Any Model (Train, Dev, or Test)",
        "Excluded audit-only fields: scene_id, predictability (90%/50%), utility, hint h, marker b, signal c, cue_patch_local, marker_bbox, distractors.\n"
        "Naive clip-level random split leaks 97.37% of test scenes into train -> scene-grouped split is mandatory; test set stays locked until Task 19.",
        fc="#FEE2E2", ec="#DC2626", title_color="#991B1B",
    )

    _draw_arrow(ax_b, (0.228, 0.65), (0.267, 0.65), "#D97706")
    _draw_arrow(ax_b, (0.478, 0.65), (0.522, 0.65), "#EA580C", label="y_tr", label_offset=(0.0, 0.055))
    _draw_arrow(ax_b, (0.743, 0.65), (0.782, 0.65), "#15803D", label="Delta_i", label_offset=(0.0, 0.055))
    _draw_arrow(ax_b, (0.125, 0.375), (0.125, 0.485), "#64748B", ls="--")

    fig.suptitle(
        "ICCV 2027 B2 · Inference Architecture (8,196 B/clip) & Train-Only Zero-Leakage Supervision",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_gpu_budget_and_gonogo(output_path: Union[str, Path]) -> Path:
    """Save 2-panel chart showing the 100 GPU-hour stage budget and the 6 GO/NO-GO decision gates."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(15.4, 6.0), gridspec_kw={"width_ratios": [1.12, 1.0]}, facecolor="white"
    )

    # Left panel: 100 GPU-hour stage caps (clean, untruncated labels)
    short_labels = [
        "Ngày 1–2\n(Checkpoint & Smoke 128)",
        "Ngày 3–4\n(Split, Cache z/p, Probes)",
        "Ngày 5–7\n(D_ref 2-Fold & Delta)",
        "Ngày 8–10\n(B2 & Learned Controls)",
        "Ngày 11–12\n(2-Seed Test & Audit)",
        "Ngày 13–14\n(Stress Test / Memo)",
        "Dự phòng\n(Rerun & Sửa lỗi)",
    ]
    caps = [float(s["cap_gpu_hours"]) for s in GPU_BUDGET_STAGES]
    colors = ["#0284C7", "#0F766E", "#6366F1", "#D97706", "#059669", "#475569", "#94A3B8"]

    y_pos = np.arange(len(short_labels))
    bars = ax_l.barh(y_pos, caps, color=colors, edgecolor="#1E293B", linewidth=0.8, height=0.62)
    ax_l.invert_yaxis()
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(short_labels, fontsize=8.8)
    ax_l.set_xlim(0, 28)
    ax_l.set_xlabel("Trần Ngân sách (GPU-hours)", fontsize=10, fontweight="bold")
    ax_l.set_title("Kế hoạch 100 GPU-Hours theo Chặng (Proposal B2)", fontsize=11.2, fontweight="bold", pad=10)
    ax_l.grid(axis="x", linestyle="--", alpha=0.35)

    cum = 0.0
    for bar, cap in zip(bars, caps):
        cum += cap
        ax_l.text(
            cap + 0.45,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cap:.0f}h (lũy kế {cum:.0f}h)",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    # Right panel: 6 Quantitative GO Gates + 4 Decision Outcomes
    ax_r.set_xlim(0.0, 1.0)
    ax_r.set_ylim(0.0, 1.0)
    ax_r.axis("off")
    ax_r.set_title("Tiêu chí GO / PIVOT / INCONCLUSIVE / NO-GO (Trang 7)", fontsize=11.2, fontweight="bold", pad=10)

    gates = [
        ("1. Predictive Gap G (2 seeds)", ">= 5.0 điểm", "#0284C7", "#E0F2FE"),
        ("2. Gap Recovery (2 seeds)", ">= 30.0 %", "#0F766E", "#CCFBF1"),
        ("3. B2 - Strongest Control (2 seeds)", ">= +1.0 điểm", "#059669", "#DCFCE7"),
        ("4. Pooled 95% Paired CI Lower", "> 0.0 điểm", "#15803D", "#DCFCE7"),
        ("5. Low-Utility Drop (2 seeds)", "<= 1.0 điểm", "#6366F1", "#EDE9FE"),
        ("6. Payload Audit (Bitmap / Permute)", "Sạch (Có)", "#D97706", "#FEF3C7"),
    ]
    for idx, (g_name, g_thr, ec, fc) in enumerate(gates):
        yy = 0.87 - idx * 0.102
        box = patches.FancyBboxPatch(
            (0.03, yy), 0.94, 0.078,
            boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=fc, edgecolor=ec, linewidth=1.2,
        )
        ax_r.add_patch(box)
        ax_r.text(0.055, yy + 0.039, g_name, va="center", ha="left", fontsize=9.2, fontweight="bold", color="#0F172A")
        ax_r.text(0.945, yy + 0.039, g_thr, va="center", ha="right", fontsize=9.2, fontweight="bold", color=ec)

    verdicts = [
        ("GO", "Đạt cả 6 gate\n-> P5 (TAP-Vid)", "#15803D", "#DCFCE7"),
        ("PIVOT", "Control thắng hoặc\nlỗi bitmap", "#D97706", "#FEF3C7"),
        ("INCONCLUSIVE", "95% CI cắt 0\n-> Tăng 1200/300/400", "#6366F1", "#EDE9FE"),
        ("NO-GO", "G<5, Probe<80%,\nhoặc rò rỉ mask", "#DC2626", "#FEE2E2"),
    ]
    for idx, (v_name, v_desc, ec, fc) in enumerate(verdicts):
        xx = 0.03 + idx * 0.24
        vbox = patches.FancyBboxPatch(
            (xx, 0.04), 0.22, 0.22,
            boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=fc, edgecolor=ec, linewidth=1.5,
        )
        ax_r.add_patch(vbox)
        ax_r.text(xx + 0.11, 0.20, v_name, ha="center", va="center", fontsize=8.8, fontweight="bold", color=ec)
        ax_r.text(xx + 0.11, 0.105, v_desc, ha="center", va="center", fontsize=7.6, color="#1E293B", linespacing=1.2)

    fig.suptitle(
        "Task 7 · Kế hoạch Ngân sách 100 GPU-Hours & Khung Quyết định GO/NO-GO",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    report = run_worked_cpu_example(seed=17)
    repo_root = Path(__file__).resolve().parents[2]
    diag_path = plot_inference_and_train_only_diagram(repo_root / "outputs" / "figures" / "task7_inference_and_train_only_diagram.png")
    budget_path = plot_gpu_budget_and_gonogo(repo_root / "outputs" / "figures" / "task7_gpu_budget_and_gonogo.png")

    print("=== TASK 7 · READY-TO-RUN CHECK SUMMARY ===")
    print(f"Problem sentences: VI={report['problem_sentences']['vi']}, EN={report['problem_sentences']['en']}")
    print(f"Zero-leakage firewall passed: {report['boundary_check']['passed']}")
    print(
        f"Backbone: {report['vjepa21_trace']['model_name']} | "
        f"Params={report['vjepa21_trace']['param_count']:,} (trainable={report['vjepa21_trace']['trainable_params']}) | "
        f"8f CPU={report['vjepa21_trace']['cpu_latency_ms_8f']} ms"
    )
    print(
        f"Exact Cue-Flip ({report['exact_cue_flip']['n_pairs']} pairs): "
        f"passed={report['exact_cue_flip']['passed']}, "
        f"outside_diff={report['exact_cue_flip']['outside_mask_max_diff']}, "
        f"vjepa_masked_diff={report['exact_cue_flip']['vjepa21_masked_feature_max_diff']}"
    )
    print(
        f"4-Cell Readiness: G={report['four_cell_summary']['predictive_gap_G']:.2f} pts, "
        f"B2 recovery={report['four_cell_summary']['b2_gap_recovery_pct']:.2f}%"
    )
    print(
        f"Page 4 Delta_i={report['hand_worked_swap_and_dummy']['delta_page4_exact']:.9f} | "
        f"Standard Byte Budget={report['byte_budget']['standard_fp16_bytes']} B/clip | "
        f"Stress={report['byte_budget']['stress_fp16_bytes']} B/clip"
    )
    print(f"Total 14-day GPU cap: {report['gpu_budget_total_hours']:.1f} GPU-hours")
    print(f"Bootstrap scenario verdicts: {json.dumps({k: v['verdict'] for k, v in report['bootstrap_verdicts'].items()})}")
    print(f"Saved diagram -> {diag_path}")
    print(f"Saved budget/GO-NO-GO chart -> {budget_path}")


if __name__ == "__main__":
    main()
