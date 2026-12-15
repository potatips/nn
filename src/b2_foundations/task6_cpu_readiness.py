"""Task 6 (Notebook CPU Readiness B2): DraftB2ClipRenderer, Exact Cue-Flip Check, and Unified Readiness Helpers.

Aligns 100% with Tasks 1-4:
  - Reuses `apply_center_pixel_mask`, `ToyFrozenVideoEncoder`, `FrozenPCARidgePredictor`, `SlotAllocator`,
    `B2TaskDecoder`, `select_slots`, `compute_byte_budget` from `task1_toy_pipeline`.
  - Reuses `run_synthetic_4cell_experiment`, `demonstrate_single_failure_case` from `task2_controlled_experiments`.
  - Reuses `paired_swap_gain_bce`, `generate_toy_bootstrap_records`, `paired_scene_bootstrap`,
    `compare_paired_vs_unpaired_bootstrap`, `evaluate_go_no_go` from `task3_metrics_and_bootstrap`.
  - Reuses `VJEPA21ViTB16Encoder`, `imagenet_normalize_clip` from `task4_vjepa21_arch`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from b2_foundations.task1_toy_pipeline import (
    B2PipelineConfig,
    B2TaskDecoder,
    FrozenPCARidgePredictor,
    SlotAllocator,
    ToyFrozenVideoEncoder,
    apply_center_pixel_mask,
    compute_byte_budget,
    select_slots,
)
from b2_foundations.task2_controlled_experiments import (
    demonstrate_single_failure_case,
    run_synthetic_4cell_experiment,
)
from b2_foundations.task3_metrics_and_bootstrap import (
    compare_paired_vs_unpaired_bootstrap,
    evaluate_go_no_go,
    generate_toy_bootstrap_records,
    paired_scene_bootstrap,
    paired_swap_gain_bce,
    run_hand_worked_metrics_verification,
)
from b2_foundations.task4_vjepa21_arch import VJEPA21ViTB16Encoder, imagenet_normalize_clip


MASK_BOUNDS_PX: Tuple[int, int] = (64, 320)
SAFE_MARKER_BOUNDS_PX: Tuple[int, int] = (80, 304)
SLOT_CENTERS_1D: Tuple[int, int, int, int] = (102, 160, 224, 282)
MARKER_HALF_SIZE_PX: int = 18  # 36x36 marker strictly inside [80, 304) and inside each 64x64 pooled slot


def _scene_seed(scene_id: Union[int, str], base_seed: int = 2027) -> int:
    digest = hashlib.sha256(f"{base_seed}:{scene_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


@dataclass(frozen=True)
class SceneRenderLayout:
    """Deterministic per-scene spatial layout inside `[64, 320)` ensuring cue-distractor disjointness."""

    scene_id: str
    cue_slot_rc: Tuple[int, int]
    cue_slot_flat_4x4: int
    cue_slot_indices_m32: Tuple[int, int]
    marker_bbox: Tuple[int, int, int, int]  # (y0, y1, x0, x1)
    distractor_slots_rc: Tuple[Tuple[int, int], ...]
    n_distractors: int


class DraftB2ClipRenderer:
    """Deterministic synthetic RGB clip renderer `(3, 8, 384, 384)` for B2 CPU readiness & Task 9 smoke tests."""

    def __init__(
        self,
        frames: int = 8,
        height: int = 384,
        width: int = 384,
        mask_frames: int = 4,
        mask_bounds_px: Tuple[int, int] = MASK_BOUNDS_PX,
        safe_bounds_px: Tuple[int, int] = SAFE_MARKER_BOUNDS_PX,
        base_seed: int = 2027,
    ):
        self.frames = frames
        self.height = height
        self.width = width
        self.mask_frames = mask_frames
        self.mask_bounds_px = mask_bounds_px
        self.safe_bounds_px = safe_bounds_px
        self.base_seed = base_seed

    def get_scene_layout(self, scene_id: Union[int, str]) -> SceneRenderLayout:
        rng = np.random.default_rng(_scene_seed(scene_id, self.base_seed))
        all_slots = [(r, c) for r in range(4) for c in range(4)]
        perm = rng.permutation(len(all_slots))
        cue_rc = all_slots[int(perm[0])]
        n_dist = int(rng.integers(6, 11))  # 6..10 moving distractor slots
        dist_rcs = tuple(all_slots[int(idx)] for idx in perm[1 : 1 + n_dist])

        cy = SLOT_CENTERS_1D[cue_rc[0]]
        cx = SLOT_CENTERS_1D[cue_rc[1]]
        y0 = cy - MARKER_HALF_SIZE_PX
        y1 = cy + MARKER_HALF_SIZE_PX
        x0 = cx - MARKER_HALF_SIZE_PX
        x1 = cx + MARKER_HALF_SIZE_PX

        s_lo, s_hi = self.safe_bounds_px
        if not (s_lo <= y0 and y1 <= s_hi and s_lo <= x0 and x1 <= s_hi):
            raise AssertionError(f"Marker bbox {(y0, y1, x0, x1)} violates safe bounds {self.safe_bounds_px}")

        flat_idx = cue_rc[0] * 4 + cue_rc[1]
        return SceneRenderLayout(
            scene_id=str(scene_id),
            cue_slot_rc=cue_rc,
            cue_slot_flat_4x4=flat_idx,
            cue_slot_indices_m32=(flat_idx, 16 + flat_idx),
            marker_bbox=(y0, y1, x0, x1),
            distractor_slots_rc=dist_rcs,
            n_distractors=n_dist,
        )

    def _slot_pixel_bounds(self, pr: int, pc: int) -> Tuple[int, int, int, int]:
        m_lo, _ = self.mask_bounds_px
        return (m_lo + 64 * pr, m_lo + 64 * (pr + 1), m_lo + 64 * pc, m_lo + 64 * (pc + 1))

    def render_clip(
        self,
        scene_id: Union[int, str],
        h: int,
        b: int,
        c: int,
    ) -> torch.Tensor:
        """Render a single `float32` RGB clip `(3, 8, 384, 384)` in `[0, 1]`."""
        if h not in (0, 1) or b not in (0, 1) or c not in (0, 1):
            raise ValueError(f"Expected binary (h, b, c) in {{0, 1}}, got {(h, b, c)}")

        layout = self.get_scene_layout(scene_id)
        rng = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 991)

        clip = np.zeros((3, self.frames, self.height, self.width), dtype=np.float32)

        # Deterministic per-scene background canvas (identical for b=0 and b=1)
        yy = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]
        phase_x = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_y = float(rng.uniform(0.0, 2.0 * math.pi))
        base_r = np.broadcast_to(
            0.22 + 0.08 * np.sin(2.0 * math.pi * xx + phase_x), (self.height, self.width)
        )
        base_g = np.broadcast_to(
            0.24 + 0.08 * np.cos(2.0 * math.pi * yy + phase_y), (self.height, self.width)
        )
        base_b = 0.28 + 0.06 * np.sin(2.0 * math.pi * (xx + yy))

        # Subtle unmasked context motion bars on left/right border strips (x < 56 or x > 328)
        for t in range(self.frames):
            tf = float(t) / max(1, self.frames - 1)
            frame = np.stack(
                [
                    base_r + 0.03 * math.sin(2.0 * math.pi * tf),
                    base_g + 0.03 * math.cos(2.0 * math.pi * tf),
                    base_b.copy(),
                ],
                axis=0,
            )

            # 1) Context hint `h` strictly outside [64, 320): top-left [8..56, 8..56]
            if h == 0:
                frame[:, 8:56, 8:56] = np.array([0.08, 0.78, 0.94], dtype=np.float32)[:, None, None]
                frame[:, 26:38, 14:50] = np.array([0.04, 0.18, 0.34], dtype=np.float32)[:, None, None]
            else:
                frame[:, 8:56, 8:56] = np.array([0.96, 0.58, 0.08], dtype=np.float32)[:, None, None]
                frame[:, 14:50, 26:38] = np.array([0.38, 0.14, 0.02], dtype=np.float32)[:, None, None]

            # 2) Independent context signal `c` strictly outside [64, 320): bottom-right [328..376, 328..376]
            if c == 0:
                frame[:, 328:376, 328:376] = np.array([0.10, 0.86, 0.34], dtype=np.float32)[:, None, None]
                frame[:, 340:364, 340:364] = np.array([0.04, 0.28, 0.12], dtype=np.float32)[:, None, None]
            else:
                frame[:, 328:376, 328:376] = np.array([0.92, 0.16, 0.80], dtype=np.float32)[:, None, None]
                frame[:, 346:358, 334:370] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
                frame[:, 334:370, 346:358] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]

            clip[:, t] = frame

        # 3) High-contrast moving distractors on frames 4..7 in 6..10 disjoint masked slots
        t_start = self.frames - self.mask_frames
        for d_idx, (dpr, dpc) in enumerate(layout.distractor_slots_rc):
            sy0, sy1, sx0, sx1 = self._slot_pixel_bounds(dpr, dpc)
            d_color = np.array(
                [
                    float(rng.uniform(0.65, 0.98)) if d_idx % 2 == 0 else float(rng.uniform(0.05, 0.25)),
                    float(rng.uniform(0.70, 0.98)) if d_idx % 3 != 0 else float(rng.uniform(0.08, 0.30)),
                    float(rng.uniform(0.10, 0.95)),
                ],
                dtype=np.float32,
            )[:, None, None]
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            for t in range(t_start, self.frames):
                local_tf = float(t - t_start) / max(1, self.mask_frames - 1)
                cy = sy0 + 32 + int(round(12.0 * math.sin(2.0 * math.pi * local_tf + phase)))
                cx = sx0 + 32 + int(round(12.0 * math.cos(2.0 * math.pi * local_tf + phase)))
                by0, by1 = max(sy0 + 4, cy - 11), min(sy1 - 4, cy + 11)
                bx0, bx1 = max(sx0 + 4, cx - 11), min(sx1 - 4, cx + 11)
                clip[:, t, by0:by1, bx0:bx1] = d_color

        # 4) Binary marker `b` strictly inside [80, 304) at scene-dependent cue slot on frames 4..7
        my0, my1, mx0, mx1 = layout.marker_bbox
        m_cy = (my0 + my1) // 2
        m_cx = (mx0 + mx1) // 2
        if b == 0:
            bg_col = np.array([0.06, 0.14, 0.88], dtype=np.float32)[:, None, None]
            fg_col = np.array([0.94, 0.96, 0.98], dtype=np.float32)[:, None, None]
            for t in range(t_start, self.frames):
                clip[:, t, my0:my1, mx0:mx1] = bg_col
                clip[:, t, m_cy - 5 : m_cy + 5, mx0 + 5 : mx1 - 5] = fg_col
        else:
            bg_col = np.array([0.94, 0.10, 0.12], dtype=np.float32)[:, None, None]
            fg_col = np.array([0.98, 0.94, 0.16], dtype=np.float32)[:, None, None]
            for t in range(t_start, self.frames):
                clip[:, t, my0:my1, mx0:mx1] = bg_col
                clip[:, t, my0 + 5 : my1 - 5, m_cx - 5 : m_cx + 5] = fg_col

        return torch.from_numpy(np.clip(clip, 0.0, 1.0))

    def render_cue_flip_pair(
        self,
        scene_id: Union[int, str],
        h: int,
        c: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return exact cue-flip pair `(clip_b0, clip_b1)` differing ONLY inside the marker bbox."""
        return (
            self.render_clip(scene_id=scene_id, h=h, b=0, c=c),
            self.render_clip(scene_id=scene_id, h=h, b=1, c=c),
        )

    def render_batch_for_smoke_test(
        self,
        n_clips: int = 128,
        seed: int = 17,
    ) -> Dict[str, Any]:
        """Render a balanced batch of `n_clips` (default 128) clips reusable in Task 9 smoke tests."""
        rng = np.random.default_rng(seed)
        clips = torch.empty((n_clips, 3, self.frames, self.height, self.width), dtype=torch.float32)
        scene_ids: List[str] = []
        h_vals = np.empty(n_clips, dtype=np.int64)
        b_vals = np.empty(n_clips, dtype=np.int64)
        c_vals = np.empty(n_clips, dtype=np.int64)
        marker_bboxes: List[Tuple[int, int, int, int]] = []
        cue_slot_rcs: List[Tuple[int, int]] = []
        n_distractors: List[int] = []

        for idx in range(n_clips):
            sid = f"smoke_{idx // 2:04d}" if idx < n_clips else f"smoke_{idx:04d}"
            # Pair consecutive clips on same scene with varied (h, b, c) while keeping balanced bits
            h = int((idx // 2) % 2)
            b = int(idx % 2)
            c = int(rng.integers(0, 2))
            clips[idx] = self.render_clip(sid, h=h, b=b, c=c)
            layout = self.get_scene_layout(sid)
            scene_ids.append(sid)
            h_vals[idx] = h
            b_vals[idx] = b
            c_vals[idx] = c
            marker_bboxes.append(layout.marker_bbox)
            cue_slot_rcs.append(layout.cue_slot_rc)
            n_distractors.append(layout.n_distractors)

        return {
            "clips": clips,
            "scene_ids": scene_ids,
            "h": torch.from_numpy(h_vals),
            "b": torch.from_numpy(b_vals),
            "c": torch.from_numpy(c_vals),
            "marker_bboxes": marker_bboxes,
            "cue_slot_rc": cue_slot_rcs,
            "n_distractors": n_distractors,
        }


def run_exact_cue_flip_check(
    n_pairs: int = 16,
    seed: int = 17,
    run_vjepa21_check: bool = True,
) -> Dict[str, Any]:
    """Run all 5 exact cue-flip assertions over `n_pairs >= 16` pairs and CPU encoders."""
    if n_pairs < 16:
        raise ValueError(f"Expected n_pairs >= 16 for cue-flip check, got {n_pairs}")

    renderer = DraftB2ClipRenderer(base_seed=2027)
    cfg = B2PipelineConfig()
    toy_encoder = ToyFrozenVideoEncoder(cfg)
    pca_ridge = FrozenPCARidgePredictor(in_dim=cfg.enc_dim, pca_dim=cfg.pca_dim, ridge_alpha=cfg.ridge_alpha)

    # Fit frozen PCA-128 + Ridge on 8 deterministic calibration clips from renderer
    calib_clips = torch.stack(
        [renderer.render_clip(f"calib_{i:03d}", h=i % 2, b=(i // 2) % 2, c=(i // 4) % 2) for i in range(8)],
        dim=0,
    )
    calib_masked = apply_center_pixel_mask(calib_clips, cfg.mask_patch_bounds, cfg.mask_frames, cfg.patch_size)
    _, calib_obs_pool = toy_encoder(calib_clips)
    _, calib_msk_pool = toy_encoder(calib_masked)
    pca_ridge.fit(calib_obs_pool, calib_msk_pool)

    m_lo, m_hi = renderer.mask_bounds_px
    s_lo, s_hi = renderer.safe_bounds_px
    t_start = renderer.frames - renderer.mask_frames

    outside_diffs: List[float] = []
    inside_diffs: List[float] = []
    distractor_diffs: List[float] = []
    masked_clip_diffs: List[float] = []
    toy_masked_feat_diffs: List[float] = []
    toy_obs_feat_diffs: List[float] = []
    margins_from_border: List[int] = []
    cue_slots_seen = set()

    for idx in range(n_pairs):
        sid = f"cue_pair_{idx:03d}"
        h = idx % 2
        c = (idx // 2) % 2
        layout = renderer.get_scene_layout(sid)
        cue_slots_seen.add(layout.cue_slot_rc)
        y0, y1, x0, x1 = layout.marker_bbox

        # 3) Marker bbox strictly inside [80, 304) (>= 16 px margin from [64, 320))
        if not (s_lo <= y0 and y1 <= s_hi and s_lo <= x0 and x1 <= s_hi):
            raise AssertionError(f"Marker bbox {layout.marker_bbox} outside safe [80, 304) for {sid}")
        margin_px = min(y0 - m_lo, m_hi - y1, x0 - m_lo, m_hi - x1)
        if margin_px < 16:
            raise AssertionError(f"Marker margin {margin_px} < 16 px for {sid}")
        margins_from_border.append(margin_px)

        clip_b0, clip_b1 = renderer.render_cue_flip_pair(sid, h=h, c=c)
        diff = (clip_b1 - clip_b0).abs()

        # 1) Exact outside_mask_max_diff == 0.0
        mask_bool = torch.zeros((3, renderer.frames, renderer.height, renderer.width), dtype=torch.bool)
        mask_bool[:, t_start:, m_lo:m_hi, m_lo:m_hi] = True
        outside_diff = float(diff[~mask_bool].max().item())
        inside_diff = float(diff[mask_bool].max().item())
        outside_diffs.append(outside_diff)
        inside_diffs.append(inside_diff)

        if outside_diff != 0.0:
            raise AssertionError(f"Outside mask pixel diff != 0.0 ({outside_diff}) for {sid}")
        if inside_diff <= 0.1:
            raise AssertionError(f"Inside mask pixel diff <= 0.1 ({inside_diff}) for {sid}")

        # Verify distractor slots are untouched by cue flip
        for dpr, dpc in layout.distractor_slots_rc:
            sy0, sy1, sx0, sx1 = renderer._slot_pixel_bounds(dpr, dpc)
            d_diff = float(diff[:, t_start:, sy0:sy1, sx0:sx1].max().item())
            distractor_diffs.append(d_diff)
            if d_diff != 0.0:
                raise AssertionError(f"Cue flip touched distractor slot {(dpr, dpc)} on {sid}: diff={d_diff}")

        # 4) Masked clips bit-for-bit identical
        pair_batch = torch.stack([clip_b0, clip_b1], dim=0)
        masked_pair = apply_center_pixel_mask(pair_batch, cfg.mask_patch_bounds, cfg.mask_frames, cfg.patch_size)
        m_diff = float((masked_pair[1] - masked_pair[0]).abs().max().item())
        masked_clip_diffs.append(m_diff)
        if m_diff != 0.0:
            raise AssertionError(f"Masked clip max diff != 0.0 ({m_diff}) for {sid}")

        # 5a) ToyFrozenVideoEncoder + FrozenPCARidgePredictor check
        _, obs_pool = toy_encoder(pair_batch)
        _, msk_pool = toy_encoder(masked_pair)
        z, _, p, _ = pca_ridge(obs_pool, msk_pool)
        toy_masked_diff = float(max((msk_pool[1] - msk_pool[0]).abs().max().item(), (p[1] - p[0]).abs().max().item()))
        toy_obs_diff = float((z[1] - z[0]).abs().max().item())
        toy_masked_feat_diffs.append(toy_masked_diff)
        toy_obs_feat_diffs.append(toy_obs_diff)
        if toy_masked_diff > 1e-5:
            raise AssertionError(f"Toy masked feature max diff {toy_masked_diff} > 1e-5 for {sid}")

    # 5b) VJEPA21ViTB16Encoder check on CPU (1 pair)
    vjepa21_masked_feat_max_diff: Optional[float] = None
    vjepa21_obs_feat_max_diff: Optional[float] = None
    if run_vjepa21_check:
        c0, c1 = renderer.render_cue_flip_pair("cue_pair_000", h=0, c=1)
        pair0 = torch.stack([c0, c1], dim=0)
        masked0 = apply_center_pixel_mask(pair0, cfg.mask_patch_bounds, cfg.mask_frames, cfg.patch_size)
        vjepa = VJEPA21ViTB16Encoder(num_frames=8, seed=seed, frozen=True)
        with torch.no_grad():
            _, m_pool_v = vjepa.encode_grid_and_pool(imagenet_normalize_clip(masked0))
            _, o_pool_v = vjepa.encode_grid_and_pool(imagenet_normalize_clip(pair0))
        vjepa21_masked_feat_max_diff = float((m_pool_v[1] - m_pool_v[0]).abs().max().item())
        vjepa21_obs_feat_max_diff = float((o_pool_v[1] - o_pool_v[0]).abs().max().item())
        if vjepa21_masked_feat_max_diff > 1e-5:
            raise AssertionError(f"V-JEPA 2.1 masked feature max diff {vjepa21_masked_feat_max_diff} > 1e-5")

    max_toy_msk = max(toy_masked_feat_diffs)
    max_feat_overall = max(max_toy_msk, vjepa21_masked_feat_max_diff or 0.0)
    return {
        "n_pairs": n_pairs,
        "unique_cue_slots_tested": len(cue_slots_seen),
        "min_marker_margin_px": min(margins_from_border),
        "outside_mask_max_diff": max(outside_diffs),
        "inside_mask_min_diff": min(inside_diffs),
        "inside_mask_max_diff": max(inside_diffs),
        "distractor_max_diff": max(distractor_diffs) if distractor_diffs else 0.0,
        "masked_clip_max_diff": max(masked_clip_diffs),
        "toy_masked_feature_max_diff": max_toy_msk,
        "toy_observed_feature_min_diff": min(toy_obs_feat_diffs),
        "vjepa21_masked_feature_max_diff": vjepa21_masked_feat_max_diff,
        "vjepa21_observed_feature_max_diff": vjepa21_obs_feat_max_diff,
        "masked_feature_max_diff": max_feat_overall,
        "passed": (
            max(outside_diffs) == 0.0
            and min(inside_diffs) > 0.1
            and min(margins_from_border) >= 16
            and max(masked_clip_diffs) == 0.0
            and max_feat_overall <= 1e-5
        ),
    }


def run_four_cell_readiness_table(
    n_train: int = 240,
    n_dev: int = 80,
    n_test: int = 240,
    K: int = 8,
    seed: int = 17,
) -> Dict[str, Any]:
    """Run the 2x2 factorial (`predictability x utility`) readiness benchmark and return structured rows."""
    exp = run_synthetic_4cell_experiment(n_train=n_train, n_dev=n_dev, n_test=n_test, K=K, seed=seed)
    res = exp["results"]
    pred_hi_lo_util = res["predictive_only"]["cells"]["high_low"]
    pred_lo_lo_util = res["predictive_only"]["cells"]["low_low"]
    pred_lo_hi_util = res["predictive_only"]["cells"]["low_high"]

    rows: List[Dict[str, Any]] = []
    order = [
        ("predictive_only", "Predictive-only"),
        ("random_topk", "Random Top-K"),
        ("residual_norm_topk", "Residual-norm Top-K"),
        ("b2_paired_swap", "B2 Paired-Swap"),
        ("raw_only", "Raw-only (all z)"),
    ]
    for key, label in order:
        r = res[key]
        c = r["cells"]
        hi_gain = c["low_high"] - pred_lo_hi_util
        lo_gain = c["low_low"] - pred_lo_lo_util
        rows.append(
            {
                "key": key,
                "method": label,
                "high_high": c["high_high"],
                "low_high": c["low_high"],
                "high_low": c["high_low"],
                "low_low": c["low_low"],
                "cue_recall_pct": r["cue_slot_hit_rate_low_high"],
                "mismatch_recall_pct": r["cue_slot_hit_rate_low_high_mismatch"],
                "avg_slots": r["avg_selected_slots"],
                "utility_did": round(hi_gain - lo_gain, 2),
                "low_util_drop": round(pred_lo_lo_util - c["low_low"], 2),
                "high_low_pred_ref": pred_hi_lo_util,
            }
        )

    return {
        "n_train_scenes": exp["n_train_scenes"],
        "n_test_scenes": exp["n_test_scenes"],
        "K": K,
        "predictive_gap_G": exp["predictive_gap_G"],
        "b2_gap_recovery_pct": exp["b2_gap_recovery_pct"],
        "rows": rows,
        "raw_experiment": exp,
    }


def run_hand_worked_swap_and_dummy_decoder(
    n_clips: int = 64,
    seed: int = 17,
) -> Dict[str, Any]:
    """Verify Page 4 swap gain `Delta = ln(0.65/0.30)` and exercise `SlotAllocator` + `B2TaskDecoder` on `[N, 32, 128]`."""
    delta_exact = paired_swap_gain_bce(0.30, 0.65, y_true=1)
    failure_case = demonstrate_single_failure_case()

    torch.manual_seed(seed)
    M, D, K, num_tasks = 32, 128, 8, 2
    p = torch.randn(n_clips, M, D) * 0.25
    r = torch.randn(n_clips, M, D) * 0.25
    task_id = torch.tensor([i % num_tasks for i in range(n_clips)], dtype=torch.long)
    y = torch.tensor([(i // 2) % 2 for i in range(n_clips)], dtype=torch.float32)

    # Plant synthetic cue signal in slot (3 if task==0 else 11) so dummy training clearly learns
    signed = (2.0 * y - 1.0).unsqueeze(-1)
    delta_target = torch.zeros(n_clips, M)
    for i in range(n_clips):
        c_idx = 3 if task_id[i].item() == 0 else 11
        r[i, c_idx, :6] = signed[i] * 2.2
        delta_target[i, c_idx] = delta_exact

    allocator = SlotAllocator(pca_dim=D, task_emb_dim=16, hidden_dim=128, num_tasks=num_tasks)
    decoder = B2TaskDecoder(num_slots=M, d_model=D, nhead=4, dim_feedforward=256, num_layers=2, num_tasks=num_tasks)

    alloc_opt = torch.optim.AdamW(allocator.parameters(), lr=1e-3, weight_decay=1e-2)
    dec_opt = torch.optim.AdamW(decoder.parameters(), lr=3e-4, weight_decay=1e-2)
    huber = nn.HuberLoss(delta=1.0)
    bce = nn.BCEWithLogitsLoss()

    alloc_losses: List[float] = []
    for _ in range(20):
        alloc_opt.zero_grad()
        scores = allocator(p, r, task_id)
        loss = huber(scores, delta_target)
        loss.backward()
        alloc_opt.step()
        alloc_losses.append(float(loss.item()))

    with torch.no_grad():
        scores_eval = allocator(p, r, task_id)
        slot_mask = select_slots(scores_eval, K=K, exact_k=False)
        mixed_slots = torch.where(slot_mask.unsqueeze(-1).bool(), r, p)

    dec_losses: List[float] = []
    for _ in range(20):
        dec_opt.zero_grad()
        logits = decoder(mixed_slots, slot_mask, task_id).squeeze(-1)
        loss = bce(logits, y)
        loss.backward()
        dec_opt.step()
        dec_losses.append(float(loss.item()))

    with torch.no_grad():
        final_logits = decoder(mixed_slots, slot_mask, task_id).squeeze(-1)
        acc = float(((final_logits > 0.0).float() == y).float().mean().item())

    return {
        "delta_page4_exact": delta_exact,
        "delta_expected_ln": math.log(0.65 / 0.30),
        "failure_case": failure_case,
        "dummy_tensor_shapes": {
            "p": tuple(p.shape),
            "r": tuple(r.shape),
            "allocator_scores": tuple(scores_eval.shape),
            "slot_mask": tuple(slot_mask.shape),
            "mixed_slots": tuple(mixed_slots.shape),
            "decoder_logits": tuple(final_logits.unsqueeze(-1).shape),
        },
        "avg_selected_slots": round(float(slot_mask.sum(dim=-1).mean().item()), 2),
        "max_selected_slots": int(slot_mask.sum(dim=-1).max().item()),
        "allocator_initial_loss": round(alloc_losses[0], 5),
        "allocator_final_loss": round(alloc_losses[-1], 5),
        "decoder_initial_loss": round(dec_losses[0], 5),
        "decoder_final_loss": round(dec_losses[-1], 5),
        "decoder_dummy_acc_pct": round(acc * 100.0, 2),
    }


def run_byte_budget_calculator_table() -> List[Dict[str, Any]]:
    """Compute exact per-clip byte budgets for B2 standard, FP32, INT8, stress test, and M=64."""
    specs = [
        ("B2 Standard (FP16)", 32, 8, 128, 2, "FP16", "Nominal ICCV 2027 B2 payload"),
        ("B2 Full Precision (FP32)", 32, 8, 128, 4, "FP32", "2x vector cost reference"),
        ("B2 Quantized (INT8)", 32, 8, 128, 1, "INT8", "Half vector cost compression"),
        ("Stress Test (M=16, K=4)", 16, 4, 128, 2, "FP16", "Tight 2x budget stress test"),
        ("Expanded Slots (M=64, K=16)", 64, 16, 128, 2, "FP16", "2x slot capacity upper sweep"),
    ]
    rows: List[Dict[str, Any]] = []
    for label, M, K, D, dtype_bytes, dtype_name, notes in specs:
        bb = compute_byte_budget(M=M, D=D, dtype_bytes=dtype_bytes)
        total = bb["total_bytes_per_clip"]
        rows.append(
            {
                "config": label,
                "M": M,
                "K": K,
                "D": D,
                "dtype": dtype_name,
                "dtype_bytes": dtype_bytes,
                "vector_bytes": bb["vector_bytes"],
                "type_bit_bytes": bb["type_bit_bytes"],
                "total_bytes_per_clip": total,
                "total_kb_per_clip": round(total / 1024.0, 3),
                "total_mb_7600_rows": round(total * 7600 / (1024.0 * 1024.0), 2),
                "notes": notes,
            }
        )
    return rows


def run_dummy_scoring_and_bootstrap(
    n_scenes: int = 300,
    n_resamples: int = 1000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """Run Task 3 metrics verification + paired scene bootstrap + GO/PIVOT/INCONCLUSIVE/NO-GO on dummy predictions."""
    hand_worked = run_hand_worked_metrics_verification()
    scenarios: Dict[str, Any] = {}
    for scen in ("go", "pivot", "inconclusive", "no_go"):
        sc_n = 40 if scen == "inconclusive" else n_scenes
        recs = generate_toy_bootstrap_records(n_scenes=sc_n, seed=seed, scenario=scen)
        boot = paired_scene_bootstrap(recs, n_resamples=n_resamples, seed=17)
        ev = evaluate_go_no_go(boot)
        comp = compare_paired_vs_unpaired_bootstrap(recs, n_resamples=n_resamples, seed=17)
        scenarios[scen] = {
            "n_scenes": sc_n,
            "verdict": ev["verdict"],
            "reason": ev["reason"],
            "pooled_margin_point": boot["pooled"]["b2_minus_ctrl"]["point"],
            "pooled_margin_ci": [
                boot["pooled"]["b2_minus_ctrl"]["ci_low"],
                boot["pooled"]["b2_minus_ctrl"]["ci_high"],
            ],
            "gap_seed17": ev["metrics_snapshot"]["gap_seed17"],
            "gap_seed43": ev["metrics_snapshot"]["gap_seed43"],
            "recovery_seed17": ev["metrics_snapshot"]["recovery_seed17"],
            "recovery_seed43": ev["metrics_snapshot"]["recovery_seed43"],
            "paired_vs_unpaired_width_reduction_pct": comp["width_reduction_pct"],
        }
    return {
        "hand_worked": hand_worked,
        "scenarios": scenarios,
    }


def plot_renderer_cue_flip_check(
    output_path: Union[str, Path],
    scene_id: Union[int, str] = "cue_pair_000",
    h: int = 0,
    c: int = 1,
) -> Path:
    """Save `outputs/figures/task6_renderer_cue_flip.png` visualizing exact cue-flip invariance."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    renderer = DraftB2ClipRenderer(base_seed=2027)
    layout = renderer.get_scene_layout(scene_id)
    clip_b0, clip_b1 = renderer.render_cue_flip_pair(scene_id, h=h, c=c)
    masked_batch = apply_center_pixel_mask(torch.stack([clip_b0, clip_b1], dim=0))

    raw_diff_f6 = (clip_b1[:, 6] - clip_b0[:, 6]).abs().max(dim=0).values.numpy()
    msk_diff_f6 = (masked_batch[1, :, 6] - masked_batch[0, :, 6]).abs().max(dim=0).values.numpy()

    f0_b0 = np.transpose(clip_b0[:, 0].numpy(), (1, 2, 0))
    f6_b0 = np.transpose(clip_b0[:, 6].numpy(), (1, 2, 0))
    f6_b1 = np.transpose(clip_b1[:, 6].numpy(), (1, 2, 0))

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), constrained_layout=True)

    def _add_boxes(ax: plt.Axes, show_legend: bool = False) -> None:
        # Outer mask [64, 320)
        ax.add_patch(
            patches.Rectangle((64, 64), 256, 256, linewidth=2.0, edgecolor="#FF3B30", facecolor="none", label="Mask [64, 320)")
        )
        # Safe margin [80, 304)
        ax.add_patch(
            patches.Rectangle(
                (80, 80), 224, 224, linewidth=1.6, linestyle="--", edgecolor="#00E5FF", facecolor="none", label="Safe [80, 304) (>=16px margin)"
            )
        )
        # Marker bbox
        y0, y1, x0, x1 = layout.marker_bbox
        ax.add_patch(
            patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2.0, edgecolor="#FFE600", facecolor="none", label=f"Marker slot {layout.cue_slot_rc}")
        )
        if show_legend:
            ax.legend(loc="lower left", fontsize=8, framealpha=0.88)

    # Panel (0,0): Unmasked Frame 0 (identical for b=0 and b=1)
    axes[0, 0].imshow(np.clip(f0_b0, 0.0, 1.0))
    _add_boxes(axes[0, 0], show_legend=True)
    axes[0, 0].set_title(f"Frame 0 (Unmasked, h={h}, c={c})\nMax |b=1 - b=0| = {(clip_b1[:, 0] - clip_b0[:, 0]).abs().max():.1e}", fontsize=10, fontweight="bold")

    # Panel (0,1): Frame 6 with b=0
    axes[0, 1].imshow(np.clip(f6_b0, 0.0, 1.0))
    _add_boxes(axes[0, 1])
    axes[0, 1].set_title(f"Frame 6 Observed (b=0)\nMarker at slot {layout.cue_slot_rc}, {layout.n_distractors} distractors", fontsize=10, fontweight="bold")

    # Panel (0,2): Frame 6 with b=1
    axes[0, 2].imshow(np.clip(f6_b1, 0.0, 1.0))
    _add_boxes(axes[0, 2])
    axes[0, 2].set_title("Frame 6 Observed (b=1)\nOnly marker box flips; distractors untouched", fontsize=10, fontweight="bold")

    # Panel (1,0): Raw pixel diff |b=1 - b=0| on Frame 6
    im_raw = axes[1, 0].imshow(raw_diff_f6, cmap="magma", vmin=0.0, vmax=1.0)
    _add_boxes(axes[1, 0])
    axes[1, 0].set_title(f"Observed |clip(b=1) - clip(b=0)| @ Frame 6\nInside max={raw_diff_f6[64:320, 64:320].max():.3f}", fontsize=10, fontweight="bold")
    fig.colorbar(im_raw, ax=axes[1, 0], shrink=0.82)

    # Panel (1,1): Masked pixel diff after apply_center_pixel_mask
    im_msk = axes[1, 1].imshow(msk_diff_f6, cmap="magma", vmin=0.0, vmax=1.0)
    _add_boxes(axes[1, 1])
    axes[1, 1].set_title(f"Post-Mask |mask(b=1) - mask(b=0)| @ Frame 6\nMax diff everywhere = {msk_diff_f6.max():.1e} (EXACT 0)", fontsize=10, fontweight="bold")
    fig.colorbar(im_msk, ax=axes[1, 1], shrink=0.82)

    # Panel (1,2): Masked clip preview
    msk_f6 = np.transpose(masked_batch[0, :, 6].numpy(), (1, 2, 0))
    axes[1, 2].imshow(np.clip(msk_f6, 0.0, 1.0))
    _add_boxes(axes[1, 2])
    axes[1, 2].set_title("Mean-Filled Masked Clip (b=0 == b=1)\nPredictive branch sees 0 cue bits", fontsize=10, fontweight="bold")

    for ax in axes.ravel():
        ax.set_xticks([0, 64, 192, 320, 384])
        ax.set_yticks([0, 64, 192, 320, 384])
        ax.tick_params(labelsize=8)

    fig.suptitle(
        f"Task 6 DraftB2ClipRenderer Exact Cue-Flip Verification ({scene_id}, marker bbox={layout.marker_bbox})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    cue_res = run_exact_cue_flip_check(n_pairs=16, seed=17, run_vjepa21_check=True)
    print("Cue-flip check:", {k: v for k, v in cue_res.items()})
    four_cell = run_four_cell_readiness_table()
    print(f"4-cell table -> G={four_cell['predictive_gap_G']}, B2 recovery={four_cell['b2_gap_recovery_pct']}%")
    swap_dec = run_hand_worked_swap_and_dummy_decoder()
    print(f"Swap Delta={swap_dec['delta_page4_exact']:.9f}, Dummy decoder acc={swap_dec['decoder_dummy_acc_pct']}%")
    budgets = run_byte_budget_calculator_table()
    print("Byte budgets:", [(r["config"], r["total_bytes_per_clip"]) for r in budgets])
    scoring = run_dummy_scoring_and_bootstrap()
    print("Scoring verdicts:", {k: v["verdict"] for k, v in scoring["scenarios"].items()})
    plot_renderer_cue_flip_check(Path("outputs/figures/task6_renderer_cue_flip.png"))
