"""Shared locality-verified B2 clip renderer (`baseline` and `hard_local` Direction 2)."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch

from b2_foundations.task1_toy_pipeline import apply_center_pixel_mask

MASK_BOUNDS_PX: Tuple[int, int] = (64, 320)
SAFE_MARKER_BOUNDS_PX: Tuple[int, int] = (80, 304)
SLOT_CENTERS_1D: Tuple[int, int, int, int] = (102, 160, 224, 282)
PATCH_ALIGNED_MARKER_START: Tuple[int, int, int, int] = (96, 144, 224, 272)


def _scene_seed(scene_id: Union[int, str], base_seed: int = 2027) -> int:
    digest = hashlib.sha256(f"{base_seed}:{scene_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


class LocalityB2ClipRenderer:
    """Deterministic clip renderer `(3, 8, 384, 384)` for B2 with slice-2 localized cue marker.

    - Frames `0..3` and outer context (`h`, `c`) are identical between `'baseline'` and `'hard_local'`.
    - Marker `b` appears ONLY in slice 2 (frames `6..7`) inside a single `cue_rc` slot;
      slice 1 (frames `4..5`, slots `0..15`) contains zero marker pixels.
    - `mode='baseline'`: `36x36` high-contrast marker + `6..10` distractors (`22x22`).
    - `mode='hard_local'` (Direction 2): `16x16` patch-aligned zero-mean-shift stripe marker (`±0.14`)
      + `13` high-contrast `44x44` distractors across frames `4..7`.
    """

    def __init__(self, mode: str = "hard_local", base_seed: int = 2027):
        if mode not in ("baseline", "hard_local"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'baseline' or 'hard_local'.")
        self.mode = mode
        self.frames = 8
        self.height = 384
        self.width = 384
        self.mask_frames = 4
        self.mask_bounds_px = MASK_BOUNDS_PX
        self.safe_bounds_px = SAFE_MARKER_BOUNDS_PX
        self.base_seed = base_seed

    def get_layout(self, scene_id: Union[int, str]) -> Dict[str, Any]:
        """Return deterministic cue and distractor slot coordinates for `scene_id`."""
        rng = np.random.default_rng(_scene_seed(scene_id, self.base_seed))
        all_slots = [(r, c) for r in range(4) for c in range(4)]
        perm = rng.permutation(len(all_slots))
        cue_rc = all_slots[int(perm[0])]
        n_dist = int(rng.integers(6, 11)) if self.mode == "baseline" else 13
        dist_rcs = tuple(all_slots[int(idx)] for idx in perm[1 : 1 + n_dist])

        if self.mode == "baseline":
            cy, cx = SLOT_CENTERS_1D[cue_rc[0]], SLOT_CENTERS_1D[cue_rc[1]]
            bbox = (cy - 18, cy + 18, cx - 18, cx + 18)
        else:
            y0 = PATCH_ALIGNED_MARKER_START[cue_rc[0]]
            x0 = PATCH_ALIGNED_MARKER_START[cue_rc[1]]
            bbox = (y0, y0 + 16, x0, x0 + 16)

        s_lo, s_hi = self.safe_bounds_px
        y0, y1, x0, x1 = bbox
        if not (s_lo <= y0 and y1 <= s_hi and s_lo <= x0 and x1 <= s_hi):
            raise AssertionError(f"Marker bbox {bbox} exceeds safe bounds {self.safe_bounds_px}")
        flat_4x4 = cue_rc[0] * 4 + cue_rc[1]
        return {
            "scene_id": str(scene_id),
            "cue_rc": cue_rc,
            "marker_slot_slice2": 16 + flat_4x4,
            "marker_bbox": bbox,
            "distractor_rcs": dist_rcs,
            "n_distractors": n_dist,
        }

    def get_distractor_slots_m32(self, scene_id: Union[int, str]) -> Tuple[int, ...]:
        """Return sorted 32-slot indices occupied by distractors across slices 1 and 2."""
        layout = self.get_layout(scene_id)
        slots = []
        for dpr, dpc in layout["distractor_rcs"]:
            flat_4x4 = dpr * 4 + dpc
            slots.append(flat_4x4)
            slots.append(16 + flat_4x4)
        return tuple(sorted(slots))

    def _slot_bounds(self, pr: int, pc: int) -> Tuple[int, int, int, int]:
        m_lo, _ = self.mask_bounds_px
        return (m_lo + 64 * pr, m_lo + 64 * (pr + 1), m_lo + 64 * pc, m_lo + 64 * (pc + 1))

    def render_clip(self, scene_id: Union[int, str], h: int, b: int, c: int) -> torch.Tensor:
        """Render a single `float32` RGB clip `(3, 8, 384, 384)` in `[0, 1]`."""
        if h not in (0, 1) or b not in (0, 1) or c not in (0, 1):
            raise ValueError(f"Expected binary (h, b, c) in {{0, 1}}, got {(h, b, c)}")

        layout = self.get_layout(scene_id)
        rng_bg = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 991)
        yy = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]
        phase_x = float(rng_bg.uniform(0.0, 2.0 * math.pi))
        phase_y = float(rng_bg.uniform(0.0, 2.0 * math.pi))
        base_r = np.broadcast_to(0.22 + 0.08 * np.sin(2.0 * math.pi * xx + phase_x), (self.height, self.width))
        base_g = np.broadcast_to(0.24 + 0.08 * np.cos(2.0 * math.pi * yy + phase_y), (self.height, self.width))
        base_b = 0.28 + 0.06 * np.sin(2.0 * math.pi * (xx + yy))

        clip = np.zeros((3, self.frames, self.height, self.width), dtype=np.float32)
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
            if h == 0:
                frame[:, 8:56, 8:56] = np.array([0.08, 0.78, 0.94], dtype=np.float32)[:, None, None]
                frame[:, 26:38, 14:50] = np.array([0.04, 0.18, 0.34], dtype=np.float32)[:, None, None]
            else:
                frame[:, 8:56, 8:56] = np.array([0.96, 0.58, 0.08], dtype=np.float32)[:, None, None]
                frame[:, 14:50, 26:38] = np.array([0.38, 0.14, 0.02], dtype=np.float32)[:, None, None]
            if c == 0:
                frame[:, 328:376, 328:376] = np.array([0.10, 0.86, 0.34], dtype=np.float32)[:, None, None]
                frame[:, 340:364, 340:364] = np.array([0.04, 0.28, 0.12], dtype=np.float32)[:, None, None]
            else:
                frame[:, 328:376, 328:376] = np.array([0.92, 0.16, 0.80], dtype=np.float32)[:, None, None]
                frame[:, 346:358, 334:370] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
                frame[:, 334:370, 346:358] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
            clip[:, t] = frame

        rng_d = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + (1501 if self.mode == "baseline" else 2503))
        t_start = self.frames - self.mask_frames
        for d_idx, (dpr, dpc) in enumerate(layout["distractor_rcs"]):
            sy0, sy1, sx0, sx1 = self._slot_bounds(dpr, dpc)
            if self.mode == "baseline":
                d_color = np.array(
                    [
                        float(rng_d.uniform(0.65, 0.98)) if d_idx % 2 == 0 else float(rng_d.uniform(0.05, 0.25)),
                        float(rng_d.uniform(0.70, 0.98)) if d_idx % 3 != 0 else float(rng_d.uniform(0.08, 0.30)),
                        float(rng_d.uniform(0.10, 0.95)),
                    ],
                    dtype=np.float32,
                )[:, None, None]
                phase = float(rng_d.uniform(0.0, 2.0 * math.pi))
                for t in range(t_start, self.frames):
                    ltf = float(t - t_start) / max(1, self.mask_frames - 1)
                    cy = sy0 + 32 + int(round(12.0 * math.sin(2.0 * math.pi * ltf + phase)))
                    cx = sx0 + 32 + int(round(12.0 * math.cos(2.0 * math.pi * ltf + phase)))
                    by0, by1 = max(sy0 + 4, cy - 11), min(sy1 - 4, cy + 11)
                    bx0, bx1 = max(sx0 + 4, cx - 11), min(sx1 - 4, cx + 11)
                    clip[:, t, by0:by1, bx0:bx1] = d_color
            else:
                c1 = np.array(
                    [
                        0.98 if d_idx % 2 == 0 else 0.02,
                        0.96 if (d_idx // 2) % 2 == 0 else 0.04,
                        0.95 if (d_idx // 3) % 2 == 0 else 0.05,
                    ],
                    dtype=np.float32,
                )[:, None, None]
                c2 = 1.0 - c1
                phase = float(rng_d.uniform(0.0, 2.0 * math.pi))
                for t in range(t_start, self.frames):
                    ltf = float(t - t_start) / max(1, self.mask_frames - 1)
                    cy = sy0 + 32 + int(round(6.0 * math.sin(2.0 * math.pi * ltf + phase)))
                    cx = sx0 + 32 + int(round(6.0 * math.cos(2.0 * math.pi * ltf + phase)))
                    by0, by1 = max(sy0 + 4, cy - 22), min(sy1 - 4, cy + 22)
                    bx0, bx1 = max(sx0 + 4, cx - 22), min(sx1 - 4, cx + 22)
                    col = c1 if (t + d_idx) % 2 == 0 else c2
                    clip[:, t, by0:by1, bx0:bx1] = col
                    clip[:, t, by0:by1:4, bx0:bx1] = 1.0 - col

        my0, my1, mx0, mx1 = layout["marker_bbox"]
        if self.mode == "baseline":
            m_cy, m_cx = (my0 + my1) // 2, (mx0 + mx1) // 2
            if b == 0:
                bg_col = np.array([0.06, 0.14, 0.88], dtype=np.float32)[:, None, None]
                fg_col = np.array([0.94, 0.96, 0.98], dtype=np.float32)[:, None, None]
                for t in (6, 7):
                    clip[:, t, my0:my1, mx0:mx1] = bg_col
                    clip[:, t, m_cy - 5 : m_cy + 5, mx0 + 5 : mx1 - 5] = fg_col
            else:
                bg_col = np.array([0.94, 0.10, 0.12], dtype=np.float32)[:, None, None]
                fg_col = np.array([0.98, 0.94, 0.16], dtype=np.float32)[:, None, None]
                for t in (6, 7):
                    clip[:, t, my0:my1, mx0:mx1] = bg_col
                    clip[:, t, my0 + 5 : my1 - 5, m_cx - 5 : m_cx + 5] = fg_col
        else:
            grid_idx = np.arange(16)
            stripe = ((grid_idx // 2) % 2).astype(np.float32) * 2.0 - 1.0
            pat = np.broadcast_to(stripe[:, None] if b == 0 else stripe[None, :], (16, 16))
            for t in (6, 7):
                patch_bg = clip[:, t, my0:my1, mx0:mx1]
                clip[:, t, my0:my1, mx0:mx1] = np.clip(patch_bg + 0.14 * pat[None, :, :], 0.0, 1.0)

        return torch.from_numpy(np.clip(clip, 0.0, 1.0))


class MinorityDistractorB2Renderer(LocalityB2ClipRenderer):
    """B2 renderer with minority random distractors (`n_distractors=5`, 10/32 slots) and 16x16 zero-mean marker.

    Keeping distractors as a minority (< 40% of slots, yet > K=8) with independent per-(scene, distractor, frame)
    random high-contrast patterns prevents `FrozenPCARidgePredictor` from predicting distractors as the majority mode,
    preserving `||r_distractor||_2 > ||r_marker||_2` at `Block 3` while keeping `masked_clip` identical to `baseline`.
    """

    def __init__(self, n_distractors: int = 5, marker_amp: float = 0.14, base_seed: int = 2027):
        super().__init__(mode="hard_local", base_seed=base_seed)
        if not (1 <= n_distractors <= 15):
            raise ValueError(f"n_distractors must be in [1, 15], got {n_distractors}")
        self.n_distractors = n_distractors
        self.marker_amp = float(marker_amp)

    def get_layout(self, scene_id: Union[int, str]) -> Dict[str, Any]:
        rng = np.random.default_rng(_scene_seed(scene_id, self.base_seed))
        all_slots = [(r, c) for r in range(4) for c in range(4)]
        perm = rng.permutation(len(all_slots))
        cue_rc = all_slots[int(perm[0])]
        dist_rcs = tuple(all_slots[int(idx)] for idx in perm[1 : 1 + self.n_distractors])

        y0 = PATCH_ALIGNED_MARKER_START[cue_rc[0]]
        x0 = PATCH_ALIGNED_MARKER_START[cue_rc[1]]
        bbox = (y0, y0 + 16, x0, x0 + 16)
        s_lo, s_hi = self.safe_bounds_px
        if not (s_lo <= bbox[0] and bbox[1] <= s_hi and s_lo <= bbox[2] and bbox[3] <= s_hi):
            raise AssertionError(f"Marker bbox {bbox} exceeds safe bounds {self.safe_bounds_px}")
        flat_4x4 = cue_rc[0] * 4 + cue_rc[1]
        return {
            "scene_id": str(scene_id),
            "cue_rc": cue_rc,
            "marker_slot_slice2": 16 + flat_4x4,
            "marker_bbox": bbox,
            "distractor_rcs": dist_rcs,
            "n_distractors": self.n_distractors,
        }

    def render_clip(self, scene_id: Union[int, str], h: int, b: int, c: int) -> torch.Tensor:
        if h not in (0, 1) or b not in (0, 1) or c not in (0, 1):
            raise ValueError(f"Expected binary (h, b, c) in {{0, 1}}, got {(h, b, c)}")

        layout = self.get_layout(scene_id)
        rng_bg = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 991)
        yy = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]
        phase_x = float(rng_bg.uniform(0.0, 2.0 * math.pi))
        phase_y = float(rng_bg.uniform(0.0, 2.0 * math.pi))
        base_r = np.broadcast_to(0.22 + 0.08 * np.sin(2.0 * math.pi * xx + phase_x), (self.height, self.width))
        base_g = np.broadcast_to(0.24 + 0.08 * np.cos(2.0 * math.pi * yy + phase_y), (self.height, self.width))
        base_b = 0.28 + 0.06 * np.sin(2.0 * math.pi * (xx + yy))

        clip = np.zeros((3, self.frames, self.height, self.width), dtype=np.float32)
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
            if h == 0:
                frame[:, 8:56, 8:56] = np.array([0.08, 0.78, 0.94], dtype=np.float32)[:, None, None]
                frame[:, 26:38, 14:50] = np.array([0.04, 0.18, 0.34], dtype=np.float32)[:, None, None]
            else:
                frame[:, 8:56, 8:56] = np.array([0.96, 0.58, 0.08], dtype=np.float32)[:, None, None]
                frame[:, 14:50, 26:38] = np.array([0.38, 0.14, 0.02], dtype=np.float32)[:, None, None]
            if c == 0:
                frame[:, 328:376, 328:376] = np.array([0.10, 0.86, 0.34], dtype=np.float32)[:, None, None]
                frame[:, 340:364, 340:364] = np.array([0.04, 0.28, 0.12], dtype=np.float32)[:, None, None]
            else:
                frame[:, 328:376, 328:376] = np.array([0.92, 0.16, 0.80], dtype=np.float32)[:, None, None]
                frame[:, 346:358, 334:370] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
                frame[:, 334:370, 346:358] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
            clip[:, t] = frame

        rng_d = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 3571)
        t_start = self.frames - self.mask_frames
        for dpr, dpc in layout["distractor_rcs"]:
            sy0, sy1, sx0, sx1 = self._slot_bounds(dpr, dpc)
            phase = float(rng_d.uniform(0.0, 2.0 * math.pi))
            mode_pat = int(rng_d.integers(0, 3))
            for t in range(t_start, self.frames):
                ltf = float(t - t_start) / max(1, self.mask_frames - 1)
                cy = sy0 + 32 + int(round(6.0 * math.sin(2.0 * math.pi * ltf + phase)))
                cx = sx0 + 32 + int(round(6.0 * math.cos(2.0 * math.pi * ltf + phase)))
                by0, by1 = max(sy0 + 2, cy - 24), min(sy1 - 2, cy + 24)
                bx0, bx1 = max(sx0 + 2, cx - 24), min(sx1 - 2, cx + 24)
                col1 = rng_d.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
                col1[int(rng_d.integers(0, 3))] = 0.98
                col1[int(rng_d.integers(0, 3))] = 0.02
                col2 = 1.0 - col1
                clip[:, t, by0:by1, bx0:bx1] = col1
                if mode_pat == 0:
                    clip[:, t, by0:by1:3, bx0:bx1] = col2
                elif mode_pat == 1:
                    clip[:, t, by0:by1, bx0:bx1:3] = col2
                else:
                    clip[:, t, by0:by1:4, bx0:bx1:4] = col2

        my0, my1, mx0, mx1 = layout["marker_bbox"]
        grid_idx = np.arange(16)
        stripe = ((grid_idx // 2) % 2).astype(np.float32) * 2.0 - 1.0
        pat = np.broadcast_to(stripe[:, None] if b == 0 else stripe[None, :], (16, 16))
        for t in (6, 7):
            patch_bg = clip[:, t, my0:my1, mx0:mx1]
            clip[:, t, my0:my1, mx0:mx1] = np.clip(patch_bg + self.marker_amp * pat[None, :, :], 0.0, 1.0)

        return torch.from_numpy(np.clip(clip, 0.0, 1.0))


class PredictableClutterB2Renderer(MinorityDistractorB2Renderer):
    """Block 3 + 5 distractor renderer with strong static scene-predictable clutter in `(64:320, 64:320)`.

    The static 16x16-patch 2px stripe/checkerboard clutter is identical across all 8 frames (`0..7`)
    and independent of `(h, b, c)`, so `FrozenPCARidgePredictor` can predict and cancel it in
    `r = z - p`, while raw `z` remains strongly interfered with by the static clutter.
    """

    def __init__(
        self,
        n_distractors: int = 5,
        marker_amp: float = 0.06,
        clutter_amp: float = 0.25,
        base_seed: int = 2027,
    ):
        super().__init__(n_distractors=n_distractors, marker_amp=marker_amp, base_seed=base_seed)
        if not (0.0 <= clutter_amp <= 0.32):
            raise ValueError(f"clutter_amp must be in [0.0, 0.32], got {clutter_amp}")
        if not (0.0 < marker_amp <= 0.20):
            raise ValueError(f"marker_amp must be in (0.0, 0.20], got {marker_amp}")
        self.clutter_amp = float(clutter_amp)

    def _build_static_clutter(self, scene_id: Union[int, str]) -> np.ndarray:
        """Build deterministic `(3, 256, 256)` 16x16-patch static clutter for `(64:320, 64:320)`."""
        rng_cl = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 4109)
        clutter = np.zeros((3, 256, 256), dtype=np.float32)
        g16 = np.arange(16)
        stripe = ((g16 // 2) % 2).astype(np.float32) * 2.0 - 1.0
        pat_h = np.broadcast_to(stripe[:, None], (16, 16))
        pat_v = np.broadcast_to(stripe[None, :], (16, 16))
        pat_c = stripe[:, None] * stripe[None, :]
        patterns = (pat_h, pat_v, pat_c)

        for pr in range(16):
            for pc in range(16):
                orient = int(rng_cl.integers(0, 3))
                sign = 1.0 if int(rng_cl.integers(0, 2)) == 0 else -1.0
                strength = float(rng_cl.uniform(0.65, 0.95)) * self.clutter_amp
                rgb_w = rng_cl.choice([-1.0, 1.0], size=3).astype(np.float32) * rng_cl.uniform(0.7, 1.0, size=3).astype(np.float32)
                dc = rng_cl.uniform(-0.20, 0.20, size=(3, 1, 1)).astype(np.float32) * self.clutter_amp
                patch = patterns[orient] * (sign * strength)
                y0, y1 = pr * 16, (pr + 1) * 16
                x0, x1 = pc * 16, (pc + 1) * 16
                clutter[:, y0:y1, x0:x1] = dc + rgb_w[:, None, None] * patch[None, :, :]
        return clutter

    def render_clip(self, scene_id: Union[int, str], h: int, b: int, c: int) -> torch.Tensor:
        if h not in (0, 1) or b not in (0, 1) or c not in (0, 1):
            raise ValueError(f"Expected binary (h, b, c) in {{0, 1}}, got {(h, b, c)}")

        layout = self.get_layout(scene_id)
        rng_bg = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 991)
        yy = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]
        phase_x = float(rng_bg.uniform(0.0, 2.0 * math.pi))
        phase_y = float(rng_bg.uniform(0.0, 2.0 * math.pi))
        base_r = np.broadcast_to(0.50 + 0.035 * np.sin(2.0 * math.pi * xx + phase_x), (self.height, self.width))
        base_g = np.broadcast_to(0.50 + 0.035 * np.cos(2.0 * math.pi * yy + phase_y), (self.height, self.width))
        base_b = 0.50 + 0.030 * np.sin(2.0 * math.pi * (xx + yy))

        m_lo, m_hi = self.mask_bounds_px
        static_clutter = self._build_static_clutter(scene_id)

        clip = np.zeros((3, self.frames, self.height, self.width), dtype=np.float32)
        for t in range(self.frames):
            tf = float(t) / max(1, self.frames - 1)
            frame = np.stack(
                [
                    base_r + 0.010 * math.sin(2.0 * math.pi * tf),
                    base_g + 0.010 * math.cos(2.0 * math.pi * tf),
                    base_b.copy(),
                ],
                axis=0,
            )
            if h == 0:
                frame[:, 8:56, 8:56] = np.array([0.08, 0.78, 0.94], dtype=np.float32)[:, None, None]
                frame[:, 26:38, 14:50] = np.array([0.04, 0.18, 0.34], dtype=np.float32)[:, None, None]
            else:
                frame[:, 8:56, 8:56] = np.array([0.96, 0.58, 0.08], dtype=np.float32)[:, None, None]
                frame[:, 14:50, 26:38] = np.array([0.38, 0.14, 0.02], dtype=np.float32)[:, None, None]
            if c == 0:
                frame[:, 328:376, 328:376] = np.array([0.10, 0.86, 0.34], dtype=np.float32)[:, None, None]
                frame[:, 340:364, 340:364] = np.array([0.04, 0.28, 0.12], dtype=np.float32)[:, None, None]
            else:
                frame[:, 328:376, 328:376] = np.array([0.92, 0.16, 0.80], dtype=np.float32)[:, None, None]
                frame[:, 346:358, 334:370] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
                frame[:, 334:370, 346:358] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
            frame[:, m_lo:m_hi, m_lo:m_hi] += static_clutter
            clip[:, t] = frame

        rng_d = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 3571)
        t_start = self.frames - self.mask_frames
        for dpr, dpc in layout["distractor_rcs"]:
            sy0, sy1, sx0, sx1 = self._slot_bounds(dpr, dpc)
            phase = float(rng_d.uniform(0.0, 2.0 * math.pi))
            mode_pat = int(rng_d.integers(0, 3))
            for t in range(t_start, self.frames):
                ltf = float(t - t_start) / max(1, self.mask_frames - 1)
                cy = sy0 + 32 + int(round(6.0 * math.sin(2.0 * math.pi * ltf + phase)))
                cx = sx0 + 32 + int(round(6.0 * math.cos(2.0 * math.pi * ltf + phase)))
                by0, by1 = max(sy0 + 2, cy - 24), min(sy1 - 2, cy + 24)
                bx0, bx1 = max(sx0 + 2, cx - 24), min(sx1 - 2, cx + 24)
                col1 = rng_d.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
                col1[int(rng_d.integers(0, 3))] = 0.98
                col1[int(rng_d.integers(0, 3))] = 0.02
                col2 = 1.0 - col1
                clip[:, t, by0:by1, bx0:bx1] = col1
                if mode_pat == 0:
                    clip[:, t, by0:by1:3, bx0:bx1] = col2
                elif mode_pat == 1:
                    clip[:, t, by0:by1, bx0:bx1:3] = col2
                else:
                    clip[:, t, by0:by1:4, bx0:bx1:4] = col2

        my0, my1, mx0, mx1 = layout["marker_bbox"]
        grid_idx = np.arange(16)
        stripe = ((grid_idx // 2) % 2).astype(np.float32) * 2.0 - 1.0
        pat = np.broadcast_to(stripe[:, None] if b == 0 else stripe[None, :], (16, 16))
        for t in (6, 7):
            patch_bg = clip[:, t, my0:my1, mx0:mx1]
            clip[:, t, my0:my1, mx0:mx1] = np.clip(patch_bg + self.marker_amp * pat[None, :, :], 0.0, 1.0)

        return torch.from_numpy(np.clip(clip, 0.0, 1.0))


class LowFreqPredictableBgB2Renderer(MinorityDistractorB2Renderer):
    """Block 3 + 5 distractor renderer with strong smooth scene-wide low-frequency background.

    Each scene samples per-channel DC shifts and smooth low-frequency spatial sine waves visible
    across both outer unmasked borders (`0:64`, `320:384`) and unmasked frames (`0..3`),
    so `FrozenPCARidgePredictor` can predict and subtract the background in `r = z - p`,
    while raw `z` retains large predictable background variance.
    """

    def __init__(
        self,
        n_distractors: int = 5,
        marker_amp: float = 0.09,
        bg_amp: float = 0.24,
        base_seed: int = 2027,
    ):
        super().__init__(n_distractors=n_distractors, marker_amp=marker_amp, base_seed=base_seed)
        if not (0.0 <= bg_amp <= 0.32):
            raise ValueError(f"bg_amp must be in [0.0, 0.32], got {bg_amp}")
        if not (0.0 < marker_amp <= 0.16):
            raise ValueError(f"marker_amp must be in (0.0, 0.16], got {marker_amp}")
        self.bg_amp = float(bg_amp)

    def _build_lowfreq_base(self, scene_id: Union[int, str]) -> np.ndarray:
        rng_bg = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 5209)
        yy = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]
        freqs = np.array([-2.0, -1.5, -1.0, 1.0, 1.5, 2.0], dtype=np.float32)

        channels = []
        for _ in range(3):
            dc = float(rng_bg.uniform(-0.55, 0.55)) * self.bg_amp
            fx = float(rng_bg.choice(freqs))
            fy = float(rng_bg.choice(freqs))
            phase = float(rng_bg.uniform(0.0, 2.0 * math.pi))
            amp = float(rng_bg.uniform(0.30, 0.45)) * self.bg_amp
            ch = 0.50 + dc + amp * np.sin(2.0 * math.pi * (fx * xx + fy * yy) + phase)
            channels.append(ch.astype(np.float32))
        return np.stack(channels, axis=0)

    def render_clip(self, scene_id: Union[int, str], h: int, b: int, c: int) -> torch.Tensor:
        if h not in (0, 1) or b not in (0, 1) or c not in (0, 1):
            raise ValueError(f"Expected binary (h, b, c) in {{0, 1}}, got {(h, b, c)}")

        layout = self.get_layout(scene_id)
        base_rgb = self._build_lowfreq_base(scene_id)

        clip = np.zeros((3, self.frames, self.height, self.width), dtype=np.float32)
        for t in range(self.frames):
            tf = float(t) / max(1, self.frames - 1)
            frame = base_rgb.copy()
            frame[0] += 0.008 * math.sin(2.0 * math.pi * tf)
            frame[1] += 0.008 * math.cos(2.0 * math.pi * tf)
            if h == 0:
                frame[:, 8:56, 8:56] = np.array([0.08, 0.78, 0.94], dtype=np.float32)[:, None, None]
                frame[:, 26:38, 14:50] = np.array([0.04, 0.18, 0.34], dtype=np.float32)[:, None, None]
            else:
                frame[:, 8:56, 8:56] = np.array([0.96, 0.58, 0.08], dtype=np.float32)[:, None, None]
                frame[:, 14:50, 26:38] = np.array([0.38, 0.14, 0.02], dtype=np.float32)[:, None, None]
            if c == 0:
                frame[:, 328:376, 328:376] = np.array([0.10, 0.86, 0.34], dtype=np.float32)[:, None, None]
                frame[:, 340:364, 340:364] = np.array([0.04, 0.28, 0.12], dtype=np.float32)[:, None, None]
            else:
                frame[:, 328:376, 328:376] = np.array([0.92, 0.16, 0.80], dtype=np.float32)[:, None, None]
                frame[:, 346:358, 334:370] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
                frame[:, 334:370, 346:358] = np.array([0.98, 0.92, 0.96], dtype=np.float32)[:, None, None]
            clip[:, t] = frame

        rng_d = np.random.default_rng(_scene_seed(scene_id, self.base_seed) + 3571)
        t_start = self.frames - self.mask_frames
        for dpr, dpc in layout["distractor_rcs"]:
            sy0, sy1, sx0, sx1 = self._slot_bounds(dpr, dpc)
            phase = float(rng_d.uniform(0.0, 2.0 * math.pi))
            mode_pat = int(rng_d.integers(0, 3))
            for t in range(t_start, self.frames):
                ltf = float(t - t_start) / max(1, self.mask_frames - 1)
                cy = sy0 + 32 + int(round(6.0 * math.sin(2.0 * math.pi * ltf + phase)))
                cx = sx0 + 32 + int(round(6.0 * math.cos(2.0 * math.pi * ltf + phase)))
                by0, by1 = max(sy0 + 2, cy - 24), min(sy1 - 2, cy + 24)
                bx0, bx1 = max(sx0 + 2, cx - 24), min(sx1 - 2, cx + 24)
                col1 = rng_d.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
                col1[int(rng_d.integers(0, 3))] = 0.98
                col1[int(rng_d.integers(0, 3))] = 0.02
                col2 = 1.0 - col1
                clip[:, t, by0:by1, bx0:bx1] = col1
                if mode_pat == 0:
                    clip[:, t, by0:by1:3, bx0:bx1] = col2
                elif mode_pat == 1:
                    clip[:, t, by0:by1, bx0:bx1:3] = col2
                else:
                    clip[:, t, by0:by1:4, bx0:bx1:4] = col2

        my0, my1, mx0, mx1 = layout["marker_bbox"]
        grid_idx = np.arange(16)
        stripe = ((grid_idx // 2) % 2).astype(np.float32) * 2.0 - 1.0
        pat = np.broadcast_to(stripe[:, None] if b == 0 else stripe[None, :], (16, 16))
        for t in (6, 7):
            patch_bg = clip[:, t, my0:my1, mx0:mx1]
            clip[:, t, my0:my1, mx0:mx1] = np.clip(patch_bg + self.marker_amp * pat[None, :, :], 0.0, 1.0)

        return torch.from_numpy(np.clip(clip, 0.0, 1.0))


def verify_locality_renderer_cue_flip(
    renderer: LocalityB2ClipRenderer,
    n_pairs: int = 8,
    mask_patch_bounds: Tuple[int, int, int, int] = (4, 20, 4, 20),
) -> Dict[str, float]:
    """Verify exact slice-2 cue-flip isolation with zero leakage into unmasked, slice-1, or distractor pixels."""
    m_lo, m_hi = renderer.mask_bounds_px
    outside_max, slice1_max, dist_max, mask_diff_max, mean_shift_max = 0.0, 0.0, 0.0, 0.0, 0.0
    for i in range(n_pairs):
        sid = f"verify_{i:03d}"
        c0 = renderer.render_clip(sid, h=i % 2, b=0, c=(i // 2) % 2)
        c1 = renderer.render_clip(sid, h=i % 2, b=1, c=(i // 2) % 2)
        diff = (c1 - c0).abs()
        mask = torch.zeros_like(diff, dtype=torch.bool)
        mask[:, 6:8, m_lo:m_hi, m_lo:m_hi] = True
        outside_max = max(outside_max, float(diff[~mask].max().item()))
        slice1_max = max(slice1_max, float(diff[:, 4:6].max().item()))
        layout = renderer.get_layout(sid)
        for dpr, dpc in layout["distractor_rcs"]:
            sy0, sy1, sx0, sx1 = renderer._slot_bounds(dpr, dpc)
            dist_max = max(dist_max, float(diff[:, 4:8, sy0:sy1, sx0:sx1].max().item()))
        m0 = apply_center_pixel_mask(c0.unsqueeze(0), mask_patch_bounds, renderer.mask_frames, 16)
        m1 = apply_center_pixel_mask(c1.unsqueeze(0), mask_patch_bounds, renderer.mask_frames, 16)
        mask_diff_max = max(mask_diff_max, float((m1 - m0).abs().max().item()))
        mean_shift_max = max(mean_shift_max, float((c1[:, 6:8].mean() - c0[:, 6:8].mean()).abs().item()))
    assert outside_max == 0.0, f"Outside-mask slice-2 leakage detected: {outside_max}"
    assert slice1_max == 0.0, f"Slice-1 (frames 4-5) leakage detected: {slice1_max}"
    assert dist_max == 0.0, f"Distractor leakage detected: {dist_max}"
    assert mask_diff_max == 0.0, f"masked_clip differs between b=0 and b=1: {mask_diff_max}"
    return {
        "outside_mask_max_diff": outside_max,
        "slice1_frame4_5_max_diff": slice1_max,
        "distractor_max_diff": dist_max,
        "masked_clip_max_diff": mask_diff_max,
        "marker_mean_rgb_shift": mean_shift_max,
    }
