"""Tests for VJEPA21ViTB16Encoder early-exit layers, LocalityB2ClipRenderer, and notebook Cell 10."""

import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from b2_foundations.locality_renderer import (
    LocalityB2ClipRenderer,
    LowFreqPredictableBgB2Renderer,
    MinorityDistractorB2Renderer,
    PredictableClutterB2Renderer,
    verify_locality_renderer_cue_flip,
)
from b2_foundations.task1_toy_pipeline import apply_center_pixel_mask
from b2_foundations.task4_vjepa21_arch import VJEPA21ViTB16Encoder


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "b2_locality_direction1_direction2_probe.ipynb"


def test_vjepa21_early_exit_extract_layer_shapes_and_skip_blocks():
    enc = VJEPA21ViTB16Encoder(num_frames=8, seed=17, frozen=True)
    clip = torch.rand(1, 3, 8, 384, 384)

    # Verify blocks[3] is NOT executed when extract_layer="block_03"
    calls = {"block4": 0}
    handle = enc.blocks[3].register_forward_hook(lambda _m, _i, _o: calls.__setitem__("block4", calls["block4"] + 1))
    try:
        tok_b3 = enc(clip, extract_layer="block_03")
        assert tuple(tok_b3.shape) == (1, 2304, 768)
        assert calls["block4"] == 0

        tok_pe = enc(clip, extract_layer="patch_embed")
        assert tuple(tok_pe.shape) == (1, 2304, 768)
        assert calls["block4"] == 0

        grid_b3, pool_b3 = enc.encode_grid_and_pool(clip, extract_layer="block_03")
        assert tuple(grid_b3.shape) == (1, 4, 24, 24, 768)
        assert tuple(pool_b3.shape) == (1, 32, 768)
        assert calls["block4"] == 0

        multi = enc.encode_multilayer_and_pool(clip, layers=("patch_embed", "block_01", "block_03", "block_12"))
        assert set(multi.keys()) == {"patch_embed", "block_01", "block_03", "block_12"}
        assert calls["block4"] == 1  # only block_12 triggered block4

        assert float((multi["block_03"] - pool_b3).abs().max().item()) < 1e-5
        _, pool_b12_default = enc.encode_grid_and_pool(clip)
        assert float((multi["block_12"] - pool_b12_default).abs().max().item()) < 1e-5
    finally:
        handle.remove()

    # default_extract_layer matches explicit extract_layer
    enc_b3 = VJEPA21ViTB16Encoder(num_frames=8, seed=17, frozen=True, default_extract_layer="block_03")
    assert enc_b3.parameter_breakdown()["total"] == 86_833_152
    _, pool_b3_def = enc_b3.encode_grid_and_pool(clip)
    assert float((pool_b3_def - pool_b3).abs().max().item()) < 1e-5


def test_vjepa21_early_exit_validation_errors():
    enc = VJEPA21ViTB16Encoder(num_frames=8, seed=17, frozen=True)
    clip = torch.rand(1, 3, 8, 384, 384)
    for bad in ("block_00", "block_13", "unknown", "block_abc"):
        try:
            enc(clip, extract_layer=bad)
            raise AssertionError(f"Expected ValueError for extract_layer={bad!r}")
        except ValueError:
            pass

    try:
        enc(clip, training=True, extract_layer="block_03")
        raise AssertionError("Expected ValueError for training=True with early-exit extract_layer")
    except ValueError:
        pass


def test_locality_renderer_cue_flip_and_notebook_parity():
    r_base = LocalityB2ClipRenderer(mode="baseline", base_seed=2027)
    r_hard = LocalityB2ClipRenderer(mode="hard_local", base_seed=2027)

    chk_b = verify_locality_renderer_cue_flip(r_base, n_pairs=6)
    chk_h = verify_locality_renderer_cue_flip(r_hard, n_pairs=6)
    assert chk_b["outside_mask_max_diff"] == 0.0
    assert chk_h["outside_mask_max_diff"] == 0.0
    assert chk_h["slice1_frame4_5_max_diff"] == 0.0
    assert chk_h["distractor_max_diff"] == 0.0
    assert chk_h["masked_clip_max_diff"] == 0.0
    assert chk_h["marker_mean_rgb_shift"] < 1e-4

    lay_h = r_hard.get_layout("train_0001")
    assert lay_h["n_distractors"] == 13
    y0, y1, x0, x1 = lay_h["marker_bbox"]
    assert (y1 - y0, x1 - x0) == (16, 16)
    assert 80 <= y0 < y1 <= 304 and 80 <= x0 < x1 <= 304
    assert len(r_hard.get_distractor_slots_m32("train_0001")) == 26

    # Shared masked_clip identity between baseline and hard_local
    mc_b = apply_center_pixel_mask(r_base.render_clip("shared_0", 0, 0, 1).unsqueeze(0), (4, 20, 4, 20), 4, 16)
    mc_h = apply_center_pixel_mask(r_hard.render_clip("shared_0", 0, 1, 1).unsqueeze(0), (4, 20, 4, 20), 4, 16)
    assert float((mc_b - mc_h).abs().max().item()) == 0.0

    # Pixel-level parity against Cell 2 of the notebook
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell2_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "b2_loc_cell_02"))
    # Execute only up to LocalityB2ClipRenderer definition to avoid running full plotting in unit test
    prefix_src = cell2_src.split("render_base = LocalityB2ClipRenderer")[0]
    ns = {
        "__builtins__": __builtins__,
        "hashlib": __import__("hashlib"),
        "math": __import__("math"),
        "np": np,
        "torch": torch,
        "Any": __import__("typing").Any,
        "Dict": __import__("typing").Dict,
        "Tuple": __import__("typing").Tuple,
        "Union": __import__("typing").Union,
    }
    exec(prefix_src, ns)
    nb_hard = ns["LocalityB2ClipRenderer"](mode="hard_local", base_seed=2027)
    assert float((nb_hard.render_clip("parity_1", 1, 0, 1) - r_hard.render_clip("parity_1", 1, 0, 1)).abs().max().item()) == 0.0


def test_notebook_cell10_resnorm_runs_cleanly_on_synthetic_bundle():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell4_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "b2_loc_cell_04"))
    cell10_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "b2_loc_cell_10"))
    ast.parse(cell10_src)

    rng = np.random.default_rng(17)
    layers = ("patch_embed", "block_01", "block_03", "block_06", "block_09", "block_12")
    n_tr, n_dv = 16, 12
    render_b = LocalityB2ClipRenderer(mode="baseline", base_seed=2027)
    render_h = LocalityB2ClipRenderer(mode="hard_local", base_seed=2027)
    dev_scenes = [{"scene_id": f"dv_{i:03d}"} for i in range(n_dv)]

    def _make_bundle_and_ds(rnd):
        y_tr = np.array([i % 2 for i in range(n_tr)], dtype=np.int64)
        y_dv = np.array([i % 2 for i in range(n_dv)], dtype=np.int64)
        mkr_tr = np.array([16 + (i % 16) for i in range(n_tr)], dtype=np.int64)
        mkr_dv = np.array([rnd.get_layout(s["scene_id"])["marker_slot_slice2"] for s in dev_scenes], dtype=np.int64)
        bundle = {}
        res_d = {}
        for lyr in layers:
            p_tr = rng.normal(0, 0.2, size=(n_tr, 32, 128)).astype(np.float32)
            p_dv = rng.normal(0, 0.2, size=(n_dv, 32, 128)).astype(np.float32)
            r_tr = rng.normal(0, 0.2, size=(n_tr, 32, 128)).astype(np.float32)
            r_dv = rng.normal(0, 0.2, size=(n_dv, 32, 128)).astype(np.float32)
            bundle[lyr] = {"p_pca_tr": p_tr, "p_pca_dv": p_dv, "r_pca_tr": r_tr, "r_pca_dv": r_dv}
            res_d[lyr] = {
                "r_pca": {"marker": 100.0},
                "headroom_r": {"fixed_k8_mean": 55.0, "random_k8_mean": 52.0},
            }
        ds_tr = {"y_b": y_tr, "marker_slot": mkr_tr, "scene_idx": np.arange(n_tr) // 2}
        ds_dv = {"y_b": y_dv, "marker_slot": mkr_dv, "scene_idx": np.arange(n_dv)}
        return bundle, ds_tr, ds_dv, res_d

    b_base, ds_tr_b, ds_dv_b, res_base = _make_bundle_and_ds(render_b)
    b_hard, ds_tr_h, ds_dv_h, res_hard = _make_bundle_and_ds(render_h)

    ns = {
        "__builtins__": __builtins__,
        "Any": __import__("typing").Any,
        "Dict": __import__("typing").Dict,
        "List": __import__("typing").List,
        "np": np,
        "torch": torch,
        "plt": plt,
        "time": __import__("time"),
        "LocalityB2ClipRenderer": LocalityB2ClipRenderer,
        "LAYER_SPECS": layers,
        "LAYER_LABELS": {k: k for k in layers},
        "CONFIG": {"probe_C": 1.0},
        "bundle_base": b_base,
        "bundle_hard": b_hard,
        "ds_tr_base": ds_tr_b,
        "ds_dv_base": ds_dv_b,
        "ds_tr_hard": ds_tr_h,
        "ds_dv_hard": ds_dv_h,
        "render_base": render_b,
        "render_hard": render_h,
        "dev_scenes": dev_scenes,
        "results_base": res_base,
        "results_hard": res_hard,
        "show_fig": lambda fig: plt.close(fig),
    }
    exec(cell4_src, ns)
    exec(cell10_src, ns)
    assert "resnorm_hard" in ns and "block_03" in ns["resnorm_hard"]
    assert 0.0 <= ns["resnorm_hard"]["block_03"]["recall_top8_pct"] <= 100.0


def test_notebook_cell12_minority_renderer_and_step1_norms():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell10_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "b2_loc_cell_10"))
    cell12_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "b2_loc_cell_12"))
    ast.parse(cell12_src)

    # Extract function and class definitions from Cell 12 without triggering full GPU sweep
    prefix_src = cell12_src.split("# --- BƯỚC 1: 0 lượt V-JEPA thêm ---")[0]
    class_src = cell12_src.split("class MinorityDistractorB2Renderer")[1].split("@torch.no_grad()")[0]
    class_src = "class MinorityDistractorB2Renderer" + class_src

    ns = {
        "__builtins__": __builtins__,
        "Any": __import__("typing").Any,
        "Dict": __import__("typing").Dict,
        "List": __import__("typing").List,
        "Sequence": __import__("typing").Sequence,
        "Union": __import__("typing").Union,
        "math": __import__("math"),
        "np": np,
        "torch": torch,
        "LocalityB2ClipRenderer": LocalityB2ClipRenderer,
        "PATCH_ALIGNED_MARKER_START": (96, 144, 224, 272),
        "_scene_seed": __import__("b2_foundations.locality_renderer", fromlist=["_scene_seed"])._scene_seed,
        "_get_distractor_slots_32": None,
    }
    exec(cell10_src.split("def evaluate_resnorm_topk_sweep")[0], ns)
    exec(prefix_src, ns)
    exec(class_src, ns)

    r_base = LocalityB2ClipRenderer(mode="baseline", base_seed=2027)
    r_min = MinorityDistractorB2Renderer(n_distractors=5, marker_amp=0.14, base_seed=2027)
    r_min_nb = ns["MinorityDistractorB2Renderer"](n_distractors=5, marker_amp=0.14, base_seed=2027)
    assert float((r_min.render_clip("parity_m", 0, 1, 0) - r_min_nb.render_clip("parity_m", 0, 1, 0)).abs().max().item()) == 0.0

    chk = verify_locality_renderer_cue_flip(r_min, n_pairs=6)
    assert chk["outside_mask_max_diff"] == 0.0
    assert chk["slice1_frame4_5_max_diff"] == 0.0
    assert chk["distractor_max_diff"] == 0.0
    assert chk["masked_clip_max_diff"] == 0.0
    assert chk["marker_mean_rgb_shift"] < 1e-4

    lay = r_min.get_layout("dv_000")
    assert lay["n_distractors"] == 5
    assert len(r_min.get_distractor_slots_m32("dv_000")) == 10
    mc_b = apply_center_pixel_mask(r_base.render_clip("shared_min", 1, 0, 1).unsqueeze(0), (4, 20, 4, 20), 4, 16)
    mc_m = apply_center_pixel_mask(r_min.render_clip("shared_min", 1, 1, 1).unsqueeze(0), (4, 20, 4, 20), 4, 16)
    assert float((mc_b - mc_m).abs().max().item()) == 0.0

    rng = np.random.default_rng(17)
    dev_scenes = [{"scene_id": f"dv_{i:03d}"} for i in range(6)]
    mkr_dv = np.array([r_min.get_layout(s["scene_id"])["marker_slot_slice2"] for s in dev_scenes], dtype=np.int64)
    bundle = {
        "block_03": {
            "r_pca_dv": rng.normal(0, 0.2, size=(6, 32, 128)).astype(np.float32),
            "z_tho_dv": rng.normal(0, 0.2, size=(6, 32, 768)).astype(np.float32),
        }
    }
    stats = ns["measure_slot_group_norms"](bundle, {"marker_slot": mkr_dv, "scene_idx": np.arange(6)}, r_min, dev_scenes, ("block_03",))
    assert stats["block_03"]["r_marker"] > 0.0
    assert stats["block_03"]["r_empty"] > 0.0
    assert stats["block_03"]["r_distractor"] > 0.0


def test_predictable_clutter_renderer_isolation_and_temporal_consistency():
    r_cl = PredictableClutterB2Renderer(n_distractors=5, marker_amp=0.06, clutter_amp=0.28, base_seed=2027)
    chk = verify_locality_renderer_cue_flip(r_cl, n_pairs=6)
    assert chk["outside_mask_max_diff"] == 0.0
    assert chk["slice1_frame4_5_max_diff"] == 0.0
    assert chk["distractor_max_diff"] == 0.0
    assert chk["masked_clip_max_diff"] == 0.0
    assert chk["marker_mean_rgb_shift"] < 1e-5

    # Static clutter inside frames 0..3 matches frames 4..5 on non-distractor marker slot
    sid = "clutter_test_01"
    clip_a = r_cl.render_clip(sid, h=0, b=0, c=1)
    clip_b = r_cl.render_clip("clutter_test_02", h=0, b=0, c=1)
    y0, y1, x0, x1 = r_cl.get_layout(sid)["marker_bbox"]
    # Between frame 3 (observable) and frame 4 (masked slice 1, no marker yet), only gentle temporal wave differs (<= 0.01)
    bg_diff = float((clip_a[:, 4, y0:y1, x0:x1] - clip_a[:, 3, y0:y1, x0:x1]).abs().max().item())
    assert bg_diff < 0.02, f"Expected static clutter preserved from frame 3 to 4, got diff={bg_diff}"
    scene_diff = float((clip_a[:, 2, 64:320, 64:320] - clip_b[:, 2, 64:320, 64:320]).abs().max().item())
    assert scene_diff > 0.15, f"Expected strong scene-dependent clutter variation, got {scene_diff}"


def test_lowfreq_predictable_bg_renderer_isolation_and_range():
    r_lf = LowFreqPredictableBgB2Renderer(n_distractors=5, marker_amp=0.09, bg_amp=0.26, base_seed=2027)
    chk = verify_locality_renderer_cue_flip(r_lf, n_pairs=6)
    assert chk["outside_mask_max_diff"] == 0.0
    assert chk["slice1_frame4_5_max_diff"] == 0.0
    assert chk["distractor_max_diff"] == 0.0
    assert chk["masked_clip_max_diff"] == 0.0
    assert chk["marker_mean_rgb_shift"] < 1e-5

    sid = "lowfreq_test_01"
    clip_a = r_lf.render_clip(sid, h=0, b=0, c=1)
    clip_b = r_lf.render_clip("lowfreq_test_02", h=0, b=0, c=1)
    y0, y1, x0, x1 = r_lf.get_layout(sid)["marker_bbox"]
    bg_diff = float((clip_a[:, 4, y0:y1, x0:x1] - clip_a[:, 3, y0:y1, x0:x1]).abs().max().item())
    assert bg_diff < 0.02, f"Expected static low-freq bg preserved from frame 3 to 4, got {bg_diff}"
    scene_diff = float((clip_a[:, 2] - clip_b[:, 2]).abs().max().item())
    assert scene_diff > 0.15, f"Expected strong scene-wide bg variation, got {scene_diff}"

