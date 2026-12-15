"""Tests for Task 6 (Notebook CPU Readiness B2): DraftB2ClipRenderer, cue-flip, and readiness helpers."""

import gc
import math

import torch

from b2_foundations.task6_cpu_readiness import (
    DraftB2ClipRenderer,
    plot_renderer_cue_flip_check,
    run_byte_budget_calculator_table,
    run_dummy_scoring_and_bootstrap,
    run_exact_cue_flip_check,
    run_four_cell_readiness_table,
    run_hand_worked_swap_and_dummy_decoder,
)


def test_draft_renderer_layout_and_128_smoke_batch():
    renderer = DraftB2ClipRenderer(base_seed=2027)
    clip = renderer.render_clip("scene_0001", h=0, b=1, c=0)
    assert tuple(clip.shape) == (3, 8, 384, 384)
    assert clip.dtype == torch.float32
    assert float(clip.min().item()) >= 0.0
    assert float(clip.max().item()) <= 1.0

    # Verify spatial cue variation across scenes so Fixed Top-K fails
    seen_slots = set()
    for i in range(32):
        layout = renderer.get_scene_layout(f"scene_{i:04d}")
        seen_slots.add(layout.cue_slot_rc)
        y0, y1, x0, x1 = layout.marker_bbox
        assert 80 <= y0 < y1 <= 304
        assert 80 <= x0 < x1 <= 304
        assert 6 <= layout.n_distractors <= 10
        assert layout.cue_slot_rc not in layout.distractor_slots_rc
    assert len(seen_slots) >= 8

    # Task 9 reusable 128-clip smoke batch
    smoke = renderer.render_batch_for_smoke_test(n_clips=128, seed=17)
    assert tuple(smoke["clips"].shape) == (128, 3, 8, 384, 384)
    assert smoke["clips"].dtype == torch.float32
    assert int(smoke["b"].sum().item()) == 64
    assert int(smoke["h"].sum().item()) == 64
    assert all(6 <= nd <= 10 for nd in smoke["n_distractors"])
    del smoke
    gc.collect()


def test_exact_cue_flip_check_toy_and_vjepa21():
    res = run_exact_cue_flip_check(n_pairs=16, seed=17, run_vjepa21_check=True)
    assert res["passed"] is True
    assert res["n_pairs"] == 16
    assert res["outside_mask_max_diff"] == 0.0
    assert res["inside_mask_min_diff"] > 0.1
    assert res["min_marker_margin_px"] >= 16
    assert res["distractor_max_diff"] == 0.0
    assert res["masked_clip_max_diff"] == 0.0
    assert res["toy_masked_feature_max_diff"] <= 1e-5
    assert res["vjepa21_masked_feature_max_diff"] <= 1e-5
    assert res["masked_feature_max_diff"] <= 1e-5
    assert res["toy_observed_feature_min_diff"] > 0.05
    assert res["vjepa21_observed_feature_max_diff"] > 0.01


def test_unified_readiness_helpers_and_plot(tmp_path):
    four_cell = run_four_cell_readiness_table(n_train=200, n_dev=40, n_test=200, K=8, seed=17)
    assert four_cell["predictive_gap_G"] >= 25.0
    assert four_cell["b2_gap_recovery_pct"] >= 60.0
    by_key = {r["key"]: r for r in four_cell["rows"]}
    assert by_key["residual_norm_topk"]["cue_recall_pct"] < 15.0
    assert by_key["b2_paired_swap"]["mismatch_recall_pct"] >= 85.0

    swap_dec = run_hand_worked_swap_and_dummy_decoder(n_clips=64, seed=17)
    assert math.isclose(swap_dec["delta_page4_exact"], math.log(0.65 / 0.30), rel_tol=1e-9)
    assert swap_dec["dummy_tensor_shapes"]["p"] == (64, 32, 128)
    assert swap_dec["dummy_tensor_shapes"]["mixed_slots"] == (64, 32, 128)
    assert swap_dec["dummy_tensor_shapes"]["decoder_logits"] == (64, 1)
    assert swap_dec["max_selected_slots"] <= 8
    assert swap_dec["allocator_final_loss"] < swap_dec["allocator_initial_loss"]
    assert swap_dec["decoder_final_loss"] < swap_dec["decoder_initial_loss"]

    budgets = run_byte_budget_calculator_table()
    budget_map = {(r["M"], r["K"], r["dtype"]): r["total_bytes_per_clip"] for r in budgets}
    assert budget_map[(32, 8, "FP16")] == 8196
    assert budget_map[(32, 8, "FP32")] == 16388
    assert budget_map[(32, 8, "INT8")] == 4100
    assert budget_map[(16, 4, "FP16")] == 4098
    assert budget_map[(64, 16, "FP16")] == 16392

    scoring = run_dummy_scoring_and_bootstrap(n_scenes=300, n_resamples=500, seed=2027)
    assert scoring["scenarios"]["go"]["verdict"] == "GO"
    assert scoring["scenarios"]["pivot"]["verdict"] == "PIVOT"
    assert scoring["scenarios"]["inconclusive"]["verdict"] == "INCONCLUSIVE"
    assert scoring["scenarios"]["no_go"]["verdict"] == "NO-GO"

    out_png = plot_renderer_cue_flip_check(tmp_path / "task6_cue.png")
    assert out_png.exists() and out_png.stat().st_size > 10_000
