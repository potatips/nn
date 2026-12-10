"""Tests for Task 1 (Buổi 1 · Tensor và training): shapes, byte budget, training loop, and gradcheck."""

import torch

from b2_foundations.task1_toy_pipeline import (
    B2PipelineConfig,
    compute_byte_budget,
    run_finite_difference_gradcheck,
    run_toy_training_demo,
    select_slots,
    trace_toy_pipeline_shapes,
)


def test_compute_byte_budget():
    bb = compute_byte_budget(M=32, D=128, dtype_bytes=2)
    assert bb["vector_bytes"] == 8192
    assert bb["type_bit_bytes"] == 4
    assert bb["total_bytes_per_clip"] == 8196


def test_trace_toy_pipeline_shapes():
    res = trace_toy_pipeline_shapes(batch_size=2, seed=17)
    step_map = {name: shape for name, shape, _, _ in res["steps"]}

    assert step_map["1. raw_clip"] == (2, 3, 8, 384, 384)
    assert step_map["3. obs_tubelet_grid"] == (2, 4, 24, 24, 192)
    assert step_map["5. obs_pooled"] == (2, 32, 192)
    assert step_map["7. pca_observed_z"] == (2, 32, 128)
    assert step_map["9. ridge_pred_p"] == (2, 32, 128)
    assert step_map["10. residual_r"] == (2, 32, 128)
    assert step_map["11. allocator_concat"] == (2, 32, 272)
    assert step_map["12. allocator_scores"] == (2, 32)
    assert step_map["13. slot_type_mask_s"] == (2, 32)
    assert step_map["15. decoder_seq"] == (2, 33, 128)
    assert step_map["18. binary_logits"] == (2, 1)

    assert res["p_plus_r_minus_z_max_err"] < 1e-5
    assert res["non_mask_pixel_max_diff"] == 0.0
    assert res["byte_budget"]["total_bytes_per_clip"] == 8196

    pc = res["param_counts"]
    assert pc["encoder_trainable"] == 0
    assert pc["pca_ridge_trainable"] == 0
    assert pc["allocator_trainable"] > 0
    assert pc["decoder_trainable"] > 0


def test_select_slots_dynamic_vs_exact_k():
    scores = torch.tensor(
        [
            [-1.0, 0.5, -0.2, 2.0, 0.1, -3.0],
            [-0.5, -0.2, -0.9, -1.2, -0.1, -0.8],
        ]
    )
    dyn = select_slots(scores, K=2, exact_k=False)
    assert dyn[0].sum().item() == 2.0
    assert dyn[0, 3].item() == 1.0 and dyn[0, 1].item() == 1.0
    assert dyn[1].sum().item() == 0.0  # all negative -> dynamic K selects 0

    ex = select_slots(scores, K=2, exact_k=True)
    assert ex[0].sum().item() == 2.0
    assert ex[1].sum().item() == 2.0


def test_toy_training_demo_decreases_loss():
    res = run_toy_training_demo(steps=25, batch_size=32, seed=17)
    assert res["allocator_final_loss"] < res["allocator_initial_loss"] * 0.6
    assert res["decoder_final_loss"] < res["decoder_initial_loss"] * 0.5
    assert res["decoder_final_train_acc"] >= 0.85


def test_finite_difference_gradcheck_passes():
    gc = run_finite_difference_gradcheck(seed=17, eps=1e-6)
    assert gc["passed"] is True
    assert gc["alloc_exhaustive_gradcheck"] is True
    assert gc["decoder_exhaustive_gradcheck"] is True
    assert gc["max_rel_err"] < 1e-5
