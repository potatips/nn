"""Tests for Task 4 (Architecture Verification): V-JEPA 2.1 ViT-B/16 (384x384) on CPU."""

import math

import torch

from b2_foundations.task4_vjepa21_arch import (
    VJEPA21PredictorSpec,
    VJEPA21ViTB16Encoder,
    plot_vjepa21_feature_map,
    trace_vjepa21_8frame_feature_map,
)


def test_vjepa21_vitb16_exact_config_and_param_count():
    enc = VJEPA21ViTB16Encoder(num_frames=8, seed=17, frozen=True)
    pb = enc.parameter_breakdown()

    assert enc.img_height == 384 and enc.img_width == 384
    assert enc.patch_size == 16 and enc.tubelet_size == 2
    assert enc.embed_dim == 768 and enc.depth == 12 and enc.num_heads == 12
    assert enc.img_temporal_dim_size == 1
    assert enc.patch_embed_img is not None
    assert pb["total"] == 86_833_152
    assert pb["trainable"] == 0
    assert pb["frozen"] == 86_833_152

    attn0 = enc.blocks[0].attn
    assert attn0.d_dim == 20 and attn0.h_dim == 20 and attn0.w_dim == 20
    assert attn0.interpolate_rope is True
    assert attn0.pretrained_grid_size == 16

    spec = VJEPA21PredictorSpec()
    assert spec.checkpoint_key == "ema_encoder"
    assert spec.predictor_embed_dim == 384
    assert spec.depth == 12 and spec.num_heads == 12
    assert spec.num_mask_tokens == 8
    assert spec.teacher_embed_dim == 1664
    assert spec.out_embed_dim == 1664


def test_vjepa21_deterministic_init_eval_and_image_mode():
    enc1 = VJEPA21ViTB16Encoder(num_frames=8, seed=17, frozen=True)
    enc2 = VJEPA21ViTB16Encoder(num_frames=8, seed=17, frozen=True)

    for (k1, v1), (k2, v2) in zip(enc1.state_dict().items(), enc2.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)
    assert enc1.training is False
    assert all(not p.requires_grad for p in enc1.parameters())

    # Single-frame image mode routes through patch_embed_img (tubelet_size=1)
    img = torch.randn(1, 3, 1, 384, 384)
    img_tok = enc1(img)
    assert tuple(img_tok.shape) == (1, 576, 768)


def test_vjepa21_8frame_and_16frame_trace_and_plot(tmp_path):
    res = trace_vjepa21_8frame_feature_map(seed=17, include_16frame_comparison=True)
    assert res["supports_8_frames"] is True
    assert res["weights_downloaded"] is False
    assert res["param_count"] == 86_833_152
    assert res["cpu_latency_ms_8f"] > 0.0
    assert res["cpu_latency_ms_16f"] > 0.0

    stage_map = {name: shape for name, shape, _ in res["stage_shapes"]}
    assert stage_map["1. raw_clip"] == (1, 3, 8, 384, 384)
    assert stage_map["2. patch_embed_3d"] == (1, 2304, 768)
    assert stage_map["3. transformer_out"] == (1, 2304, 768)
    assert stage_map["4. grid_4d"] == (1, 4, 24, 24, 768)
    assert stage_map["5. mask_slice_crop"] == (1, 2, 16, 16, 768)
    assert stage_map["6. pooled_masked_slots"] == (1, 32, 768)

    comp = {row["num_frames"]: row for row in res["frame_comparison"]}
    assert comp[8]["grid_shape"] == (1, 4, 24, 24, 768)
    assert comp[16]["token_seq_shape"] == (1, 4608, 768)
    assert comp[16]["grid_shape"] == (1, 8, 24, 24, 768)
    assert comp[16]["pooled_masked_shape"] == (1, 32, 768)

    assert len(res["slice_stats"]) == 4
    for st in res["slice_stats"]:
        assert math.isclose(st["l2_norm_mean"], math.sqrt(768), abs_tol=1e-2)
        assert st["pre_ln_l2_norm_std"] > 0.0

    out_png = plot_vjepa21_feature_map(res, tmp_path / "task4_feat.png")
    assert out_png.exists() and out_png.stat().st_size > 10_000
