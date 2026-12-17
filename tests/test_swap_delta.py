"""Tests for b2_pilot.swap_delta: candidates, backgrounds, paired passes, cross-fitting, calibration, fake-data signs."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from b2_pilot.fake_slots import make_fake_slots
from b2_pilot.swap_delta import (
    SOURCE_NORM,
    RefDecoderConfig,
    TemperatureScaled,
    compute_swap_deltas,
    cross_fitted_swap_deltas,
    expected_calibration_error,
    fit_temperature,
    grouped_folds,
    pick_background,
    pick_candidates,
    query_probe_fake,
    reference_diagnostics,
    sample_reference_inputs,
    summarize_fake,
    train_reference_decoder,
)


def test_background_has_k_minus_1_other_slots():
    g = torch.Generator().manual_seed(0)
    for candidate in range(32):
        for _ in range(20):
            bg = pick_background(32, candidate, k_max=8, generator=g).tolist()
            assert len(bg) == 7
            assert len(set(bg)) == 7
            assert candidate not in bg
            assert all(0 <= s < 32 for s in bg)


def test_candidates_half_by_norm_then_uniform():
    g = torch.Generator().manual_seed(0)
    norms = torch.zeros(32)
    norms[[3, 11, 17, 29]] = torch.tensor([9.0, 8.0, 7.0, 6.0])
    for _ in range(50):
        cand, source = pick_candidates(norms, 8, g)
        assert cand[:4].tolist() == [3, 11, 17, 29]
        assert (source[:4] == SOURCE_NORM).all()
        assert len(set(cand.tolist())) == 8


def test_reference_inputs_respect_budget():
    g = torch.Generator().manual_seed(0)
    p = torch.randn(300, 32, 4)
    r = torch.randn(300, 32, 4)
    x, slot_type = sample_reference_inputs(p, r, k_max=8, generator=g)
    n_res = slot_type.sum(dim=1)
    assert n_res.max() <= 8
    is_r = slot_type.bool()[..., None]
    raw_rows = (x - (p + r)).abs().amax(dim=(1, 2)) < 1e-6
    mixed = torch.where(is_r, r, p)
    assert (((x - mixed).abs().amax(dim=(1, 2)) < 1e-6) | raw_rows).all()
    assert (n_res[raw_rows] == 0).all()  # raw-only rows carry no residual bits
    assert raw_rows.any() and (n_res > 0).any() and ((n_res == 0) & ~raw_rows).any()


class _SumDecoder(nn.Module):
    """Logit = sum of channel 0 over slots; checks that type bits match the slot contents."""

    def forward(self, x, slot_type, task_id):
        assert torch.equal(slot_type.bool(), x[..., 0] != 0)
        return x[..., 0].sum(dim=-1, keepdim=True)


def test_paired_passes_differ_only_in_candidate():
    n, m = 6, 32
    w = torch.linspace(0.1, 1.0, m)
    p = torch.zeros(n, m, 2)
    r = torch.zeros(n, m, 2)
    r[:, :, 0] = w  # slot s adds w[s] to the logit only when it holds r
    r[:, :, 1] = torch.rand(n, m)  # varies the residual norm ranking
    y = torch.ones(n)
    out = compute_swap_deltas(_SumDecoder(), p, r, torch.zeros(n, dtype=torch.long), y, k_max=8, n_cand=8)

    for i in range(n):
        for j in range(8):
            bg = out["background"][i, j]
            c = int(out["cand"][i, j])
            assert c not in bg.tolist()
            base = float(w[bg].sum())
            expect_p = F.softplus(torch.tensor(-base)).item()
            expect_r = F.softplus(torch.tensor(-(base + float(w[c])))).item()
            assert math.isclose(out["loss_p"][i, j].item(), expect_p, rel_tol=1e-5)
            assert math.isclose(out["loss_r"][i, j].item(), expect_r, rel_tol=1e-5)
    assert (out["delta"] > 0).all()  # every residual pushes the logit toward y = 1


def test_folds_keep_scenes_together_and_rows_scored_by_other_fold():
    data = make_fake_slots(n_clips=40, dim=16, seed=3)
    fold = grouped_folds(data["scene_id"])
    for k in range(0, len(fold), 2):
        assert fold[k] == fold[k + 1]  # both queries of a clip share a fold
    cfg = RefDecoderConfig(max_epochs=1)
    table, decoders, _ = cross_fitted_swap_deltas(
        data["p"], data["r"], data["task_id"], data["y"], fold, cfg=cfg
    )
    assert torch.equal(table["scored_by"], 1 - fold)
    assert table["delta"].shape == (80, 8)
    assert all(not prm.requires_grad for d in decoders.values() for prm in d.parameters())


def test_fake_data_delta_signs():
    """Answer hidden in r of the cue slot helps; replacing the slot that holds c hurts."""
    data = make_fake_slots(n_clips=800, seed=17)
    fold = grouped_folds(data["scene_id"])
    table, _, _ = cross_fitted_swap_deltas(data["p"], data["r"], data["task_id"], data["y"], fold)
    s = summarize_fake(table, data)
    assert s["ask_b/cue"]["n"] > 30 and s["ask_b/cue"]["mean_delta"] > 0.1
    assert s["ask_c/context"]["mean_delta"] < -0.1
    assert abs(s["ask_b/distractor"]["mean_delta"]) < 0.05
    assert abs(s["ask_c/distractor"]["mean_delta"]) < 0.05


class _ScaledLogitDecoder(nn.Module):
    """Stub whose logit is `scale` times the value stored in x[:, 0, 0]."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x, slot_type, task_id):
        return self.scale * x[:, 0, :1]


def test_fit_temperature_undoes_overconfidence():
    g = torch.Generator().manual_seed(0)
    true_logit = 2.0 * torch.randn(20000, generator=g)
    y = torch.bernoulli(torch.sigmoid(true_logit), generator=g)
    x = torch.zeros(20000, 2, 4)
    x[:, 0, 0] = true_logit
    slot_type, task_id = torch.zeros(20000, 2), torch.zeros(20000, dtype=torch.long)
    t = fit_temperature(_ScaledLogitDecoder(3.0), x, slot_type, task_id, y)
    assert abs(t - 3.0) < 0.15  # logits were 3x too large
    assert abs(fit_temperature(_ScaledLogitDecoder(1.0), x, slot_type, task_id, y) - 1.0) < 0.05
    calibrated = TemperatureScaled(_ScaledLogitDecoder(3.0), t)
    assert torch.allclose(calibrated(x[:5], slot_type[:5], task_id[:5]).squeeze(-1), 3.0 * true_logit[:5] / t)


def test_expected_calibration_error():
    y = torch.tensor([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(torch.tensor([20.0, 20.0, -20.0, -20.0]), y) < 1e-6  # sure and right
    assert expected_calibration_error(torch.tensor([20.0, -20.0, 20.0, -20.0]), y) > 0.49  # sure, half wrong


def test_calibrated_reference_decoder_is_frozen_wrapper():
    data = make_fake_slots(n_clips=40, dim=16, seed=5)
    val = {k: make_fake_slots(n_clips=20, dim=16, seed=6)[k] for k in ("p", "r", "task_id", "y")}
    cfg = RefDecoderConfig(max_epochs=2, early_stop=False, calibrate=True)
    dec, hist = train_reference_decoder(data["p"], data["r"], data["task_id"], data["y"], cfg, val=val)
    assert isinstance(dec, TemperatureScaled)
    assert len(hist["train_bce"]) == 2 and len(hist["val_bce"]) == 2 and len(hist["temperature"]) == 1
    assert math.isclose(float(dec.temperature), hist["temperature"][0], rel_tol=1e-6)
    assert all(not prm.requires_grad for prm in dec.parameters())
    diag = reference_diagnostics(dec, val, k_max=8)
    assert set(diag) == {"predictive", "raw", "replace"}
    assert all(0.0 <= v["ece"] <= 1.0 and 0.0 <= v["acc"] <= 1.0 for v in diag.values())
    probe = query_probe_fake(dec, make_fake_slots(n_clips=20, dim=16, seed=6))
    assert 0.0 <= probe["acc_c"] <= 1.0 and 0.0 <= probe["agree_b"] <= 1.0


def test_calibrate_needs_dev_data():
    data = make_fake_slots(n_clips=10, dim=16, seed=7)
    try:
        train_reference_decoder(data["p"], data["r"], data["task_id"], data["y"], RefDecoderConfig(calibrate=True))
    except ValueError:
        return
    raise AssertionError("calibrate without val should fail")
