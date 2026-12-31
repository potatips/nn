"""Unit tests for Task 10 GPU budget calculator and markdown report."""

from b2_pilot.gpu_budget import (
    PEAK_VRAM_CAP_GB,
    TOTAL_PILOT_GPU_CAP_HOURS,
    compute_gpu_budget_plan,
    render_gpu_budget_markdown,
)


def test_gpu_budget_stays_under_100h_and_22gb():
    plan = compute_gpu_budget_plan()
    totals = plan["totals"]
    assert totals["total_cap_hours"] == TOTAL_PILOT_GPU_CAP_HOURS
    assert totals["primary_total_hours"] < 15.0
    assert totals["conservative_total_hours"] < TOTAL_PILOT_GPU_CAP_HOURS
    assert totals["max_peak_vram_gb"] < PEAK_VRAM_CAP_GB
    assert totals["all_checks_pass"] is True
    assert all(s["within_cap"] for s in plan["stages"])


def test_gpu_budget_reflects_locked_block3_and_markdown():
    plan = compute_gpu_budget_plan()
    lc = plan["locked_config"]
    assert lc["extract_block"] == 3
    assert lc["byte_budget_per_clip"] == 8196
    assert lc["total_encoder_passes"] == 4754

    md = render_gpu_budget_markdown(plan)
    assert "Block 3" in md
    assert "MinorityDistractorB2Renderer" in md
    assert "100.0 GPU-hours" in md
    assert "PASS" in md
