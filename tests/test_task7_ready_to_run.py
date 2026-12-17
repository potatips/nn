"""Tests for Task 7 (Ready-to-run check với thầy): spec, zero-leakage boundary, worked CPU example, and charts."""

from __future__ import annotations

import math

from b2_foundations.task7_ready_to_run import (
    GO_NO_GO_CRITERIA,
    GPU_BUDGET_STAGES,
    LOCKED_PILOT_CONFIG,
    PROBLEM_STATEMENT_EN,
    PROBLEM_STATEMENT_VI,
    TRAIN_ONLY_VS_INFERENCE_BOUNDARY,
    count_sentences,
    plot_gpu_budget_and_gonogo,
    plot_inference_and_train_only_diagram,
    run_worked_cpu_example,
    verify_zero_leakage_boundary,
)


def test_problem_statements_are_exactly_two_sentences():
    assert count_sentences(PROBLEM_STATEMENT_VI) == 2
    assert count_sentences(PROBLEM_STATEMENT_EN) == 2
    assert "8,196" in PROBLEM_STATEMENT_VI
    assert "8,196" in PROBLEM_STATEMENT_EN


def test_zero_leakage_boundary_passes_and_catches_leak():
    clean = verify_zero_leakage_boundary()
    assert clean["passed"] is True
    assert clean["violations"] == []
    assert clean["inference_train_overlap"] == []
    assert clean["inference_metadata_overlap"] == []
    assert clean["train_metadata_overlap"] == []

    # Inject a train-only label into inference inputs -> must catch violation
    leaked_train = {
        k: list(v) for k, v in TRAIN_ONLY_VS_INFERENCE_BOUNDARY.items()
    }
    leaked_train["inference_legal_inputs"].append("ground_truth_label_y")
    bad_train = verify_zero_leakage_boundary(leaked_train)
    assert bad_train["passed"] is False
    assert "ground_truth_label_y" in bad_train["inference_train_overlap"]

    # Inject hidden metadata into inference inputs -> must catch violation
    leaked_meta = {
        k: list(v) for k, v in TRAIN_ONLY_VS_INFERENCE_BOUNDARY.items()
    }
    leaked_meta["inference_legal_inputs"].append("marker_bit_b")
    bad_meta = verify_zero_leakage_boundary(leaked_meta)
    assert bad_meta["passed"] is False
    assert "marker_bit_b" in bad_meta["inference_metadata_overlap"]


def test_gpu_budget_and_go_no_go_specs():
    assert sum(float(s["cap_gpu_hours"]) for s in GPU_BUDGET_STAGES) == 100.0
    assert LOCKED_PILOT_CONFIG["mask_and_pool"]["standard_byte_budget"] == 8196
    assert LOCKED_PILOT_CONFIG["mask_and_pool"]["stress_test_config"]["byte_budget"] == 4098

    thr = GO_NO_GO_CRITERIA["thresholds"]
    assert thr["predictive_gap_G_min"] == 5.0
    assert thr["gap_recovery_pct_min"] == 30.0
    assert thr["b2_minus_strongest_control_min"] == 1.0
    assert thr["pooled_95_ci_lower_gt"] == 0.0
    assert thr["low_util_drop_max"] == 1.0
    assert thr["payload_audit_passed"] is True
    assert {v["verdict"] for v in GO_NO_GO_CRITERIA["verdicts"]} == {"GO", "PIVOT", "INCONCLUSIVE", "NO-GO"}


def test_worked_cpu_example_and_diagrams(tmp_path):
    report = run_worked_cpu_example(
        seed=17,
        n_cue_pairs=16,
        n_four_cell_scenes=200,
        n_bootstrap_scenes=300,
        n_bootstrap_resamples=400,
    )
    assert report["boundary_check"]["passed"] is True
    assert report["exact_cue_flip"]["passed"] is True
    assert report["exact_cue_flip"]["outside_mask_max_diff"] == 0.0
    assert report["exact_cue_flip"]["vjepa21_masked_feature_max_diff"] <= 1e-5

    swap = report["hand_worked_swap_and_dummy"]
    assert math.isclose(swap["delta_page4_exact"], math.log(0.65 / 0.30), rel_tol=1e-9)
    assert swap["failure_case"]["residual_norm_topk"]["correct"] is False
    assert swap["failure_case"]["b2_allocator"]["correct"] is True

    assert report["byte_budget"]["standard_fp16_bytes"] == 8196
    assert report["byte_budget"]["stress_fp16_bytes"] == 4098
    assert report["byte_budget"]["matches_table"] is True

    assert report["four_cell_summary"]["predictive_gap_G"] >= 25.0
    assert report["four_cell_summary"]["b2_gap_recovery_pct"] >= 60.0

    verdicts = {k: v["verdict"] for k, v in report["bootstrap_verdicts"].items()}
    assert verdicts == {
        "go": "GO",
        "pivot": "PIVOT",
        "inconclusive": "INCONCLUSIVE",
        "no_go": "NO-GO",
    }

    diag_png = plot_inference_and_train_only_diagram(tmp_path / "diag.png")
    budget_png = plot_gpu_budget_and_gonogo(tmp_path / "budget.png")
    assert diag_png.exists() and diag_png.stat().st_size > 20_000
    assert budget_png.exists() and budget_png.stat().st_size > 20_000
