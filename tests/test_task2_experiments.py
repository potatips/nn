"""Tests for Task 2 (Buổi 2 · Thí nghiệm có đối chứng): failure mode, controls, manifest, and stopping rules."""

import math

from b2_foundations.task2_controlled_experiments import (
    demonstrate_naive_split_leakage,
    demonstrate_single_failure_case,
    generate_grouped_split_manifest,
    get_stopping_criteria_matrix,
    get_strongest_alternatives_table,
    run_synthetic_4cell_experiment,
    validate_grouped_split_manifest,
)


def test_single_failure_case_matches_page4():
    fc = demonstrate_single_failure_case()
    assert fc["M"] == 32 and fc["K"] == 8
    assert math.isclose(fc["exact_paired_swap_gain_delta"], math.log(0.65 / 0.30), rel_tol=1e-9)
    assert fc["cue_residual_norm"] < fc["max_distractor_norm"]
    assert fc["predictive_only"]["correct"] is False
    assert fc["residual_norm_topk"]["contains_cue_slot"] is False
    assert fc["residual_norm_topk"]["correct"] is False
    assert fc["b2_allocator"]["contains_cue_slot"] is True
    assert fc["b2_allocator"]["correct"] is True


def test_synthetic_4cell_experiment_reproduces_failure_and_recovery():
    exp = run_synthetic_4cell_experiment(n_train=200, n_dev=40, n_test=200, K=8, seed=17)
    res = exp["results"]

    # Predictive-only drops from high_high (~90) to low_high (~50) -> G >= 25
    assert exp["predictive_gap_G"] >= 25.0
    # Residual-norm Top-K fails on low_high because distractors dominate ||r||
    assert res["residual_norm_topk"]["cue_slot_hit_rate_low_high"] < 15.0
    assert res["residual_norm_topk"]["cells"]["low_high"] < 65.0
    # B2 recovers cue slots (especially on unexpected-cue mismatch stratum) and recovers >= 60% of the gap
    assert res["b2_paired_swap"]["cue_slot_hit_rate_low_high_mismatch"] >= 85.0
    assert res["b2_paired_swap"]["cue_slot_hit_rate_low_high"] >= 60.0
    assert res["b2_paired_swap"]["cells"]["low_high"] >= 85.0
    assert exp["b2_gap_recovery_pct"] >= 60.0
    low_util_drop = res["predictive_only"]["cells"]["low_low"] - res["b2_paired_swap"]["cells"]["low_low"]
    assert low_util_drop <= 1.0


def test_grouped_split_manifest_1200_300_400_zero_leakage():
    manifest = generate_grouped_split_manifest(n_train=1200, n_dev=300, n_test=400, seed=2027)
    assert manifest["counts"]["train_scenes"] == 1200
    assert manifest["counts"]["train_fold0_scenes"] == 600
    assert manifest["counts"]["train_fold1_scenes"] == 600
    assert manifest["counts"]["dev_scenes"] == 300
    assert manifest["counts"]["test_scenes"] == 400
    assert manifest["counts"]["total_scenes"] == 1900
    assert manifest["counts"]["total_clip_variants"] == 3800
    assert manifest["counts"]["total_clip_query_rows"] == 7600
    assert manifest["counts"]["unique_rendered_clips_dedup"] < 3800

    val = validate_grouped_split_manifest(manifest)
    assert val["valid"] is True
    assert val["cross_split_scene_overlap"] == 0
    assert val["train_fold_scene_overlap"] == 0

    leak = demonstrate_naive_split_leakage(manifest)
    assert leak["naive_test_leak_pct"] > 75.0
    assert leak["naive_dev_leak_pct"] > 75.0


def test_tables_cover_mandatory_controls_and_stopping_verdicts():
    alts = get_strongest_alternatives_table()
    names = {row["method"] for row in alts}
    for required in (
        "Predictive-only",
        "Raw-only",
        "Residual-norm Top-K",
        "Learned raw replacement",
        "Learned bottleneck",
        "Task-only residual selector",
        "Oracle swap (dev only)",
    ):
        assert required in names

    stops = get_stopping_criteria_matrix()
    verdicts = " ".join(row["verdict"] for row in stops)
    for tag in ("NO-GO", "PIVOT", "INCONCLUSIVE", "GO"):
        assert tag in verdicts
