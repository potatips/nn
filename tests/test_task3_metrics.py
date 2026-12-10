"""Tests for Task 3 (Buổi 3 · Metrics và đọc paper): hand-worked metrics, paired bootstrap, GO/NO-GO."""

import math

from b2_foundations.task3_metrics_and_bootstrap import (
    balanced_accuracy,
    compare_paired_vs_unpaired_bootstrap,
    cue_flip_consistency,
    evaluate_go_no_go,
    gap_recovery,
    generate_toy_bootstrap_records,
    paired_scene_bootstrap,
    paired_swap_gain_bce,
    predictive_gap,
    run_hand_worked_metrics_verification,
    utility_interaction_did,
)


def test_hand_worked_metrics_match_exact_arithmetic():
    hw = run_hand_worked_metrics_verification()
    ex_a = hw["example_a_toy20"]
    assert math.isclose(ex_a["ba_pred_high_high"], 90.0, abs_tol=1e-9)
    assert math.isclose(ex_a["ba_pred_low_high"], 50.0, abs_tol=1e-9)
    assert math.isclose(ex_a["ba_ctrl_low_high"], 65.0, abs_tol=1e-9)
    assert math.isclose(ex_a["ba_b2_low_high"], 80.0, abs_tol=1e-9)
    assert math.isclose(ex_a["gap_G"], 40.0, abs_tol=1e-9)
    assert math.isclose(ex_a["recovery_b2_pct"], 75.0, abs_tol=1e-9)
    assert math.isclose(ex_a["recovery_ctrl_pct"], 37.5, abs_tol=1e-9)
    assert math.isclose(ex_a["b2_minus_ctrl"], 15.0, abs_tol=1e-9)
    assert math.isclose(ex_a["utility_did"], 30.0, abs_tol=1e-9)
    assert math.isclose(ex_a["cue_flip_high_util_pct"], 80.0, abs_tol=1e-9)
    assert math.isclose(ex_a["cue_flip_low_util_pct"], 90.0, abs_tol=1e-9)
    assert math.isclose(ex_a["imbalanced_raw_acc_pct"], 80.0, abs_tol=1e-9)
    assert math.isclose(ex_a["imbalanced_balanced_acc_pct"], 50.0, abs_tol=1e-9)

    ex_b = hw["example_b_page4"]
    assert math.isclose(ex_b["delta_i"], math.log(0.65 / 0.30), rel_tol=1e-9)
    assert round(ex_b["delta_i"], 2) == 0.77

    ex_c = hw["example_c_page7_mockup"]
    assert ex_c["gap_G"] == 8.0
    assert math.isclose(ex_c["recovery_b2_pct"], 60.0, rel_tol=1e-9)
    assert math.isclose(ex_c["recovery_ctrl_pct"], 35.0, rel_tol=1e-9)
    assert math.isclose(ex_c["b2_minus_ctrl"], 2.0, rel_tol=1e-9)


def test_basic_metric_edge_cases():
    assert balanced_accuracy([1, 1, 0, 0], [1, 0, 0, 1]) == 50.0
    assert predictive_gap(78.0, 70.0) == 8.0
    assert gap_recovery(74.8, 70.0, 0.0) == 0.0
    assert utility_interaction_did(80.0, 50.0, 94.0, 95.0) == 31.0
    assert math.isclose(paired_swap_gain_bce(0.30, 0.65, 1), math.log(0.65 / 0.30), rel_tol=1e-9)
    assert cue_flip_consistency([0, 1, 0, 1], [1, 0, 1, 1], "high") == 75.0
    assert cue_flip_consistency([0, 1, 0, 1], [0, 1, 0, 0], "low") == 75.0


def test_paired_bootstrap_deterministic_and_narrower_than_unpaired():
    recs = generate_toy_bootstrap_records(n_scenes=300, seed=2027, scenario="go")
    b1 = paired_scene_bootstrap(recs, n_resamples=1000, seed=17)
    b2 = paired_scene_bootstrap(recs, n_resamples=1000, seed=17)
    assert b1 == b2

    comp = compare_paired_vs_unpaired_bootstrap(recs, n_resamples=1000, seed=17)
    assert comp["paired_b2_minus_ctrl"]["ci_width"] < comp["unpaired_b2_minus_ctrl"]["ci_width"]
    assert comp["width_reduction_pct"] > 0.0


def test_go_pivot_inconclusive_no_go_verdicts():
    recs_go = generate_toy_bootstrap_records(n_scenes=300, seed=2027, scenario="go")
    ev_go = evaluate_go_no_go(paired_scene_bootstrap(recs_go, n_resamples=1000, seed=17))
    assert ev_go["verdict"] == "GO"

    recs_pivot = generate_toy_bootstrap_records(n_scenes=300, seed=2027, scenario="pivot")
    ev_pivot = evaluate_go_no_go(paired_scene_bootstrap(recs_pivot, n_resamples=1000, seed=17))
    assert ev_pivot["verdict"] == "PIVOT"

    # Inconclusive: synthetic high-variance small N where mean > 0 but pooled 95% CI crosses 0
    recs_inc = generate_toy_bootstrap_records(n_scenes=40, seed=2027, scenario="inconclusive")
    ev_inc = evaluate_go_no_go(paired_scene_bootstrap(recs_inc, n_resamples=1000, seed=17))
    assert ev_inc["verdict"] == "INCONCLUSIVE"

    recs_nogo = generate_toy_bootstrap_records(n_scenes=300, seed=2027, scenario="no_go")
    ev_nogo = evaluate_go_no_go(paired_scene_bootstrap(recs_nogo, n_resamples=1000, seed=17))
    assert ev_nogo["verdict"] == "NO-GO"

    # Payload audit failure forces PIVOT even if raw numbers look GO
    ev_audit_fail = evaluate_go_no_go(
        paired_scene_bootstrap(recs_go, n_resamples=1000, seed=17),
        payload_audit_passed=False,
    )
    assert ev_audit_fail["verdict"] == "PIVOT"
