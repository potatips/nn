"""Tests for b2_pilot.probes: metrics, loading, sensitivity controls, and the task-13 checks on fake data.

The three fake-data cases use make_toy_manifest (400 train / 200 dev scenes):
  clean:  b only in z, so every gated check passes.
  leak:   b also in p, so the marker-leak check fails.
  weak:   b barely in z, so full-observed fails and the leak checks are invalid, not passed.
"""

import numpy as np
import pytest
import torch

from b2_pilot.fake_slots import make_fake_clip_features, make_toy_manifest
from b2_pilot.probes import (
    ProbeSpec,
    apply_controls,
    balanced_accuracy,
    clip_labels,
    default_specs,
    fake_split_data,
    holdout_mask,
    load_split_features,
    run_probes,
    scene_bootstrap_ci,
    summarize,
)


@pytest.fixture(scope="module")
def manifest():
    return make_toy_manifest()


def _run(manifest, **fake_kwargs):
    train = fake_split_data(manifest, "train", 17, **fake_kwargs)
    dev = fake_split_data(manifest, "dev", 43, **fake_kwargs)
    results = run_probes(train, dev, n_boot=500)
    return {r["name"]: r for r in results}, summarize(results)


@pytest.fixture(scope="module")
def clean(manifest):
    return _run(manifest)


@pytest.fixture(scope="module")
def leaky(manifest):
    return _run(manifest, leak=1.5)


@pytest.fixture(scope="module")
def weak(manifest):
    return _run(manifest, marker=0.1)


# ---------------------------------------------------------------------------
# The three fake-data cases
# ---------------------------------------------------------------------------


def test_clean_features_pass_every_check(clean):
    by_name, summary = clean
    assert summary["all_passed"], summary
    assert summary["failed"] == [] and summary["invalid"] == []
    assert by_name["context_hint"]["ba"] >= 90
    assert by_name["full_observed"]["ba"] >= 90
    for name in ("marker_leak_linear", "marker_leak_best"):
        assert by_name[name]["passed"] is True
        assert by_name[name]["ci_low"] <= 50 <= by_name[name]["ci_high"]
    # b = h in 90% of high-predictability scenes, so p reads b there through the hint.
    assert 80 <= by_name["predictive_high"]["ba"] <= 97
    assert 25 <= summary["gap_preview"] <= 55


def test_full_observed_is_not_weaker_than_linear(clean):
    """The higher-capacity probe must not fall below the linear one (the bug this module had)."""
    by_name, _ = clean
    assert by_name["full_observed"]["ba"] >= by_name["raw_linear"]["ba"] - 2
    assert by_name["full_observed"]["info"]["chosen"] in ("linear", "slot_mlp")


def test_leak_into_p_fails_the_marker_check(leaky):
    by_name, summary = leaky
    assert by_name["marker_leak_linear"]["passed"] is False
    assert by_name["marker_leak_linear"]["ba"] >= 90
    assert "marker_leak_linear" in summary["failed"]
    assert not summary["all_passed"]
    assert by_name["full_observed"]["passed"] is True  # z still reads b


def test_weak_marker_fails_full_observed_and_voids_leak_checks(weak):
    by_name, summary = weak
    assert by_name["full_observed"]["passed"] is False
    for name in ("marker_leak_linear", "marker_leak_best"):
        # The probes cannot read b even from z, so chance on p proves nothing.
        assert by_name[name]["passed"] is None
        assert by_name[name]["rule"].startswith("invalid")
    assert summary["failed"] == ["full_observed"]
    assert set(summary["invalid"]) == {"marker_leak_linear", "marker_leak_best"}
    assert not summary["all_passed"]
    assert "reason" in summary


# ---------------------------------------------------------------------------
# Sensitivity controls and summary
# ---------------------------------------------------------------------------


def _result(name, ba, check, passed):
    return {"name": name, "ba": ba, "check": check, "passed": passed, "rule": check}


def test_control_below_bar_marks_chance_check_invalid():
    specs = [
        ProbeSpec("ctrl", "z", "b", "low", "linear"),
        ProbeSpec("leak", "p", "b", "low", "linear", chance=True, control="ctrl", control_min_ba=80.0),
    ]
    low = apply_controls(specs, [_result("ctrl", 62.0, "report", None), _result("leak", 51.0, "chance", True)])
    assert low[1]["passed"] is None and low[1]["rule"] == "invalid: ctrl 62.0 < 80"
    high = apply_controls(specs, [_result("ctrl", 95.0, "report", None), _result("leak", 51.0, "chance", True)])
    assert high[1]["passed"] is True
    # A failed chance check stays failed when its control is fine.
    failed = apply_controls(specs, [_result("ctrl", 95.0, "report", None), _result("leak", 70.0, "chance", False)])
    assert failed[1]["passed"] is False


def test_summary_needs_one_valid_leak_check_and_ignores_report_rows():
    one_valid = [
        _result("full", 90.0, "min_ba", True),
        _result("leak_a", 50.0, "chance", None),
        _result("leak_b", 51.0, "chance", True),
        _result("info", 10.0, "report", None),
    ]
    s = summarize(one_valid)
    assert s["all_passed"] and s["invalid"] == ["leak_a"] and s["failed"] == []
    none_valid = [_result("full", 90.0, "min_ba", True), _result("leak_a", 50.0, "chance", None)]
    assert not summarize(none_valid)["all_passed"]


def test_run_probes_rejects_unknown_control(manifest):
    data = fake_split_data(manifest, "train", 17)
    bad = [ProbeSpec("leak", "p", "b", "low", "linear", chance=True, control="nope", control_min_ba=80.0)]
    with pytest.raises(ValueError, match="control"):
        run_probes(data, data, bad)


def test_default_specs_controls_exist_and_names_are_unique():
    specs = default_specs()
    names = [s.name for s in specs]
    assert len(set(names)) == len(names)
    for s in specs:
        if s.chance:
            assert s.control in names and s.control_min_ba == 80.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_balanced_accuracy_by_hand():
    # TPR 1/2, TNR 2/2 -> 75.
    assert balanced_accuracy([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(75.0)
    # Always predicting one class is chance, whatever the class balance.
    assert balanced_accuracy([1, 1, 1, 0], [1, 1, 1, 1]) == pytest.approx(50.0)
    with pytest.raises(ValueError):
        balanced_accuracy([1, 1], [1, 0])


def test_scene_bootstrap_interval():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    scenes = [f"s{i // 2}" for i in range(400)]
    assert scene_bootstrap_ci(y, y, scenes, n_boot=200) == (100.0, 100.0)
    pred = rng.integers(0, 2, 400)
    lo, hi = scene_bootstrap_ci(y, pred, scenes, n_boot=500)
    assert lo <= balanced_accuracy(y, pred) <= hi
    assert 3 < hi - lo < 25


def test_holdout_mask_keeps_scenes_whole():
    scenes = [f"s{i // 3}" for i in range(30)]
    held = holdout_mask(scenes, 0.2, seed=1)
    held_scenes = {s for s, h in zip(scenes, held.tolist()) if h}
    assert len(held_scenes) == 2
    assert all(h == (s in held_scenes) for s, h in zip(scenes, held.tolist()))
    assert not holdout_mask(["a", "b"], 0.9, seed=0).all()  # never holds out every scene


# ---------------------------------------------------------------------------
# Loading and labels
# ---------------------------------------------------------------------------


def _features(n=6):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 32, 128, generator=g), torch.randn(n, 32, 128, generator=g)


def test_load_split_features_pt_and_npz(tmp_path):
    z, p = _features()
    ids = [f"scene_{k:04d}_low" for k in range(6)]
    torch.save({"z": z, "p": p, "clip_id": ids}, tmp_path / "f.pt")
    np.savez(tmp_path / "f.npz", z=z.numpy(), p=p.numpy(), clip_id=np.array(ids))
    for name in ("f.pt", "f.npz"):
        out = load_split_features(tmp_path / name)
        assert out["clip_id"] == ids
        assert torch.equal(out["z"], z) and torch.equal(out["p"], p)


@pytest.mark.parametrize("problem", ["shape", "ids", "repeat", "nan"])
def test_load_split_features_rejects_bad_files(tmp_path, problem):
    z, p = _features()
    ids = [f"c{k}" for k in range(6)]
    if problem == "shape":
        p = p[:, :16]
    elif problem == "ids":
        ids = ids[:5]
    elif problem == "repeat":
        ids[1] = ids[0]
    else:
        z[2, 3, 4] = float("nan")
    torch.save({"z": z, "p": p, "clip_id": ids}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        load_split_features(tmp_path / "bad.pt")


def test_clip_labels_checks_split_and_membership(manifest):
    dev_clip = next(r["clip_id"] for r in manifest["rows"] if r["split"] == "dev")
    labels = clip_labels(manifest, [dev_clip], "dev")
    assert labels["predictability"] == [dev_clip.rsplit("_", 1)[1]]
    with pytest.raises(ValueError, match="not in split"):
        clip_labels(manifest, [dev_clip], "train")
    with pytest.raises(KeyError):
        clip_labels(manifest, ["no_such_clip"])
    broken = {"rows": [dict(r) for r in manifest["rows"][:2]]}
    broken["rows"][1]["b"] = 1 - broken["rows"][0]["b"]  # two rows of one clip disagree
    with pytest.raises(ValueError, match="disagree"):
        clip_labels(broken, [broken["rows"][0]["clip_id"]])


# ---------------------------------------------------------------------------
# Fake data generators
# ---------------------------------------------------------------------------


def test_toy_manifest_matches_the_design(manifest):
    rows = manifest["rows"]
    assert len(rows) == (400 + 200) * 4
    real_keys = {"row_id", "clip_id", "scene_id", "split", "fold", "predictability", "utility", "h", "b", "c", "label"}
    assert real_keys <= set(rows[0])
    splits = {}
    for r in rows:
        splits.setdefault(r["scene_id"], set()).add(r["split"])
        assert r["label"] == (r["b"] if r["utility"] == "high" else r["c"])
    assert all(len(s) == 1 for s in splits.values())  # every scene in one split
    high = {r["clip_id"]: r for r in rows if r["predictability"] == "high"}.values()
    match = np.mean([r["b"] == r["h"] for r in high])
    assert 0.85 <= match <= 0.95


def test_fake_clip_features_put_b_only_in_the_residual():
    n = 400
    g = torch.Generator().manual_seed(3)
    h, b, c = (torch.randint(0, 2, (n,), generator=g) for _ in range(3))
    out = make_fake_clip_features(h, b, c)
    assert out["z"].shape == out["p"].shape == (n, 32, 128)

    def gap(x, bit, slot):
        v = x[:, slot, :16].mean(1)
        return float(v[bit == 1].mean() - v[bit == 0].mean())

    assert gap(out["p"], b, 5) == pytest.approx(0.0, abs=0.3)  # no marker in p
    assert gap(out["z"], b, 5) > 2.0  # marker in z
    assert gap(out["p"], h, 2) > 2.0  # hint in p
    leaky = make_fake_clip_features(h, b, c, leak=1.5)
    assert gap(leaky["p"], b, 5) > 2.0
