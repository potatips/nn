"""Unit & integration tests for Tasks 18-20 (`src/b2_pilot/`)."""

import csv
import json

import numpy as np
import pytest
import torch

from b2_foundations.task1_toy_pipeline import compute_byte_budget
from b2_pilot.heldout_eval import run_heldout_confirmatory_eval
from b2_pilot.io_contracts import (
    align_split_dataset,
    assert_zero_scene_overlap,
    load_manifest_rows,
    load_split_features,
    load_swap_delta_table,
    make_pilot_block3_synthetic_bundle,
)
from b2_pilot.learned_controls import (
    ALL_METHOD_NAMES,
    STRICT_BYTE_BUDGET,
    LearnedBottleneckModel,
    PilotTrainConfig,
    TaskOnlySelectorModel,
    _select_best_threshold_row,
    evaluate_four_cells,
)
from b2_pilot.protocol_lock import run_dev_protocol_lock, verify_protocol_lock


def test_io_contracts_supports_minhtuan_and_scene_manifests(tmp_path):
    # 1) MinhTuan manifest['rows'] + .npz + CSV swap deltas
    toy_manifest = {
        "schema_version": "toy",
        "rows": [
            {
                "row_id": "s0_high_high", "clip_id": "s0_high", "scene_id": "s0",
                "split": "train", "fold": 0, "predictability": "high", "utility": "high",
                "h": 1, "b": 1, "c": 0, "label": 1,
            },
            {
                "row_id": "s0_high_low", "clip_id": "s0_high", "scene_id": "s0",
                "split": "train", "fold": 0, "predictability": "high", "utility": "low",
                "h": 1, "b": 1, "c": 0, "label": 0,
            },
            {
                "row_id": "s1_low_high", "clip_id": "s1_low", "scene_id": "s1",
                "split": "dev", "fold": 1, "predictability": "low", "utility": "high",
                "h": 0, "b": 1, "c": 1, "label": 1,
            },
        ],
    }
    rows, _ = load_manifest_rows(toy_manifest)
    assert len(rows) == 3

    npz_path = tmp_path / "feats.npz"
    z = np.random.randn(2, 32, 128).astype(np.float32)
    p = np.random.randn(2, 32, 128).astype(np.float32)
    np.savez(npz_path, z=z, p=p, clip_id=np.array(["s0_high", "s1_low"]))
    feats = load_split_features(npz_path)
    tr = align_split_dataset(feats, rows, "train")
    dv = align_split_dataset(feats, rows, "dev")
    assert_zero_scene_overlap(tr, dv)
    assert tr.p.shape == (2, 32, 128)
    assert torch.allclose(tr.p + tr.r, tr.z, atol=1e-5)

    csv_path = tmp_path / "deltas.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row", "slot", "source", "background", "loss_p", "loss_r", "delta", "scored_by"])
        w.writeheader()
        for ri, rid in enumerate(tr.row_id):
            for s in range(4):
                w.writerow({"row": rid, "slot": s, "source": "norm", "background": "0 1", "loss_p": 0.7, "loss_r": 0.3, "delta": 0.4, "scored_by": 1})
    dt = load_swap_delta_table(csv_path, tr.row_id)
    assert dt["cand"].shape == (2, 4)
    assert torch.allclose(dt["delta"], torch.full((2, 4), 0.4))

    # 2) Real repo grouped manifest['scenes'] schema (must prefer sorted 'scenes' over unsorted 'rows')
    sc_rows, sha = load_manifest_rows("manifests/b2_grouped_split_1200_300_400.json")
    assert len(sc_rows) == 7600
    assert len(sha) == 64
    assert [r["scene_id"] for r in sc_rows] == sorted(r["scene_id"] for r in sc_rows)


def test_budget_enforcement_and_task_only_ste_gradients():
    cfg = PilotTrainConfig(max_epochs=3, batch_size=32, device="cpu")
    assert STRICT_BYTE_BUDGET == 8196
    assert cfg.byte_budget_bytes() == compute_byte_budget(32, 128, 2)["total_bytes_per_clip"] == 8196

    bundle = make_pilot_block3_synthetic_bundle(n_train_scenes=32, n_dev_scenes=16, n_test_scenes=16, seed=11)
    tos = TaskOnlySelectorModel(cfg).fit(bundle["train"], bundle["dev"], seed=17)
    out = tos.predict(bundle["dev"])
    assert out.byte_budget == 8196
    assert float(out.slot_mask.sum(axis=1).max()) <= cfg.k_max

    lb = LearnedBottleneckModel(cfg).fit(bundle["train"], bundle["dev"], seed=17)
    out_lb = lb.predict(bundle["dev"])
    assert out_lb.byte_budget <= 8196

    cfg_db8 = PilotTrainConfig(k_max=8, max_epochs=3, batch_size=32, bottleneck_mode="delta_budget", device="cpu")
    lb_db8 = LearnedBottleneckModel(cfg_db8).fit(bundle["train"], bundle["dev"], seed=17)
    out_db8 = lb_db8.predict(bundle["dev"])
    out_db8_bm = lb_db8.predict(bundle["dev"], audit_mode="bitmap_only")
    assert lb_db8.bottleneck_dim == 32 and out_db8.byte_budget == 2048
    assert out_db8_bm.byte_budget == 2048

    cfg_db1 = PilotTrainConfig(k_max=1, max_epochs=3, batch_size=32, bottleneck_mode="delta_budget", device="cpu")
    lb_db1 = LearnedBottleneckModel(cfg_db1).fit(bundle["train"], bundle["dev"], seed=17)
    assert lb_db1.bottleneck_dim == 4 and lb_db1.predict(bundle["dev"]).byte_budget == 256

    # Ensure STE allocator weights actually moved from seed-17 initialization
    torch.manual_seed(17)
    from b2_foundations.task1_toy_pipeline import SlotAllocator
    fresh_alloc = SlotAllocator(pca_dim=cfg.dim, task_emb_dim=cfg.task_emb_dim, hidden_dim=cfg.allocator_hidden, num_tasks=cfg.num_tasks)
    fresh_sd = fresh_alloc.state_dict()
    assert any(not torch.allclose(fresh_sd[k], tos.allocator.state_dict()[k]) for k in fresh_sd), (
        "TaskOnlySelector allocator weights did not update via STE gradients!"
    )


def test_protocol_lock_rejects_test_and_detects_tampering(tmp_path):
    bundle = make_pilot_block3_synthetic_bundle(n_train_scenes=24, n_dev_scenes=12, n_test_scenes=12, seed=7)
    cfg = PilotTrainConfig(max_epochs=2, patience=2, batch_size=32, device="cpu")

    with pytest.raises(ValueError, match="forbidden"):
        run_dev_protocol_lock(bundle["train"], bundle["test"], cfg=cfg, seed=17)

    lock_file = tmp_path / "lock.json"
    lock = run_dev_protocol_lock(bundle["train"], bundle["dev"], cfg=cfg, seed=17, out_path=lock_file)
    verified = verify_protocol_lock(lock_file)
    assert verified["lock_sha256"] == lock["lock_sha256"]
    assert set(ALL_METHOD_NAMES).issubset(set(lock["dev_metrics_table"].keys()))

    tampered = json.loads(lock_file.read_text(encoding="utf-8"))
    tampered["strongest_matched_control"] = "Random Top-K"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="tampered"):
        verify_protocol_lock(tampered_path)


def test_end_to_end_id18_to_id20_block3_bundle(tmp_path):
    bundle = make_pilot_block3_synthetic_bundle(n_train_scenes=100, n_dev_scenes=40, n_test_scenes=40, seed=2027)
    cfg = PilotTrainConfig(max_epochs=15, patience=4, batch_size=64, bottleneck_mode="delta_budget", device="cpu")
    lock_path = tmp_path / "protocol_lock.json"
    lock = run_dev_protocol_lock(
        bundle["train"],
        bundle["dev"],
        cfg=cfg,
        seed=17,
        out_path=lock_path,
        threshold_grid=(0.0, 0.05, 0.10),
    )
    assert "threshold_sweep" in lock and len(lock["threshold_sweep"]) == 3
    b2_metrics = lock["dev_metrics_table"]["B2 Paired-Swap"]
    assert "mean_k_hiu" in b2_metrics and "mean_k_lou" in b2_metrics

    res = run_heldout_confirmatory_eval(
        lock_path,
        bundle["train"],
        bundle["dev"],
        bundle["test"],
        seeds=(17, 43),
        n_bootstrap=200,
        out_dir=tmp_path / "heldout",
    )
    assert (tmp_path / "heldout" / "heldout_results.json").exists()
    assert (tmp_path / "heldout" / "heldout_summary.md").exists()
    assert res["byte_budget_per_clip"] == 8196
    assert set(res["mean_test_table"].keys()) == set(ALL_METHOD_NAMES)
    assert res["go_no_go"]["verdict"] in ("GO", "PIVOT", "INCONCLUSIVE", "NO-GO")

    # On Block 3 + 5 distractor synthetic geometry, B2 must clearly beat Residual-norm Top-K
    b2_ba = res["mean_test_table"]["B2 Paired-Swap"]["LoP_HiU"]
    rn_ba = res["mean_test_table"]["Residual-norm Top-K"]["LoP_HiU"]
    assert b2_ba >= rn_ba + 20.0, f"Expected B2 ({b2_ba}) >> Residual-norm ({rn_ba})"
    assert res["payload_audit"]["passed"] is True
    # Regression guard: bootstrap Gap G must match 4-cell Predictive-only gap_G (separate b_high vs b_low labels)
    tbl_gap = res["mean_test_table"]["Predictive-only"]["gap_G"]
    boot_gap = res["bootstrap"]["pooled"]["gap"]["point"]
    assert abs(tbl_gap - boot_gap) < 1e-2, f"Gap mismatch: table={tbl_gap} vs bootstrap={boot_gap}"


def test_manifest_scene_order_and_delta_pt_row_id_alignment(tmp_path):
    unsorted_manifest = {
        "schema_version": "unsorted_scenes",
        "scenes": [
            {"scene_id": "scene_0009", "split": "train", "fold": 1, "h": 0, "b_high": 0, "b_low": 1, "c": 0},
            {"scene_id": "scene_0001", "split": "train", "fold": 0, "h": 1, "b_high": 1, "b_low": 0, "c": 1},
            {"scene_id": "scene_0005", "split": "train", "fold": 0, "h": 0, "b_high": 1, "b_low": 1, "c": 0},
        ],
    }
    rows, _ = load_manifest_rows(unsorted_manifest)
    scene_order = [r["scene_id"] for r in rows]
    assert scene_order == sorted(scene_order), f"Expected sorted scenes, got {scene_order}"

    req_rids = [r["row_id"] for r in rows]
    shuffled_rids = list(reversed(req_rids))
    cand_shuf = torch.arange(len(shuffled_rids), dtype=torch.long).unsqueeze(1).repeat(1, 2)
    delta_shuf = torch.arange(len(shuffled_rids), dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    pt_path = tmp_path / "deltas_shuffled.pt"
    torch.save({"cand": cand_shuf, "delta": delta_shuf, "row_id": shuffled_rids}, pt_path)

    loaded = load_swap_delta_table(pt_path, req_rids)
    expected_idx = torch.tensor([shuffled_rids.index(rid) for rid in req_rids], dtype=torch.long)
    assert torch.equal(loaded["cand"][:, 0], expected_idx)
    assert torch.allclose(loaded["delta"][:, 0], expected_idx.float())


def test_threshold_selection_handles_split_hiu_lou_optima():
    rows = [
        {"threshold": 0.00, "LoP_HiU": 90.0, "LoP_LoU": 98.0, "mean_active_k": 7.9},
        {"threshold": 0.05, "LoP_HiU": 90.0, "LoP_LoU": 97.5, "mean_active_k": 1.2},
        {"threshold": 0.10, "LoP_HiU": 70.0, "LoP_LoU": 100.0, "mean_active_k": 0.1},
    ]
    chosen = _select_best_threshold_row(rows)
    assert chosen["threshold"] == 0.10

    rows2 = [
        {"threshold": 0.00, "LoP_HiU": 90.0, "LoP_LoU": 99.5, "mean_active_k": 7.9},
        {"threshold": 0.05, "LoP_HiU": 89.8, "LoP_LoU": 99.2, "mean_active_k": 1.2},
        {"threshold": 0.10, "LoP_HiU": 70.0, "LoP_LoU": 100.0, "mean_active_k": 0.1},
    ]
    chosen2 = _select_best_threshold_row(rows2)
    assert chosen2["threshold"] == 0.05
