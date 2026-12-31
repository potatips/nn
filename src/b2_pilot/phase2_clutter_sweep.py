"""Phase 2 clutter & marker-amplitude sweep and full train+dev validation (test LOCKED)."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from b2_foundations.locality_renderer import (
    LowFreqPredictableBgB2Renderer,
    MinorityDistractorB2Renderer,
    PredictableClutterB2Renderer,
    verify_locality_renderer_cue_flip,
)
from b2_foundations.task1_toy_pipeline import FrozenPCARidgePredictor, apply_center_pixel_mask
from b2_foundations.task4_vjepa21_arch import (
    VJEPA21PredictorSpec,
    VJEPA21ViTB16Encoder,
    imagenet_normalize_clip,
)
from b2_pilot.io_contracts import (
    PilotSplitData,
    align_split_dataset,
    assert_zero_scene_overlap,
    compute_cross_fitted_deltas,
    compute_sha256_file,
    load_manifest_rows,
)
from b2_pilot.learned_controls import (
    ALL_METHOD_NAMES,
    DeltaAllocatedMethod,
    LearnedBottleneckModel,
    PilotTrainConfig,
    TaskOnlySelectorModel,
    _StaticOrHeuristicMethod,
    evaluate_four_cells,
    resolve_device,
    sweep_b2_score_threshold,
)
from b2_pilot.phase1_diagnostics import run_slot_decoder_z_probe
from b2_pilot.protocol_lock import run_dev_protocol_lock

MASK_PATCH_BOUNDS: Tuple[int, int, int, int] = (4, 20, 4, 20)


def _load_vjepa21_encoder(ckpt_path: Path, device: torch.device) -> VJEPA21ViTB16Encoder:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt_path.exists():
        url = VJEPA21PredictorSpec().checkpoint_url
        print(f"Downloading V-JEPA 2.1 checkpoint (~1.55 GiB) from {url} ...")
        urllib.request.urlretrieve(url, str(ckpt_path))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cleaned_sd: Dict[str, torch.Tensor] = {}
    for k, v in ckpt["ema_encoder"].items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("backbone."):
            k = k[len("backbone.") :]
        cleaned_sd[k] = v
    enc = VJEPA21ViTB16Encoder(seed=17, frozen=True)
    enc.load_state_dict(cleaned_sd, strict=True)
    enc.freeze()
    enc.to(device)
    return enc


def _take_balanced_train_dev(
    raw_manifest: Dict[str, Any],
    n_train: int,
    n_dev: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select sorted balanced train (per fold, h, b_low) and dev (per h, b_low), strictly excluding test."""
    all_tr = sorted([s for s in raw_manifest["scenes"] if s["split"] == "train"], key=lambda s: str(s["scene_id"]))
    all_dv = sorted([s for s in raw_manifest["scenes"] if s["split"] == "dev"], key=lambda s: str(s["scene_id"]))

    if n_train < len(all_tr):
        assert n_train % 8 == 0, f"n_train ({n_train}) must be divisible by 8 for balanced folds"
        per_stratum = n_train // 8
        tr_picked: List[Dict[str, Any]] = []
        for fv in (0, 1):
            for hv in (0, 1):
                for bv in (0, 1):
                    grp = [s for s in all_tr if int(s["fold"]) == fv and int(s["h"]) == hv and int(s["b_low"]) == bv]
                    tr_picked.extend(grp[:per_stratum])
        tr_scenes = sorted(tr_picked, key=lambda s: str(s["scene_id"]))
    else:
        tr_scenes = all_tr

    if n_dev < len(all_dv):
        assert n_dev % 4 == 0, f"n_dev ({n_dev}) must be divisible by 4"
        per_cell = n_dev // 4
        dv_picked: List[Dict[str, Any]] = []
        for hv in (0, 1):
            for bv in (0, 1):
                grp = [s for s in all_dv if int(s["h"]) == hv and int(s["b_low"]) == bv]
                dv_picked.extend(grp[:per_cell])
        dv_scenes = sorted(dv_picked, key=lambda s: str(s["scene_id"]))
    else:
        dv_scenes = all_dv

    subset = tr_scenes + dv_scenes
    assert all(s["split"] in ("train", "dev") for s in subset), "Test scene leaked into Phase 2 subset!"
    assert len({s["scene_id"] for s in tr_scenes} & {s["scene_id"] for s in dv_scenes}) == 0
    rows, _ = load_manifest_rows({"scenes": subset})
    return tr_scenes, dv_scenes, rows


@torch.no_grad()
def _extract_block3_streaming(
    enc: VJEPA21ViTB16Encoder,
    renderer: PredictableClutterB2Renderer,
    scenes: Sequence[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    obs_jobs: List[Tuple[str, int, int, int]] = []
    obs_key_to_idx: Dict[Tuple[str, int, int, int], int] = {}
    clip_ids: List[str] = []
    clip_obs_idx: List[int] = []
    clip_msk_idx: List[int] = []

    for s_idx, s in enumerate(scenes):
        sid = str(s["scene_id"])
        hv, cv = int(s["h"]), int(s["c"])
        for pred_name, bv in (("high", int(s["b_high"])), ("low", int(s["b_low"]))):
            key = (sid, hv, bv, cv)
            if key not in obs_key_to_idx:
                obs_key_to_idx[key] = len(obs_jobs)
                obs_jobs.append(key)
            clip_ids.append(f"{sid}_{pred_name}")
            clip_obs_idx.append(obs_key_to_idx[key])
            clip_msk_idx.append(s_idx)

    use_amp = device.type == "cuda"

    def _run(n_items: int, fn: Callable[[int], torch.Tensor]) -> torch.Tensor:
        outs: List[torch.Tensor] = []
        for start in range(0, n_items, batch_size):
            end = min(n_items, start + batch_size)
            batch_t = torch.stack([fn(i) for i in range(start, end)], dim=0)
            x = imagenet_normalize_clip(batch_t.to(device, dtype=torch.float32))
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else torch.amp.autocast("cpu", enabled=False)
            with ctx:
                _, pooled = enc.encode_grid_and_pool(
                    x,
                    mask_patch_bounds=MASK_PATCH_BOUNDS,
                    mask_frames=4,
                    pool_grid=(4, 4),
                    extract_layer="block_03",
                )
            outs.append(pooled.detach().cpu().to(torch.float32))
            del batch_t, x, pooled
        return torch.cat(outs, dim=0)

    obs_feats = _run(len(obs_jobs), lambda i: renderer.render_clip(*obs_jobs[i]))
    msk_feats = _run(
        len(scenes),
        lambda i: apply_center_pixel_mask(
            renderer.render_clip(str(scenes[i]["scene_id"]), int(scenes[i]["h"]), 0, int(scenes[i]["c"])).unsqueeze(0),
            MASK_PATCH_BOUNDS,
            4,
            16,
        ).squeeze(0),
    )
    return {
        "obs_pooled": obs_feats[torch.tensor(clip_obs_idx, dtype=torch.long)],
        "msk_pooled": msk_feats[torch.tensor(clip_msk_idx, dtype=torch.long)],
        "clip_id": clip_ids,
    }


def _encode_aligned_splits(
    enc: VJEPA21ViTB16Encoder,
    renderer: PredictableClutterB2Renderer,
    tr_scenes: Sequence[Dict[str, Any]],
    dv_scenes: Sequence[Dict[str, Any]],
    manifest_rows: Sequence[Dict[str, Any]],
    batch_enc: int,
    device: torch.device,
) -> Tuple[PilotSplitData, PilotSplitData, FrozenPCARidgePredictor, Dict[str, Any], Dict[str, Any]]:
    raw_tr = _extract_block3_streaming(enc, renderer, tr_scenes, batch_enc, device)
    raw_dv = _extract_block3_streaming(enc, renderer, dv_scenes, batch_enc, device)

    pca_ridge = FrozenPCARidgePredictor(in_dim=768, pca_dim=128, ridge_alpha=1.0)
    pca_ridge.fit(raw_tr["obs_pooled"], raw_tr["msk_pooled"])

    z_tr, _, p_tr, _ = pca_ridge(raw_tr["obs_pooled"], raw_tr["msk_pooled"])
    z_dv, _, p_dv, _ = pca_ridge(raw_dv["obs_pooled"], raw_dv["msk_pooled"])
    tr_feats = {"z": z_tr.float(), "p": p_tr.float(), "clip_id": raw_tr["clip_id"]}
    dv_feats = {"z": z_dv.float(), "p": p_dv.float(), "clip_id": raw_dv["clip_id"]}

    tr_data = align_split_dataset(tr_feats, manifest_rows, "train")
    dv_data = align_split_dataset(dv_feats, manifest_rows, "dev")
    assert_zero_scene_overlap(tr_data, dv_data)
    return tr_data, dv_data, pca_ridge, tr_feats, dv_feats


def _measure_residual_inversion(dev_data: PilotSplitData, renderer: PredictableClutterB2Renderer, k_max: int = 8) -> Dict[str, float]:
    dv_lo = (np.asarray(dev_data.predictability) == "low") & (np.asarray(dev_data.utility) == "high")
    r_dv = dev_data.r[dv_lo].numpy()
    sids = [dev_data.scene_id[i] for i in np.where(dv_lo)[0]]
    n_mkr, n_bg, n_dst, rec_hits = [], [], [], []
    for i, sid in enumerate(sids):
        ms = int(renderer.get_layout(sid)["marker_slot_slice2"])
        dst = set(renderer.get_distractor_slots_m32(sid))
        bg = [s for s in range(32) if s != ms and s not in dst]
        norms = np.linalg.norm(r_dv[i], axis=-1)
        n_mkr.append(float(norms[ms]))
        n_bg.append(float(norms[bg].mean()))
        n_dst.append(float(norms[sorted(dst)].mean()))
        rank_ms = int(np.where(np.argsort(-norms) == ms)[0][0]) + 1
        rec_hits.append(1.0 if rank_ms <= k_max else 0.0)
    mkr_m = float(np.mean(n_mkr))
    dst_m = float(np.mean(n_dst))
    return {
        "r_mkr": round(mkr_m, 2),
        "r_bg": round(float(np.mean(n_bg)), 2),
        "r_dst": round(dst_m, 2),
        "dst_over_mkr": round(dst_m / max(mkr_m, 1e-6), 2),
        "recall_at_8": round(100.0 * float(np.mean(rec_hits)), 1),
    }


def _parse_grid(grid_str: str) -> List[Tuple[float, float]]:
    pairs: List[Tuple[float, float]] = []
    for item in grid_str.split(","):
        item = item.strip()
        if not item:
            continue
        cl_s, mk_s = item.split(":")
        pairs.append((float(cl_s), float(mk_s)))
    return pairs


def _make_renderer(renderer_kind: str, bg_amp: float, marker_amp: float) -> MinorityDistractorB2Renderer:
    if renderer_kind == "clutter_2px":
        return PredictableClutterB2Renderer(n_distractors=5, marker_amp=marker_amp, clutter_amp=bg_amp, base_seed=2027)
    if renderer_kind == "lowfreq_bg":
        return LowFreqPredictableBgB2Renderer(n_distractors=5, marker_amp=marker_amp, bg_amp=bg_amp, base_seed=2027)
    raise ValueError(f"Unsupported renderer_kind={renderer_kind!r}")


def run_sweep(
    enc: VJEPA21ViTB16Encoder,
    raw_manifest: Dict[str, Any],
    out_dir: Path,
    grid: Sequence[Tuple[float, float]],
    n_train: int,
    n_dev: int,
    batch_enc: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    renderer_kind: str = "clutter_2px",
) -> List[Dict[str, Any]]:
    tr_scenes, dv_scenes, manifest_rows = _take_balanced_train_dev(raw_manifest, n_train=n_train, n_dev=n_dev)
    dev_str = str(device)
    thresholds = (0.0, 0.05, 0.10, 0.15, 0.20)
    summary_rows: List[Dict[str, Any]] = []

    print(f"[Phase 2 Sweep · {renderer_kind}] Subset train={len(tr_scenes)} scenes / dev={len(dv_scenes)} scenes (test LOCKED)")
    for cl_amp, mk_amp in grid:
        t0 = time.perf_counter()
        renderer = _make_renderer(renderer_kind, bg_amp=cl_amp, marker_amp=mk_amp)
        cue_chk = verify_locality_renderer_cue_flip(renderer, n_pairs=4, mask_patch_bounds=MASK_PATCH_BOUNDS)
        assert cue_chk["outside_mask_max_diff"] == 0.0 and cue_chk["masked_clip_max_diff"] == 0.0

        tr_data, dv_data, _, _, _ = _encode_aligned_splits(
            enc, renderer, tr_scenes, dv_scenes, manifest_rows, batch_enc, device
        )
        norms = _measure_residual_inversion(dv_data, renderer)

        delta_res = compute_cross_fitted_deltas(
            tr_data, dv_data, target_mode="residual", k_max=8, n_candidates=8,
            max_epochs=20, patience=4, calibrate=True, seed=seed, device=dev_str,
        )
        delta_raw = compute_cross_fitted_deltas(
            tr_data, dv_data, target_mode="raw", k_max=8, n_candidates=8,
            max_epochs=20, patience=4, calibrate=True, seed=seed, device=dev_str,
        )

        cfg_delta = PilotTrainConfig(
            k_max=8, max_epochs=max_epochs, patience=patience, bottleneck_mode="delta_budget", device=dev_str
        )
        chosen_thr, _ = sweep_b2_score_threshold(tr_data, dv_data, delta_res, cfg_delta, thresholds=thresholds, seed=seed)
        cfg_b2_dyn = replace(cfg_delta, score_threshold=chosen_thr, exact_k=False)
        cfg_b2_ex = replace(cfg_delta, exact_k=True)
        cfg_full = replace(cfg_delta, bottleneck_mode="full_slots")

        pred_m = _StaticOrHeuristicMethod("Predictive-only", cfg_delta, mask_kind="none").fit(tr_data, dv_data, seed)
        rn_m = _StaticOrHeuristicMethod("Residual-norm Top-K", cfg_delta, mask_kind="residual_norm").fit(tr_data, dv_data, seed)
        raw_all_m = _StaticOrHeuristicMethod("Raw-only (all z)", cfg_delta, mask_kind="none", use_all_z=True).fit(tr_data, dv_data, seed)
        task_only_m = TaskOnlySelectorModel(cfg_delta).fit(tr_data, dv_data, seed)
        raw_repl_m = DeltaAllocatedMethod("Learned raw repl.", cfg_delta, use_raw=True).fit(tr_data, dv_data, delta_raw, seed)
        btl_d_m = LearnedBottleneckModel(cfg_delta).fit(tr_data, dv_data, seed)
        btl_f_m = LearnedBottleneckModel(cfg_full).fit(tr_data, dv_data, seed)
        b2_dyn_m = DeltaAllocatedMethod("B2 Paired-Swap", cfg_b2_dyn, use_raw=False).fit(tr_data, dv_data, delta_res, seed)
        b2_ex_m = DeltaAllocatedMethod("B2 Paired-Swap (exact-K)", cfg_b2_ex, use_raw=False).fit(tr_data, dv_data, delta_res, seed)

        m_pred = evaluate_four_cells(dv_data, pred_m.predict(dv_data, seed=seed))
        m_rn = evaluate_four_cells(dv_data, rn_m.predict(dv_data, seed=seed))
        m_raw_all = evaluate_four_cells(dv_data, raw_all_m.predict(dv_data, seed=seed))
        m_task = evaluate_four_cells(dv_data, task_only_m.predict(dv_data, seed=seed))
        m_raw_repl = evaluate_four_cells(dv_data, raw_repl_m.predict(dv_data, seed=seed))
        m_btl_d = evaluate_four_cells(dv_data, btl_d_m.predict(dv_data, seed=seed))
        m_btl_f = evaluate_four_cells(dv_data, btl_f_m.predict(dv_data, seed=seed))
        m_b2_dyn = evaluate_four_cells(dv_data, b2_dyn_m.predict(dv_data, seed=seed))
        m_b2_ex = evaluate_four_cells(dv_data, b2_ex_m.predict(dv_data, seed=seed))

        b2_best = max(m_b2_dyn["LoP_HiU"], m_b2_ex["LoP_HiU"])
        row = {
            "clutter_amp": cl_amp,
            "marker_amp": mk_amp,
            "chosen_thr": chosen_thr,
            "norms": norms,
            "gap_G": m_pred["gap_G"],
            "raw_all": m_raw_all["LoP_HiU"],
            "resnorm": m_rn["LoP_HiU"],
            "task_only": m_task["LoP_HiU"],
            "raw_repl": m_raw_repl["LoP_HiU"],
            "btl_delta": m_btl_d["LoP_HiU"],
            "btl_full": m_btl_f["LoP_HiU"],
            "b2_dyn": m_b2_dyn["LoP_HiU"],
            "b2_dyn_k": m_b2_dyn["mean_active_k"],
            "b2_dyn_k_hi": m_b2_dyn["mean_k_hiu"],
            "b2_dyn_k_lo": m_b2_dyn["mean_k_lou"],
            "b2_dyn_lou": m_b2_dyn["LoP_LoU"],
            "b2_ex": m_b2_ex["LoP_HiU"],
            "margin_vs_raw": round(b2_best - m_raw_repl["LoP_HiU"], 2),
            "margin_vs_btl_delta": round(b2_best - m_btl_d["LoP_HiU"], 2),
            "margin_vs_btl_full": round(b2_best - m_btl_f["LoP_HiU"], 2),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        summary_rows.append(row)
        print(
            f"  [done clutter={cl_amp:.2f} marker={mk_amp:.2f} in {row['elapsed_s']:.1f}s] "
            f"RawAll={row['raw_all']:.1f} | B2(dyn/ex)={row['b2_dyn']:.1f}/{row['b2_ex']:.1f} | "
            f"RawRepl={row['raw_repl']:.1f} | Btl(d/f)={row['btl_delta']:.1f}/{row['btl_full']:.1f}"
        )

    print("\n" + "=" * 124)
    print(f"BẢNG QUÉT GIAI ĐOẠN 2 ({len(tr_scenes)} train / {len(dv_scenes)} dev, Block 3 + Predictable Clutter + 5 Distractor, dev LoP/HiU %)")
    print("Config (cl/mk) | Dst/Mkr Rec8 | GapG | RawAll | ResN | TaskO | RawRepl | Btl(d) | Btl(f) | B2(dyn) MeanK | B2(ex) | B2-Raw | B2-Btl(d)")
    print("-" * 124)
    for r in summary_rows:
        cfg_lbl = f"{r['clutter_amp']:.2f}/{r['marker_amp']:.2f}"
        print(
            f"{cfg_lbl:<14} | {r['norms']['dst_over_mkr']:5.2f}x {r['norms']['recall_at_8']:4.1f}% | "
            f"{r['gap_G']:+4.1f} | {r['raw_all']:6.2f} | {r['resnorm']:4.1f} | {r['task_only']:5.1f} | "
            f"{r['raw_repl']:7.2f} | {r['btl_delta']:6.2f} | {r['btl_full']:6.2f} | "
            f"{r['b2_dyn']:7.2f} {r['b2_dyn_k']:5.2f} | {r['b2_ex']:6.2f} | "
            f"{r['margin_vs_raw']:+6.2f} | {r['margin_vs_btl_delta']:+9.2f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase2_sweep_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary_rows


def run_full_phase2(
    enc: VJEPA21ViTB16Encoder,
    raw_manifest: Dict[str, Any],
    out_dir: Path,
    clutter_amp: float,
    marker_amp: float,
    batch_enc: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    renderer_kind: str = "clutter_2px",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tr_scenes, dv_scenes, manifest_rows = _take_balanced_train_dev(raw_manifest, n_train=1200, n_dev=300)
    manifest_sha = str(raw_manifest.get("sha256", ""))
    dev_str = str(device)

    renderer = _make_renderer(renderer_kind, bg_amp=clutter_amp, marker_amp=marker_amp)
    cue_chk = verify_locality_renderer_cue_flip(renderer, n_pairs=8, mask_patch_bounds=MASK_PATCH_BOUNDS)
    print(f"[Phase 2 Full · {renderer_kind}] bg/clutter={clutter_amp:.2f}, marker={marker_amp:.2f} | cue_flip={cue_chk}")

    tr_data, dv_data, pca_ridge, tr_feats, dv_feats = _encode_aligned_splits(
        enc, renderer, tr_scenes, dv_scenes, manifest_rows, batch_enc, device
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "backbone": "vjepa2_1_vit_base_384",
        "extract_layer": "block_03",
        "renderer": type(renderer).__name__,
        "clutter_amp": clutter_amp,
        "marker_amp": marker_amp,
        "n_distractors": 5,
        "manifest_sha256": manifest_sha,
    }
    torch.save({**tr_feats, "metadata": meta}, str(out_dir / "train_block3_clutter.pt"))
    torch.save({**dv_feats, "metadata": meta}, str(out_dir / "dev_block3_clutter.pt"))
    torch.save(pca_ridge.state_dict(), str(out_dir / "pca_ridge_block3_clutter.pt"))

    norms = _measure_residual_inversion(dv_data, renderer)
    z_probe = run_slot_decoder_z_probe(
        tr_data, dv_data, max_epochs=max_epochs, patience=patience, n_boot=1000, seed=seed, device=dev_str
    )
    print(
        f"[Gate 13 Slot-Decoder (z -> b, LoP)] BA={z_probe['ba']:.2f}% [{z_probe['ci_low']:.2f}, {z_probe['ci_high']:.2f}] | "
        f"{'PASS' if z_probe['passed'] else 'FAIL'} | Norms: r_mkr={norms['r_mkr']} r_dst={norms['r_dst']} ({norms['dst_over_mkr']}x) Rec@8={norms['recall_at_8']}%"
    )

    delta_res = compute_cross_fitted_deltas(
        tr_data, dv_data, target_mode="residual", k_max=8, n_candidates=8,
        max_epochs=max_epochs, patience=patience, calibrate=True, seed=seed, device=dev_str,
    )
    delta_raw = compute_cross_fitted_deltas(
        tr_data, dv_data, target_mode="raw", k_max=8, n_candidates=8,
        max_epochs=max_epochs, patience=patience, calibrate=True, seed=seed, device=dev_str,
    )
    torch.save(delta_res, str(out_dir / "delta_res_train.pt"))
    torch.save(delta_raw, str(out_dir / "delta_raw_train.pt"))

    cfg = PilotTrainConfig(
        num_slots=32, k_max=8, dim=128, max_epochs=max_epochs, patience=patience,
        bottleneck_mode="delta_budget", device=dev_str,
    )
    lock_path = out_dir / "protocol_lock_phase2.json"
    lock = run_dev_protocol_lock(
        tr_data, dv_data, cfg=cfg, seed=seed, delta_res=delta_res, delta_raw=delta_raw,
        manifest_sha256=manifest_sha, out_path=lock_path, threshold_grid=(0.0, 0.05, 0.10, 0.15, 0.20),
    )
    btl_full = LearnedBottleneckModel(replace(cfg, bottleneck_mode="full_slots")).fit(tr_data, dv_data, seed=seed)
    m_btl_full = evaluate_four_cells(dv_data, btl_full.predict(dv_data, seed=seed))

    strongest = str(lock["strongest_matched_control"])
    b2_var = str(lock["b2_variant"])
    chosen_thr = float(lock["score_threshold"])
    dev_tbl = lock["dev_metrics_table"]

    print(f"\n[Phase 2 Full dev Table (thr={chosen_thr:.2f}, lock={lock['lock_sha256'][:16]}...)]")
    print(f"{'Phương pháp':<28} | {'HiP/HiU':>7} {'LoP/HiU*':>8} {'HiP/LoU':>7} {'LoP/LoU':>7} | {'Gap G':>6} {'MeanK':>5} {'K(Hi)':>5} {'K(Lo)':>5}")
    print("-" * 96)
    for name in list(ALL_METHOD_NAMES) + ["B2 Paired-Swap (exact-K)"]:
        m = dev_tbl[name]
        tag = " *" if name == strongest else (" >" if name == "B2 Paired-Swap" else "")
        print(
            f"{name + tag:<28} | {m['HiP_HiU']:7.2f} {m['LoP_HiU']:8.2f} {m['HiP_LoU']:7.2f} {m['LoP_LoU']:7.2f} | "
            f"{m['gap_G']:+6.2f} {m['mean_active_k']:5.2f} {m['mean_k_hiu']:5.2f} {m['mean_k_lou']:5.2f}"
        )
    print(
        f"{'Bottleneck (full 8,192 B)':<28} | {m_btl_full['HiP_HiU']:7.2f} {m_btl_full['LoP_HiU']:8.2f} "
        f"{m_btl_full['HiP_LoU']:7.2f} {m_btl_full['LoP_LoU']:7.2f} | "
        f"{m_btl_full['gap_G']:+6.2f} {m_btl_full['mean_active_k']:5.2f} {m_btl_full['mean_k_hiu']:5.2f} {m_btl_full['mean_k_lou']:5.2f}"
    )

    cfg_audit = replace(cfg, score_threshold=chosen_thr, exact_k=(b2_var == "exact_k"))
    b2_audit = DeltaAllocatedMethod("B2 Paired-Swap", cfg_audit, use_raw=False).fit(tr_data, dv_data, delta_res, seed=seed)
    audit = {
        mode: evaluate_four_cells(dv_data, b2_audit.predict(dv_data, audit_mode=mode, seed=seed))["LoP_HiU"]
        for mode in ("normal", "bitmap_only", "permuted_residual", "hide_type_bit")
    }
    audit["drop_bitmap"] = round(audit["normal"] - audit["bitmap_only"], 2)
    audit["drop_perm"] = round(audit["normal"] - audit["permuted_residual"], 2)
    audit["clean"] = bool(
        (audit["normal"] - dev_tbl["Predictive-only"]["LoP_HiU"] < 5.0)
        or (audit["drop_bitmap"] >= 5.0 and audit["drop_perm"] >= 5.0)
    )
    b2_score = dev_tbl["B2 Paired-Swap"]["LoP_HiU"] if b2_var == "dynamic_k" else dev_tbl["B2 Paired-Swap (exact-K)"]["LoP_HiU"]
    margin = round(b2_score - dev_tbl[strongest]["LoP_HiU"], 2)
    print(f"\nStrongest: {strongest} ({dev_tbl[strongest]['LoP_HiU']:.2f}) | B2 ({b2_var}): {b2_score:.2f} | Margin: {margin:+.2f} | Payload Audit: {audit}")
    print(f"Completed Phase 2 Full in {time.perf_counter() - t0:.1f}s")

    res = {
        "clutter_amp": clutter_amp,
        "marker_amp": marker_amp,
        "norms": norms,
        "gate13_slot_decoder": z_probe,
        "strongest_matched_control": strongest,
        "b2_variant": b2_var,
        "chosen_threshold": chosen_thr,
        "margin_vs_strongest": margin,
        "payload_audit": audit,
        "bottleneck_full_8192": m_btl_full,
        "lock_sha256": lock["lock_sha256"],
    }
    (out_dir / "phase2_full_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Predictable Clutter sweep and full train+dev validation.")
    ap.add_argument("--stage", choices=("sweep", "full"), required=True)
    ap.add_argument("--renderer", choices=("clutter_2px", "lowfreq_bg"), default="clutter_2px")
    ap.add_argument("--manifest", default="manifests/b2_grouped_split_1200_300_400.json")
    ap.add_argument("--checkpoint", default="/content/nn/data/vjepa2_1_vitb_dist_vitG_384.pt")
    ap.add_argument("--out-dir", default="/content/nn/data/b2_pilot_phase2_cache")
    ap.add_argument("--grid", default="0.25:0.05,0.25:0.07,0.25:0.09,0.30:0.06")
    ap.add_argument("--clutter-amp", type=float, default=0.25)
    ap.add_argument("--marker-amp", type=float, default=0.06)
    ap.add_argument("--n-sweep-train", type=int, default=240)
    ap.add_argument("--n-sweep-dev", type=int, default=80)
    ap.add_argument("--batch-enc", type=int, default=32)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    device = resolve_device("auto")
    raw_manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if not raw_manifest.get("sha256"):
        raw_manifest["sha256"] = compute_sha256_file(args.manifest)
    enc = _load_vjepa21_encoder(Path(args.checkpoint), device)

    if args.stage == "sweep":
        run_sweep(
            enc=enc,
            raw_manifest=raw_manifest,
            out_dir=Path(args.out_dir),
            grid=_parse_grid(args.grid),
            n_train=args.n_sweep_train,
            n_dev=args.n_sweep_dev,
            batch_enc=args.batch_enc,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=args.seed,
            device=device,
            renderer_kind=args.renderer,
        )
    else:
        run_full_phase2(
            enc=enc,
            raw_manifest=raw_manifest,
            out_dir=Path(args.out_dir),
            clutter_amp=args.clutter_amp,
            marker_amp=args.marker_amp,
            batch_enc=args.batch_enc,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=args.seed,
            device=device,
            renderer_kind=args.renderer,
        )


if __name__ == "__main__":
    main()
