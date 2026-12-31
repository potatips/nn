"""Shared data contracts & loaders compatible with `MinhTuan` `src/b2_pilot/` and grouped manifests.

Supports:
  - Feature caches (`.pt` or `.npz`) holding `{z, p, clip_id}` (`[N_clips, M, D]`), computing `r = z - p` on-the-fly.
  - Split manifests in EITHER:
      * `manifest["rows"]` schema (`MinhTuan/src/b2_pilot/fake_slots.py`: `make_toy_manifest`)
      * `manifest["scenes"]` schema (`manifests/b2_grouped_split_1200_300_400.json`)
  - Precomputed swap-delta targets from `MinhTuan/src/b2_pilot/swap_delta.py` (`.pt` dict or `.csv` via `save_delta_csv`).
  - Built-in 2-fold cross-fitted paired-swap generator (`Δ_res` for `p→r` and `Δ_raw` for `p→z`).
  - Leak-free synthetic generator matching the locked `Block 3 + 5 distractor` geometry for fast tests & dry-runs.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b2_foundations.task1_toy_pipeline import B2TaskDecoder


@dataclass
class PilotSplitData:
    """Clip-query aligned tensors for a single split (`train`, `dev`, or `test`)."""

    split: str
    p: torch.Tensor               # (N_rows, M, D) float32
    z: torch.Tensor               # (N_rows, M, D) float32
    r: torch.Tensor               # (N_rows, M, D) float32 (= z - p)
    task_id: torch.Tensor         # (N_rows,) int64: 0 = high utility (ask b), 1 = low utility (ask c)
    y: torch.Tensor               # (N_rows,) float32: binary target {0.0, 1.0}
    scene_id: List[str]
    clip_id: List[str]
    row_id: List[str]
    predictability: List[str]     # "high" or "low"
    utility: List[str]            # "high" or "low"
    fold: torch.Tensor            # (N_rows,) int64: 0 or 1 (grouped by scene_id)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    @property
    def num_slots(self) -> int:
        return int(self.p.shape[1])

    @property
    def dim(self) -> int:
        return int(self.p.shape[2])

    def to(self, device: torch.device) -> "PilotSplitData":
        return PilotSplitData(
            split=self.split,
            p=self.p.to(device),
            z=self.z.to(device),
            r=self.r.to(device),
            task_id=self.task_id.to(device),
            y=self.y.to(device),
            scene_id=self.scene_id,
            clip_id=self.clip_id,
            row_id=self.row_id,
            predictability=self.predictability,
            utility=self.utility,
            fold=self.fold.to(device),
        )


def compute_sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split_features(path: Union[str, Path]) -> Dict[str, Any]:
    """Load `{z, p, clip_id}` from a `.pt` or `.npz` cache file with strict shape/finiteness checks."""
    p_path = Path(path)
    if p_path.suffix == ".npz":
        with np.load(p_path, allow_pickle=False) as d:
            raw = {
                "z": torch.from_numpy(d["z"]),
                "p": torch.from_numpy(d["p"]),
                "clip_id": [str(c) for c in d["clip_id"].tolist()],
            }
    else:
        raw = torch.load(p_path, map_location="cpu", weights_only=True)

    z = raw["z"].to(torch.float32)
    p = raw["p"].to(torch.float32)
    clip_id = [str(c) for c in raw["clip_id"]]

    if z.ndim != 3 or z.shape != p.shape:
        raise ValueError(f"{p_path}: expected z/p shape [N, M, D], got {tuple(z.shape)} vs {tuple(p.shape)}")
    if len(clip_id) != z.shape[0]:
        raise ValueError(f"{p_path}: {len(clip_id)} clip_ids for {z.shape[0]} rows")
    if len(set(clip_id)) != len(clip_id):
        raise ValueError(f"{p_path}: duplicate clip_id found")
    if not (torch.isfinite(z).all() and torch.isfinite(p).all()):
        raise ValueError(f"{p_path}: non-finite values in z or p")
    return {"z": z, "p": p, "clip_id": clip_id}


def load_manifest_rows(manifest_or_path: Union[str, Path, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """Normalize either `manifest['rows']` or `manifest['scenes']` into canonical clip-query rows."""
    if isinstance(manifest_or_path, dict):
        manifest = manifest_or_path
        sha = str(manifest.get("sha256", ""))
    else:
        m_path = Path(manifest_or_path)
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        sha = str(manifest.get("sha256", compute_sha256_file(m_path)))

    if "scenes" in manifest:
        rows: List[Dict[str, Any]] = []
        for s in sorted(manifest["scenes"], key=lambda x: str(x["scene_id"])):
            sid = str(s["scene_id"])
            sp = str(s["split"])
            fold = int(s.get("fold", 0))
            h_v, c_v = int(s["h"]), int(s["c"])
            for pred, b_v in (("high", int(s["b_high"])), ("low", int(s["b_low"]))):
                cid = f"{sid}_{pred}"
                for util in ("high", "low"):
                    rows.append(
                        {
                            "row_id": f"{sid}_{pred}_{util}",
                            "clip_id": cid,
                            "scene_id": sid,
                            "split": sp,
                            "fold": fold,
                            "predictability": pred,
                            "utility": util,
                            "h": h_v,
                            "b": b_v,
                            "c": c_v,
                            "label": b_v if util == "high" else c_v,
                        }
                    )
        return rows, sha

    if "rows" in manifest:
        rows = []
        for r in manifest["rows"]:
            rows.append(
                {
                    "row_id": str(r["row_id"]),
                    "clip_id": str(r["clip_id"]),
                    "scene_id": str(r["scene_id"]),
                    "split": str(r["split"]),
                    "fold": int(r.get("fold", 0)),
                    "predictability": str(r["predictability"]),
                    "utility": str(r["utility"]),
                    "h": int(r["h"]),
                    "b": int(r["b"]),
                    "c": int(r["c"]),
                    "label": int(r["label"]),
                }
            )
        return rows, sha

    raise ValueError("Manifest must contain either 'rows' (MinhTuan schema) or 'scenes' (grouped split schema).")


def align_split_dataset(
    features: Dict[str, Any],
    manifest_rows: Sequence[Dict[str, Any]],
    split: str,
) -> PilotSplitData:
    """Align clip-level `{z, p, clip_id}` features with clip-query rows for `split`."""
    clip_to_idx = {str(cid): idx for idx, cid in enumerate(features["clip_id"])}
    selected = [r for r in manifest_rows if str(r["split"]) == split]
    if not selected:
        raise ValueError(f"No manifest rows found for split={split!r}")

    feat_idx: List[int] = []
    task_id: List[int] = []
    y: List[float] = []
    scene_id: List[str] = []
    clip_id: List[str] = []
    row_id: List[str] = []
    pred_list: List[str] = []
    util_list: List[str] = []
    fold: List[int] = []

    for r in selected:
        cid = str(r["clip_id"])
        if cid not in clip_to_idx:
            raise KeyError(f"Clip {cid!r} from manifest split={split!r} missing from feature cache")
        feat_idx.append(clip_to_idx[cid])
        u = str(r["utility"])
        if u not in ("high", "low"):
            raise ValueError(f"Invalid utility={u!r} in row {r['row_id']}")
        task_id.append(0 if u == "high" else 1)
        y.append(float(r["label"]))
        scene_id.append(str(r["scene_id"]))
        clip_id.append(cid)
        row_id.append(str(r["row_id"]))
        pred_list.append(str(r["predictability"]))
        util_list.append(u)
        fold.append(int(r.get("fold", 0)))

    idx_t = torch.tensor(feat_idx, dtype=torch.long)
    p = features["p"][idx_t].to(torch.float32).contiguous()
    z = features["z"][idx_t].to(torch.float32).contiguous()
    r_mat = (z - p).contiguous()

    return PilotSplitData(
        split=split,
        p=p,
        z=z,
        r=r_mat,
        task_id=torch.tensor(task_id, dtype=torch.long),
        y=torch.tensor(y, dtype=torch.float32),
        scene_id=scene_id,
        clip_id=clip_id,
        row_id=row_id,
        predictability=pred_list,
        utility=util_list,
        fold=torch.tensor(fold, dtype=torch.long),
    )


def assert_zero_scene_overlap(
    train_data: PilotSplitData,
    dev_data: PilotSplitData,
    test_data: Optional[PilotSplitData] = None,
) -> None:
    """Enforce zero scene_id leakage across train, dev, and optional held-out test splits."""
    s_tr = set(train_data.scene_id)
    s_dv = set(dev_data.scene_id)
    ov_td = s_tr & s_dv
    if ov_td:
        raise AssertionError(f"Scene leakage between train and dev: {sorted(ov_td)[:5]}")
    if test_data is not None:
        s_te = set(test_data.scene_id)
        if s_tr & s_te:
            raise AssertionError(f"Scene leakage between train and test: {sorted(s_tr & s_te)[:5]}")
        if s_dv & s_te:
            raise AssertionError(f"Scene leakage between dev and test: {sorted(s_dv & s_te)[:5]}")


def load_swap_delta_table(path: Union[str, Path], row_ids: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Load precomputed paired swap targets (`cand`, `delta`) from `.pt` or `MinhTuan` `.csv`."""
    p_path = Path(path)
    n_rows = len(row_ids)
    row_to_idx = {rid: i for i, rid in enumerate(row_ids)}

    if p_path.suffix == ".csv":
        grouped: Dict[int, List[Tuple[int, float]]] = {}
        with p_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for rec in reader:
                r_key = str(rec["row"])
                if r_key in row_to_idx:
                    ri = row_to_idx[r_key]
                elif r_key.isdigit() and int(r_key) < n_rows:
                    ri = int(r_key)
                else:
                    continue
                grouped.setdefault(ri, []).append((int(rec["slot"]), float(rec["delta"])))
        if len(grouped) != n_rows:
            raise ValueError(f"{p_path}: matched {len(grouped)}/{n_rows} rows")
        n_cand = min(len(v) for v in grouped.values())
        cand = torch.empty((n_rows, n_cand), dtype=torch.long)
        delta = torch.empty((n_rows, n_cand), dtype=torch.float32)
        for ri in range(n_rows):
            pairs = grouped[ri][:n_cand]
            cand[ri] = torch.tensor([pt[0] for pt in pairs], dtype=torch.long)
            delta[ri] = torch.tensor([pt[1] for pt in pairs], dtype=torch.float32)
        return {"cand": cand, "delta": delta}

    raw = torch.load(p_path, map_location="cpu", weights_only=True)
    cand = raw["cand"].to(torch.long)
    delta = raw["delta"].to(torch.float32)
    if cand.shape != delta.shape or cand.shape[0] != n_rows:
        raise ValueError(f"{p_path}: expected shape ({n_rows}, C), got {tuple(cand.shape)} / {tuple(delta.shape)}")
    if "row_id" in raw:
        raw_rids = [str(r) for r in raw["row_id"]]
        if len(raw_rids) != cand.shape[0]:
            raise ValueError(f"{p_path}: row_id length {len(raw_rids)} != {cand.shape[0]}")
        src_map = {rid: i for i, rid in enumerate(raw_rids)}
        missing = [rid for rid in row_ids if rid not in src_map]
        if missing:
            raise KeyError(f"{p_path}: missing row_ids in delta table, e.g. {missing[:5]}")
        order = torch.tensor([src_map[str(rid)] for rid in row_ids], dtype=torch.long)
        cand = cand[order]
        delta = delta[order]
    return {"cand": cand, "delta": delta}


def _sample_ref_inputs(
    p: torch.Tensor,
    alt: torch.Tensor,
    k_max: int,
    gen: torch.Generator,
    mode_override: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample mixed reference-decoder inputs (predictive / raw / random replace, 1/3 each)."""
    n, m, _ = p.shape
    if mode_override is None:
        mode = torch.randint(0, 3, (n,), generator=gen)
    else:
        mode = torch.full((n,), int(mode_override), dtype=torch.long)
    k = torch.randint(1, min(k_max, m) + 1, (n,), generator=gen)
    rank = torch.rand(n, m, generator=gen).argsort(dim=1).argsort(dim=1)
    replaced = ((rank < k[:, None]) & (mode == 2)[:, None]).to(p.device)
    raw_mask = (mode == 1).to(p.device)
    x = torch.where(replaced[..., None], alt, p)
    x = torch.where(raw_mask[:, None, None], p + alt if alt is not None else p, x)
    return x, replaced.float()


def _fit_temperature_scaling(
    decoder: nn.Module,
    x: torch.Tensor,
    s_mask: torch.Tensor,
    task_id: torch.Tensor,
    y: torch.Tensor,
) -> float:
    """Fit positive scalar temperature T on dev logits to calibrate swap-delta probabilities."""
    decoder.eval()
    with torch.no_grad():
        logits = decoder(x, s_mask, task_id).squeeze(-1).detach().cpu().double()
    target = y.detach().cpu().double()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.exp(), target)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.1, 15.0))


def compute_cross_fitted_deltas(
    train_data: PilotSplitData,
    dev_data: Optional[PilotSplitData] = None,
    target_mode: str = "residual",
    k_max: int = 8,
    n_candidates: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    max_epochs: int = 20,
    patience: int = 4,
    calibrate: bool = True,
    seed: int = 17,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Compute 2-fold cross-fitted paired swap targets `Δ_i = BCE(p_i) - BCE(alt_i)`.

    When `target_mode='residual'`, swaps `p_i → r_i` (`Δ_res` for B2).
    When `target_mode='raw'`, swaps `p_i → z_i` (`Δ_raw` for `Learned raw replacement`).
    """
    if target_mode not in ("residual", "raw"):
        raise ValueError(f"target_mode must be 'residual' or 'raw', got {target_mode!r}")
    dev = torch.device(device)
    n, m, d = train_data.p.shape
    folds = train_data.fold
    uniq_folds = sorted(int(f) for f in folds.unique().tolist())
    if len(uniq_folds) < 2:
        # Fallback deterministic scene-grouped 2-fold split if caller provided single fold
        scenes = sorted(set(train_data.scene_id))
        random.Random(seed).shuffle(scenes)
        fmap = {s: i % 2 for i, s in enumerate(scenes)}
        folds = torch.tensor([fmap[s] for s in train_data.scene_id], dtype=torch.long)

    p_all = train_data.p.to(dev)
    z_all = train_data.z.to(dev)
    r_all = train_data.r.to(dev)
    alt_all = r_all if target_mode == "residual" else z_all
    q_all = train_data.task_id.to(dev)
    y_all = train_data.y.to(dev)

    if dev_data is not None:
        vp = dev_data.p.to(dev)
        valt = (dev_data.r if target_mode == "residual" else dev_data.z).to(dev)
        vz = dev_data.z.to(dev)
        vq = dev_data.task_id.to(dev)
        vy = dev_data.y.to(dev)
    else:
        vp = valt = vz = vq = vy = None

    c_eff = min(n_candidates, m)
    cand_out = torch.empty((n, c_eff), dtype=torch.long)
    delta_out = torch.empty((n, c_eff), dtype=torch.float32)

    for fit_f in (0, 1):
        fit_idx = (folds == fit_f).nonzero(as_tuple=True)[0].to(dev)
        score_idx = (folds != fit_f).nonzero(as_tuple=True)[0].to(dev)
        if fit_idx.numel() == 0 or score_idx.numel() == 0:
            raise ValueError("Both fold 0 and fold 1 must be non-empty for cross-fitted swap deltas.")

        torch.manual_seed(seed + fit_f * 101)
        dec = B2TaskDecoder(num_slots=m, d_model=d, nhead=4, dim_feedforward=256, num_layers=2, num_tasks=2).to(dev)
        opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=weight_decay)
        gen = torch.Generator().manual_seed(seed + fit_f * 101)

        val_pack = None
        if vp is not None:
            g_val = torch.Generator().manual_seed(seed + 777 + fit_f)
            vm = torch.randint(0, 3, (vp.shape[0],), generator=g_val)
            vk = torch.randint(1, min(k_max, m) + 1, (vp.shape[0],), generator=g_val)
            vrk = torch.rand(vp.shape[0], m, generator=g_val).argsort(dim=1).argsort(dim=1)
            vrep = ((vrk < vk[:, None]) & (vm == 2)[:, None]).to(dev)
            vraw = (vm == 1).to(dev)
            vx = torch.where(vrep[..., None], valt, vp)
            vx = torch.where(vraw[:, None, None], vz, vx)
            val_pack = (vx, vrep.float(), vq, vy)

        best_val, best_state, bad = float("inf"), None, 0
        for _ in range(max_epochs):
            dec.train()
            perm = fit_idx[torch.randperm(fit_idx.numel(), generator=gen).to(dev)]
            for s in range(0, perm.numel(), batch_size):
                bi = perm[s : s + batch_size]
                bn = bi.numel()
                bm = torch.randint(0, 3, (bn,), generator=gen)
                bk = torch.randint(1, min(k_max, m) + 1, (bn,), generator=gen)
                brk = torch.rand(bn, m, generator=gen).argsort(dim=1).argsort(dim=1)
                brep = ((brk < bk[:, None]) & (bm == 2)[:, None]).to(dev)
                braw = (bm == 1).to(dev)
                bx = torch.where(brep[..., None], alt_all[bi], p_all[bi])
                bx = torch.where(braw[:, None, None], z_all[bi], bx)
                logits = dec(bx, brep.float(), q_all[bi]).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y_all[bi])
                opt.zero_grad()
                loss.backward()
                opt.step()

            if val_pack is not None and not calibrate:
                dec.eval()
                with torch.no_grad():
                    vl = F.binary_cross_entropy_with_logits(
                        dec(val_pack[0], val_pack[1], val_pack[2]).squeeze(-1), val_pack[3]
                    ).item()
                if vl < best_val - 1e-4:
                    best_val, best_state, bad = vl, copy.deepcopy(dec.state_dict()), 0
                else:
                    bad += 1
                    if bad >= patience:
                        break

        if best_state is not None:
            dec.load_state_dict(best_state)
        dec.eval()
        temp = _fit_temperature_scaling(dec, *val_pack) if (calibrate and val_pack is not None) else 1.0

        # Score held-out fold with matched candidate list (half norm, half uniform) & 7-slot background
        g_sc = torch.Generator().manual_seed(seed + 500 + fit_f)
        norms = r_all[score_idx].detach().cpu().norm(dim=-1)
        half = c_eff // 2
        bg_k = max(0, min(k_max - 1, m - 1))

        sc_cands = torch.empty((score_idx.numel(), c_eff), dtype=torch.long)
        sc_deltas = torch.empty((score_idx.numel(), c_eff), dtype=torch.float32)

        with torch.no_grad():
            for local_i in range(score_idx.numel()):
                gi = int(score_idx[local_i].item())
                chosen: List[int] = [int(s) for s in torch.topk(norms[local_i], half).indices.tolist()]
                for s in torch.randperm(m, generator=g_sc).tolist():
                    if len(chosen) >= c_eff:
                        break
                    if s not in chosen:
                        chosen.append(int(s))
                sc_cands[local_i] = torch.tensor(chosen, dtype=torch.long)

                # Build batched paired-swap evaluations (c_eff with p_i, c_eff with alt_i)
                p_row = p_all[gi].unsqueeze(0).expand(c_eff, m, d)
                alt_row = alt_all[gi].unsqueeze(0).expand(c_eff, m, d)
                x_p = p_row.clone()
                mask_p = torch.zeros((c_eff, m), device=dev)

                for j, slot_j in enumerate(chosen):
                    pool = [u for u in range(m) if u != slot_j]
                    bg_perm = torch.randperm(len(pool), generator=g_sc)[:bg_k].tolist()
                    bg_slots = [pool[u] for u in bg_perm]
                    if bg_slots:
                        bt = torch.tensor(bg_slots, dtype=torch.long, device=dev)
                        x_p[j, bt] = alt_row[j, bt]
                        mask_p[j, bt] = 1.0

                x_alt = x_p.clone()
                mask_alt = mask_p.clone()
                ct = torch.tensor(chosen, dtype=torch.long, device=dev)
                rows_j = torch.arange(c_eff, device=dev)
                x_alt[rows_j, ct] = alt_row[rows_j, ct]
                mask_alt[rows_j, ct] = 1.0

                q_b = q_all[gi].expand(c_eff)
                y_b = y_all[gi].expand(c_eff)
                lp = dec(x_p, mask_p, q_b).squeeze(-1) / temp
                la = dec(x_alt, mask_alt, q_b).squeeze(-1) / temp
                loss_p = F.binary_cross_entropy_with_logits(lp, y_b, reduction="none")
                loss_a = F.binary_cross_entropy_with_logits(la, y_b, reduction="none")
                sc_deltas[local_i] = (loss_p - loss_a).detach().cpu()

        cand_out[score_idx.cpu()] = sc_cands
        delta_out[score_idx.cpu()] = sc_deltas

    return {"cand": cand_out, "delta": delta_out, "row_id": list(train_data.row_id)}


def make_pilot_block3_synthetic_bundle(
    n_train_scenes: int = 120,
    n_dev_scenes: int = 60,
    n_test_scenes: int = 60,
    num_slots: int = 32,
    dim: int = 128,
    n_distractors: int = 5,
    seed: int = 2027,
) -> Dict[str, Any]:
    """Generate a leak-free synthetic Pilot bundle mirroring `Block 3 + 5 distractor` geometry.

    Properties:
      - Scene-dependent cue slot in lát 2 (`16..31`) carries `b` in `r_cue` with moderate norm (`~4.7`).
      - `5` random distractor slots carry pure noise in `r` with `~2.7×` larger norm (`~12.7`).
      - Context hint `h` (`90% == b` on HiP, `50% == b` on LoP) and signal `c` live in `p` (unmasked context).
      - Strictly zero `scene_id` overlap across `train / dev / test`.
    """
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)

    # Fixed orthogonal signal directions (unit norm)
    q_mat, _ = torch.linalg.qr(torch.randn(dim, 3, generator=g))
    u_h, u_b, u_c = q_mat[:, 0], q_mat[:, 1], q_mat[:, 2]

    def _build_split(split_name: str, n_scenes: int, prefix: str) -> PilotSplitData:
        n_clips = 2 * n_scenes
        p_clips = 0.25 * torch.randn(n_clips, num_slots, dim, generator=g)
        # Match measured Block 3 + 5 distractor L4 residual norms (Slide 9):
        #   distractors (5) = 12.67 > background (~26) = 5.24 > cue marker (1) = 4.69
        r_clips = 0.463 * torch.randn(n_clips, num_slots, dim, generator=g)

        rows_p, rows_z, rows_r = [], [], []
        task_id, y, scene_ids, clip_ids, row_ids, preds, utils, folds = [], [], [], [], [], [], [], []

        for s_idx in range(n_scenes):
            sid = f"{prefix}_{s_idx:04d}"
            fold_v = s_idx % 2
            h_v = int(s_idx % 2)
            c_v = int((s_idx // 2) % 2)
            b_high = h_v if rng.random() < 0.90 else (1 - h_v)
            b_low = int((s_idx // 4) % 2)

            # Scene-dependent cue slot (strictly in slice 2: 16..31) & 5 disjoint distractors
            perm = rng.permutation(16)
            cue_slot = 16 + int(perm[0])
            dist_slots = [16 + int(k) for k in perm[1 : 1 + n_distractors]]
            h_slot = int(s_idx % 4)
            c_slot = 4 + int((s_idx // 2) % 4)

            for offset, (pred_name, b_v) in enumerate((("high", b_high), ("low", b_low))):
                ci = 2 * s_idx + offset
                cid = f"{sid}_{pred_name}"

                # Predictable context: hint h and independent signal c live in p
                p_clips[ci, h_slot] += 3.2 * (2.0 * h_v - 1.0) * u_h
                p_clips[ci, c_slot] += 3.4 * (2.0 * c_v - 1.0) * u_c

                # Unexpected marker b lives in r[cue_slot] with moderate norm (~4.69 < background 5.24)
                cue_noise = 0.21 * torch.randn(dim, generator=g)
                r_clips[ci, cue_slot] = cue_noise + 4.05 * (2.0 * b_v - 1.0) * u_b
                # 5 distractors carry high-norm uninformative noise (~12.67 = 2.7x cue norm)
                d_noise = torch.randn(n_distractors, dim, generator=g)
                d_noise = d_noise / d_noise.norm(dim=-1, keepdim=True).clamp(min=1e-6) * 12.67
                r_clips[ci, dist_slots] = d_noise

                z_clip = p_clips[ci] + r_clips[ci]
                for u_idx, (util_name, lbl) in enumerate((("high", b_v), ("low", c_v))):
                    rows_p.append(p_clips[ci])
                    rows_z.append(z_clip)
                    rows_r.append(r_clips[ci])
                    task_id.append(u_idx)
                    y.append(float(lbl))
                    scene_ids.append(sid)
                    clip_ids.append(cid)
                    row_ids.append(f"{sid}_{pred_name}_{util_name}")
                    preds.append(pred_name)
                    utils.append(util_name)
                    folds.append(fold_v)

        return PilotSplitData(
            split=split_name,
            p=torch.stack(rows_p, dim=0),
            z=torch.stack(rows_z, dim=0),
            r=torch.stack(rows_r, dim=0),
            task_id=torch.tensor(task_id, dtype=torch.long),
            y=torch.tensor(y, dtype=torch.float32),
            scene_id=scene_ids,
            clip_id=clip_ids,
            row_id=row_ids,
            predictability=preds,
            utility=utils,
            fold=torch.tensor(folds, dtype=torch.long),
        )

    tr = _build_split("train", n_train_scenes, "tr_scene")
    dv = _build_split("dev", n_dev_scenes, "dv_scene")
    te = _build_split("test", n_test_scenes, "te_scene")
    assert_zero_scene_overlap(tr, dv, te)
    return {"train": tr, "dev": dv, "test": te, "manifest_sha256": "synthetic_block3_5dist_v1"}
