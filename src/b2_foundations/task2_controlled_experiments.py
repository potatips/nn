"""Task 2 (Buổi 2 · Thí nghiệm có đối chứng): Controlled simulator, failure mode, alternatives, grouped splits, and stopping rules.

Implements the four core deliverables for Task 2 of Proposal B2 (ICCV 2027):
  1. Synthetic 2x2 factorial (predictability x utility) clip/slot simulator & failure case demonstration
     showing why Predictive-only and Residual-norm Top-K fail against distractors while B2 succeeds.
  2. Structured Strongest Alternatives (matched-budget controls) table per Section 4 of B2.
  3. Leakage-free Grouped Split Manifest generator (1,200 train / 300 dev / 400 test scenes,
     2 grouped train folds, stratified match/mismatch bit balance, SHA-256 checksum) + naive-split leakage demo.
  4. Stopping criteria matrix (GO / PIVOT / INCONCLUSIVE / NO-GO) explaining which results halt the project.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. Synthetic Failure Mode & 2x2 Factorial Slot Simulator
# ---------------------------------------------------------------------------


def demonstrate_single_failure_case() -> Dict[str, Any]:
    """Reproduce the Page 4 worked example (h=0, b=1, M=32, K=8) with large-norm distractors."""
    M, K = 32, 8
    h = 0
    b = 1
    cue_slot = 7
    distractor_slots = [1, 3, 5, 9, 12, 16, 21, 25, 28, 30]
    distractor_norms = {s: round(4.1 + 0.08 * idx, 2) for idx, s in enumerate(distractor_slots)}

    slots: List[Dict[str, Any]] = []
    for i in range(M):
        if i == cue_slot:
            norm = 1.20
            p_prob_p = 0.30
            p_prob_r = 0.65
            delta = math.log(p_prob_r / p_prob_p)  # BCE(0.30, 1) - BCE(0.65, 1)
            role = "target_cue"
        elif i in distractor_norms:
            norm = distractor_norms[i]
            p_prob_p = 0.30
            p_prob_r = 0.30
            delta = 0.0
            role = "distractor"
        else:
            norm = 0.25
            p_prob_p = 0.30
            p_prob_r = 0.30
            delta = 0.0
            role = "background"
        slots.append(
            {
                "slot": i,
                "role": role,
                "residual_norm": norm,
                "prob_with_p": p_prob_p,
                "prob_with_r": p_prob_r,
                "delta_i": round(delta, 6),
            }
        )

    # Residual-norm Top-K picks the K=8 slots with highest ||r_i||
    norm_topk = sorted(slots, key=lambda x: x["residual_norm"], reverse=True)[:K]
    norm_selected_ids = [s["slot"] for s in norm_topk]
    norm_has_cue = cue_slot in norm_selected_ids
    norm_pred_prob = 0.65 if norm_has_cue else 0.30
    norm_pred_bit = int(norm_pred_prob >= 0.5)

    # B2 Paired-swap allocator selects slots with positive predicted Delta_i (top-K)
    b2_candidates = sorted([s for s in slots if s["delta_i"] > 0.0], key=lambda x: x["delta_i"], reverse=True)[:K]
    b2_selected_ids = [s["slot"] for s in b2_candidates]
    b2_has_cue = cue_slot in b2_selected_ids
    b2_pred_prob = 0.65 if b2_has_cue else 0.30
    b2_pred_bit = int(b2_pred_prob >= 0.5)

    return {
        "context_hint_h": h,
        "true_marker_b": b,
        "M": M,
        "K": K,
        "cue_slot": cue_slot,
        "cue_residual_norm": 1.20,
        "max_distractor_norm": max(distractor_norms.values()),
        "exact_paired_swap_gain_delta": math.log(0.65 / 0.30),
        "predictive_only": {"prob_b1": 0.30, "pred_b": 0, "correct": False},
        "residual_norm_topk": {
            "selected_slots": norm_selected_ids,
            "contains_cue_slot": norm_has_cue,
            "prob_b1": norm_pred_prob,
            "pred_b": norm_pred_bit,
            "correct": norm_pred_bit == b,
        },
        "b2_allocator": {
            "selected_slots": b2_selected_ids,
            "contains_cue_slot": b2_has_cue,
            "prob_b1": b2_pred_prob,
            "pred_b": b2_pred_bit,
            "correct": b2_pred_bit == b,
        },
        "slots": slots,
    }


def simulate_controlled_dataset(
    scene_records: List[Dict[str, Any]],
    seed: int = 17,
    M: int = 32,
    D: int = 16,
    n_distractors: int = 10,
    distractor_norm: float = 4.5,
    cue_signal_amp: float = 1.20,
) -> Dict[str, Any]:
    """Simulate latent slot tensors (p, r, z) for a list of scene-variant-query records.

    Geometry in R^D:
      - dim 0: marker b signal. Predictive slot encodes hint h weakly (0.45*(2h-1));
               observed z encodes true marker b strongly (1.20*(2b-1)) -> residual r = z - p
               carries true b direction with moderate norm (~0.8 to ~1.7 << distractor_norm).
      - dim 1: independent signal c (queryable in low-utility). Both p and z encode c cleanly.
      - dims 4..D-1: unpredictable task-irrelevant nuisance motion on distractor slots
                     creating large ||r_distractor|| ~= distractor_norm.
    """
    rng = np.random.default_rng(seed)

    # Precompute per-scene slot layout so variants & queries of the same scene share geometry
    scene_layout: Dict[str, Dict[str, Any]] = {}
    for rec in scene_records:
        sid = rec["scene_id"]
        if sid not in scene_layout:
            perm = rng.permutation(M)
            cue_slot = int(perm[0])
            ctx_slot = int(perm[1])
            dist_slots = [int(x) for x in perm[2 : 2 + n_distractors]]
            scene_layout[sid] = {
                "cue_slot": cue_slot,
                "ctx_slot": ctx_slot,
                "dist_slots": dist_slots,
            }

    N = len(scene_records)
    p = rng.normal(0.0, 0.04, size=(N, M, D)).astype(np.float32)
    z = p + rng.normal(0.0, 0.04, size=(N, M, D)).astype(np.float32)

    task_id = np.zeros(N, dtype=np.int64)
    y = np.zeros(N, dtype=np.float32)
    cue_slots = np.zeros(N, dtype=np.int64)
    ctx_slots = np.zeros(N, dtype=np.int64)
    distractor_masks = np.zeros((N, M), dtype=bool)

    for idx, rec in enumerate(scene_records):
        layout = scene_layout[rec["scene_id"]]
        c_slot = layout["cue_slot"]
        x_slot = layout["ctx_slot"]
        d_slots = layout["dist_slots"]

        cue_slots[idx] = c_slot
        ctx_slots[idx] = x_slot
        distractor_masks[idx, d_slots] = True

        h_sign = 1.0 if rec["h"] == 1 else -1.0
        b_sign = 1.0 if rec["b"] == 1 else -1.0
        c_sign = 1.0 if rec["c"] == 1 else -1.0

        # Predictive branch sees object presence at cue_slot (dim 2) + context hint h (dim 0), never b
        p[idx, c_slot, 0] = 1.6 * h_sign + float(rng.normal(0.0, 0.04))
        p[idx, c_slot, 2] = 1.2
        # Observed branch sees true marker b strongly -> r = z - p keeps dim 2 > 0 (1.4) with norm <= ~4.81
        z[idx, c_slot, 0] = 3.0 * b_sign + float(rng.normal(0.0, 0.04))
        z[idx, c_slot, 2] = 2.6

        # Independent context signal c visible in both branches (dim 1 + presence tag dim 3)
        p[idx, x_slot, 1] = 1.6 * c_sign + float(rng.normal(0.0, 0.04))
        p[idx, x_slot, 3] = 1.8
        z[idx, x_slot, 1] = 1.6 * c_sign + float(rng.normal(0.0, 0.04))
        z[idx, x_slot, 3] = 1.8

        # Large-norm unpredictable nuisance residuals on distractor slots (dims 4:)
        for ds in d_slots:
            vec = rng.normal(0.0, 1.0, size=(D - 4,))
            vec = vec / (np.linalg.norm(vec) + 1e-8) * (distractor_norm + 2.5)
            z[idx, ds, 4:] = p[idx, ds, 4:] + vec.astype(np.float32)

        is_high_util = rec["utility"] == "high"
        task_id[idx] = 0 if is_high_util else 1
        y[idx] = float(rec["b"] if is_high_util else rec["c"])

    r = z - p
    return {
        "p": p,
        "r": r,
        "z": z,
        "task_id": task_id,
        "y": y,
        "cue_slot": cue_slots,
        "ctx_slot": ctx_slots,
        "distractor_mask": distractor_masks,
        "records": scene_records,
    }


class _ToyPermutationDecoder(nn.Module):
    """Lightweight task-conditioned cross-attention slot decoder for fast CPU experiments."""

    def __init__(self, d_in: int = 16, hidden: int = 32, num_tasks: int = 2):
        super().__init__()
        self.type_emb = nn.Embedding(2, d_in)
        self.task_query = nn.Embedding(num_tasks, hidden)
        self.key_proj = nn.Linear(d_in, hidden)
        self.val_proj = nn.Linear(d_in, hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, slot_vecs: torch.Tensor, slot_type: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        x = slot_vecs + self.type_emb(slot_type.long())
        k = self.key_proj(x)
        v = self.val_proj(x)
        q = self.task_query(task_id)
        attn_logits = torch.einsum("bmd,bd->bm", k, q) / math.sqrt(k.shape[-1])
        weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled = (weights * v).sum(dim=1)
        return self.head(torch.cat([pooled, q], dim=-1)).squeeze(-1)


class _ToyAllocatorMLP(nn.Module):
    """Shared MLP scoring each slot's swap utility from [p_i, r_i, e_q]."""

    def __init__(self, d_in: int = 16, task_emb_dim: int = 8, hidden: int = 32, num_tasks: int = 2):
        super().__init__()
        self.task_emb = nn.Embedding(num_tasks, task_emb_dim)
        self.net = nn.Sequential(
            nn.Linear(2 * d_in + task_emb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, p: torch.Tensor, r: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        B, M, _ = p.shape
        q = self.task_emb(task_id).unsqueeze(1).expand(B, M, -1)
        return self.net(torch.cat([p, r, q], dim=-1)).squeeze(-1)


def _balanced_accuracy_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    tpr = float(np.mean(y_pred[pos] == 1)) if pos.any() else 0.0
    tnr = float(np.mean(y_pred[neg] == 0)) if neg.any() else 0.0
    return 50.0 * (tpr + tnr)


def _build_mixed_inputs(
    p_t: torch.Tensor, r_t: torch.Tensor, z_t: torch.Tensor, s_t: torch.Tensor, use_raw_z: bool = False
) -> torch.Tensor:
    if use_raw_z:
        return torch.where(s_t.unsqueeze(-1).bool(), z_t, p_t)
    return torch.where(s_t.unsqueeze(-1).bool(), r_t, p_t)


def _train_decoder_cpu(
    p: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
    mask_fn,
    task_id: np.ndarray,
    y: np.ndarray,
    epochs: int = 50,
    lr: float = 8e-3,
    seed: int = 17,
    use_raw_z: bool = False,
) -> _ToyPermutationDecoder:
    torch.manual_seed(seed)
    N, M, D = p.shape
    model = _ToyPermutationDecoder(d_in=D, hidden=32, num_tasks=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss()

    p_t = torch.from_numpy(p)
    r_t = torch.from_numpy(r)
    z_t = torch.from_numpy(z)
    tid_t = torch.from_numpy(task_id)
    y_t = torch.from_numpy(y)
    s_t = mask_fn(p_t, r_t, tid_t)
    x_t = _build_mixed_inputs(p_t, r_t, z_t, s_t, use_raw_z=use_raw_z)

    batch_size = min(128, N)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(x_t[idx], s_t[idx], tid_t[idx])
            loss = bce(logits, y_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


def run_synthetic_4cell_experiment(
    n_train: int = 240,
    n_dev: int = 80,
    n_test: int = 240,
    K: int = 8,
    seed: int = 17,
) -> Dict[str, Any]:
    """Train & evaluate Predictive-only, Random Top-K, Residual-norm Top-K, B2, and Raw-only on CPU."""
    manifest = generate_grouped_split_manifest(
        n_train=n_train, n_dev=n_dev, n_test=n_test, seed=seed
    )
    train_rows = [row for row in manifest["rows"] if row["split"] == "train"]
    test_rows = [row for row in manifest["rows"] if row["split"] == "test"]

    train_sim = simulate_controlled_dataset(train_rows, seed=seed, M=32, D=16)
    test_sim = simulate_controlled_dataset(test_rows, seed=seed + 1000, M=32, D=16)

    p_tr, r_tr, z_tr, tid_tr, y_tr = (
        train_sim["p"],
        train_sim["r"],
        train_sim["z"],
        train_sim["task_id"],
        train_sim["y"],
    )
    p_te, r_te, z_te, tid_te, y_te = (
        test_sim["p"],
        test_sim["r"],
        test_sim["z"],
        test_sim["task_id"],
        test_sim["y"],
    )
    N_tr, M, D = p_tr.shape

    rng_mask = torch.Generator().manual_seed(seed)

    def mask_pred_only(p_t, r_t, t_t):
        return torch.zeros(p_t.shape[:2], dtype=torch.float32)

    def mask_raw_only(p_t, r_t, t_t):
        return torch.ones(p_t.shape[:2], dtype=torch.float32)

    def mask_random_topk(p_t, r_t, t_t):
        scores = torch.rand(p_t.shape[:2], generator=rng_mask)
        _, idx = torch.topk(scores, k=K, dim=-1)
        m = torch.zeros_like(scores)
        m.scatter_(1, idx, 1.0)
        return m

    def mask_norm_topk(p_t, r_t, t_t):
        norms = r_t.norm(dim=-1)
        _, idx = torch.topk(norms, k=K, dim=-1)
        m = torch.zeros_like(norms)
        m.scatter_(1, idx, 1.0)
        return m

    # 1) 2-fold out-of-fold reference decoders (trained on random legal replacements) to compute Delta_i
    fold_arr = np.array([row["fold"] for row in train_rows])
    ref_decoders: Dict[int, _ToyPermutationDecoder] = {}
    for train_fold in (0, 1):
        fit_idx = fold_arr == train_fold
        ref_decoders[train_fold] = _train_decoder_cpu(
            p_tr[fit_idx],
            r_tr[fit_idx],
            z_tr[fit_idx],
            mask_random_topk,
            tid_tr[fit_idx],
            y_tr[fit_idx],
            epochs=50,
            lr=8e-3,
            seed=seed + train_fold,
        )

    # 2) Compute out-of-fold paired swap targets Delta_i on 8 sampled candidate slots per clip/query
    delta_targets = np.zeros((N_tr, M), dtype=np.float32)
    sampled_mask = np.zeros((N_tr, M), dtype=bool)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    rng_cand = np.random.default_rng(seed + 55)
    with torch.no_grad():
        for eval_fold in (0, 1):
            ref = ref_decoders[1 - eval_fold]
            eval_idx = np.where(fold_arr == eval_fold)[0]
            p_f = torch.from_numpy(p_tr[eval_idx])
            r_f = torch.from_numpy(r_tr[eval_idx])
            t_f = torch.from_numpy(tid_tr[eval_idx])
            y_f = torch.from_numpy(y_tr[eval_idx])

            for local_i in range(len(eval_idx)):
                # Follow B2 Section 2.2: 4 norm-ranked + 4 uniform random (deduplicated + filled with uniform)
                norms_i = r_f[local_i].norm(dim=-1)
                top_norm_cands = torch.topk(norms_i, k=4).indices.tolist()
                uniform_pool = [int(x) for x in rng_cand.permutation(M) if int(x) not in top_norm_cands]
                cands = (top_norm_cands + uniform_pool)[:8]
                bg_mask = torch.zeros(M, dtype=torch.float32)
                for cand in cands:
                    m_before = bg_mask.clone()
                    m_after = bg_mask.clone()
                    m_after[cand] = 1.0
                    x_before = torch.where(m_before.unsqueeze(-1).bool(), r_f[local_i], p_f[local_i]).unsqueeze(0)
                    x_after = torch.where(m_after.unsqueeze(-1).bool(), r_f[local_i], p_f[local_i]).unsqueeze(0)
                    l_before = ref(x_before, m_before.unsqueeze(0), t_f[local_i : local_i + 1])
                    l_after = ref(x_after, m_after.unsqueeze(0), t_f[local_i : local_i + 1])
                    bce_b = bce_none(l_before, y_f[local_i : local_i + 1]).item()
                    bce_a = bce_none(l_after, y_f[local_i : local_i + 1]).item()
                    delta_targets[eval_idx[local_i], cand] = bce_b - bce_a
                    sampled_mask[eval_idx[local_i], cand] = True

    # 3) Fit B2 Allocator using Huber loss ONLY on the sampled candidate slots
    torch.manual_seed(seed)
    allocator = _ToyAllocatorMLP(d_in=D, task_emb_dim=8, hidden=32, num_tasks=2)
    alloc_opt = torch.optim.AdamW(allocator.parameters(), lr=1e-2, weight_decay=1e-2)
    huber = nn.HuberLoss(delta=0.5, reduction="none")
    p_tr_t = torch.from_numpy(p_tr)
    r_tr_t = torch.from_numpy(r_tr)
    tid_tr_t = torch.from_numpy(tid_tr)
    d_tr_t = torch.from_numpy(delta_targets)
    samp_t = torch.from_numpy(sampled_mask)

    for _ in range(260):
        alloc_opt.zero_grad()
        pred_d = allocator(p_tr_t, r_tr_t, tid_tr_t)
        loss = (huber(pred_d, d_tr_t) * samp_t).sum() / samp_t.sum().clamp(min=1)
        loss.backward()
        alloc_opt.step()
    allocator.eval()

    def mask_b2(p_t, r_t, t_t):
        with torch.no_grad():
            scores = allocator(p_t, r_t, t_t)
            top_vals, top_idx = torch.topk(scores, k=K, dim=-1)
            m = torch.zeros_like(scores)
            # Only swap slots with clearly positive predicted gain (avoid swapping on ~0 noise)
            m.scatter_(1, top_idx, (top_vals > 0.05).to(scores.dtype))
            return m

    # 4) Train final decoder per policy & evaluate across all 4 cells on held-out test set
    policies = {
        "predictive_only": (mask_pred_only, False),
        "random_topk": (mask_random_topk, False),
        "residual_norm_topk": (mask_norm_topk, False),
        "b2_paired_swap": (mask_b2, False),
        "raw_only": (mask_raw_only, True),
    }

    p_te_t = torch.from_numpy(p_te)
    r_te_t = torch.from_numpy(r_te)
    z_te_t = torch.from_numpy(z_te)
    tid_te_t = torch.from_numpy(tid_te)

    cell_indices = {
        (pred, util): np.array(
            [i for i, row in enumerate(test_rows) if row["predictability"] == pred and row["utility"] == util]
        )
        for pred in ("high", "low")
        for util in ("high", "low")
    }

    results: Dict[str, Any] = {}
    for name, (m_fn, use_raw_z) in policies.items():
        dec = _train_decoder_cpu(
            p_tr, r_tr, z_tr, m_fn, tid_tr, y_tr, epochs=50, lr=8e-3, seed=seed + 7, use_raw_z=use_raw_z
        )
        with torch.no_grad():
            m_te = m_fn(p_te_t, r_te_t, tid_te_t)
            x_te = _build_mixed_inputs(p_te_t, r_te_t, z_te_t, m_te, use_raw_z=use_raw_z)
            logits_te = dec(x_te, m_te, tid_te_t).numpy()
            preds_te = (logits_te >= 0.0).astype(np.float32)

        # Compute cue recall on low-pred high-util cell (overall and unexpected-cue b != h stratum)
        lphu_idx = cell_indices[("low", "high")]
        lphu_mismatch_idx = [i for i in lphu_idx if test_rows[i]["b"] != test_rows[i]["h"]]
        m_np = m_te.numpy()
        cue_hit_rate = float(np.mean([m_np[i, test_sim["cue_slot"][i]] > 0.5 for i in lphu_idx]))
        cue_hit_rate_mismatch = (
            float(np.mean([m_np[i, test_sim["cue_slot"][i]] > 0.5 for i in lphu_mismatch_idx]))
            if lphu_mismatch_idx
            else 0.0
        )
        avg_selected = float(m_np[lphu_idx].sum(axis=1).mean())

        cells = {}
        for (pred, util), idxs in cell_indices.items():
            cells[f"{pred}_{util}"] = round(_balanced_accuracy_np(y_te[idxs], preds_te[idxs]), 2)

        results[name] = {
            "cells": cells,
            "cue_slot_hit_rate_low_high": round(cue_hit_rate * 100.0, 2),
            "cue_slot_hit_rate_low_high_mismatch": round(cue_hit_rate_mismatch * 100.0, 2),
            "avg_selected_slots": round(avg_selected, 2),
        }

    pred_gap = results["predictive_only"]["cells"]["high_high"] - results["predictive_only"]["cells"]["low_high"]
    b2_recovery = (
        100.0 * (results["b2_paired_swap"]["cells"]["low_high"] - results["predictive_only"]["cells"]["low_high"]) / pred_gap
        if pred_gap > 0
        else 0.0
    )

    return {
        "n_train_scenes": n_train,
        "n_test_scenes": n_test,
        "K": K,
        "results": results,
        "predictive_gap_G": round(pred_gap, 2),
        "b2_gap_recovery_pct": round(b2_recovery, 2),
    }


# ---------------------------------------------------------------------------
# 2. Strongest Alternatives Table (Proposal B2 Section 4)
# ---------------------------------------------------------------------------


def get_strongest_alternatives_table() -> List[Dict[str, str]]:
    """Return structured comparison of all mandatory baselines and decisive controls in B2."""
    return [
        {
            "method": "Predictive-only",
            "budget": "M=32 slots, 128-d (100% p)",
            "supervision": "BCE on task label y",
            "purpose": "Establishes predictive gap G = BA(high) - BA(low) on high-utility cell.",
            "decision_if_ties_b2": "NO-GO if G < 5 pts (task needs no residual).",
        },
        {
            "method": "Raw-only",
            "budget": "M=32 slots, 128-d (100% z)",
            "supervision": "BCE on task label y (1 pass)",
            "purpose": "Full-observed upper reference at same slot count & bottleneck dim.",
            "decision_if_ties_b2": "Expected to be strong ceiling; B2 aims to retain predictive efficiency while closing gap.",
        },
        {
            "method": "Fixed Top-K",
            "budget": "M=32, <=K=8 slots fixed coords",
            "supervision": "BCE on task label y",
            "purpose": "Verifies cue location varies meaningfully; prevents spatial shortcut.",
            "decision_if_ties_b2": "Renderer/mask failed spatial variation check -> fix data.",
        },
        {
            "method": "Random Top-K",
            "budget": "M=32, K=8 random slots",
            "supervision": "BCE on task label y",
            "purpose": "Reference decoder policy & chance selection baseline.",
            "decision_if_ties_b2": "NO-GO if learned selection brings zero benefit over random.",
        },
        {
            "method": "Residual-norm Top-K",
            "budget": "M=32, K=8 largest ||r_i||",
            "supervision": "Unsupervised error norm + BCE decoder",
            "purpose": "Tests core hypothesis: high prediction error != task utility (distractor failure).",
            "decision_if_ties_b2": "NO-GO: task-agnostic error norm suffices; task-conditioned allocator unnecessary.",
        },
        {
            "method": "Learned raw replacement",
            "budget": "M=32, K=8 slots swapping p_i -> z_i",
            "supervision": "Paired Delta^raw_i (same capacity/budget)",
            "purpose": "Tests whether r_i = z_i - p_i beats directly replacing p_i with raw z_i.",
            "decision_if_ties_b2": "PIVOT: keep paired-swap allocator, swap target is raw z_i rather than residual r_i.",
        },
        {
            "method": "Learned bottleneck",
            "budget": "M=32 tokens projected from [p, z]",
            "supervision": "End-to-end BCE (no paired swap)",
            "purpose": "Tests whether generic residual-aware compression matches B2's slot allocation.",
            "decision_if_ties_b2": "PIVOT to diagnostic: generic compression catches up with B2.",
        },
        {
            "method": "Task-only residual selector",
            "budget": "Same 272->128->1 MLP, <=K=8",
            "supervision": "End-to-end BCE via straight-through top-K",
            "purpose": "DECISIVE CONTROL: isolates value of paired intervention Delta_i vs end-to-end BCE.",
            "decision_if_ties_b2": "PIVOT: narrow claim to learned residual allocation without paired-swap supervision.",
        },
        {
            "method": "Oracle swap (dev only)",
            "budget": "Greedy true-label Delta on dev",
            "supervision": "Uses ground-truth label y (upper bound)",
            "purpose": "Measures theoretical headroom of slot swapping on reference decoder.",
            "decision_if_ties_b2": "NO-GO if oracle headroom disappears after sanity checks.",
        },
        {
            "method": "Payload audit (Bitmap-only / Permuted / Exact-K)",
            "budget": "Same slot-type mask s, zero or permuted r",
            "supervision": "Audits channel leakage",
            "purpose": "Proves gains come from residual vector content, not slot-type bitmap side-channel.",
            "decision_if_ties_b2": "MUST audit & retrain with hidden type bit before any claim.",
        },
    ]


# ---------------------------------------------------------------------------
# 3. Grouped Split Manifest Generator & Anti-Leakage Validator
# ---------------------------------------------------------------------------


def _build_stratified_blocks(n_scenes: int, rng: random.Random) -> List[Tuple[int, int, int, int]]:
    """Create stratified (h, b_high, b_low, c) tuples in blocks of 20 scenes.

    Guarantees:
      - high_pred: exact 90% match (18/20), 50/50 bit balance in match & mismatch strata.
      - low_pred: exact 50% match (10/20), independent b_low vs h -> 50% Bayes accuracy from h.
      - c: exact 50/50 balance, orthogonal to h across the block.
    """
    if n_scenes % 20 != 0:
        raise ValueError(f"n_scenes must be divisible by 20 for exact 90%/50% stratification, got {n_scenes}")
    tuples: List[Tuple[int, int, int, int]] = []
    n_blocks = n_scenes // 20
    for _ in range(n_blocks):
        # 20 items: (h, b_high) has 9x(0,0), 9x(1,1), 1x(0,1), 1x(1,0)
        h_vals = [0] * 10 + [1] * 10
        b_high_vals = [0] * 9 + [1] + [1] * 9 + [0]
        # Inside h=0 (10 items): 5x0, 5x1 for b_low; inside h=1 (10 items): 5x0, 5x1
        b_low_h0 = [0] * 5 + [1] * 5
        b_low_h1 = [0] * 5 + [1] * 5
        rng.shuffle(b_low_h0)
        rng.shuffle(b_low_h1)
        b_low_vals = b_low_h0 + b_low_h1

        c_h0 = [0] * 5 + [1] * 5
        c_h1 = [0] * 5 + [1] * 5
        rng.shuffle(c_h0)
        rng.shuffle(c_h1)
        c_vals = c_h0 + c_h1

        block = list(zip(h_vals, b_high_vals, b_low_vals, c_vals))
        rng.shuffle(block)
        tuples.extend(block)
    return tuples


def generate_grouped_split_manifest(
    n_train: int = 1200,
    n_dev: int = 300,
    n_test: int = 400,
    seed: int = 2027,
) -> Dict[str, Any]:
    """Generate frozen scene-grouped manifest with 2 grouped train folds and stratified bit balance."""
    rng = random.Random(seed)
    total_scenes = n_train + n_dev + n_test
    scene_ids = [f"scene_{i:04d}" for i in range(total_scenes)]
    rng.shuffle(scene_ids)

    train_ids = scene_ids[:n_train]
    dev_ids = scene_ids[n_train : n_train + n_dev]
    test_ids = scene_ids[n_train + n_dev :]

    half_train = n_train // 2
    fold0_ids = train_ids[:half_train]
    fold1_ids = train_ids[half_train:]

    split_specs = [
        ("train", 0, fold0_ids),
        ("train", 1, fold1_ids),
        ("dev", -1, dev_ids),
        ("test", -1, test_ids),
    ]

    scenes: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    unique_pixel_keys = set()

    for split_name, fold_id, id_list in split_specs:
        strata = _build_stratified_blocks(len(id_list), rng)
        for sid, (h, b_high, b_low, c) in zip(id_list, strata):
            # Deterministic scene-level nuisance seed / cue coordinate for audit traceability
            cue_row = rng.randint(1, 14)
            cue_col = rng.randint(1, 14)
            scenes.append(
                {
                    "scene_id": sid,
                    "split": split_name,
                    "fold": fold_id,
                    "h": h,
                    "b_high": b_high,
                    "b_low": b_low,
                    "c": c,
                    "cue_patch_local": [cue_row, cue_col],
                }
            )
            for pred, b_val in (("high", b_high), ("low", b_low)):
                pixel_cache_key = f"{sid}_h{h}_b{b_val}_c{c}"
                unique_pixel_keys.add(pixel_cache_key)
                clip_id = f"{sid}_{pred}"
                for util in ("high", "low"):
                    rows.append(
                        {
                            "row_id": f"{clip_id}_{util}",
                            "clip_id": clip_id,
                            "pixel_cache_key": pixel_cache_key,
                            "scene_id": sid,
                            "split": split_name,
                            "fold": fold_id,
                            "predictability": pred,
                            "utility": util,
                            "h": h,
                            "b": b_val,
                            "c": c,
                            "label": b_val if util == "high" else c,
                        }
                    )

    payload_for_hash = json.dumps({"scenes": scenes, "rows": rows}, sort_keys=True, separators=(",", ":"))
    sha256_digest = hashlib.sha256(payload_for_hash.encode("utf-8")).hexdigest()

    return {
        "schema_version": "b2_grouped_split_v1",
        "seed": seed,
        "counts": {
            "train_scenes": n_train,
            "train_fold0_scenes": len(fold0_ids),
            "train_fold1_scenes": len(fold1_ids),
            "dev_scenes": n_dev,
            "test_scenes": n_test,
            "total_scenes": total_scenes,
            "total_clip_variants": total_scenes * 2,
            "unique_rendered_clips_dedup": len(unique_pixel_keys),
            "total_clip_query_rows": len(rows),
        },
        "model_visible_fields": ["clip_features_p_r_z", "task_id"],
        "excluded_audit_only_fields": ["scene_id", "predictability", "utility", "h", "b", "c", "cue_patch_local"],
        "sha256": sha256_digest,
        "scenes": scenes,
        "rows": rows,
    }


def validate_grouped_split_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Run strict anti-leakage and statistical balance checks on a grouped split manifest."""
    rows = manifest["rows"]
    scenes = manifest["scenes"]

    by_split_scenes: Dict[str, set] = {"train": set(), "dev": set(), "test": set()}
    train_folds: Dict[int, set] = {0: set(), 1: set()}
    scene_to_splits: Dict[str, set] = {}
    scene_row_counts: Dict[str, int] = {}

    for s in scenes:
        by_split_scenes[s["split"]].add(s["scene_id"])
        if s["split"] == "train":
            train_folds[s["fold"]].add(s["scene_id"])

    for r in rows:
        sid = r["scene_id"]
        scene_to_splits.setdefault(sid, set()).add(r["split"])
        scene_row_counts[sid] = scene_row_counts.get(sid, 0) + 1

    overlap_train_dev = len(by_split_scenes["train"] & by_split_scenes["dev"])
    overlap_train_test = len(by_split_scenes["train"] & by_split_scenes["test"])
    overlap_dev_test = len(by_split_scenes["dev"] & by_split_scenes["test"])
    overlap_folds = len(train_folds[0] & train_folds[1])

    if overlap_train_dev or overlap_train_test or overlap_dev_test:
        raise AssertionError("Scene leakage detected across train/dev/test splits!")
    if overlap_folds:
        raise AssertionError("Scene leakage detected between train fold 0 and fold 1!")
    if any(len(sp) != 1 for sp in scene_to_splits.values()):
        raise AssertionError("A scene_id appears in multiple splits!")
    if any(cnt != 4 for cnt in scene_row_counts.values()):
        raise AssertionError("Every scene_id must have exactly 4 (predictability x utility) rows!")

    # Check predictability & bit balance per split
    split_stats: Dict[str, Dict[str, float]] = {}
    for sp in ("train", "dev", "test"):
        sp_scenes = [s for s in scenes if s["split"] == sp]
        high_match = sum(1 for s in sp_scenes if s["b_high"] == s["h"]) / len(sp_scenes)
        low_match = sum(1 for s in sp_scenes if s["b_low"] == s["h"]) / len(sp_scenes)
        b_high_rate = sum(s["b_high"] for s in sp_scenes) / len(sp_scenes)
        b_low_rate = sum(s["b_low"] for s in sp_scenes) / len(sp_scenes)
        c_rate = sum(s["c"] for s in sp_scenes) / len(sp_scenes)

        if not math.isclose(high_match, 0.90, abs_tol=1e-9):
            raise AssertionError(f"Split {sp} high_pred match rate {high_match} != 0.90")
        if not math.isclose(low_match, 0.50, abs_tol=1e-9):
            raise AssertionError(f"Split {sp} low_pred match rate {low_match} != 0.50")
        if not math.isclose(b_high_rate, 0.50, abs_tol=1e-9) or not math.isclose(b_low_rate, 0.50, abs_tol=1e-9):
            raise AssertionError(f"Split {sp} marker bit imbalance!")

        split_stats[sp] = {
            "n_scenes": len(sp_scenes),
            "high_pred_match_rate": high_match,
            "low_pred_match_rate": low_match,
            "b_high_positive_rate": b_high_rate,
            "b_low_positive_rate": b_low_rate,
            "c_positive_rate": c_rate,
        }

    # Verify excluded metadata fields are separated from model inputs
    overlap_fields = set(manifest["model_visible_fields"]) & set(manifest["excluded_audit_only_fields"])
    if overlap_fields:
        raise AssertionError(f"Audit-only metadata leaked into model inputs: {overlap_fields}")

    return {
        "valid": True,
        "cross_split_scene_overlap": 0,
        "train_fold_scene_overlap": 0,
        "split_stats": split_stats,
        "sha256": manifest["sha256"],
    }


def demonstrate_naive_split_leakage(manifest: Dict[str, Any], seed: int = 2027) -> Dict[str, Any]:
    """Quantify scene leakage when splitting naively by clip/query row instead of scene_id."""
    rows = list(manifest["rows"])
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_total = len(rows)
    n_tr = int(n_total * (manifest["counts"]["train_scenes"] / manifest["counts"]["total_scenes"]))
    n_dev = int(n_total * (manifest["counts"]["dev_scenes"] / manifest["counts"]["total_scenes"]))

    naive_train_scenes = {r["scene_id"] for r in rows[:n_tr]}
    naive_dev_scenes = {r["scene_id"] for r in rows[n_tr : n_tr + n_dev]}
    naive_test_scenes = {r["scene_id"] for r in rows[n_tr + n_dev :]}

    dev_leaked = len(naive_dev_scenes & naive_train_scenes)
    test_leaked = len(naive_test_scenes & naive_train_scenes)
    return {
        "naive_dev_scenes": len(naive_dev_scenes),
        "naive_dev_leaked_to_train": dev_leaked,
        "naive_dev_leak_pct": round(100.0 * dev_leaked / len(naive_dev_scenes), 2),
        "naive_test_scenes": len(naive_test_scenes),
        "naive_test_leaked_to_train": test_leaked,
        "naive_test_leak_pct": round(100.0 * test_leaked / len(naive_test_scenes), 2),
    }


def save_grouped_split_manifest(manifest: Dict[str, Any], output_path: Path) -> Path:
    """Write frozen grouped split manifest JSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# 4. Stopping Criteria Matrix (GO / PIVOT / INCONCLUSIVE / NO-GO)
# ---------------------------------------------------------------------------


def get_stopping_criteria_matrix() -> List[Dict[str, str]]:
    """Return concrete quantitative triggers explaining when the team must stop or pivot B2."""
    return [
        {
            "verdict": "NO-GO (Dừng đề tài B2)",
            "condition": "Predictive gap G < 5 điểm ở một trong hai seed hoặc biến mất sau khi sửa mask/cue.",
            "interpretation": "Predictive-only đã giải quyết được bài toán (hoặc mask bị rò rỉ pixel cue); không có vấn đề cần residual.",
            "action": "Kiểm tra cue-flip & mask bounds 1 lần. Nếu G vẫn < 5 hoặc oracle headroom ≈ 0 -> DỪNG pilot B2, không mở rộng.",
        },
        {
            "verdict": "NO-GO (Thất bại sanity check)",
            "condition": "Full-observed probe < 80% BA ở low predictability, hoặc masked prediction thay đổi khi flip cue trong mask.",
            "interpretation": "Backbone/renderer không đọc được marker ngay cả khi thấy đủ clip, hoặc mask để lọt tín hiệu.",
            "action": "DỪNG toàn bộ benchmark trước khi tốn GPU train allocator/decoder.",
        },
        {
            "verdict": "NO-GO (Lệch phân bố / rò rỉ kênh phụ)",
            "condition": "Bitmap-only (zero payload) đạt gần bằng B2, hoặc permuted residual payload không làm giảm hiệu năng.",
            "interpretation": "Allocator đang giấu đáp án vào mẫu bit 0/1 của slot-type mask chứ không truyền nội dung vector residual.",
            "action": "Ẩn type bit, chạy audit mask-pattern-only decoder; nếu gain chỉ đến từ bitmap -> KHÔNG được claim B2.",
        },
        {
            "verdict": "PIVOT (Thu hẹp hoặc đổi hướng)",
            "condition": "G >= 5 nhưng Task-only selector / Learned raw / Learned bottleneck ngang hoặc thắng B2 (margin < 1 điểm).",
            "interpretation": "Lỗ hổng predictive có thật, nhưng cơ chế riêng của B2 (paired swap Delta hoặc residual r) chưa vượt trội.",
            "action": "Thu hẹp claim về 'learned allocation' (nếu task-only ngang B2) hoặc chuyển pilot thành bài diagnostic.",
        },
        {
            "verdict": "INCONCLUSIVE (Chưa đủ bằng chứng)",
            "condition": "Điểm trung bình có vẻ tốt nhưng khoảng tin cậy 95% ghép cặp (pooled CI) cắt qua 0.",
            "interpretation": "Phương sai giữa scene quá lớn hoặc chưa phân biệt được các phương pháp ở quy mô thử nghiệm.",
            "action": "Không kết luận GO; tăng số scene từ sàn 800/200/300 lên 1200/300/400 hoặc kiểm tra tính ổn định seed.",
        },
        {
            "verdict": "GO (Đi tiếp TAP-Vid & ICCV)",
            "condition": "Cả 2 seed (17, 43) có G >= 5, recovery >= 30%, B2 hơn strongest control >= 1 điểm, pooled 95% CI > 0, low-util drop <= 1 điểm, payload audit sạch.",
            "interpretation": "Mọi giả thuyết cốt lõi của B2 đều được xác nhận ở cùng byte budget 8,196 bytes/clip.",
            "action": "Chuyển sang P5: TAP-Vid-DAVIS, native V-JEPA predictor, backbone thứ hai và viết paper.",
        },
    ]


if __name__ == "__main__":
    fc = demonstrate_single_failure_case()
    print(
        f"Page 4 Failure Case -> cue_slot={fc['cue_slot']} (norm={fc['cue_residual_norm']} < max_distractor={fc['max_distractor_norm']}), "
        f"Delta={fc['exact_paired_swap_gain_delta']:.4f}"
    )
    print(f"  Residual-norm Top-K correct={fc['residual_norm_topk']['correct']} (contains cue={fc['residual_norm_topk']['contains_cue_slot']})")
    print(f"  B2 Allocator        correct={fc['b2_allocator']['correct']} (contains cue={fc['b2_allocator']['contains_cue_slot']})")

    manifest = generate_grouped_split_manifest()
    val = validate_grouped_split_manifest(manifest)
    leak = demonstrate_naive_split_leakage(manifest)
    print(f"Manifest valid={val['valid']} | counts={manifest['counts']} | sha256={manifest['sha256'][:16]}...")
    print(f"Naive split leakage -> test leak={leak['naive_test_leak_pct']}% ({leak['naive_test_leaked_to_train']}/{leak['naive_test_scenes']})")
    exp = run_synthetic_4cell_experiment()
    print("4-cell synthetic experiment:", json.dumps(exp, indent=2))
