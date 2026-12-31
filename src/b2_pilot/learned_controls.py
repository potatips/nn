"""Task 18 (Ngày 8–10 · Learned Controls cùng budget 8,196 bytes/clip) & All 9 B2 Pilot Methods.

All 9 methods share a unified `fit()` / `predict(audit_mode=...)` interface and reuse
`SlotAllocator`, `B2TaskDecoder`, `select_slots`, and `compute_byte_budget` from
`b2_foundations.task1_toy_pipeline`:

  1. `Predictive-only`     — Reference lower bound (all `p_i`, 0 residual slots)
  2. `Fixed Top-K`         — Deterministic fixed slot subset
  3. `Random Top-K`        — Random slot subset per row
  4. `Residual-norm Top-K` — ApET-like heuristic selecting largest `||r_i||_2`
  5. `Learned raw repl.`   — ID 18 control: `SlotAllocator` trained on `Δ_raw` (`p → z`)
  6. `Learned bottleneck`  — ID 18 control: per-slot `MLP([p, z, e_q]) → 128-d` (`8,192 B ≤ 8,196 B`)
  7. `Task-only selector`  — ID 18 decisive control: `SlotAllocator` + `B2TaskDecoder` end-to-end BCE (no `Δ_i`)
  8. `B2 Paired-Swap`      — Proposed method: `SlotAllocator` trained on `Δ_res` (`p → r`) + `B2TaskDecoder`
  9. `Raw-only (all z)`    — Reference upper bound (all `z_i` at same 128-d bottleneck)
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b2_foundations.task1_toy_pipeline import (
    B2TaskDecoder,
    SlotAllocator,
    compute_byte_budget,
    select_slots,
)
from b2_foundations.task3_metrics_and_bootstrap import _ba_fast
from b2_pilot.io_contracts import PilotSplitData


ALL_METHOD_NAMES: Tuple[str, ...] = (
    "Predictive-only",
    "Fixed Top-K",
    "Random Top-K",
    "Residual-norm Top-K",
    "Learned raw repl.",
    "Learned bottleneck",
    "Task-only selector",
    "B2 Paired-Swap",
    "Raw-only (all z)",
)

MATCHED_CONTROL_NAMES: Tuple[str, ...] = (
    "Fixed Top-K",
    "Random Top-K",
    "Residual-norm Top-K",
    "Learned raw repl.",
    "Learned bottleneck",
    "Task-only selector",
)

STRICT_BYTE_BUDGET: int = compute_byte_budget(M=32, D=128, dtype_bytes=2)["total_bytes_per_clip"]
assert STRICT_BYTE_BUDGET == 8196


def resolve_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


@dataclass(frozen=True)
class PilotTrainConfig:
    """Locked training recipe aligned with Proposal B2 page 5."""

    num_slots: int = 32
    k_max: int = 8
    dim: int = 128
    task_emb_dim: int = 16
    allocator_hidden: int = 128
    decoder_heads: int = 4
    decoder_ffn: int = 256
    decoder_layers: int = 2
    num_tasks: int = 2
    batch_size: int = 64
    decoder_lr: float = 3e-4
    allocator_lr: float = 1e-3
    weight_decay: float = 1e-2
    max_epochs: int = 30
    patience: int = 5
    huber_delta: float = 1.0
    score_threshold: float = 0.0
    exact_k: bool = False
    bottleneck_mode: str = "full_slots"
    task_only_tau: float = 0.5
    task_only_sparsity_weight: float = 0.02
    device: str = "auto"

    def byte_budget_bytes(self) -> int:
        return compute_byte_budget(M=self.num_slots, D=self.dim, dtype_bytes=2)["total_bytes_per_clip"]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionOutput:
    """Unified prediction record returned by every model variant."""

    method_name: str
    logits: np.ndarray
    probs: np.ndarray
    preds: np.ndarray
    slot_mask: np.ndarray       # (N, M) binary {0, 1}
    mean_active_k: float
    byte_budget: int
    audit_mode: str = "normal"


def _select_with_threshold(scores: torch.Tensor, k: int, exact_k: bool, threshold: float) -> torch.Tensor:
    if threshold == 0.0 or exact_k:
        return select_slots(scores, K=k, exact_k=exact_k)
    b, m = scores.shape
    k_eff = min(k, m)
    top_vals, top_idx = torch.topk(scores, k=k_eff, dim=-1)
    mask = torch.zeros((b, m), dtype=scores.dtype, device=scores.device)
    keep = (top_vals > threshold).to(scores.dtype)
    mask.scatter_(1, top_idx, keep)
    return mask


def _apply_payload_audit(
    base_p: torch.Tensor,
    alt_vec: torch.Tensor,
    slot_mask: torch.Tensor,
    audit_mode: str,
    seed: int = 17,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Payload Audit perturbations at inference without altering `slot_mask`."""
    if audit_mode == "normal":
        x = torch.where(slot_mask.unsqueeze(-1) > 0.5, alt_vec, base_p)
        return x, slot_mask
    if audit_mode == "bitmap_only":
        zero_alt = torch.zeros_like(alt_vec)
        x = torch.where(slot_mask.unsqueeze(-1) > 0.5, zero_alt, base_p)
        return x, slot_mask
    if audit_mode == "permuted_residual":
        gen = torch.Generator().manual_seed(seed + 909)
        perm = torch.randperm(alt_vec.shape[0], generator=gen).to(alt_vec.device)
        x = torch.where(slot_mask.unsqueeze(-1) > 0.5, alt_vec[perm], base_p)
        return x, slot_mask
    if audit_mode == "hide_type_bit":
        x = torch.where(slot_mask.unsqueeze(-1) > 0.5, alt_vec, base_p)
        return x, torch.zeros_like(slot_mask)
    raise ValueError(f"Unknown audit_mode={audit_mode!r}")


def _train_decoder_with_masks(
    tr_data: PilotSplitData,
    dv_data: PilotSplitData,
    tr_alt: torch.Tensor,
    dv_alt: torch.Tensor,
    tr_masks: torch.Tensor,
    dv_masks: torch.Tensor,
    cfg: PilotTrainConfig,
    seed: int,
    use_all_alt: bool = False,
) -> B2TaskDecoder:
    """Train a `B2TaskDecoder` with BCE loss + dev early stopping."""
    dev = resolve_device(cfg.device)
    torch.manual_seed(seed)
    dec = B2TaskDecoder(
        num_slots=cfg.num_slots,
        d_model=cfg.dim,
        nhead=cfg.decoder_heads,
        dim_feedforward=cfg.decoder_ffn,
        num_layers=cfg.decoder_layers,
        num_tasks=cfg.num_tasks,
    ).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=cfg.decoder_lr, weight_decay=cfg.weight_decay)

    tr_p, tr_q, tr_y = tr_data.p.to(dev), tr_data.task_id.to(dev), tr_data.y.to(dev)
    dv_p, dv_q, dv_y = dv_data.p.to(dev), dv_data.task_id.to(dev), dv_data.y.to(dev)
    tr_a, dv_a = tr_alt.to(dev), dv_alt.to(dev)
    tr_m, dv_m = tr_masks.to(dev), dv_masks.to(dev)

    tr_x = tr_a if use_all_alt else torch.where(tr_m.unsqueeze(-1) > 0.5, tr_a, tr_p)
    dv_x = dv_a if use_all_alt else torch.where(dv_m.unsqueeze(-1) > 0.5, dv_a, dv_p)
    tr_t = torch.zeros_like(tr_m) if use_all_alt else tr_m
    dv_t = torch.zeros_like(dv_m) if use_all_alt else dv_m

    gen = torch.Generator().manual_seed(seed)
    n = tr_x.shape[0]
    best_val, best_state, bad = float("inf"), None, 0

    for _ in range(cfg.max_epochs):
        dec.train()
        order = torch.randperm(n, generator=gen).to(dev)
        for s in range(0, n, cfg.batch_size):
            idx = order[s : s + cfg.batch_size]
            logits = dec(tr_x[idx], tr_t[idx], tr_q[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, tr_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        dec.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(dec(dv_x, dv_t, dv_q).squeeze(-1), dv_y).item()
        if vl < best_val - 1e-4:
            best_val, best_state, bad = vl, copy.deepcopy(dec.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is not None:
        dec.load_state_dict(best_state)
    dec.eval()
    return dec


def _train_allocator_on_deltas(
    tr_data: PilotSplitData,
    delta_table: Dict[str, torch.Tensor],
    cfg: PilotTrainConfig,
    seed: int,
) -> SlotAllocator:
    """Fit shared `SlotAllocator` MLP via Huber loss on paired swap targets `Δ_i`."""
    dev = resolve_device(cfg.device)
    torch.manual_seed(seed)
    alloc = SlotAllocator(
        pca_dim=cfg.dim,
        task_emb_dim=cfg.task_emb_dim,
        hidden_dim=cfg.allocator_hidden,
        num_tasks=cfg.num_tasks,
    ).to(dev)
    opt = torch.optim.AdamW(alloc.parameters(), lr=cfg.allocator_lr, weight_decay=cfg.weight_decay)

    p = tr_data.p.to(dev)
    r = tr_data.r.to(dev)
    q = tr_data.task_id.to(dev)
    cand = delta_table["cand"].to(dev)
    targets = delta_table["delta"].to(dev)

    gen = torch.Generator().manual_seed(seed + 13)
    n = p.shape[0]
    epochs = max(12, min(cfg.max_epochs, 25))
    for _ in range(epochs):
        alloc.train()
        order = torch.randperm(n, generator=gen).to(dev)
        for s in range(0, n, cfg.batch_size):
            idx = order[s : s + cfg.batch_size]
            scores = alloc(p[idx], r[idx], q[idx])  # (B, M)
            pred_d = torch.gather(scores, dim=1, index=cand[idx])
            loss = F.huber_loss(pred_d, targets[idx], delta=cfg.huber_delta)
            opt.zero_grad()
            loss.backward()
            opt.step()

    alloc.eval()
    return alloc


class _BasePilotMethod:
    method_name: str = ""
    byte_budget: int = STRICT_BYTE_BUDGET

    def predict(self, data: PilotSplitData, audit_mode: str = "normal", seed: int = 17) -> PredictionOutput:
        raise NotImplementedError


class _StaticOrHeuristicMethod(_BasePilotMethod):
    """Covers Predictive-only, Raw-only, Fixed Top-K, Random Top-K, and Residual-norm Top-K."""

    def __init__(self, method_name: str, cfg: PilotTrainConfig, mask_kind: str, use_all_z: bool = False):
        self.method_name = method_name
        self.cfg = cfg
        self.mask_kind = mask_kind
        self.use_all_z = use_all_z
        self.byte_budget = cfg.byte_budget_bytes()
        self.decoder: Optional[B2TaskDecoder] = None
        self.fixed_indices: Optional[torch.Tensor] = None

    def _compute_masks(self, data: PilotSplitData, seed: int) -> torch.Tensor:
        n, m, _ = data.p.shape
        k = min(self.cfg.k_max, m)
        if self.mask_kind == "none":
            return torch.zeros((n, m), dtype=torch.float32)
        if self.mask_kind == "fixed":
            if self.fixed_indices is None:
                # Evenly spaced across slice 2 (`16..31`) if M==32 else across `0..M-1`
                pool = torch.arange(m // 2, m) if m >= 16 else torch.arange(m)
                pos = torch.linspace(0, len(pool) - 1, steps=k).round().long()
                self.fixed_indices = pool[pos]
            mask = torch.zeros((n, m), dtype=torch.float32)
            mask[:, self.fixed_indices] = 1.0
            return mask
        if self.mask_kind == "random":
            gen = torch.Generator().manual_seed(seed + 404)
            ranks = torch.rand(n, m, generator=gen).argsort(dim=1)[:, :k]
            mask = torch.zeros((n, m), dtype=torch.float32)
            mask.scatter_(1, ranks, 1.0)
            return mask
        if self.mask_kind == "residual_norm":
            norms = data.r.norm(dim=-1)
            top_idx = torch.topk(norms, k=k, dim=-1).indices
            mask = torch.zeros((n, m), dtype=torch.float32)
            mask.scatter_(1, top_idx, 1.0)
            return mask
        raise ValueError(f"Unknown mask_kind={self.mask_kind!r}")

    def fit(self, tr_data: PilotSplitData, dv_data: PilotSplitData, seed: int = 17) -> "_StaticOrHeuristicMethod":
        tr_m = self._compute_masks(tr_data, seed=seed)
        dv_m = self._compute_masks(dv_data, seed=seed + 1)
        tr_alt = tr_data.z if self.use_all_z else tr_data.r
        dv_alt = dv_data.z if self.use_all_z else dv_data.r
        self.decoder = _train_decoder_with_masks(
            tr_data, dv_data, tr_alt, dv_alt, tr_m, dv_m, self.cfg, seed=seed, use_all_alt=self.use_all_z
        )
        return self

    def predict(self, data: PilotSplitData, audit_mode: str = "normal", seed: int = 17) -> PredictionOutput:
        assert self.decoder is not None
        dev = resolve_device(self.cfg.device)
        m = self._compute_masks(data, seed=seed + 2).to(dev)
        p = data.p.to(dev)
        alt = (data.z if self.use_all_z else data.r).to(dev)
        if self.use_all_z:
            x, t_bit = alt, torch.zeros_like(m)
        else:
            x, t_bit = _apply_payload_audit(p, alt, m, audit_mode=audit_mode, seed=seed)
        with torch.no_grad():
            logits = self.decoder(x, t_bit, data.task_id.to(dev)).squeeze(-1).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        preds = (probs >= 0.5).astype(np.int64)
        mask_np = m.cpu().numpy()
        return PredictionOutput(
            method_name=self.method_name,
            logits=logits,
            probs=probs,
            preds=preds,
            slot_mask=mask_np,
            mean_active_k=float(mask_np.sum(axis=1).mean()),
            byte_budget=self.byte_budget,
            audit_mode=audit_mode,
        )


class DeltaAllocatedMethod(_BasePilotMethod):
    """Covers both `B2 Paired-Swap` (`use_raw=False`) and `Learned raw repl.` (`use_raw=True`)."""

    def __init__(self, method_name: str, cfg: PilotTrainConfig, use_raw: bool = False):
        self.method_name = method_name
        self.cfg = cfg
        self.use_raw = use_raw
        self.byte_budget = cfg.byte_budget_bytes()
        self.allocator: Optional[SlotAllocator] = None
        self.decoder: Optional[B2TaskDecoder] = None

    def fit(
        self,
        tr_data: PilotSplitData,
        dv_data: PilotSplitData,
        delta_table: Dict[str, torch.Tensor],
        seed: int = 17,
    ) -> "DeltaAllocatedMethod":
        self.allocator = _train_allocator_on_deltas(tr_data, delta_table, self.cfg, seed=seed)
        dev = resolve_device(self.cfg.device)
        with torch.no_grad():
            tr_sc = self.allocator(tr_data.p.to(dev), tr_data.r.to(dev), tr_data.task_id.to(dev)).cpu()
            dv_sc = self.allocator(dv_data.p.to(dev), dv_data.r.to(dev), dv_data.task_id.to(dev)).cpu()
        tr_m = _select_with_threshold(tr_sc, self.cfg.k_max, self.cfg.exact_k, self.cfg.score_threshold)
        dv_m = _select_with_threshold(dv_sc, self.cfg.k_max, self.cfg.exact_k, self.cfg.score_threshold)

        tr_alt = tr_data.z if self.use_raw else tr_data.r
        dv_alt = dv_data.z if self.use_raw else dv_data.r
        self.decoder = _train_decoder_with_masks(
            tr_data, dv_data, tr_alt, dv_alt, tr_m, dv_m, self.cfg, seed=seed + 31, use_all_alt=False
        )
        return self

    def predict(self, data: PilotSplitData, audit_mode: str = "normal", seed: int = 17) -> PredictionOutput:
        assert self.allocator is not None and self.decoder is not None
        dev = resolve_device(self.cfg.device)
        p = data.p.to(dev)
        r = data.r.to(dev)
        alt = (data.z if self.use_raw else data.r).to(dev)
        q = data.task_id.to(dev)
        with torch.no_grad():
            scores = self.allocator(p, r, q)
            m = _select_with_threshold(scores, self.cfg.k_max, self.cfg.exact_k, self.cfg.score_threshold)
            x, t_bit = _apply_payload_audit(p, alt, m, audit_mode=audit_mode, seed=seed)
            logits = self.decoder(x, t_bit, q).squeeze(-1).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        preds = (probs >= 0.5).astype(np.int64)
        mask_np = m.cpu().numpy()
        return PredictionOutput(
            method_name=self.method_name,
            logits=logits,
            probs=probs,
            preds=preds,
            slot_mask=mask_np,
            mean_active_k=float(mask_np.sum(axis=1).mean()),
            byte_budget=self.byte_budget,
            audit_mode=audit_mode,
        )


class LearnedBottleneckModel(_BasePilotMethod):
    """ID 18 matched control: per-slot bottleneck MLP compressing `[p_i, z_i, e_q]` within budget."""

    def __init__(self, cfg: PilotTrainConfig):
        if cfg.bottleneck_mode not in ("full_slots", "delta_budget"):
            raise ValueError(
                f"Unsupported bottleneck_mode={cfg.bottleneck_mode!r}; expected 'full_slots' or 'delta_budget'."
            )
        self.method_name = "Learned bottleneck"
        self.cfg = cfg
        self.bottleneck_mode = cfg.bottleneck_mode
        if self.bottleneck_mode == "full_slots":
            self.bottleneck_dim = cfg.dim
            self.byte_budget = compute_byte_budget(M=cfg.num_slots, D=cfg.dim, dtype_bytes=2)["vector_bytes"]
            assert self.byte_budget <= cfg.byte_budget_bytes()
        else:
            self.bottleneck_dim = max(4, (cfg.k_max * cfg.dim) // cfg.num_slots)
            self.byte_budget = int(cfg.num_slots * self.bottleneck_dim * 2)
            assert self.byte_budget <= cfg.k_max * cfg.dim * 2
            assert self.byte_budget <= cfg.byte_budget_bytes()
        self.task_emb: Optional[nn.Embedding] = None
        self.compressor: Optional[nn.Sequential] = None
        self.decompressor: Optional[nn.Linear] = None
        self.decoder: Optional[B2TaskDecoder] = None

    def _encode(self, p: torch.Tensor, z: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        assert self.task_emb is not None and self.compressor is not None
        e_q = self.task_emb(q).unsqueeze(1).expand(p.shape[0], p.shape[1], -1)
        return self.compressor(torch.cat([p, z, e_q], dim=-1))

    def _decode_slots(self, slots: torch.Tensor) -> torch.Tensor:
        if self.decompressor is not None:
            return self.decompressor(slots)
        return slots

    def fit(self, tr_data: PilotSplitData, dv_data: PilotSplitData, seed: int = 17) -> "LearnedBottleneckModel":
        dev = resolve_device(self.cfg.device)
        torch.manual_seed(seed)
        in_dim = 2 * self.cfg.dim + self.cfg.task_emb_dim
        self.task_emb = nn.Embedding(self.cfg.num_tasks, self.cfg.task_emb_dim).to(dev)
        self.compressor = nn.Sequential(
            nn.Linear(in_dim, self.cfg.allocator_hidden),
            nn.GELU(),
            nn.Linear(self.cfg.allocator_hidden, self.bottleneck_dim),
        ).to(dev)
        self.decompressor = (
            nn.Linear(self.bottleneck_dim, self.cfg.dim).to(dev)
            if self.bottleneck_mode == "delta_budget"
            else None
        )
        self.decoder = B2TaskDecoder(
            num_slots=self.cfg.num_slots,
            d_model=self.cfg.dim,
            nhead=self.cfg.decoder_heads,
            dim_feedforward=self.cfg.decoder_ffn,
            num_layers=self.cfg.decoder_layers,
            num_tasks=self.cfg.num_tasks,
        ).to(dev)

        params = list(self.task_emb.parameters()) + list(self.compressor.parameters()) + list(self.decoder.parameters())
        if self.decompressor is not None:
            params += list(self.decompressor.parameters())
        opt = torch.optim.AdamW(params, lr=self.cfg.decoder_lr, weight_decay=self.cfg.weight_decay)

        tr_p, tr_z, tr_q, tr_y = tr_data.p.to(dev), tr_data.z.to(dev), tr_data.task_id.to(dev), tr_data.y.to(dev)
        dv_p, dv_z, dv_q, dv_y = dv_data.p.to(dev), dv_data.z.to(dev), dv_data.task_id.to(dev), dv_data.y.to(dev)
        zero_tr = torch.zeros((tr_p.shape[0], tr_p.shape[1]), device=dev)
        zero_dv = torch.zeros((dv_p.shape[0], dv_p.shape[1]), device=dev)

        gen = torch.Generator().manual_seed(seed)
        best_val, best_state, bad = float("inf"), None, 0
        for _ in range(self.cfg.max_epochs):
            self.task_emb.train()
            self.compressor.train()
            if self.decompressor is not None:
                self.decompressor.train()
            self.decoder.train()
            order = torch.randperm(tr_p.shape[0], generator=gen).to(dev)
            for s in range(0, tr_p.shape[0], self.cfg.batch_size):
                idx = order[s : s + self.cfg.batch_size]
                slots = self._decode_slots(self._encode(tr_p[idx], tr_z[idx], tr_q[idx]))
                logits = self.decoder(slots, zero_tr[: idx.numel()], tr_q[idx]).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, tr_y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

            self.task_emb.eval()
            self.compressor.eval()
            if self.decompressor is not None:
                self.decompressor.eval()
            self.decoder.eval()
            with torch.no_grad():
                dv_slots = self._decode_slots(self._encode(dv_p, dv_z, dv_q))
                vl = F.binary_cross_entropy_with_logits(
                    self.decoder(dv_slots, zero_dv, dv_q).squeeze(-1), dv_y
                ).item()
            if vl < best_val - 1e-4:
                best_val = vl
                best_state = (
                    copy.deepcopy(self.task_emb.state_dict()),
                    copy.deepcopy(self.compressor.state_dict()),
                    copy.deepcopy(self.decompressor.state_dict()) if self.decompressor is not None else None,
                    copy.deepcopy(self.decoder.state_dict()),
                )
                bad = 0
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    break

        if best_state is not None:
            self.task_emb.load_state_dict(best_state[0])
            self.compressor.load_state_dict(best_state[1])
            if self.decompressor is not None and best_state[2] is not None:
                self.decompressor.load_state_dict(best_state[2])
            self.decoder.load_state_dict(best_state[3])
        self.task_emb.eval()
        self.compressor.eval()
        if self.decompressor is not None:
            self.decompressor.eval()
        self.decoder.eval()
        return self

    def predict(self, data: PilotSplitData, audit_mode: str = "normal", seed: int = 17) -> PredictionOutput:
        assert self.decoder is not None
        dev = resolve_device(self.cfg.device)
        p, z, q = data.p.to(dev), data.z.to(dev), data.task_id.to(dev)
        zeros = torch.zeros((p.shape[0], p.shape[1]), device=dev)
        with torch.no_grad():
            slots = self._encode(p, z, q)
            if audit_mode == "bitmap_only":
                slots = torch.zeros_like(slots)
            elif audit_mode == "permuted_residual":
                gen = torch.Generator().manual_seed(seed + 909)
                perm = torch.randperm(slots.shape[0], generator=gen).to(dev)
                slots = slots[perm]
            slots_dec = self._decode_slots(slots)
            logits = self.decoder(slots_dec, zeros, q).squeeze(-1).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        preds = (probs >= 0.5).astype(np.int64)
        mask_np = np.zeros((p.shape[0], p.shape[1]), dtype=np.float32)
        return PredictionOutput(
            method_name=self.method_name,
            logits=logits,
            probs=probs,
            preds=preds,
            slot_mask=mask_np,
            mean_active_k=0.0,
            byte_budget=self.byte_budget,
            audit_mode=audit_mode,
        )


class TaskOnlySelectorModel(_BasePilotMethod):
    """ID 18 decisive control: same `SlotAllocator` + `B2TaskDecoder`, end-to-end BCE ONLY (no `Δ_i`).

    Uses Straight-Through Top-K gating during training so gradients flow into `SlotAllocator`
    purely from the downstream classification loss, and discrete `select_slots(scores, K)` at eval.
    """

    def __init__(self, cfg: PilotTrainConfig):
        self.method_name = "Task-only selector"
        self.cfg = cfg
        self.byte_budget = cfg.byte_budget_bytes()
        self.allocator: Optional[SlotAllocator] = None
        self.decoder: Optional[B2TaskDecoder] = None

    def fit(self, tr_data: PilotSplitData, dv_data: PilotSplitData, seed: int = 17) -> "TaskOnlySelectorModel":
        dev = resolve_device(self.cfg.device)
        torch.manual_seed(seed)
        self.allocator = SlotAllocator(
            pca_dim=self.cfg.dim,
            task_emb_dim=self.cfg.task_emb_dim,
            hidden_dim=self.cfg.allocator_hidden,
            num_tasks=self.cfg.num_tasks,
        ).to(dev)
        self.decoder = B2TaskDecoder(
            num_slots=self.cfg.num_slots,
            d_model=self.cfg.dim,
            nhead=self.cfg.decoder_heads,
            dim_feedforward=self.cfg.decoder_ffn,
            num_layers=self.cfg.decoder_layers,
            num_tasks=self.cfg.num_tasks,
        ).to(dev)

        opt = torch.optim.AdamW(
            [
                {"params": self.allocator.parameters(), "lr": self.cfg.allocator_lr},
                {"params": self.decoder.parameters(), "lr": self.cfg.decoder_lr},
            ],
            weight_decay=self.cfg.weight_decay,
        )

        tr_p, tr_r, tr_q, tr_y = tr_data.p.to(dev), tr_data.r.to(dev), tr_data.task_id.to(dev), tr_data.y.to(dev)
        dv_p, dv_r, dv_q, dv_y = dv_data.p.to(dev), dv_data.r.to(dev), dv_data.task_id.to(dev), dv_data.y.to(dev)

        gen = torch.Generator().manual_seed(seed)
        best_val, best_state, bad = float("inf"), None, 0
        tau = float(self.cfg.task_only_tau)

        for _ in range(self.cfg.max_epochs):
            self.allocator.train()
            self.decoder.train()
            order = torch.randperm(tr_p.shape[0], generator=gen).to(dev)
            for s in range(0, tr_p.shape[0], self.cfg.batch_size):
                idx = order[s : s + self.cfg.batch_size]
                bp, br, bq, by = tr_p[idx], tr_r[idx], tr_q[idx], tr_y[idx]
                scores = self.allocator(bp, br, bq)
                soft = torch.sigmoid(scores / tau)
                with torch.no_grad():
                    hard = select_slots(scores, K=self.cfg.k_max, exact_k=self.cfg.exact_k)
                gate = hard - soft.detach() + soft  # Straight-Through Estimator
                x = bp + gate.unsqueeze(-1) * (br - bp)
                logits = self.decoder(x, gate, bq).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, by) + self.cfg.task_only_sparsity_weight * soft.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

            self.allocator.eval()
            self.decoder.eval()
            with torch.no_grad():
                dv_sc = self.allocator(dv_p, dv_r, dv_q)
                dv_m = _select_with_threshold(dv_sc, self.cfg.k_max, self.cfg.exact_k, self.cfg.score_threshold)
                dv_x = torch.where(dv_m.unsqueeze(-1) > 0.5, dv_r, dv_p)
                vl = F.binary_cross_entropy_with_logits(self.decoder(dv_x, dv_m, dv_q).squeeze(-1), dv_y).item()
            if vl < best_val - 1e-4:
                best_val = vl
                best_state = (copy.deepcopy(self.allocator.state_dict()), copy.deepcopy(self.decoder.state_dict()))
                bad = 0
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    break

        if best_state is not None:
            self.allocator.load_state_dict(best_state[0])
            self.decoder.load_state_dict(best_state[1])
        self.allocator.eval()
        self.decoder.eval()
        return self

    def predict(self, data: PilotSplitData, audit_mode: str = "normal", seed: int = 17) -> PredictionOutput:
        assert self.allocator is not None and self.decoder is not None
        dev = resolve_device(self.cfg.device)
        p, r, q = data.p.to(dev), data.r.to(dev), data.task_id.to(dev)
        with torch.no_grad():
            scores = self.allocator(p, r, q)
            m = _select_with_threshold(scores, self.cfg.k_max, self.cfg.exact_k, self.cfg.score_threshold)
            x, t_bit = _apply_payload_audit(p, r, m, audit_mode=audit_mode, seed=seed)
            logits = self.decoder(x, t_bit, q).squeeze(-1).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        preds = (probs >= 0.5).astype(np.int64)
        mask_np = m.cpu().numpy()
        return PredictionOutput(
            method_name=self.method_name,
            logits=logits,
            probs=probs,
            preds=preds,
            slot_mask=mask_np,
            mean_active_k=float(mask_np.sum(axis=1).mean()),
            byte_budget=self.byte_budget,
            audit_mode=audit_mode,
        )


def train_all_nine_methods(
    tr_data: PilotSplitData,
    dv_data: PilotSplitData,
    delta_res: Dict[str, torch.Tensor],
    delta_raw: Dict[str, torch.Tensor],
    cfg: PilotTrainConfig,
    seed: int = 17,
) -> Dict[str, _BasePilotMethod]:
    """Train all 9 Proposal B2 methods with matched capacity, optimizer, and 8,196 B/clip budget."""
    models: Dict[str, _BasePilotMethod] = {
        "Predictive-only": _StaticOrHeuristicMethod("Predictive-only", cfg, mask_kind="none").fit(tr_data, dv_data, seed),
        "Fixed Top-K": _StaticOrHeuristicMethod("Fixed Top-K", cfg, mask_kind="fixed").fit(tr_data, dv_data, seed),
        "Random Top-K": _StaticOrHeuristicMethod("Random Top-K", cfg, mask_kind="random").fit(tr_data, dv_data, seed),
        "Residual-norm Top-K": _StaticOrHeuristicMethod("Residual-norm Top-K", cfg, mask_kind="residual_norm").fit(tr_data, dv_data, seed),
        "Learned raw repl.": DeltaAllocatedMethod("Learned raw repl.", cfg, use_raw=True).fit(tr_data, dv_data, delta_raw, seed),
        "Learned bottleneck": LearnedBottleneckModel(cfg).fit(tr_data, dv_data, seed),
        "Task-only selector": TaskOnlySelectorModel(cfg).fit(tr_data, dv_data, seed),
        "B2 Paired-Swap": DeltaAllocatedMethod("B2 Paired-Swap", cfg, use_raw=False).fit(tr_data, dv_data, delta_res, seed),
        "Raw-only (all z)": _StaticOrHeuristicMethod("Raw-only (all z)", cfg, mask_kind="none", use_all_z=True).fit(tr_data, dv_data, seed),
    }
    return models


def _select_best_threshold_row(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Select the highest threshold preserving LoU guardrail and LoP/HiU within 0.5 pts."""
    best_lop_lou = max(r["LoP_LoU"] for r in rows)
    guardrail_ok = [r for r in rows if r["LoP_LoU"] >= best_lop_lou - 1.0] or list(rows)
    best_lop_hiu = max(r["LoP_HiU"] for r in guardrail_ok)
    feasible = [r for r in guardrail_ok if r["LoP_HiU"] >= best_lop_hiu - 0.5]
    return max(feasible, key=lambda r: (r["threshold"], -r["mean_active_k"]))


def sweep_b2_score_threshold(
    train_data: PilotSplitData,
    dev_data: PilotSplitData,
    delta_res: Dict[str, torch.Tensor],
    cfg: PilotTrainConfig,
    thresholds: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20),
    seed: int = 17,
) -> Tuple[float, List[Dict[str, float]]]:
    """Sweep `score_threshold` on `dev` without re-training `SlotAllocator` to minimize `Mean K`."""
    thr_list = sorted({float(t) for t in thresholds})
    if not thr_list:
        raise ValueError("thresholds must be non-empty.")

    alloc = _train_allocator_on_deltas(train_data, delta_res, cfg, seed=seed)
    dev = resolve_device(cfg.device)
    with torch.no_grad():
        tr_sc = alloc(train_data.p.to(dev), train_data.r.to(dev), train_data.task_id.to(dev)).cpu()
        dv_sc = alloc(dev_data.p.to(dev), dev_data.r.to(dev), dev_data.task_id.to(dev)).cpu()

    dv_p_dev = dev_data.p.to(dev)
    dv_r_dev = dev_data.r.to(dev)
    dv_q_dev = dev_data.task_id.to(dev)
    rows: List[Dict[str, float]] = []

    for thr in thr_list:
        tr_m = _select_with_threshold(tr_sc, cfg.k_max, False, thr)
        dv_m = _select_with_threshold(dv_sc, cfg.k_max, False, thr)
        dec = _train_decoder_with_masks(
            train_data, dev_data, train_data.r, dev_data.r, tr_m, dv_m, cfg, seed=seed + 31, use_all_alt=False
        )
        dv_m_dev = dv_m.to(dev)
        with torch.no_grad():
            x = torch.where(dv_m_dev.unsqueeze(-1) > 0.5, dv_r_dev, dv_p_dev)
            logits = dec(x, dv_m_dev, dv_q_dev).squeeze(-1).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        preds = (probs >= 0.5).astype(np.int64)
        mask_np = dv_m.numpy()
        out = PredictionOutput(
            method_name="B2 Paired-Swap",
            logits=logits,
            probs=probs,
            preds=preds,
            slot_mask=mask_np,
            mean_active_k=float(mask_np.sum(axis=1).mean()),
            byte_budget=cfg.byte_budget_bytes(),
            audit_mode="normal",
        )
        rows.append({"threshold": thr, **evaluate_four_cells(dev_data, out)})

    chosen = _select_best_threshold_row(rows)
    return float(chosen["threshold"]), rows


def evaluate_four_cells(data: PilotSplitData, output: PredictionOutput) -> Dict[str, float]:
    """Compute Balanced Accuracy across all 4 factorial cells (`HiP/LoP × HiU/LoU`)."""
    y_np = data.y.cpu().numpy().astype(np.int64)
    p_arr = np.asarray(data.predictability)
    u_arr = np.asarray(data.utility)

    def _cell(pred_v: str, util_v: str) -> float:
        m = (p_arr == pred_v) & (u_arr == util_v)
        return round(float(_ba_fast(y_np[m], output.preds[m])), 4) if np.any(m) else float("nan")

    hp_hu = _cell("high", "high")
    lp_hu = _cell("low", "high")
    hp_lu = _cell("high", "low")
    lp_lu = _cell("low", "low")
    k_per_row = output.slot_mask.sum(axis=1)
    m_hiu = u_arr == "high"
    m_lou = u_arr == "low"
    return {
        "HiP_HiU": hp_hu,
        "LoP_HiU": lp_hu,
        "HiP_LoU": hp_lu,
        "LoP_LoU": lp_lu,
        "gap_G": round(hp_hu - lp_hu, 4),
        "mean_active_k": round(output.mean_active_k, 3),
        "mean_k_hiu": round(float(k_per_row[m_hiu].mean()), 3) if np.any(m_hiu) else 0.0,
        "mean_k_lou": round(float(k_per_row[m_lou].mean()), 3) if np.any(m_lou) else 0.0,
        "byte_budget": float(output.byte_budget),
    }
