"""Task 1 (Buổi 1 · Tensor và training): Toy B2 pipeline shapes, forward pass, training loop, and gradcheck.

Implements the exact tensor layout and budget structure of Proposal B2 (ICCV 2027, pages 4-5)
in a lightweight CPU-runnable PyTorch module:
  - Frozen 3D patch/tubelet encoder (input 8 x 384 x 384 -> 4 x 24 x 24 grid)
  - Patch-aligned center pixel mask on last 4 frames -> pooled 2 x 4 x 4 = 32 slots
  - Frozen shared PCA-128 projection + closed-form Ridge predictor P(c_i) -> residual r_i = z_i - p_i
  - Trainable SlotAllocator MLP (272 -> 128 -> 1) with task embedding (16-d)
  - Trainable 2-layer Transformer task decoder (width 128, 4 heads, FFN 256)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class B2PipelineConfig:
    """Configuration matching Proposal B2 defaults with CPU-friendly toy encoder width."""

    frames: int = 8
    height: int = 384
    width: int = 384
    patch_size: int = 16
    tubelet_size: int = 2
    enc_dim: int = 192  # Toy CPU encoder dim (> pca_dim=128 so PCA truly compresses)
    mask_frames: int = 4  # Last 4 frames = last 2 temporal slices
    mask_patch_bounds: Tuple[int, int, int, int] = (4, 20, 4, 20)  # Patch-aligned central 16x16 region
    pool_grid: Tuple[int, int] = (4, 4)
    pca_dim: int = 128
    task_emb_dim: int = 16
    allocator_hidden: int = 128
    max_residual_slots_k: int = 8
    decoder_dim: int = 128
    decoder_heads: int = 4
    decoder_ffn: int = 256
    decoder_layers: int = 2
    num_tasks: int = 2
    ridge_alpha: float = 1.0

    @property
    def temporal_slices(self) -> int:
        return self.frames // self.tubelet_size

    @property
    def spatial_grid(self) -> Tuple[int, int]:
        return (self.height // self.patch_size, self.width // self.patch_size)

    @property
    def mask_temporal_slices(self) -> int:
        return self.mask_frames // self.tubelet_size

    @property
    def num_slots(self) -> int:
        return self.mask_temporal_slices * self.pool_grid[0] * self.pool_grid[1]

    @property
    def allocator_in_dim(self) -> int:
        return 2 * self.pca_dim + self.task_emb_dim


def compute_byte_budget(M: int = 32, D: int = 128, dtype_bytes: int = 2) -> Dict[str, int]:
    """Compute B2 payload byte budget per clip: M * D * FP16 + packed slot-type bits."""
    vector_bytes = M * D * dtype_bytes
    type_bit_bytes = math.ceil(M / 8)
    return {
        "M": M,
        "D": D,
        "dtype_bytes": dtype_bytes,
        "vector_bytes": vector_bytes,
        "type_bit_bytes": type_bit_bytes,
        "total_bytes_per_clip": vector_bytes + type_bit_bytes,
    }


def b2_full_vitb16_shape_spec(batch_size: int = 2) -> List[Dict[str, Any]]:
    """Reference tensor shape specification for full frozen V-JEPA 2.1 ViT-B/16 (D=768) in B2."""
    B = batch_size
    return [
        {"step": "raw_clip", "shape": (B, 3, 8, 384, 384), "notes": "8 frames RGB @ 384x384"},
        {"step": "vit_b16_tubelets", "shape": (B, 4, 24, 24, 768), "notes": "tubelet=2, patch=16 -> 2,304 tokens"},
        {"step": "mask_slice_crop", "shape": (B, 2, 16, 16, 768), "notes": "last 4 frames (2 slices), center 16x16 patches"},
        {"step": "pooled_slots_raw", "shape": (B, 32, 768), "notes": "adaptive pool 4x4 per slice -> M=32 slots"},
        {"step": "pca_projection", "shape": (B, 32, 128), "notes": "frozen PCA 768 -> 128 shared by z and c"},
        {"step": "ridge_prediction", "shape": (B, 32, 128), "notes": "frozen Ridge p = W c + b; residual r = z - p"},
        {"step": "allocator_input", "shape": (B, 32, 272), "notes": "concat [p_i (128), r_i (128), e_q (16)]"},
        {"step": "allocator_scores", "shape": (B, 32), "notes": "shared MLP 272 -> 128 -> 1"},
        {"step": "decoder_sequence", "shape": (B, 33, 128), "notes": "1 task query token + M=32 slots (p_i or r_i)"},
        {"step": "decoder_logits", "shape": (B, 1), "notes": "binary classification logit"},
    ]


def apply_center_pixel_mask(
    clip: torch.Tensor,
    mask_patch_bounds: Tuple[int, int, int, int] = (4, 20, 4, 20),
    mask_frames: int = 4,
    patch_size: int = 16,
) -> torch.Tensor:
    """Mean-fill a patch-aligned central region on the last `mask_frames` frames.

    Non-mask pixels are kept bit-for-bit identical to the observed clip so the predictive branch
    sees zero signal from the masked cue region.
    """
    if clip.ndim != 5:
        raise ValueError(f"Expected 5D clip tensor (B, C, T, H, W), got {tuple(clip.shape)}")
    B, C, T, H, W = clip.shape
    p_top, p_bot, p_left, p_right = mask_patch_bounds
    h0, h1 = p_top * patch_size, p_bot * patch_size
    w0, w1 = p_left * patch_size, p_right * patch_size

    mask = torch.zeros((B, 1, T, H, W), dtype=torch.bool, device=clip.device)
    mask[:, :, T - mask_frames :, h0:h1, w0:w1] = True

    unmasked_count = (~mask).sum(dim=(2, 3, 4), keepdim=True).clamp(min=1)
    fill_mean = (clip * (~mask)).sum(dim=(2, 3, 4), keepdim=True) / unmasked_count
    masked_clip = torch.where(mask, fill_mean.expand_as(clip), clip)
    return masked_clip


class ToyFrozenVideoEncoder(nn.Module):
    """Frozen toy 3D tubelet encoder matching V-JEPA 2.1 grid 4x24x24 and 4x4 spatial pooling."""

    def __init__(self, cfg: B2PipelineConfig):
        super().__init__()
        self.cfg = cfg
        self.tubelet_embed = nn.Conv3d(
            in_channels=3,
            out_channels=cfg.enc_dim,
            kernel_size=(cfg.tubelet_size, cfg.patch_size, cfg.patch_size),
            stride=(cfg.tubelet_size, cfg.patch_size, cfg.patch_size),
            bias=True,
        )
        # Lightweight 1x1 mixing projection to mimic transformer token normalization/projection
        self.token_norm = nn.LayerNorm(cfg.enc_dim)
        self.freeze()

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def encode_grid(self, clip: torch.Tensor) -> torch.Tensor:
        """Encode (B, 3, 8, 384, 384) -> (B, 4, 24, 24, enc_dim)."""
        feats = self.tubelet_embed(clip)  # (B, enc_dim, 4, 24, 24)
        feats = feats.permute(0, 2, 3, 4, 1).contiguous()
        feats = self.token_norm(feats)
        return feats

    @torch.no_grad()
    def pool_masked_region(self, grid_tokens: torch.Tensor) -> torch.Tensor:
        """Pool last 2 temporal slices inside mask bounds into M = 2 * 4 * 4 = 32 slots."""
        B, T_s, H_p, W_p, D = grid_tokens.shape
        p_top, p_bot, p_left, p_right = self.cfg.mask_patch_bounds
        t_slices = self.cfg.mask_temporal_slices
        cropped = grid_tokens[:, T_s - t_slices :, p_top:p_bot, p_left:p_right, :]  # (B, 2, Hm, Wm, D)
        hm, wm = cropped.shape[2], cropped.shape[3]
        flat = cropped.permute(0, 1, 4, 2, 3).reshape(B * t_slices, D, hm, wm)
        pooled = F.adaptive_avg_pool2d(flat, self.cfg.pool_grid)  # (B*2, D, 4, 4)
        pooled = pooled.reshape(B, t_slices, D, self.cfg.pool_grid[0], self.cfg.pool_grid[1])
        pooled = pooled.permute(0, 1, 3, 4, 2).reshape(B, self.cfg.num_slots, D).contiguous()
        return pooled

    @torch.no_grad()
    def forward(self, clip: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        grid = self.encode_grid(clip)
        pooled = self.pool_masked_region(grid)
        return grid, pooled


class FrozenPCARidgePredictor(nn.Module):
    """Frozen shared PCA projection + Ridge regression predictor P(c_i) = c_i W^T + b."""

    def __init__(self, in_dim: int = 192, pca_dim: int = 128, ridge_alpha: float = 1.0):
        super().__init__()
        self.in_dim = in_dim
        self.pca_dim = pca_dim
        self.ridge_alpha = ridge_alpha
        self.register_buffer("pca_mean", torch.zeros(in_dim))
        self.register_buffer("pca_components", torch.eye(in_dim, pca_dim))
        self.register_buffer("ridge_weight", torch.eye(pca_dim))
        self.register_buffer("ridge_bias", torch.zeros(pca_dim))
        self.register_buffer("is_fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, observed_pooled: torch.Tensor, masked_pooled: torch.Tensor) -> None:
        """Fit PCA on observed training features, then Ridge from masked->observed in PCA space."""
        obs_flat = observed_pooled.reshape(-1, self.in_dim).to(torch.float64)
        msk_flat = masked_pooled.reshape(-1, self.in_dim).to(torch.float64)
        if obs_flat.shape[0] < self.pca_dim:
            raise ValueError(
                f"Need at least {self.pca_dim} slot vectors to fit PCA-{self.pca_dim}, got {obs_flat.shape[0]}"
            )

        mean = obs_flat.mean(dim=0)
        obs_centered = obs_flat - mean
        # SVD: obs_centered = U S V^T -> principal axes are columns of V
        _, _, vt = torch.linalg.svd(obs_centered, full_matrices=False)
        components = vt[: self.pca_dim].T.contiguous()  # (in_dim, pca_dim)

        z = (obs_flat - mean) @ components
        c = (msk_flat - mean) @ components

        # Closed-form Ridge with unpenalized intercept
        c_mean = c.mean(dim=0)
        z_mean = z.mean(dim=0)
        c_ctr = c - c_mean
        z_ctr = z - z_mean

        reg = self.ridge_alpha * torch.eye(self.pca_dim, dtype=torch.float64, device=c.device)
        # Solve (C^T C + alpha I) W^T = C^T Z
        w_t = torch.linalg.solve(c_ctr.T @ c_ctr + reg, c_ctr.T @ z_ctr)
        b = z_mean - c_mean @ w_t

        self.pca_mean.copy_(mean.to(observed_pooled.dtype))
        self.pca_components.copy_(components.to(observed_pooled.dtype))
        self.ridge_weight.copy_(w_t.T.to(observed_pooled.dtype))
        self.ridge_bias.copy_(b.to(observed_pooled.dtype))
        self.is_fitted.fill_(True)

    @torch.no_grad()
    def project(self, pooled: torch.Tensor) -> torch.Tensor:
        return (pooled - self.pca_mean) @ self.pca_components

    @torch.no_grad()
    def predict(self, c: torch.Tensor) -> torch.Tensor:
        return F.linear(c, self.ridge_weight, self.ridge_bias)

    @torch.no_grad()
    def forward(
        self, observed_pooled: torch.Tensor, masked_pooled: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not bool(self.is_fitted.item()):
            raise RuntimeError("FrozenPCARidgePredictor must be fitted before forward().")
        z = self.project(observed_pooled)
        c = self.project(masked_pooled)
        p = self.predict(c)
        r = z - p
        return z, c, p, r


class SlotAllocator(nn.Module):
    """Shared MLP (272 -> 128 -> 1) predicting per-slot swap gain from [p_i, r_i, e_q]."""

    def __init__(
        self,
        pca_dim: int = 128,
        task_emb_dim: int = 16,
        hidden_dim: int = 128,
        num_tasks: int = 2,
    ):
        super().__init__()
        self.pca_dim = pca_dim
        self.task_emb_dim = task_emb_dim
        self.task_embedding = nn.Embedding(num_tasks, task_emb_dim)
        in_dim = 2 * pca_dim + task_emb_dim
        # GELU keeps the MLP C-infinity smooth for exact finite-difference gradient checks
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def build_features(
        self, p: torch.Tensor, r: torch.Tensor, task_id: torch.Tensor
    ) -> torch.Tensor:
        """Concatenate [p_i, r_i, e_q] -> (B, M, 2 * pca_dim + task_emb_dim)."""
        B, M, _ = p.shape
        e_q = self.task_embedding(task_id)  # (B, task_emb_dim)
        e_q_exp = e_q.unsqueeze(1).expand(B, M, self.task_emb_dim)
        return torch.cat([p, r, e_q_exp], dim=-1)

    def forward(self, p: torch.Tensor, r: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        feats = self.build_features(p, r, task_id)
        scores = self.net(feats).squeeze(-1)  # (B, M)
        return scores


def select_slots(
    scores: torch.Tensor,
    K: int = 8,
    exact_k: bool = False,
) -> torch.Tensor:
    """Select at most K (or exactly K) slots per clip based on predicted swap gain.

    Returns binary slot-type mask `s` of shape (B, M): 1.0 = residual r_i, 0.0 = predictive p_i.
    """
    B, M = scores.shape
    k_eff = min(K, M)
    top_vals, top_idx = torch.topk(scores, k=k_eff, dim=-1)
    mask = torch.zeros((B, M), dtype=scores.dtype, device=scores.device)
    if exact_k:
        mask.scatter_(1, top_idx, 1.0)
    else:
        keep = (top_vals > 0.0).to(scores.dtype)
        mask.scatter_(1, top_idx, keep)
    return mask


class B2TaskDecoder(nn.Module):
    """2-layer Transformer task decoder receiving M slot vectors, type bits, fixed pos, and task query."""

    def __init__(
        self,
        num_slots: int = 32,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 256,
        num_layers: int = 2,
        num_tasks: int = 2,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.d_model = d_model
        # Two learnable slot-type vectors (0 = predictive p, 1 = residual r), written smoothly so
        # continuous soft mixing weights g in [0, 1] are differentiable during gradcheck.
        self.slot_type_vecs = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.02)
        self.task_query_emb = nn.Embedding(num_tasks, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def encode_sequence(
        self,
        slot_vectors: torch.Tensor,
        slot_type_mask: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble (B, 1 + M, d_model) input sequence for TransformerEncoder."""
        g = slot_type_mask.unsqueeze(-1)  # (B, M, 1)
        type_emb = (1.0 - g) * self.slot_type_vecs[0] + g * self.slot_type_vecs[1]
        slot_tokens = slot_vectors + type_emb + self.pos_emb
        query_token = self.task_query_emb(task_id).unsqueeze(1)  # (B, 1, d_model)
        return torch.cat([query_token, slot_tokens], dim=1)

    def forward(
        self,
        slot_vectors: torch.Tensor,
        slot_type_mask: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        seq = self.encode_sequence(slot_vectors, slot_type_mask, task_id)
        out = self.transformer(seq)
        query_out = out[:, 0, :]
        logits = self.head(query_out)
        return logits


def trace_toy_pipeline_shapes(
    batch_size: int = 2,
    seed: int = 17,
    cfg: Optional[B2PipelineConfig] = None,
) -> Dict[str, Any]:
    """Run an end-to-end CPU forward pass on (B, 3, 8, 384, 384) clips and record all tensor shapes."""
    torch.manual_seed(seed)
    cfg = cfg or B2PipelineConfig()

    encoder = ToyFrozenVideoEncoder(cfg)
    pca_ridge = FrozenPCARidgePredictor(
        in_dim=cfg.enc_dim, pca_dim=cfg.pca_dim, ridge_alpha=cfg.ridge_alpha
    )
    allocator = SlotAllocator(
        pca_dim=cfg.pca_dim,
        task_emb_dim=cfg.task_emb_dim,
        hidden_dim=cfg.allocator_hidden,
        num_tasks=cfg.num_tasks,
    )
    decoder = B2TaskDecoder(
        num_slots=cfg.num_slots,
        d_model=cfg.decoder_dim,
        nhead=cfg.decoder_heads,
        dim_feedforward=cfg.decoder_ffn,
        num_layers=cfg.decoder_layers,
        num_tasks=cfg.num_tasks,
    )

    # Fit frozen PCA-128 + Ridge on 8 calibration clips (8 * 32 = 256 slot vectors > 192 enc_dim)
    calib_clips = torch.randn(8, 3, cfg.frames, cfg.height, cfg.width)
    calib_masked = apply_center_pixel_mask(
        calib_clips, cfg.mask_patch_bounds, cfg.mask_frames, cfg.patch_size
    )
    _, calib_obs_pooled = encoder(calib_clips)
    _, calib_msk_pooled = encoder(calib_masked)
    pca_ridge.fit(calib_obs_pooled, calib_msk_pooled)

    # Trace target batch
    clips = torch.randn(batch_size, 3, cfg.frames, cfg.height, cfg.width)
    masked_clips = apply_center_pixel_mask(
        clips, cfg.mask_patch_bounds, cfg.mask_frames, cfg.patch_size
    )

    # Sanity check: outside masked region, masked_clips == clips
    p_top, p_bot, p_left, p_right = cfg.mask_patch_bounds
    h0, h1 = p_top * cfg.patch_size, p_bot * cfg.patch_size
    w0, w1 = p_left * cfg.patch_size, p_right * cfg.patch_size
    non_mask_diff_early = (clips[:, :, : cfg.frames - cfg.mask_frames] - masked_clips[:, :, : cfg.frames - cfg.mask_frames]).abs().max().item()
    non_mask_diff_border = (clips[:, :, -cfg.mask_frames :, :h0, :] - masked_clips[:, :, -cfg.mask_frames :, :h0, :]).abs().max().item()

    obs_grid, obs_pooled = encoder(clips)
    msk_grid, msk_pooled = encoder(masked_clips)
    z, c, p, r = pca_ridge(obs_pooled, msk_pooled)

    basis_err = (p + r - z).abs().max().item()
    if not torch.allclose(p + r, z, atol=1e-5):
        raise AssertionError(f"Basis mismatch p + r != z, max error {basis_err}")

    task_id = torch.tensor([0 if i % 2 == 0 else 1 for i in range(batch_size)], dtype=torch.long)
    alloc_in = allocator.build_features(p, r, task_id)
    scores = allocator(p, r, task_id)
    slot_mask = select_slots(scores, K=cfg.max_residual_slots_k, exact_k=False)
    mixed_slots = torch.where(slot_mask.unsqueeze(-1).bool(), r, p)

    seq = decoder.encode_sequence(mixed_slots, slot_mask, task_id)
    trans_out = decoder.transformer(seq)
    query_out = trans_out[:, 0, :]
    logits = decoder.head(query_out)

    steps = [
        ("1. raw_clip", tuple(clips.shape), str(clips.dtype), "Input 8 frames @ 384x384"),
        ("2. masked_clip", tuple(masked_clips.shape), str(masked_clips.dtype), "Center patch mask mean-filled on last 4 frames"),
        ("3. obs_tubelet_grid", tuple(obs_grid.shape), str(obs_grid.dtype), "Frozen Conv3d tubelets: 4x24x24 grid"),
        ("4. msk_tubelet_grid", tuple(msk_grid.shape), str(msk_grid.dtype), "Predictive branch Conv3d grid"),
        ("5. obs_pooled", tuple(obs_pooled.shape), str(obs_pooled.dtype), "Pooled last 2 slices (4x4 each -> M=32)"),
        ("6. msk_pooled", tuple(msk_pooled.shape), str(msk_pooled.dtype), "Masked pooled features"),
        ("7. pca_observed_z", tuple(z.shape), str(z.dtype), "Shared frozen PCA-128 on observed"),
        ("8. pca_context_c", tuple(c.shape), str(c.dtype), "Shared frozen PCA-128 on masked context"),
        ("9. ridge_pred_p", tuple(p.shape), str(p.dtype), "Frozen Ridge P(c_i) = c_i W^T + b"),
        ("10. residual_r", tuple(r.shape), str(r.dtype), "Residual r = z - p in same 128-d basis"),
        ("11. allocator_concat", tuple(alloc_in.shape), str(alloc_in.dtype), "[p_i (128), r_i (128), e_q (16)] -> 272"),
        ("12. allocator_scores", tuple(scores.shape), str(scores.dtype), "Predicted swap gain per slot"),
        ("13. slot_type_mask_s", tuple(slot_mask.shape), str(slot_mask.dtype), f"Binary mask (<= K={cfg.max_residual_slots_k} active)"),
        ("14. mixed_slots_x", tuple(mixed_slots.shape), str(mixed_slots.dtype), "Each slot is p_i (s=0) or r_i (s=1)"),
        ("15. decoder_seq", tuple(seq.shape), str(seq.dtype), "Prepend 1 task query token -> 33x128"),
        ("16. decoder_trans_out", tuple(trans_out.shape), str(trans_out.dtype), "2-layer TransformerEncoder output"),
        ("17. decoder_query_out", tuple(query_out.shape), str(query_out.dtype), "Query token output [:, 0, :]"),
        ("18. binary_logits", tuple(logits.shape), str(logits.dtype), "Binary classification logit"),
    ]

    param_counts = {
        "encoder_trainable": sum(x.numel() for x in encoder.parameters() if x.requires_grad),
        "encoder_frozen": sum(x.numel() for x in encoder.parameters() if not x.requires_grad),
        "pca_ridge_trainable": sum(x.numel() for x in pca_ridge.parameters() if x.requires_grad),
        "allocator_trainable": sum(x.numel() for x in allocator.parameters() if x.requires_grad),
        "decoder_trainable": sum(x.numel() for x in decoder.parameters() if x.requires_grad),
    }

    return {
        "steps": steps,
        "param_counts": param_counts,
        "byte_budget": compute_byte_budget(cfg.num_slots, cfg.pca_dim, 2),
        "p_plus_r_minus_z_max_err": basis_err,
        "non_mask_pixel_max_diff": max(non_mask_diff_early, non_mask_diff_border),
        "selected_slots_per_clip": slot_mask.sum(dim=-1).tolist(),
        "vitb16_reference": b2_full_vitb16_shape_spec(batch_size),
    }


def run_toy_training_demo(steps: int = 30, batch_size: int = 32, seed: int = 17) -> Dict[str, Any]:
    """Run D2L-style training loops on CPU for SlotAllocator (Huber) and B2TaskDecoder (BCE)."""
    torch.manual_seed(seed)
    M, D, num_tasks, K = 32, 128, 2, 8

    # Synthetic separable training batch: slot 0 carries useful signal when task_id == 0,
    # slot 5 carries useful signal when task_id == 1.
    p = torch.randn(batch_size, M, D) * 0.3
    r = torch.randn(batch_size, M, D) * 0.3
    task_id = torch.randint(0, num_tasks, (batch_size,))
    y_bit = torch.randint(0, 2, (batch_size,)).float()

    # Inject true cue into r[:, 0, :4] (task 0) or r[:, 5, :4] (task 1)
    signed = (2.0 * y_bit - 1.0).unsqueeze(-1)
    for idx in range(batch_size):
        cue_idx = 0 if task_id[idx].item() == 0 else 5
        r[idx, cue_idx, :4] = signed[idx] * 2.5

    # Ground-truth paired swap target Delta_i
    delta_target = torch.zeros(batch_size, M)
    for idx in range(batch_size):
        cue_idx = 0 if task_id[idx].item() == 0 else 5
        delta_target[idx, cue_idx] = 0.85

    allocator = SlotAllocator(pca_dim=D, task_emb_dim=16, hidden_dim=128, num_tasks=num_tasks)
    decoder = B2TaskDecoder(num_slots=M, d_model=D, nhead=4, dim_feedforward=256, num_layers=2, num_tasks=num_tasks)

    alloc_opt = torch.optim.AdamW(allocator.parameters(), lr=1e-3, weight_decay=1e-2)
    dec_opt = torch.optim.AdamW(decoder.parameters(), lr=3e-4, weight_decay=1e-2)
    huber = nn.HuberLoss(delta=1.0)
    bce = nn.BCEWithLogitsLoss()

    alloc_losses: List[float] = []
    alloc_grad_norms: List[float] = []
    for _ in range(steps):
        alloc_opt.zero_grad()
        pred_delta = allocator(p, r, task_id)
        loss = huber(pred_delta, delta_target)
        loss.backward()
        total_norm = sum(par.grad.detach().norm().item() ** 2 for par in allocator.parameters() if par.grad is not None) ** 0.5
        alloc_opt.step()
        alloc_losses.append(float(loss.item()))
        alloc_grad_norms.append(float(total_norm))

    with torch.no_grad():
        learned_scores = allocator(p, r, task_id)
        slot_mask = select_slots(learned_scores, K=K, exact_k=True)
        mixed_slots = torch.where(slot_mask.unsqueeze(-1).bool(), r, p)

    dec_losses: List[float] = []
    dec_grad_norms: List[float] = []
    for _ in range(steps):
        dec_opt.zero_grad()
        logits = decoder(mixed_slots, slot_mask, task_id).squeeze(-1)
        loss = bce(logits, y_bit)
        loss.backward()
        total_norm = sum(par.grad.detach().norm().item() ** 2 for par in decoder.parameters() if par.grad is not None) ** 0.5
        dec_opt.step()
        dec_losses.append(float(loss.item()))
        dec_grad_norms.append(float(total_norm))

    with torch.no_grad():
        final_acc = ((decoder(mixed_slots, slot_mask, task_id).squeeze(-1) > 0).float() == y_bit).float().mean().item()

    return {
        "steps": steps,
        "allocator_losses": alloc_losses,
        "allocator_grad_norms": alloc_grad_norms,
        "decoder_losses": dec_losses,
        "decoder_grad_norms": dec_grad_norms,
        "allocator_initial_loss": alloc_losses[0],
        "allocator_final_loss": alloc_losses[-1],
        "decoder_initial_loss": dec_losses[0],
        "decoder_final_loss": dec_losses[-1],
        "decoder_final_train_acc": float(final_acc),
    }


def _manual_central_diff_check(
    loss_fn,
    named_tensors: List[Tuple[str, torch.Tensor]],
    max_coords_per_tensor: int = 8,
    eps: float = 1e-6,
    seed: int = 17,
) -> List[Dict[str, Any]]:
    """Compare PyTorch autograd gradients against float64 central finite differences."""
    rng = torch.Generator().manual_seed(seed)
    for _, t in named_tensors:
        if t.grad is not None:
            t.grad.zero_()

    loss = loss_fn()
    loss.backward()

    results: List[Dict[str, Any]] = []
    for name, tensor in named_tensors:
        grad = tensor.grad.detach().clone()
        flat_t = tensor.data.view(-1)
        flat_g = grad.view(-1)
        n = flat_t.numel()
        if n <= max_coords_per_tensor:
            indices = list(range(n))
        else:
            perm = torch.randperm(n, generator=rng)[:max_coords_per_tensor]
            indices = perm.tolist()

        max_abs = 0.0
        max_rel = 0.0
        for idx in indices:
            orig = flat_t[idx].item()
            with torch.no_grad():
                flat_t[idx] = orig + eps
                l_plus = float(loss_fn().item())
                flat_t[idx] = orig - eps
                l_minus = float(loss_fn().item())
                flat_t[idx] = orig
            fd = (l_plus - l_minus) / (2.0 * eps)
            ag = float(flat_g[idx].item())
            abs_err = abs(ag - fd)
            # Match torch.autograd.gradcheck tolerance: |ag - fd| <= atol + rtol * max(|ag|, |fd|)
            # and compute stabilized rel_err with 1e-4 floor so ~1e-11 float64 cancellation on ~1e-8 grads doesn't blow up.
            denom = max(abs(ag), abs(fd), 1e-4)
            rel_err = abs_err / denom
            max_abs = max(max_abs, abs_err)
            max_rel = max(max_rel, rel_err)

        results.append(
            {
                "tensor": name,
                "num_checked": len(indices),
                "total_elements": n,
                "max_abs_err": max_abs,
                "max_rel_err": max_rel,
                "passed": (max_rel < 1e-5) and (max_abs < 1e-6),
            }
        )
    return results


def run_finite_difference_gradcheck(seed: int = 17, eps: float = 1e-6) -> Dict[str, Any]:
    """Verify autograd gradients in float64 using central differences and torch.autograd.gradcheck."""
    torch.manual_seed(seed)

    # 1) Full-size SlotAllocator sampled coordinate check across every parameter tensor
    alloc_full = SlotAllocator(pca_dim=128, task_emb_dim=16, hidden_dim=128, num_tasks=2).double()
    p_full = torch.randn(4, 32, 128, dtype=torch.float64)
    r_full = torch.randn(4, 32, 128, dtype=torch.float64)
    tid_full = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    delta_full = torch.randn(4, 32, dtype=torch.float64) * 0.5
    huber = nn.HuberLoss(delta=1.0)

    alloc_checks = _manual_central_diff_check(
        lambda: huber(alloc_full(p_full, r_full, tid_full), delta_full),
        [(n, param) for n, param in alloc_full.named_parameters()],
        max_coords_per_tensor=8,
        eps=eps,
        seed=seed,
    )

    # 2) Full-size B2TaskDecoder sampled coordinate check + relaxed gate g in (0, 1)
    dec_full = B2TaskDecoder(num_slots=32, d_model=128, nhead=4, dim_feedforward=256, num_layers=2, num_tasks=2).double()
    g_full = torch.sigmoid(torch.randn(3, 32, dtype=torch.float64)).requires_grad_(True)
    y_full = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    tid_dec = torch.tensor([0, 1, 0], dtype=torch.long)
    p_d = torch.randn(3, 32, 128, dtype=torch.float64)
    r_d = torch.randn(3, 32, 128, dtype=torch.float64)
    bce = nn.BCEWithLogitsLoss()

    def dec_full_loss():
        x_mix = (1.0 - g_full.unsqueeze(-1)) * p_d + g_full.unsqueeze(-1) * r_d
        logits = dec_full(x_mix, g_full, tid_dec).squeeze(-1)
        return bce(logits, y_full)

    dec_named = [("soft_gate_g", g_full)] + [(n, param) for n, param in dec_full.named_parameters()]
    dec_checks = _manual_central_diff_check(
        dec_full_loss,
        dec_named,
        max_coords_per_tensor=4,
        eps=eps,
        seed=seed + 1,
    )

    # 3) Exhaustive torch.autograd.gradcheck on compact SlotAllocator & compact B2TaskDecoder
    alloc_small = SlotAllocator(pca_dim=6, task_emb_dim=4, hidden_dim=6, num_tasks=2).double()
    p_s = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    r_s = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    tid_s = torch.tensor([0, 1], dtype=torch.long)
    delta_s = torch.randn(2, 4, dtype=torch.float64)
    alloc_params = tuple(alloc_small.parameters())
    alloc_exhaustive_ok = bool(
        torch.autograd.gradcheck(
            lambda p_in, r_in, *params: huber(alloc_small(p_in, r_in, tid_s), delta_s),
            (p_s, r_s, *alloc_params),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    )

    dec_small = B2TaskDecoder(num_slots=4, d_model=8, nhead=2, dim_feedforward=16, num_layers=2, num_tasks=2).double()
    g_s = torch.sigmoid(torch.randn(2, 4, dtype=torch.float64)).requires_grad_(True)
    p_ds = torch.randn(2, 4, 8, dtype=torch.float64)
    r_ds = torch.randn(2, 4, 8, dtype=torch.float64)
    y_s = torch.tensor([1.0, 0.0], dtype=torch.float64)

    def dec_small_fn(g_in, *params):
        x_mix = (1.0 - g_in.unsqueeze(-1)) * p_ds + g_in.unsqueeze(-1) * r_ds
        return bce(dec_small(x_mix, g_in, tid_s).squeeze(-1), y_s)

    dec_exhaustive_ok = bool(
        torch.autograd.gradcheck(
            dec_small_fn,
            (g_s, *tuple(dec_small.parameters())),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    )

    all_checks = alloc_checks + dec_checks
    max_abs_err = max(row["max_abs_err"] for row in all_checks)
    max_rel_err = max(row["max_rel_err"] for row in all_checks)
    passed = all(row["passed"] for row in all_checks) and alloc_exhaustive_ok and dec_exhaustive_ok

    return {
        "allocator_checks": alloc_checks,
        "decoder_checks": dec_checks,
        "alloc_exhaustive_gradcheck": alloc_exhaustive_ok,
        "decoder_exhaustive_gradcheck": dec_exhaustive_ok,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "passed": passed,
    }


def format_shape_report(trace_result: Dict[str, Any]) -> str:
    """Format traced shapes and byte budget as a readable ASCII/Markdown table."""
    lines = [
        f"{'Step':<24} | {'Shape':<22} | {'Dtype':<14} | Notes",
        "-" * 96,
    ]
    for step, shape, dtype, notes in trace_result["steps"]:
        lines.append(f"{step:<24} | {str(shape):<22} | {dtype:<14} | {notes}")
    bb = trace_result["byte_budget"]
    pc = trace_result["param_counts"]
    lines.extend(
        [
            "-" * 96,
            f"Byte budget @ M={bb['M']}, D={bb['D']}: {bb['vector_bytes']} (FP16) + {bb['type_bit_bytes']} (type bits) = {bb['total_bytes_per_clip']} bytes/clip",
            f"Max |p + r - z|: {trace_result['p_plus_r_minus_z_max_err']:.2e} | Non-mask pixel max diff: {trace_result['non_mask_pixel_max_diff']:.2e}",
            f"Trainable params -> encoder={pc['encoder_trainable']}, pca_ridge={pc['pca_ridge_trainable']}, allocator={pc['allocator_trainable']}, decoder={pc['decoder_trainable']}",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    trace = trace_toy_pipeline_shapes()
    print(format_shape_report(trace))
    train_res = run_toy_training_demo()
    print(
        f"\nToy training -> Allocator Huber: {train_res['allocator_initial_loss']:.4f} -> {train_res['allocator_final_loss']:.4f} | "
        f"Decoder BCE: {train_res['decoder_initial_loss']:.4f} -> {train_res['decoder_final_loss']:.4f} (acc={train_res['decoder_final_train_acc']:.2%})"
    )
    gc_res = run_finite_difference_gradcheck()
    print(
        f"Gradcheck passed={gc_res['passed']} | max_abs_err={gc_res['max_abs_err']:.2e} | max_rel_err={gc_res['max_rel_err']:.2e}"
    )
