"""Task 4 (Architecture Verification): Exact V-JEPA 2.1 ViT-B/16 (384x384) encoder & predictor spec on CPU.

Verified directly against `facebookresearch/vjepa2`:
  - `src/hub/backbones.py` (`vjepa2_1_vit_base_384`, `_make_vjepa2_1_model`)
  - `app/vjepa_2_1/models/vision_transformer.py` (`VisionTransformer`, `vit_base`)
  - `app/vjepa_2_1/models/predictor.py` (`VisionTransformerPredictor`, `vit_predictor`)
  - `app/vjepa_2_1/models/utils/modules.py` (`Block`, `RoPEAttention`, `MLP`, `rotate_queries_or_keys`)
  - `app/vjepa_2_1/models/utils/patch_embed.py` (`PatchEmbed3D`)
  - `app/vjepa_2_1/train.py` & `app/vjepa_2_1/transforms.py` (normalization & target layers)

Notes for B2:
  - Uses deterministic CPU initialization (NO `.pt` checkpoint download; weight loading is reserved for Task 8 on GPU).
  - Runs in `eval()` + `torch.no_grad()` with `requires_grad=False`.
  - Confirms 8-frame compatibility `(1, 3, 8, 384, 384) -> (1, 2304, 768) -> (1, 4, 24, 24, 768) -> (1, 32, 768)`
    alongside 16-frame compatibility `(1, 3, 16, 384, 384) -> (1, 4608, 768) -> (1, 8, 24, 24, 768)`.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _no_grad_trunc_normal_(
    tensor: torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> torch.Tensor:
    """Truncated normal initializer matching `src/utils/tensors.py` in `facebookresearch/vjepa2`."""

    def norm_cdf(x: float) -> float:
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        lower = norm_cdf((a - mean) / std)
        upper = norm_cdf((b - mean) / std)
        tensor.uniform_(2.0 * lower - 1.0, 2.0 * upper - 1.0)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(
    tensor: torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> torch.Tensor:
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.drop_prob, self.training)


def rotate_queries_or_keys(
    x: torch.Tensor,
    pos: torch.Tensor,
    n_registers: int = 0,
    has_cls_first: bool = False,
) -> torch.Tensor:
    """1D rotary position rotation applied to a single (T, H, or W) axis slice."""
    _, _, N, D = x.size()
    if D % 2 != 0:
        raise ValueError(f"RoPE axis dimension must be even, got {D}")

    n_cls = 1 if has_cls_first else 0
    start_ctx = n_cls
    end_ctx = N - n_registers

    x_cls = x[..., :n_cls, :] if n_cls else None
    x_ctx = x[..., start_ctx:end_ctx, :]
    x_reg = x[..., end_ctx:, :] if n_registers > 0 else None

    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / (10000.0 ** omega)
    freq = torch.einsum("..., f -> ... f", pos.to(x.dtype), omega)

    emb_sin = freq.sin().repeat_interleave(2, dim=-1)
    emb_cos = freq.cos().repeat_interleave(2, dim=-1)

    y = x_ctx.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)

    out_ctx = (x_ctx * emb_cos) + (y * emb_sin)

    parts = []
    if n_cls:
        parts.append(x_cls)
    parts.append(out_ctx)
    if n_registers:
        parts.append(x_reg)
    return torch.cat(parts, dim=-2)


class PatchEmbed3D(nn.Module):
    """3D tubelet patch embedding matching `app/vjepa_2_1/models/utils/patch_embed.py`."""

    def __init__(
        self,
        patch_size: int = 16,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class MLP(nn.Module):
    """Feed-forward block matching `app/vjepa_2_1/models/utils/modules.py`."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class RoPEAttention(nn.Module):
    """3D separable RoPE attention matching `vjepa2_1_vit_base_384` (with `interpolate_rope=True`)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_sdpa: bool = True,
        grid_size: int = 24,
        is_causal: bool = False,
        n_registers: int = 0,
        has_cls_first: bool = False,
        interpolate_rope: bool = True,
        patch_size: int = 16,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        # 3D separable axis split: for head_dim=64 -> d=20, h=20, w=20, unrotated=4
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = grid_size
        self.is_causal = is_causal
        self.n_registers = n_registers
        self.has_cls_first = has_cls_first
        self.interpolate_rope = interpolate_rope
        self.pretrained_patch_size = patch_size
        if patch_size == 14:
            self.pretrained_grid_size = int(252 / patch_size)
        elif patch_size == 16:
            self.pretrained_grid_size = int(256 / patch_size)
        else:
            self.pretrained_grid_size = grid_size

    def _get_frame_pos(
        self, ids: torch.Tensor, H_patches: Optional[int] = None, W_patches: Optional[int] = None
    ) -> torch.Tensor:
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
        else:
            tokens_per_frame = int(H_patches * W_patches)
        return ids // tokens_per_frame

    def _get_height_pos(
        self, ids: torch.Tensor, H_patches: Optional[int] = None, W_patches: Optional[int] = None
    ) -> torch.Tensor:
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        ids = ids - tokens_per_frame * frame_ids
        return ids // tokens_per_row

    def separate_positions(
        self, ids: torch.Tensor, H_patches: Optional[int] = None, W_patches: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        height_ids = self._get_height_pos(ids, H_patches, W_patches)
        width_ids = (ids - tokens_per_frame * frame_ids) - tokens_per_row * height_ids
        return 1.0 * frame_ids, 1.0 * height_ids, 1.0 * width_ids

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        T: Optional[int] = None,
        H_patches: Optional[int] = None,
        W_patches: Optional[int] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, C = x.size()
        N_ctx = N - self.n_registers
        grid_depth = int(N_ctx // (self.grid_size * self.grid_size))

        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if mask is not None:
            mask_heads = mask.unsqueeze(1).repeat(1, self.num_heads, 1)
            d_mask, h_mask, w_mask = self.separate_positions(mask_heads, H_patches, W_patches)
        else:
            if T is None or H_patches is None or W_patches is None:
                pos_ids = torch.arange(
                    int(grid_depth * self.grid_size * self.grid_size), device=x.device
                )
            else:
                pos_ids = torch.arange(int(T * H_patches * W_patches), device=x.device)
            d_mask, h_mask, w_mask = self.separate_positions(pos_ids, H_patches, W_patches)

        if self.interpolate_rope:
            h_eff = int(self.grid_size if H_patches is None else H_patches)
            w_eff = int(self.grid_size if W_patches is None else W_patches)
            if h_eff > 1:
                h_mask = h_mask * (self.pretrained_grid_size - 1) / (h_eff - 1)
            if w_eff > 1:
                w_mask = w_mask * (self.pretrained_grid_size - 1) / (w_eff - 1)

        s = 0
        qd = rotate_queries_or_keys(q[..., s : s + self.d_dim], pos=d_mask, n_registers=self.n_registers, has_cls_first=self.has_cls_first)
        kd = rotate_queries_or_keys(k[..., s : s + self.d_dim], pos=d_mask, n_registers=self.n_registers, has_cls_first=self.has_cls_first)
        s += self.d_dim

        qh = rotate_queries_or_keys(q[..., s : s + self.h_dim], pos=h_mask, n_registers=self.n_registers, has_cls_first=self.has_cls_first)
        kh = rotate_queries_or_keys(k[..., s : s + self.h_dim], pos=h_mask, n_registers=self.n_registers, has_cls_first=self.has_cls_first)
        s += self.h_dim

        qw = rotate_queries_or_keys(q[..., s : s + self.w_dim], pos=w_mask, n_registers=self.n_registers, has_cls_first=self.has_cls_first)
        kw = rotate_queries_or_keys(k[..., s : s + self.w_dim], pos=w_mask, n_registers=self.n_registers, has_cls_first=self.has_cls_first)
        s += self.w_dim

        if s < self.head_dim:
            q = torch.cat([qd, qh, qw, q[..., s:]], dim=-1)
            k = torch.cat([kd, kh, kw, k[..., s:]], dim=-1)
        else:
            q = torch.cat([qd, qh, qw], dim=-1)
            k = torch.cat([kd, kh, kw], dim=-1)

        if self.use_sdpa and not return_attn:
            dp = self.proj_drop_prob if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=self.is_causal)
            attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            out = attn @ v

        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out, (attn if return_attn else None)


class Block(nn.Module):
    """Transformer block matching `app/vjepa_2_1/models/utils/modules.py`."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: Any = nn.LayerNorm,
        use_sdpa: bool = True,
        is_causal: bool = False,
        grid_size: int = 24,
        use_rope: bool = True,
        n_registers: int = 0,
        has_cls_first: bool = False,
        interpolate_rope: bool = True,
        patch_size: int = 16,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.use_rope = use_rope
        if not use_rope:
            raise ValueError("VJEPA21ViTB16Encoder expects use_rope=True matching vjepa2_1_vit_base_384.")
        self.attn = RoPEAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_sdpa=use_sdpa,
            grid_size=grid_size,
            is_causal=is_causal,
            n_registers=n_registers,
            has_cls_first=has_cls_first,
            interpolate_rope=interpolate_rope,
            patch_size=patch_size,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        T: Optional[int] = None,
        H_patches: Optional[int] = None,
        W_patches: Optional[int] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        y, attn = self.attn(
            self.norm1(x),
            mask=mask,
            T=T,
            H_patches=H_patches,
            W_patches=W_patches,
            return_attn=return_attn,
        )
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, (attn if return_attn else None)


@dataclass(frozen=True)
class VJEPA21PredictorSpec:
    """Verified predictor specification for `vjepa2_1_vit_base_384` from `facebookresearch/vjepa2`."""

    model_name: str = "vjepa2_1_vit_base_384"
    checkpoint_key: str = "ema_encoder"
    checkpoint_url: str = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
    img_size: Tuple[int, int] = (384, 384)
    patch_size: int = 16
    tubelet_size: int = 2
    embed_dim: int = 768
    predictor_embed_dim: int = 384
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    num_mask_tokens: int = 8
    n_output_distillation: int = 1
    hierarchical_layers: Tuple[int, ...] = (11,)
    return_all_tokens: bool = True
    teacher_embed_dim: int = 1664
    out_embed_dim: int = 1664
    use_rope: bool = True
    interpolate_rope: bool = False
    img_temporal_dim_size: int = 1
    modality_embedding: bool = True
    use_silu: bool = False
    wide_silu: bool = True
    verified_predictor_param_count: int = 22_874_752

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VJEPA21ViTB16Encoder(nn.Module):
    """Exact CPU-verified `vjepa2_1_vit_base_384` encoder architecture from `facebookresearch/vjepa2`.

    Architecture defaults match `vjepa2_1_vit_base_384`:
      - img_size=384, patch_size=16, tubelet_size=2, embed_dim=768, depth=12, num_heads=12
      - mlp_ratio=4.0, qkv_bias=True, LayerNorm(eps=1e-6), GELU MLP
      - 3D separable RoPE (`d_dim=20, h_dim=20, w_dim=20, unrotated=4`) with `interpolate_rope=True`
      - `img_temporal_dim_size=1` (`patch_embed_img` + `img_mod_embed` / `video_mod_embed`)
      - `hierarchical_layers=[2, 5, 8, 11]`, `n_output_distillation=1` (`norms_block[-1]` at eval)
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 384,
        patch_size: int = 16,
        num_frames: int = 8,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        use_sdpa: bool = True,
        use_rope: bool = True,
        interpolate_rope: bool = True,
        img_temporal_dim_size: Optional[int] = 1,
        handle_nonsquare_inputs: bool = True,
        modality_embedding: bool = True,
        n_output_distillation: int = 1,
        init_std: float = 0.02,
        seed: Optional[int] = 17,
        frozen: bool = True,
        default_extract_layer: Optional[str] = None,
    ):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.embed_dim = self.num_features = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.use_rope = use_rope
        self.interpolate_rope = interpolate_rope
        self.img_temporal_dim_size = img_temporal_dim_size
        self.handle_nonsquare_inputs = handle_nonsquare_inputs
        self.init_std = init_std

        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.patch_embed = PatchEmbed3D(
            patch_size=patch_size,
            tubelet_size=tubelet_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.num_patches = (
            (num_frames // tubelet_size)
            * (self.img_height // patch_size)
            * (self.img_width // patch_size)
        )

        if self.img_temporal_dim_size is not None:
            self.patch_embed_img = PatchEmbed3D(
                patch_size=patch_size,
                tubelet_size=1,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
        else:
            self.patch_embed_img = None

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    act_layer=nn.GELU,
                    norm_layer=norm_layer,
                    use_sdpa=use_sdpa,
                    grid_size=self.img_height // patch_size,
                    use_rope=use_rope,
                    interpolate_rope=interpolate_rope,
                    patch_size=patch_size,
                )
                for i in range(depth)
            ]
        )

        if depth == 12:
            self.hierarchical_layers = [2, 5, 8, 11]
            self.out_layers_distillation = [2, 5, 8, 11] if n_output_distillation == 4 else [11]
        else:
            self.hierarchical_layers = [depth - 1]
            self.out_layers_distillation = [depth - 1]

        self.norms_block = nn.ModuleList(
            [norm_layer(embed_dim) for _ in range(len(self.hierarchical_layers))]
        )

        self.modality_embedding = bool(modality_embedding)
        if self.modality_embedding:
            self.img_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.video_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            self.img_mod_embed = None
            self.video_mod_embed = None

        self.default_extract_layer: Optional[str] = None
        if default_extract_layer is not None:
            self._resolve_extract_layer(default_extract_layer)
            self.default_extract_layer = default_extract_layer

        self._init_all(seed=seed)
        if frozen:
            self.freeze()

    def _resolve_extract_layer(self, layer: Optional[str]) -> int:
        """Map `'patch_embed'` or `'block_01'..'block_12'` to transformer block count."""
        target = self.default_extract_layer if layer is None else layer
        if target is None:
            return self.depth
        if target == "patch_embed":
            return 0
        if target.startswith("block_"):
            suffix = target[len("block_") :]
            if suffix.isdigit():
                idx = int(suffix)
                if 1 <= idx <= self.depth:
                    return idx
        raise ValueError(
            f"Unsupported extract_layer={target!r}; expected 'patch_embed' or 'block_01'..'block_{self.depth:02d}'."
        )

    def _normalize_layer_tokens(self, tok: torch.Tensor, block_count: int) -> torch.Tensor:
        if block_count == self.depth:
            return self.norms_block[-1](tok)
        return F.layer_norm(tok.float(), (self.embed_dim,), eps=1e-6).to(tok.dtype)

    def _embed_and_prepare(
        self,
        x: torch.Tensor,
        masks: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], int, int, int, Optional[int], Optional[int], Optional[int]]:
        if x.ndim == 4:
            x = x.unsqueeze(2)
        if x.ndim != 5:
            raise ValueError(f"Expected 5D clip tensor (B, 3, T, H, W), got {tuple(x.shape)}")

        _, _, T_frames, H, W = x.shape
        is_img = self.check_temporal_dim(x.shape)
        if not is_img and T_frames % self.tubelet_size != 0:
            raise ValueError(f"T={T_frames} must be divisible by tubelet_size={self.tubelet_size}")
        if H % self.patch_size != 0 or W % self.patch_size != 0:
            raise ValueError(f"Spatial dims {(H, W)} must be divisible by patch_size={self.patch_size}")

        T_patches = 1 if is_img else T_frames // self.tubelet_size
        H_patches = H // self.patch_size
        W_patches = W // self.patch_size

        if is_img:
            if self.patch_embed_img is None:
                raise RuntimeError("patch_embed_img is required for single-frame image inputs.")
            tok = self.patch_embed_img(x)
            if self.modality_embedding:
                tok = tok + self.img_mod_embed.expand(tok.shape[0], -1, -1)
        else:
            tok = self.patch_embed(x)
            if self.modality_embedding:
                tok = tok + self.video_mod_embed.expand(tok.shape[0], -1, -1)

        mask_cat = None
        if masks is not None:
            if not isinstance(masks, list):
                masks = [masks]
            kept = []
            for m in masks:
                idx = m.unsqueeze(-1).expand(-1, -1, tok.size(-1))
                kept.append(torch.gather(tok, dim=1, index=idx))
            tok = torch.cat(kept, dim=0)
            mask_cat = torch.cat(masks, dim=0)

        t_arg = T_patches if self.handle_nonsquare_inputs else None
        h_arg = H_patches if self.handle_nonsquare_inputs else None
        w_arg = W_patches if self.handle_nonsquare_inputs else None
        return tok, mask_cat, T_patches, H_patches, W_patches, t_arg, h_arg, w_arg

    def _init_all(self, seed: Optional[int]) -> None:
        def _run_init() -> None:
            self.apply(self._init_weights)
            self._rescale_blocks()
            if self.modality_embedding:
                nn.init.normal_(self.img_mod_embed, std=1e-6)
                nn.init.normal_(self.video_mod_embed, std=1e-6)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                _run_init()
        else:
            _run_init()

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def _rescale_blocks(self) -> None:
        for layer_id, layer in enumerate(self.blocks):
            scale = math.sqrt(2.0 * (layer_id + 1))
            layer.attn.proj.weight.data.div_(scale)
            layer.mlp.fc2.weight.data.div_(scale)

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def check_temporal_dim(self, shape: Tuple[int, ...]) -> bool:
        return self.img_temporal_dim_size is not None and shape[2] == self.img_temporal_dim_size

    def parameter_breakdown(self) -> Dict[str, int]:
        patch_video = sum(p.numel() for p in self.patch_embed.parameters())
        patch_img = sum(p.numel() for p in self.patch_embed_img.parameters()) if self.patch_embed_img is not None else 0
        blocks = sum(p.numel() for p in self.blocks.parameters())
        norms = sum(p.numel() for p in self.norms_block.parameters())
        modality = (
            (self.img_mod_embed.numel() + self.video_mod_embed.numel())
            if self.modality_embedding
            else 0
        )
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "patch_embed_video": patch_video,
            "patch_embed_img": patch_img,
            "blocks_12": blocks,
            "norms_block_4": norms,
            "modality_embeddings": modality,
        }

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        masks: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        training: bool = False,
        return_pre_norm: bool = False,
        extract_layer: Optional[str] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        target_blocks = self._resolve_extract_layer(extract_layer)
        if training and target_blocks < self.depth:
            raise ValueError("Early-exit extract_layer is only supported when training=False.")

        tok, mask_cat, _, _, _, t_arg, h_arg, w_arg = self._embed_and_prepare(x, masks=masks)

        if target_blocks < self.depth:
            for i in range(target_blocks):
                tok, _ = self.blocks[i](tok, mask=mask_cat, T=t_arg, H_patches=h_arg, W_patches=w_arg)
            out = self._normalize_layer_tokens(tok, target_blocks)
            if return_pre_norm:
                return out, tok
            return out

        hier: List[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            tok, _ = blk(tok, mask=mask_cat, T=t_arg, H_patches=h_arg, W_patches=w_arg)
            if training and i in self.out_layers_distillation:
                out_idx = self.hierarchical_layers.index(i)
                hier.append(self.norms_block[out_idx](tok))

        if training:
            out = torch.cat(hier, dim=2)
        else:
            out = self.norms_block[-1](tok)
        if return_pre_norm:
            return out, tok
        return out

    @torch.no_grad()
    def encode_grid(self, clip: torch.Tensor, extract_layer: Optional[str] = None) -> torch.Tensor:
        """Encode `(B, 3, T, H, W)` -> `(B, T // 2, H // 16, W // 16, 768)`."""
        was_training = self.training
        self.eval()
        B, _, T_frames, H, W = clip.shape
        tokens = self.forward(clip, training=False, extract_layer=extract_layer)
        T_s = 1 if self.check_temporal_dim(clip.shape) else T_frames // self.tubelet_size
        H_p = H // self.patch_size
        W_p = W // self.patch_size
        grid = tokens.reshape(B, T_s, H_p, W_p, self.embed_dim).contiguous()
        if was_training:
            self.train()
        return grid

    @torch.no_grad()
    def pool_masked_region(
        self,
        grid_tokens: torch.Tensor,
        mask_patch_bounds: Tuple[int, int, int, int] = (4, 20, 4, 20),
        mask_frames: int = 4,
        pool_grid: Tuple[int, int] = (4, 4),
    ) -> torch.Tensor:
        """Pool last `mask_frames // tubelet_size` slices inside `[4:20, 4:20]` -> `(B, 32, 768)`."""
        B, T_s, _, _, D = grid_tokens.shape
        p_top, p_bot, p_left, p_right = mask_patch_bounds
        t_slices = mask_frames // self.tubelet_size
        cropped = grid_tokens[:, T_s - t_slices :, p_top:p_bot, p_left:p_right, :]
        hm, wm = cropped.shape[2], cropped.shape[3]
        flat = cropped.permute(0, 1, 4, 2, 3).reshape(B * t_slices, D, hm, wm)
        pooled = F.adaptive_avg_pool2d(flat, pool_grid)
        pooled = pooled.reshape(B, t_slices, D, pool_grid[0], pool_grid[1])
        return pooled.permute(0, 1, 3, 4, 2).reshape(B, t_slices * pool_grid[0] * pool_grid[1], D).contiguous()

    @torch.no_grad()
    def encode_grid_and_pool(
        self,
        clip: torch.Tensor,
        mask_patch_bounds: Tuple[int, int, int, int] = (4, 20, 4, 20),
        mask_frames: int = 4,
        pool_grid: Tuple[int, int] = (4, 4),
        extract_layer: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grid = self.encode_grid(clip, extract_layer=extract_layer)
        pooled = self.pool_masked_region(
            grid, mask_patch_bounds=mask_patch_bounds, mask_frames=mask_frames, pool_grid=pool_grid
        )
        return grid, pooled

    @torch.no_grad()
    def encode_multilayer_and_pool(
        self,
        clip: torch.Tensor,
        layers: Sequence[str] = ("patch_embed", "block_01", "block_03", "block_06", "block_09", "block_12"),
        mask_patch_bounds: Tuple[int, int, int, int] = (4, 20, 4, 20),
        mask_frames: int = 4,
        pool_grid: Tuple[int, int] = (4, 4),
    ) -> Dict[str, torch.Tensor]:
        """Extract pooled `(B, 32, 768)` slots across multiple layers in a single forward pass."""
        if not layers:
            return {}
        resolved = [(lyr, self._resolve_extract_layer(lyr)) for lyr in layers]
        max_blocks = max(bc for _, bc in resolved)
        by_block_count: Dict[int, List[str]] = {}
        for lyr, bc in resolved:
            by_block_count.setdefault(bc, []).append(lyr)

        was_training = self.training
        self.eval()
        B = clip.shape[0]
        tok, mask_cat, T_s, H_p, W_p, t_arg, h_arg, w_arg = self._embed_and_prepare(clip, masks=None)

        def _pool_at(t_seq: torch.Tensor, block_count: int) -> torch.Tensor:
            normed = self._normalize_layer_tokens(t_seq, block_count)
            grid = normed.reshape(B, T_s, H_p, W_p, self.embed_dim).contiguous()
            return self.pool_masked_region(
                grid,
                mask_patch_bounds=mask_patch_bounds,
                mask_frames=mask_frames,
                pool_grid=pool_grid,
            )

        collected: Dict[str, torch.Tensor] = {}
        if 0 in by_block_count:
            pooled0 = _pool_at(tok, 0)
            for lyr in by_block_count[0]:
                collected[lyr] = pooled0

        for i in range(max_blocks):
            tok, _ = self.blocks[i](tok, mask=mask_cat, T=t_arg, H_patches=h_arg, W_patches=w_arg)
            bc = i + 1
            if bc in by_block_count:
                pooled = _pool_at(tok, bc)
                for lyr in by_block_count[bc]:
                    collected[lyr] = pooled

        if was_training:
            self.train()
        return {lyr: collected[lyr] for lyr, _ in resolved}


def imagenet_normalize_clip(clip: torch.Tensor) -> torch.Tensor:
    """Normalize `(B, 3, T, H, W)` or `(3, T, H, W)` in `[0, 1]` using V-JEPA 2.1 ImageNet stats."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=clip.dtype, device=clip.device)
    std = torch.tensor(IMAGENET_STD, dtype=clip.dtype, device=clip.device)
    if clip.ndim == 4:
        return (clip - mean[:, None, None, None]) / std[:, None, None, None]
    if clip.ndim == 5:
        return (clip - mean[None, :, None, None, None]) / std[None, :, None, None, None]
    raise ValueError(f"Expected 4D or 5D clip tensor, got shape {tuple(clip.shape)}")


def _make_structured_demo_clip(seed: int = 17, frames: int = 8, height: int = 384, width: int = 384) -> torch.Tensor:
    """Create a deterministic structured RGB video `(1, 3, T, 384, 384)` in `[0, 1]` for CPU tracing."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / float(height)
    xn = xx / float(width)

    clip = np.zeros((1, 3, frames, height, width), dtype=np.float32)
    phase_x = float(rng.uniform(0.0, 2.0 * math.pi))
    phase_y = float(rng.uniform(0.0, 2.0 * math.pi))

    for t in range(frames):
        tf = float(t) / max(1, frames - 1)
        r_ch = 0.22 + 0.14 * np.sin(2.0 * math.pi * (xn * 1.5 + 0.25 * tf) + phase_x)
        g_ch = 0.28 + 0.14 * np.cos(2.0 * math.pi * (yn * 1.5 - 0.20 * tf) + phase_y)
        b_ch = 0.34 + 0.12 * np.sin(2.0 * math.pi * (xn + yn + 0.30 * tf))

        frame = np.stack([r_ch, g_ch, b_ch], axis=0)

        # Context hint bar outside mask (top-left [12..52, 12..52])
        frame[:, 12:52, 12:52] = np.array([0.10, 0.78, 0.92], dtype=np.float32)[:, None, None]
        # Independent context signal outside mask (bottom-right [332..372, 332..372])
        frame[:, 332:372, 332:372] = np.array([0.92, 0.28, 0.76], dtype=np.float32)[:, None, None]

        # Moving distractor ring inside mask border
        dy = int(round(10.0 * math.sin(2.0 * math.pi * tf)))
        dx = int(round(10.0 * math.cos(2.0 * math.pi * tf)))
        frame[:, 200 + dy : 240 + dy, 96 + dx : 136 + dx] = np.array([0.95, 0.85, 0.15], dtype=np.float32)[:, None, None]

        # Binary marker appearing in last 4 frames inside safe inner box [142..182, 206..246]
        if t >= frames - 4:
            frame[:, 142:182, 206:246] = np.array([0.96, 0.24, 0.18], dtype=np.float32)[:, None, None]

        clip[0, :, t] = np.clip(frame, 0.0, 1.0)

    return torch.from_numpy(clip)


def _compute_pca3_rgb(grid_features: np.ndarray) -> np.ndarray:
    """Project `(T_s, H_p, W_p, D)` features onto shared top-3 principal components in `[0, 1]`."""
    T_s, H_p, W_p, D = grid_features.shape
    flat = grid_features.reshape(-1, D).astype(np.float64)
    centered = flat - flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[:3].T
    lo = proj.min(axis=0, keepdims=True)
    hi = proj.max(axis=0, keepdims=True)
    span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
    rgb = ((proj - lo) / span).reshape(T_s, H_p, W_p, 3).astype(np.float32)
    return np.clip(rgb, 0.0, 1.0)


def trace_vjepa21_8frame_feature_map(
    clip: Optional[torch.Tensor] = None,
    seed: int = 17,
    normalize_imagenet: bool = True,
    include_16frame_comparison: bool = True,
) -> Dict[str, Any]:
    """Trace exact `vjepa2_1_vit_base_384` shapes, parameter count, CPU latency, and slice stats."""
    if clip is None:
        raw_clip_01 = _make_structured_demo_clip(seed=seed, frames=8, height=384, width=384)
    else:
        raw_clip_01 = clip.unsqueeze(0) if clip.ndim == 4 else clip
        raw_clip_01 = raw_clip_01.detach().to(dtype=torch.float32).cpu()

    model_input_8f = imagenet_normalize_clip(raw_clip_01) if normalize_imagenet else raw_clip_01

    encoder = VJEPA21ViTB16Encoder(num_frames=8, seed=seed, frozen=True)
    predictor_spec = VJEPA21PredictorSpec()
    param_breakdown = encoder.parameter_breakdown()

    with torch.no_grad():
        t0 = time.perf_counter()
        patch_tokens_8f = encoder.patch_embed(model_input_8f)
        seq_tokens_8f, pre_ln_tokens_8f = encoder(model_input_8f, training=False, return_pre_norm=True)
        T_s = model_input_8f.shape[2] // encoder.tubelet_size
        H_p = model_input_8f.shape[3] // encoder.patch_size
        W_p = model_input_8f.shape[4] // encoder.patch_size
        grid_8f = seq_tokens_8f.reshape(model_input_8f.shape[0], T_s, H_p, W_p, encoder.embed_dim).contiguous()
        pre_ln_grid_8f = pre_ln_tokens_8f.reshape(model_input_8f.shape[0], T_s, H_p, W_p, encoder.embed_dim).contiguous()
        t1 = time.perf_counter()
        cpu_latency_ms_8f = (t1 - t0) * 1000.0

        crop_8f = grid_8f[:, 2:, 4:20, 4:20, :]
        pooled_8f = encoder.pool_masked_region(grid_8f)

    grid_np = grid_8f[0].cpu().numpy()
    pre_ln_np = pre_ln_grid_8f[0].cpu().numpy()
    l2_norms = np.linalg.norm(grid_np, axis=-1)  # Post-LayerNorm: sqrt(768) = 27.7128 at unit gamma
    pre_ln_l2_norms = np.linalg.norm(pre_ln_np, axis=-1)  # Pre-LayerNorm spatial variation
    pca_rgb = _compute_pca3_rgb(grid_np)

    slice_stats: List[Dict[str, Any]] = []
    for t_idx in range(grid_np.shape[0]):
        sl = grid_np[t_idx]
        norms_t = l2_norms[t_idx]
        pre_t = pre_ln_l2_norms[t_idx]
        slice_stats.append(
            {
                "slice_idx": t_idx,
                "frame_span": f"frames {2 * t_idx}..{2 * t_idx + 1}",
                "in_mask_half": t_idx >= 2,
                "l2_norm_mean": round(float(norms_t.mean()), 4),
                "l2_norm_std": round(float(norms_t.std()), 4),
                "pre_ln_l2_norm_mean": round(float(pre_t.mean()), 4),
                "pre_ln_l2_norm_std": round(float(pre_t.std()), 4),
                "pre_ln_l2_norm_min": round(float(pre_t.min()), 4),
                "pre_ln_l2_norm_max": round(float(pre_t.max()), 4),
                "channel_mean": round(float(sl.mean()), 6),
                "channel_std": round(float(sl.std()), 4),
                "channel_abs_max": round(float(np.abs(sl).max()), 4),
            }
        )

    frame_comparison: List[Dict[str, Any]] = [
        {
            "num_frames": 8,
            "input_shape": tuple(model_input_8f.shape),
            "token_seq_shape": tuple(seq_tokens_8f.shape),
            "grid_shape": tuple(grid_8f.shape),
            "num_tokens": int(seq_tokens_8f.shape[1]),
            "pooled_masked_shape": tuple(pooled_8f.shape),
            "cpu_latency_ms": round(cpu_latency_ms_8f, 2),
            "rope_t_range": "0..3",
            "compatible": True,
        }
    ]

    cpu_latency_ms_16f: Optional[float] = None
    if include_16frame_comparison:
        clip_16f = _make_structured_demo_clip(seed=seed, frames=16, height=384, width=384)
        inp_16f = imagenet_normalize_clip(clip_16f) if normalize_imagenet else clip_16f
        with torch.no_grad():
            s0 = time.perf_counter()
            seq_16f = encoder(inp_16f, training=False)
            grid_16f = seq_16f.reshape(1, 8, 24, 24, encoder.embed_dim).contiguous()
            s1 = time.perf_counter()
            cpu_latency_ms_16f = (s1 - s0) * 1000.0
            pooled_16f = encoder.pool_masked_region(grid_16f)
        frame_comparison.append(
            {
                "num_frames": 16,
                "input_shape": tuple(inp_16f.shape),
                "token_seq_shape": tuple(seq_16f.shape),
                "grid_shape": tuple(grid_16f.shape),
                "num_tokens": int(seq_16f.shape[1]),
                "pooled_masked_shape": tuple(pooled_16f.shape),
                "cpu_latency_ms": round(cpu_latency_ms_16f, 2),
                "rope_t_range": "0..7",
                "compatible": True,
            }
        )

    stage_shapes = [
        ("1. raw_clip", tuple(model_input_8f.shape), "8 frames RGB @ 384x384"),
        ("2. patch_embed_3d", tuple(patch_tokens_8f.shape), "Conv3d tubelet (2x16x16) + video_mod_embed -> 2,304 tokens"),
        ("3. transformer_out", tuple(seq_tokens_8f.shape), "12 RoPE blocks (12 heads, head_dim=64, 3D RoPE) + norms_block[-1]"),
        ("4. grid_4d", tuple(grid_8f.shape), "Reshaped spatio-temporal grid (4 tubelet slices x 24 x 24 x 768)"),
        ("5. mask_slice_crop", tuple(crop_8f.shape), "Last 2 slices (frames 4..7), center 16x16 patches [4:20, 4:20]"),
        ("6. pooled_masked_slots", tuple(pooled_8f.shape), "AdaptiveAvgPool2d 4x4 per masked slice -> M = 32 x 768 slots"),
    ]

    attn0 = encoder.blocks[0].attn
    return {
        "model_name": "vjepa2_1_vit_base_384",
        "checkpoint_key": "ema_encoder",
        "supports_8_frames": True,
        "weights_downloaded": False,
        "stage_shapes": stage_shapes,
        "param_count": param_breakdown["total"],
        "param_breakdown": param_breakdown,
        "cpu_latency_ms_8f": round(cpu_latency_ms_8f, 2),
        "cpu_latency_ms_16f": round(cpu_latency_ms_16f, 2) if cpu_latency_ms_16f is not None else None,
        "slice_stats": slice_stats,
        "frame_comparison": frame_comparison,
        "predictor_spec": predictor_spec.to_dict(),
        "rope_details": {
            "use_rope": True,
            "interpolate_rope": True,
            "pretrained_grid_size": attn0.pretrained_grid_size,
            "d_dim": attn0.d_dim,
            "h_dim": attn0.h_dim,
            "w_dim": attn0.w_dim,
            "unrotated_head_dims": attn0.head_dim - (attn0.d_dim + attn0.h_dim + attn0.w_dim),
            "img_temporal_dim_size": encoder.img_temporal_dim_size,
        },
        "input_clip_np": raw_clip_01[0].cpu().numpy(),
        "grid_features_np": grid_np,
        "l2_norms_4x24x24": l2_norms,
        "pre_ln_l2_norms_4x24x24": pre_ln_l2_norms,
        "pca_rgb_4x24x24x3": pca_rgb,
    }


def plot_vjepa21_feature_map(result: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Save `task4_vjepa21_feature_map_8f.png` showing frames, L2-norm heatmaps, and PCA-3 RGB maps."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clip_np = result["input_clip_np"]
    heat_norms = result.get("pre_ln_l2_norms_4x24x24", result["l2_norms_4x24x24"])
    pca_rgb = result["pca_rgb_4x24x24x3"]

    vmin = float(heat_norms.min())
    vmax = float(heat_norms.max())

    fig, axes = plt.subplots(3, 4, figsize=(15.5, 11.0), constrained_layout=True)

    im_heat = None
    for t_idx in range(4):
        frame_idx = 2 * t_idx
        rgb_frame = np.transpose(clip_np[:, frame_idx], (1, 2, 0))

        ax0 = axes[0, t_idx]
        ax0.imshow(np.clip(rgb_frame, 0.0, 1.0))
        is_masked_half = t_idx >= 2
        box_color = "#FF3B30" if is_masked_half else "#00D4FF"
        box_ls = "-" if is_masked_half else "--"
        rect0 = patches.Rectangle(
            (64, 64), 256, 256, linewidth=2.2, edgecolor=box_color, facecolor="none", linestyle=box_ls
        )
        ax0.add_patch(rect0)
        tag = "MASKED HALF" if is_masked_half else "UNMASKED HALF"
        ax0.set_title(f"Tubelet t={t_idx} (f={frame_idx}..{frame_idx+1})\n{tag}", fontsize=10, fontweight="bold")
        ax0.set_xticks([0, 64, 192, 320, 384])
        ax0.set_yticks([0, 64, 192, 320, 384])
        ax0.tick_params(labelsize=8)
        if t_idx == 0:
            ax0.set_ylabel("Input Frame (384x384)\nMask Box [64, 320)", fontsize=10, fontweight="bold")

        ax1 = axes[1, t_idx]
        im_heat = ax1.imshow(heat_norms[t_idx], cmap="viridis", vmin=vmin, vmax=vmax, origin="upper")
        rect1 = patches.Rectangle(
            (3.5, 3.5), 16.0, 16.0, linewidth=1.8, edgecolor=box_color, facecolor="none", linestyle=box_ls
        )
        ax1.add_patch(rect1)
        s_stat = result["slice_stats"][t_idx]
        pre_mean = s_stat.get("pre_ln_l2_norm_mean", s_stat["l2_norm_mean"])
        pre_std = s_stat.get("pre_ln_l2_norm_std", s_stat["l2_norm_std"])
        ax1.set_title(
            f"Pre-LN ||h||_2={pre_mean:.2f}+/-{pre_std:.2f} | Post-LN={s_stat['l2_norm_mean']:.2f}",
            fontsize=8.8,
        )
        ax1.set_xticks([0, 4, 12, 19, 23])
        ax1.set_yticks([0, 4, 12, 19, 23])
        ax1.tick_params(labelsize=8)
        if t_idx == 0:
            ax1.set_ylabel("Pre-LN Token L2 Norm\n(24x24 grid, 768-d)", fontsize=10, fontweight="bold")

        ax2 = axes[2, t_idx]
        ax2.imshow(pca_rgb[t_idx], origin="upper")
        rect2 = patches.Rectangle(
            (3.5, 3.5), 16.0, 16.0, linewidth=1.8, edgecolor=box_color, facecolor="none", linestyle=box_ls
        )
        ax2.add_patch(rect2)
        ax2.set_title(f"Post-LN PCA-3 RGB (t={t_idx})", fontsize=9.5)
        ax2.set_xticks([0, 4, 12, 19, 23])
        ax2.set_yticks([0, 4, 12, 19, 23])
        ax2.tick_params(labelsize=8)
        if t_idx == 0:
            ax2.set_ylabel("Post-LN PCA-3 RGB\n(24x24 spatial tokens)", fontsize=10, fontweight="bold")

    if im_heat is not None:
        cbar = fig.colorbar(im_heat, ax=axes[1, :].tolist(), shrink=0.88, pad=0.02)
        cbar.set_label("Pre-LN Token L2 Norm", fontsize=9.5)

    p_m = result["param_count"] / 1e6
    fig.suptitle(
        f"V-JEPA 2.1 ViT-B/16 (384x384) 8-Frame CPU Verification | "
        f"(1,3,8,384,384) -> (1,4,24,24,768) -> (1,32,768) | {p_m:.2f}M params | "
        f"CPU: {result['cpu_latency_ms_8f']:.1f} ms",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def format_vjepa21_report(result: Dict[str, Any]) -> str:
    """Format Task 4 verification metrics into a compact readable summary."""
    lines = [
        f"Model: {result['model_name']} (checkpoint_key={result['checkpoint_key']}, supports_8_frames={result['supports_8_frames']})",
        f"Params: {result['param_count']:,} ({result['param_count'] / 1e6:.2f}M, trainable={result['param_breakdown']['trainable']})",
        f"CPU runtime: 8-frame={result['cpu_latency_ms_8f']:.2f} ms"
        + (f" | 16-frame={result['cpu_latency_ms_16f']:.2f} ms" if result["cpu_latency_ms_16f"] is not None else ""),
        "",
        f"{'Stage':<24} | {'Shape':<22} | Notes",
        "-" * 92,
    ]
    for name, shape, notes in result["stage_shapes"]:
        lines.append(f"{name:<24} | {str(shape):<22} | {notes}")
    lines.extend(["", "Per-tubelet slice statistics (t=0..3):"])
    for st in result["slice_stats"]:
        lines.append(
            f"  t={st['slice_idx']} ({st['frame_span']}, mask={st['in_mask_half']}): "
            f"Post-LN L2={st['l2_norm_mean']:.4f}+/-{st['l2_norm_std']:.4f} | "
            f"Pre-LN L2={st['pre_ln_l2_norm_mean']:.4f}+/-{st['pre_ln_l2_norm_std']:.4f}, "
            f"ch_mean={st['channel_mean']:+.6f}, ch_std={st['channel_std']:.4f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    res = trace_vjepa21_8frame_feature_map()
    print(format_vjepa21_report(res))
    fig_path = Path("outputs/figures/task4_vjepa21_feature_map_8f.png")
    plot_vjepa21_feature_map(res, fig_path)
    print(f"Saved figure -> {fig_path}")
