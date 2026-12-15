"""Fake slot features with answers hidden in known slots, to check Delta before real z and p exist.

Each clip has two rows, one per query, like the real data:
  q = 0 asks b. b is hidden only in the residual r[cue_slot], so swapping p -> r there should
        help (Delta close to ln 2 = 0.69).
  q = 1 asks c. c is in p[context_slot] (predictable from context) and therefore in z, but not
        in r. Swapping that slot to r removes c, so Delta should be negative.
  Distractor slots have large residuals that carry nothing. They top the residual-norm ranking
  but should get Delta close to 0.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch


def make_fake_slots(
    n_clips: int = 400,
    num_slots: int = 32,
    dim: int = 128,
    cue_slot: int = 5,
    context_slot: int = 9,
    distractor_slots: Sequence[int] = tuple(range(20, 28)),
    signal: float = 1.5,
    signal_dims: int = 16,
    residual_noise: float = 0.3,
    distractor_scale: float = 1.5,
    seed: int = 17,
) -> Dict[str, Any]:
    """Return per-row tensors p, r of shape (2 * n_clips, num_slots, dim) plus task_id, y, scene_id."""
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, 2, (n_clips,), generator=g)
    c = torch.randint(0, 2, (n_clips,), generator=g)

    p = torch.randn(n_clips, num_slots, dim, generator=g)
    r = residual_noise * torch.randn(n_clips, num_slots, dim, generator=g)
    p[:, context_slot, :signal_dims] += signal * (2.0 * c.float() - 1.0)[:, None]
    r[:, cue_slot, :signal_dims] += signal * (2.0 * b.float() - 1.0)[:, None]
    dist = list(distractor_slots)
    r[:, dist] = distractor_scale * torch.randn(n_clips, len(dist), dim, generator=g)

    # Row 2k asks b about clip k, row 2k + 1 asks c about the same clip.
    return {
        "p": p.repeat_interleave(2, dim=0),
        "r": r.repeat_interleave(2, dim=0),
        "task_id": torch.tensor([0, 1] * n_clips, dtype=torch.long),
        "y": torch.stack([b, c], dim=1).reshape(-1).float(),
        "scene_id": [f"scene_{k:04d}" for k in range(n_clips) for _ in range(2)],
        "cue_slot": cue_slot,
        "context_slot": context_slot,
        "distractor_slots": dist,
    }
