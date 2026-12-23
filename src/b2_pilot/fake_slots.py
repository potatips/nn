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


def make_toy_manifest(n_train: int = 400, n_dev: int = 200, seed: int = 2027) -> Dict[str, Any]:
    """A small split manifest with the same row schema as manifests/b2_grouped_split_*.json.

    Each scene has a hint h, a signal c, and two clips: high predictability (b = h in 90% of
    scenes) and low predictability (b independent of h). Each clip has one row per query.
    """
    g = torch.Generator().manual_seed(seed)
    rows = []
    for k in range(n_train + n_dev):
        split = "train" if k < n_train else "dev"
        h, c, b_low = (int(v) for v in torch.randint(0, 2, (3,), generator=g))
        b_high = h if float(torch.rand((), generator=g)) < 0.9 else 1 - h
        scene = f"scene_{k:04d}"
        for pred, b in (("high", b_high), ("low", b_low)):
            for util in ("high", "low"):
                rows.append(
                    {
                        "row_id": f"{scene}_{pred}_{util}",
                        "clip_id": f"{scene}_{pred}",
                        "scene_id": scene,
                        "split": split,
                        "fold": k % 2,
                        "predictability": pred,
                        "utility": util,
                        "h": h,
                        "b": b,
                        "c": c,
                        "label": b if util == "high" else c,
                    }
                )
    return {"schema_version": "toy", "rows": rows}


def make_fake_clip_features(
    h: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_slots: int = 32,
    dim: int = 128,
    hint_slot: int = 2,
    signal_slot: int = 9,
    cue_slot: int = 5,
    signal: float = 1.5,
    marker: float = 1.5,
    leak: float = 0.0,
    signal_dims: int = 16,
    residual_noise: float = 0.3,
    seed: int = 17,
) -> Dict[str, torch.Tensor]:
    """Fake per-clip z and p with known content, to check the task-13 probes.

    p (what the context predicts) holds the hint h in p[hint_slot] and the signal c in
    p[signal_slot]. The marker b is only in the residual r[cue_slot] with strength `marker`,
    and z = p + r. leak > 0 also puts b into p[cue_slot], like a mask that lets the marker through.
    """
    g = torch.Generator().manual_seed(seed)
    n = h.shape[0]

    def pm(v: torch.Tensor) -> torch.Tensor:
        return (2.0 * v.float() - 1.0)[:, None]

    p = torch.randn(n, num_slots, dim, generator=g)
    r = residual_noise * torch.randn(n, num_slots, dim, generator=g)
    p[:, hint_slot, :signal_dims] += signal * pm(h)
    p[:, signal_slot, :signal_dims] += signal * pm(c)
    p[:, cue_slot, :signal_dims] += leak * pm(b)
    r[:, cue_slot, :signal_dims] += marker * pm(b)
    return {"p": p, "z": p + r}
