"""Task 13 probes: check that the cached slot features carry what B2 needs, before training B2.

The proposal's sanity checks (page 6), run on the low-predictability clips:
  1. Context probe: the predictive slots p must read the hint h.
  2. Masked marker: p must not read the marker bit b, so its balanced accuracy (BA) stays at
     chance. If it does not, the mask lets the marker through and the predictive gap is fake.
  3. Full-observed: a higher-capacity probe on the observed slots z must reach at least 80 BA
     on b on development. If not, the marker is not in the features and no allocator can help.
Report-only rows: p -> b on high predictability (with check 2, a rough preview of the gap G),
a linear z -> b probe, the B2 decoder architecture as a z -> b probe, and p / z -> c (the
low-utility query needs c).

The higher-capacity probe ("best") is the linear probe or a slot-wise MLP, whichever has the lower
BCE on held-out train scenes. With about 1,000 train clips of 4,096 numbers, neural probes are
easily weaker than a tuned linear one. On fake data at pilot size, the B2 decoder architecture
reached 66 BA and an MLP on all slots flattened 88 BA where the linear probe reached 100, and
neither read a marker coded as an XOR of two directions. The slot-wise MLP (a small hidden layer
per slot) matched the linear probe and read the XOR marker (89 BA vs 50). On smaller data it falls
behind the linear probe again, which is why "best" keeps the linear probe as a candidate: check 3
must not fail just because a neural probe underfits.

A probe that learns nothing also scores at chance, so check 2 alone cannot tell "p has no b"
from "the probe failed". Each check-2 probe therefore has a sensitivity control: the same kind of
probe must reach the full-observed bar on z -> b. If it does not, that check is reported as
invalid, not passed. Check 2 passes only if at least one of its probes is valid and none fails.

Probes train on train and are scored on dev; nothing is chosen on dev. The linear probe picks
its L2 weight by 2-fold cross-validation over train scenes, and the neural probes stop early on
held-out train scenes. The 95% intervals resample dev scenes. With about 300 dev clips an
interval is roughly +-6 BA wide, so check 2 cannot rule out a leak smaller than that.

Feature files, one per split, come from task 12: a torch .pt or a .npz holding
  z, p:     float [clips, 32, 128], after the frozen PCA and ridge
  clip_id:  the clip of each row, as in the split manifest
Labels (h, b, c, predictability, scene) are read from the split manifest, never the feature file.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b2_foundations.task1_toy_pipeline import B2TaskDecoder
from b2_pilot.swap_delta import grouped_folds

L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


PROBE_KINDS = ("linear", "slot_mlp", "best", "transformer")


@dataclass(frozen=True)
class ProbeSpec:
    name: str
    features: str  # "p" or "z"
    target: str  # "h", "b" or "c"
    subset: str  # predictability of the clips used: "low" or "high"
    probe: str  # one of PROBE_KINDS
    min_ba: Optional[float] = None  # pass if dev BA >= min_ba
    chance: bool = False  # pass if the dev 95% interval contains 50
    control: Optional[str] = None  # chance checks: a probe of the same kind on z -> b ...
    control_min_ba: Optional[float] = None  # ... that must reach this BA, or the check is invalid
    note: str = ""


def default_specs(hint_min_ba: float = 70.0, full_observed_min_ba: float = 80.0) -> Tuple[ProbeSpec, ...]:
    """The task-13 probes. hint_min_ba is our own bar: the proposal only says the hint must be readable."""
    bar = full_observed_min_ba
    return (
        ProbeSpec("context_hint", "p", "h", "low", "linear", min_ba=hint_min_ba, note="p reads the hint"),
        ProbeSpec("full_observed", "z", "b", "low", "best", min_ba=bar, note="z reads b (ceiling)"),
        ProbeSpec("raw_linear", "z", "b", "low", "linear", note="report; control for marker_leak_linear"),
        ProbeSpec(
            "marker_leak_linear", "p", "b", "low", "linear", chance=True, control="raw_linear", control_min_ba=bar,
            note="p must not see b",
        ),
        ProbeSpec(
            "marker_leak_best", "p", "b", "low", "best", chance=True, control="full_observed", control_min_ba=bar,
            note="p must not see b, also nonlinearly",
        ),
        ProbeSpec("decoder_z", "z", "b", "low", "transformer", note="report; B2 decoder architecture as a probe"),
        ProbeSpec("predictive_high", "p", "b", "high", "linear", note="about 90 expected, via the hint"),
        ProbeSpec("signal_p", "p", "c", "low", "linear", note="low-utility query needs c in p"),
        ProbeSpec("signal_z", "z", "c", "low", "linear", note="report only"),
    )


@dataclass
class NeuralProbeConfig:
    """AdamW with early stopping on held-out train scenes, shared by the MLP and transformer probes."""

    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-2
    max_epochs: int = 30
    patience: int = 5
    holdout: float = 0.2  # share of train scenes held out for early stopping
    seed: int = 17


@dataclass
class TransformerProbeConfig(NeuralProbeConfig):
    """Same capacity and starting recipe as the B2 decoder (proposal page 5)."""


@dataclass
class SlotMLPProbeConfig(NeuralProbeConfig):
    """A hidden layer of `hidden` units per slot (own weights per slot), then one linear output."""

    hidden: int = 16
    dropout: float = 0.1
    lr: float = 1e-3
    max_epochs: int = 300
    patience: int = 20


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_split_features(path: str | Path) -> Dict[str, Any]:
    """Read one split's z, p and clip_id from a .pt or .npz file and check the shapes."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as d:
            raw = {"z": torch.from_numpy(d["z"]), "p": torch.from_numpy(d["p"]), "clip_id": d["clip_id"].tolist()}
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    z, p, clip_id = raw["z"].float(), raw["p"].float(), [str(c) for c in raw["clip_id"]]
    if z.ndim != 3 or z.shape != p.shape:
        raise ValueError(f"{path}: z {tuple(z.shape)} and p {tuple(p.shape)} must both be [clips, slots, dim]")
    if len(clip_id) != z.shape[0]:
        raise ValueError(f"{path}: {len(clip_id)} clip ids for {z.shape[0]} rows")
    if len(set(clip_id)) != len(clip_id):
        raise ValueError(f"{path}: clip ids repeat")
    if not (torch.isfinite(z).all() and torch.isfinite(p).all()):
        raise ValueError(f"{path}: z or p has NaN or inf")
    return {"z": z, "p": p, "clip_id": clip_id}


def clip_labels(manifest: Dict[str, Any], clip_ids: Sequence[str], split: Optional[str] = None) -> Dict[str, Any]:
    """Look up scene, predictability, h, b and c for each clip in the manifest's rows."""
    keys = ("scene_id", "split", "predictability", "h", "b", "c")
    by_clip: Dict[str, Dict[str, Any]] = {}
    for row in manifest["rows"]:
        info = {k: row[k] for k in keys}
        old = by_clip.setdefault(row["clip_id"], info)
        if old != info:
            raise ValueError(f"manifest rows disagree for clip {row['clip_id']}")
    missing = [c for c in clip_ids if c not in by_clip]
    if missing:
        raise KeyError(f"{len(missing)} clip ids are not in the manifest, e.g. {missing[:3]}")
    rows = [by_clip[c] for c in clip_ids]
    if split is not None:
        wrong = [c for c, r in zip(clip_ids, rows) if r["split"] != split]
        if wrong:
            raise ValueError(f"{len(wrong)} clips are not in split {split!r}, e.g. {wrong[:3]}")
    out: Dict[str, Any] = {"scene_id": [r["scene_id"] for r in rows]}
    out["predictability"] = [r["predictability"] for r in rows]
    for k in ("h", "b", "c"):
        out[k] = torch.tensor([float(r[k]) for r in rows])
    return out


def split_data(manifest: Dict[str, Any], features: Dict[str, Any], split: str) -> Dict[str, Any]:
    return {**features, **clip_labels(manifest, features["clip_id"], split)}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def balanced_accuracy(y: torch.Tensor | np.ndarray, pred: torch.Tensor | np.ndarray) -> float:
    """Balanced accuracy on the 0-100 scale."""
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    if y.all() or (~y).all():
        raise ValueError("balanced accuracy needs both classes")
    return 50.0 * (float(pred[y].mean()) + float((~pred[~y]).mean()))


def scene_bootstrap_ci(
    y: torch.Tensor | np.ndarray,
    pred: torch.Tensor | np.ndarray,
    scene_ids: Sequence[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> Tuple[float, float]:
    """95% percentile interval of balanced accuracy, resampling whole scenes."""
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    scenes, idx = np.unique(np.asarray(scene_ids), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(scenes), np.full(len(scenes), 1.0 / len(scenes)), size=n_boot)
    w = counts[:, idx].astype(np.float64)  # (n_boot, rows): how often each row is drawn
    pos, neg = w @ y, w @ ~y
    ok = (pos > 0) & (neg > 0)
    tpr = (w @ (y & pred))[ok] / pos[ok]
    tnr = (w @ (~y & ~pred))[ok] / neg[ok]
    lo, hi = np.percentile(50.0 * (tpr + tnr), [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _standardize(train: torch.Tensor, *others: torch.Tensor) -> List[torch.Tensor]:
    mean, std = train.mean(0), train.std(0).clamp_min(1e-6)
    return [(x - mean) / std for x in (train, *others)]


def fit_logistic(x: torch.Tensor, y: torch.Tensor, l2: float, max_iter: int = 300) -> Tuple[torch.Tensor, torch.Tensor]:
    """L2-penalised logistic regression, full batch, LBFGS in float64. Returns (w, b)."""
    x, y = x.double(), y.double()
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w + b, y) + l2 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def linear_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    scenes_train: Sequence[str],
    x_eval: torch.Tensor,
    l2_grid: Sequence[float] = L2_GRID,
    seed: int = 17,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Logistic regression on all slots flattened. L2 is picked by 2-fold CV over train scenes."""
    x_train, x_eval = x_train.flatten(1), x_eval.flatten(1)
    folds = grouped_folds(scenes_train, seed)
    cv_bce = {}
    for l2 in l2_grid:
        losses = []
        for k in (0, 1):
            fit, held = folds != k, folds == k
            xa, xb = _standardize(x_train[fit], x_train[held])
            w, b = fit_logistic(xa, y_train[fit], l2)
            losses.append(F.binary_cross_entropy_with_logits(xb.double() @ w + b, y_train[held].double()).item())
        cv_bce[l2] = sum(losses) / len(losses)
    best = min(cv_bce, key=cv_bce.get)
    xa, xe = _standardize(x_train, x_eval)
    w, b = fit_logistic(xa, y_train, best)
    return (xe.double() @ w + b).float(), {"l2": best, "cv_bce": round(cv_bce[best], 4)}


def holdout_mask(scene_ids: Sequence[str], share: float, seed: int) -> torch.Tensor:
    """Mark the rows of a random `share` of scenes (at least one, never all) as held out."""
    scenes = sorted(set(scene_ids))
    if len(scenes) < 2:
        raise ValueError("early stopping needs at least two train scenes")
    order = torch.randperm(len(scenes), generator=torch.Generator().manual_seed(seed)).tolist()
    n_held = min(len(scenes) - 1, max(1, round(share * len(scenes))))
    held = {scenes[i] for i in order[:n_held]}
    return torch.tensor([s in held for s in scene_ids])


def _fit_early_stopping(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    held: torch.Tensor,
    cfg: NeuralProbeConfig,
) -> Dict[str, Any]:
    """AdamW with BCE on the rows not held out; keep the epoch with the lowest held-out BCE.

    x and y are on the model's device; held is a CPU bool mask over the rows of x.
    """
    device = x.device
    fit_idx, held_idx = (~held).nonzero().squeeze(1), held.nonzero().squeeze(1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    best_bce, best_state, best_epoch, bad, epochs = float("inf"), None, 0, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        epochs = epoch
        model.train()
        perm = fit_idx[torch.randperm(len(fit_idx), generator=gen)]
        for s in range(0, len(perm), cfg.batch_size):
            batch = perm[s : s + cfg.batch_size].to(device)
            loss = F.binary_cross_entropy_with_logits(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        held_bce = F.binary_cross_entropy_with_logits(_predict(model, x[held_idx]), y[held_idx]).item()
        if held_bce < best_bce:
            best_bce, best_state, best_epoch, bad = held_bce, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is None:
        raise RuntimeError("held-out BCE was never finite; check the features for extreme values")
    model.load_state_dict(best_state)
    return {"epochs": epochs, "best_epoch": best_epoch, "held_bce": round(best_bce, 4)}


def _predict(model: nn.Module, x: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[s : s + chunk]) for s in range(0, x.shape[0], chunk)])


class _SlotMLP(nn.Module):
    """Each slot has its own (dim -> hidden) layer; the hidden units of all slots feed one linear output."""

    def __init__(self, num_slots: int, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(num_slots, dim, hidden) / dim**0.5)
        self.b1 = nn.Parameter(torch.zeros(num_slots, hidden))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(num_slots * hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(torch.einsum("nmd,mdh->nmh", x, self.w1) + self.b1)
        return self.out(self.drop(h).flatten(1)).squeeze(-1)


class _DecoderProbe(nn.Module):
    """B2TaskDecoder with every slot typed as p and a single fixed query."""

    def __init__(self, num_slots: int, dim: int):
        super().__init__()
        self.decoder = B2TaskDecoder(
            num_slots=num_slots, d_model=dim, nhead=4, dim_feedforward=256, num_layers=2, num_tasks=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, m, _ = x.shape
        types = torch.zeros(n, m, device=x.device)
        task = torch.zeros(n, dtype=torch.long, device=x.device)
        return self.decoder(x, types, task).squeeze(-1)


def slot_mlp_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    scenes_train: Sequence[str],
    x_eval: torch.Tensor,
    cfg: Optional[SlotMLPProbeConfig] = None,
    device: str = "cpu",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Slot-wise MLP on features standardized with train statistics, early-stopped on held-out train scenes."""
    cfg = cfg or SlotMLPProbeConfig()
    n, m, d = x_train.shape
    flat_train, flat_eval = _standardize(x_train.flatten(1), x_eval.flatten(1))
    xs, xe = flat_train.view(n, m, d), flat_eval.view(-1, m, d)
    held = holdout_mask(scenes_train, cfg.holdout, cfg.seed)
    torch.manual_seed(cfg.seed)
    model = _SlotMLP(m, d, cfg.hidden, cfg.dropout).to(device)
    info = _fit_early_stopping(model, xs.to(device), y_train.float().to(device), held, cfg)
    return _predict(model, xe.to(device)).cpu(), info


def best_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    scenes_train: Sequence[str],
    x_eval: torch.Tensor,
    cfg: Optional[SlotMLPProbeConfig] = None,
    device: str = "cpu",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """The linear or the slot-wise MLP probe, whichever has the lower BCE on held-out train scenes.

    Both are scored on the same held-out scenes, the ones the slot MLP early-stops on. For the
    comparison the linear probe is fit on the other train scenes; if it wins it is refit on all of
    train. The slot MLP's held-out BCE is slightly optimistic, since it also picked the epoch.
    """
    cfg = cfg or SlotMLPProbeConfig()
    held = holdout_mask(scenes_train, cfg.holdout, cfg.seed)
    fit_scenes = [s for s, h in zip(scenes_train, held.tolist()) if not h]
    lin_held, _ = linear_probe(x_train[~held], y_train[~held], fit_scenes, x_train[held])
    lin_bce = F.binary_cross_entropy_with_logits(lin_held.double(), y_train[held].double()).item()
    mlp_out, mlp_info = slot_mlp_probe(x_train, y_train, scenes_train, x_eval, cfg, device)
    scores = {"held_bce_linear": round(lin_bce, 4), "held_bce_slot_mlp": mlp_info["held_bce"]}
    if lin_bce <= mlp_info["held_bce"]:
        out, info = linear_probe(x_train, y_train, scenes_train, x_eval)
        return out, {"chosen": "linear", **scores, **info}
    return mlp_out, {"chosen": "slot_mlp", **scores, **mlp_info}


def transformer_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    scenes_train: Sequence[str],
    x_eval: torch.Tensor,
    cfg: Optional[TransformerProbeConfig] = None,
    device: str = "cpu",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """The B2 decoder architecture with every slot typed as p and one fixed query, trained with BCE."""
    cfg = cfg or TransformerProbeConfig()
    n, m, d = x_train.shape
    flat_train, flat_eval = _standardize(x_train.flatten(1), x_eval.flatten(1))
    xs, xe = flat_train.view(n, m, d), flat_eval.view(-1, m, d)
    held = holdout_mask(scenes_train, cfg.holdout, cfg.seed)
    torch.manual_seed(cfg.seed)
    model = _DecoderProbe(m, d).to(device)
    info = _fit_early_stopping(model, xs.to(device), y_train.float().to(device), held, cfg)
    return _predict(model, xe.to(device)).cpu(), info


# ---------------------------------------------------------------------------
# Running the checks
# ---------------------------------------------------------------------------


def _subset(data: Dict[str, Any], predictability: str) -> torch.Tensor:
    return torch.tensor([v == predictability for v in data["predictability"]])


def run_probe(
    spec: ProbeSpec,
    train: Dict[str, Any],
    dev: Dict[str, Any],
    mlp_cfg: Optional[SlotMLPProbeConfig] = None,
    tf_cfg: Optional[TransformerProbeConfig] = None,
    device: str = "cpu",
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Train one probe on train, score it on dev. A chance check's control is applied by run_probes."""
    tr, dv = _subset(train, spec.subset), _subset(dev, spec.subset)
    scenes_tr = [s for s, keep in zip(train["scene_id"], tr.tolist()) if keep]
    scenes_dv = [s for s, keep in zip(dev["scene_id"], dv.tolist()) if keep]
    x_tr, x_dv = train[spec.features][tr], dev[spec.features][dv]
    y_tr, y_dv = train[spec.target][tr], dev[spec.target][dv]

    if spec.probe == "linear":
        out, info = linear_probe(x_tr, y_tr, scenes_tr, x_dv)
    elif spec.probe == "slot_mlp":
        out, info = slot_mlp_probe(x_tr, y_tr, scenes_tr, x_dv, mlp_cfg, device)
    elif spec.probe == "best":
        out, info = best_probe(x_tr, y_tr, scenes_tr, x_dv, mlp_cfg, device)
    elif spec.probe == "transformer":
        out, info = transformer_probe(x_tr, y_tr, scenes_tr, x_dv, tf_cfg, device)
    else:
        raise ValueError(f"unknown probe {spec.probe!r}; expected one of {PROBE_KINDS}")

    pred = (out > 0).numpy()
    ba = balanced_accuracy(y_dv.numpy(), pred)
    lo, hi = scene_bootstrap_ci(y_dv.numpy(), pred, scenes_dv, n_boot=n_boot)
    if spec.chance:
        check, passed, rule = "chance", lo <= 50.0 <= hi, "95% CI contains 50"
    elif spec.min_ba is not None:
        check, passed, rule = "min_ba", ba >= spec.min_ba, f"BA >= {spec.min_ba:g}"
    else:
        check, passed, rule = "report", None, "report"
    return {
        "name": spec.name,
        "features": spec.features,
        "target": spec.target,
        "subset": spec.subset,
        "probe": spec.probe,
        "n_train": int(tr.sum()),
        "n_dev": int(dv.sum()),
        "ba": round(ba, 2),
        "ci_low": round(lo, 2),
        "ci_high": round(hi, 2),
        "check": check,
        "rule": rule,
        "passed": passed,
        "note": spec.note,
        "info": info,
    }


def apply_controls(specs: Sequence[ProbeSpec], results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mark a chance check invalid (passed = None) when its control probe stays below control_min_ba."""
    by_name = {r["name"]: r for r in results}
    out = []
    for spec, r in zip(specs, results):
        r = dict(r)
        if spec.chance and spec.control is not None:
            ctrl = by_name[spec.control]
            r["control"] = spec.control
            if spec.control_min_ba is not None and ctrl["ba"] < spec.control_min_ba:
                r["passed"] = None
                r["rule"] = f"invalid: {spec.control} {ctrl['ba']:.1f} < {spec.control_min_ba:g}"
        out.append(r)
    return out


def run_probes(
    train: Dict[str, Any],
    dev: Dict[str, Any],
    specs: Optional[Sequence[ProbeSpec]] = None,
    mlp_cfg: Optional[SlotMLPProbeConfig] = None,
    tf_cfg: Optional[TransformerProbeConfig] = None,
    device: str = "cpu",
    n_boot: int = 2000,
) -> List[Dict[str, Any]]:
    specs = list(specs or default_specs())
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("probe names repeat")
    for s in specs:
        if s.control is not None and s.control not in names:
            raise ValueError(f"{s.name}: control {s.control!r} is not among the probes")
    results = [run_probe(s, train, dev, mlp_cfg, tf_cfg, device, n_boot) for s in specs]
    return apply_controls(specs, results)


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """all_passed: no gated check failed, and if there are chance checks, at least one of them is valid."""
    by_name = {r["name"]: r for r in results}
    gated = [r for r in results if r["check"] != "report"]
    failed = [r["name"] for r in gated if r["passed"] is False]
    invalid = [r["name"] for r in gated if r["passed"] is None]
    chance = [r for r in gated if r["check"] == "chance"]
    chance_ok = not chance or any(r["passed"] is not None for r in chance)
    out: Dict[str, Any] = {"all_passed": not failed and chance_ok, "failed": failed, "invalid": invalid}
    if not chance_ok:
        out["reason"] = "no valid marker-leak check: no probe could read b even from z"
    if "predictive_high" in by_name and "marker_leak_linear" in by_name:
        # Rough preview only: G itself is measured with the predictive-only decoder.
        out["gap_preview"] = round(by_name["predictive_high"]["ba"] - by_name["marker_leak_linear"]["ba"], 2)
    return out


def format_table(results: Sequence[Dict[str, Any]]) -> str:
    head = f"{'probe':<20} {'input':<6} {'subset':<7} {'kind':<11} {'BA':>6}  {'95% CI':<15} {'rule':<33} result"
    lines = [head, "-" * len(head)]
    for r in results:
        if r["check"] == "report":
            verdict = "-"
        else:
            verdict = {True: "PASS", False: "FAIL", None: "INVALID"}[r["passed"]]
        ci = f"[{r['ci_low']:.1f}, {r['ci_high']:.1f}]"
        lines.append(
            f"{r['name']:<20} {r['features'] + '->' + r['target']:<6} {r['subset']:<7} {r['probe']:<11} "
            f"{r['ba']:>6.1f}  {ci:<15} {r['rule']:<33} {verdict}"
        )
    return "\n".join(lines)


def save_csv(results: Sequence[Dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "name", "features", "target", "subset", "probe", "n_train", "n_dev", "ba", "ci_low", "ci_high",
        "check", "rule", "passed", "control", "note", "info",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({**r, "info": json.dumps(r["info"])})
    return path


def fake_split_data(manifest: Dict[str, Any], split: str, seed: int, **fake_kwargs: Any) -> Dict[str, Any]:
    """Fake z and p for every clip of a split, using the manifest's own labels."""
    from b2_pilot.fake_slots import make_fake_clip_features

    clip_ids = sorted({r["clip_id"] for r in manifest["rows"] if r["split"] == split})
    labels = clip_labels(manifest, clip_ids, split)
    feats = make_fake_clip_features(labels["h"], labels["b"], labels["c"], seed=seed, **fake_kwargs)
    return {**feats, "clip_id": clip_ids, **labels}


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 13 probes on cached B2 slot features.")
    ap.add_argument("--manifest", default="manifests/b2_grouped_split_1200_300_400.json")
    ap.add_argument("--train", help="train features (.pt or .npz) with z, p, clip_id")
    ap.add_argument("--dev", help="dev features (.pt or .npz) with z, p, clip_id")
    ap.add_argument("--fake", action="store_true", help="use fake features for the manifest's clips")
    ap.add_argument("--fake-leak", type=float, default=0.0, help="fake only: how much b leaks into p")
    ap.add_argument("--fake-marker", type=float, default=1.5, help="fake only: strength of b in r")
    ap.add_argument("--hint-min-ba", type=float, default=70.0)
    ap.add_argument("--full-observed-min-ba", type=float, default=80.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--csv", help="write the result table here")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    if args.fake:
        kw = {"leak": args.fake_leak, "marker": args.fake_marker}
        train, dev = fake_split_data(manifest, "train", 17, **kw), fake_split_data(manifest, "dev", 43, **kw)
    elif args.train and args.dev:
        train = split_data(manifest, load_split_features(args.train), "train")
        dev = split_data(manifest, load_split_features(args.dev), "dev")
    else:
        ap.error("give --train and --dev, or --fake")

    print(f"train clips {len(train['clip_id'])}, dev clips {len(dev['clip_id'])}, slots {tuple(train['z'].shape[1:])}")
    specs = default_specs(args.hint_min_ba, args.full_observed_min_ba)
    results = run_probes(train, dev, specs, device=args.device)
    print(format_table(results))
    for r in results:
        print(f"  {r['name']}: {r['info']}")
    summary = summarize(results)
    print("summary:", summary)
    if args.csv:
        print("wrote", save_csv(results, args.csv))


if __name__ == "__main__":
    main()
