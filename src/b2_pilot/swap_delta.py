"""Reference decoders and paired swap gain Delta for B2 (proposal p.5, section 2, steps 1-2).

Step 1, reference decoders. Train rows are split into two scene-grouped folds. One decoder is
fit on each fold with BCE on a mix of three input kinds, then frozen:
  - predictive-only: all 32 slots hold p,
  - raw-only: all 32 slots hold z = p + r,
  - random legal replacement: p with 1..K slots replaced by r.
Each decoder scores the rows of the other fold, so no row is scored by a decoder that saw its
label. PCA and ridge are fit upstream on all train features and are shared by both folds.

Step 2, paired interventions. Each scored row gets up to 8 candidate slots: half by residual
magnitude, half uniform, topped up with uniform slots after removing duplicates. For candidate
i one background S_-i is drawn: K - 1 residual slots at other positions. The frozen decoder
scores two inputs that differ only in slot i:

    Delta_i = BCE(D_ref(S_-i, p_i, q), y) - BCE(D_ref(S_-i, r_i, q), y)

Delta_i > 0 means r_i in slot i lowers the task loss; Delta_i < 0 means it hurts. With K = 8
both inputs stay within the budget: 7 residual slots, then 8.

The decoder is B2TaskDecoder from b2_foundations (2 layers, width 128, 4 heads, FFN 256). Its
slot-type bit is 1 for a slot holding r and 0 for a slot holding a full vector (p, or z in
raw-only inputs).

Optional calibration (not in the proposal, off by default): after training, one temperature T is
fit on dev data and every logit is divided by T. Delta is a difference of two losses, so a decoder
that is more confident than it should be inflates |Delta|.
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from b2_foundations.task1_toy_pipeline import B2TaskDecoder

TYPE_FULL = 0  # slot holds p, or z in raw-only inputs
TYPE_RESIDUAL = 1  # slot holds r

MODE_PREDICTIVE, MODE_RAW, MODE_REPLACE = 0, 1, 2
MODE_NAMES = {MODE_PREDICTIVE: "predictive", MODE_RAW: "raw", MODE_REPLACE: "replace"}

SOURCE_NORM, SOURCE_UNIFORM, SOURCE_FILL = 0, 1, 2
SOURCE_NAMES = {SOURCE_NORM: "norm", SOURCE_UNIFORM: "uniform", SOURCE_FILL: "fill"}


@dataclass(frozen=True)
class RefDecoderConfig:
    """Training recipe for reference decoders (proposal p.5, step 4 recipe)."""

    k_max: int = 8
    num_tasks: int = 2
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-2
    max_epochs: int = 30
    patience: int = 5
    seed: int = 17
    early_stop: bool = True  # stop on dev BCE with `patience` (needs val)
    calibrate: bool = False  # fit a temperature on dev after training (needs val); not in the proposal


def grouped_folds(scene_ids: Sequence[str], seed: int = 17) -> torch.Tensor:
    """Assign each row to fold 0 or 1 so that all rows of a scene share a fold."""
    scenes = sorted(set(scene_ids))
    random.Random(seed).shuffle(scenes)
    fold_of = {s: i % 2 for i, s in enumerate(scenes)}
    return torch.tensor([fold_of[s] for s in scene_ids], dtype=torch.long)


def sample_reference_inputs(
    p: torch.Tensor, r: torch.Tensor, k_max: int, generator: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw one input per row: predictive-only, raw-only or random replacement, 1/3 each.

    Returns slot vectors (N, M, D) and slot-type bits (N, M) as float.
    """
    n, m, _ = p.shape
    mode = torch.randint(0, 3, (n,), generator=generator)
    k = torch.randint(1, k_max + 1, (n,), generator=generator)
    rank = torch.rand(n, m, generator=generator).argsort(dim=1).argsort(dim=1)
    replaced = (rank < k[:, None]) & (mode == MODE_REPLACE)[:, None]
    raw = mode == MODE_RAW

    replaced = replaced.to(p.device)
    raw = raw.to(p.device)
    x = torch.where(replaced[..., None], r, p)
    x = torch.where(raw[:, None, None], p + r, x)
    return x, replaced.float()


def _logits(
    decoder: nn.Module,
    x: torch.Tensor,
    slot_type: torch.Tensor,
    task_id: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat(
            [
                decoder(x[s : s + batch_size], slot_type[s : s + batch_size], task_id[s : s + batch_size]).squeeze(-1)
                for s in range(0, x.shape[0], batch_size)
            ]
        )


def _mean_bce(
    decoder: nn.Module,
    x: torch.Tensor,
    slot_type: torch.Tensor,
    task_id: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 512,
) -> float:
    logits = _logits(decoder, x, slot_type, task_id, batch_size)
    return F.binary_cross_entropy_with_logits(logits, y).item()


class TemperatureScaled(nn.Module):
    """A frozen decoder whose logits are divided by a temperature fit on dev data."""

    def __init__(self, decoder: nn.Module, temperature: float):
        super().__init__()
        self.decoder = decoder
        self.register_buffer("temperature", torch.tensor(float(temperature)))

    def forward(self, slot_vectors: torch.Tensor, slot_type_mask: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        return self.decoder(slot_vectors, slot_type_mask, task_id) / self.temperature


def fit_temperature(
    decoder: nn.Module,
    x: torch.Tensor,
    slot_type: torch.Tensor,
    task_id: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 512,
) -> float:
    """Return the temperature T > 0 that minimises the BCE of logits / T on the given (dev) inputs."""
    logits = _logits(decoder, x, slot_type, task_id, batch_size).detach().cpu().double()
    target = y.detach().cpu().double()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.exp(), target)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def train_reference_decoder(
    p: torch.Tensor,
    r: torch.Tensor,
    task_id: torch.Tensor,
    y: torch.Tensor,
    cfg: RefDecoderConfig = RefDecoderConfig(),
    val: Optional[Dict[str, torch.Tensor]] = None,
    device: str = "cpu",
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """Fit one reference decoder with BCE on mixed inputs, then freeze it.

    `val` (keys p, r, task_id, y) is dev data. Its mixed inputs are drawn once, so the dev loss is
    comparable across epochs. With `cfg.early_stop` training stops after `cfg.patience` epochs
    without improvement and keeps the best epoch; otherwise it runs `cfg.max_epochs`. With
    `cfg.calibrate` a temperature is fit on the same dev inputs and the returned decoder is a
    TemperatureScaled wrapper.
    """
    if cfg.calibrate and val is None:
        raise ValueError("cfg.calibrate needs dev data (val)")
    dev = torch.device(device)
    p, r, task_id, y = p.to(dev), r.to(dev), task_id.to(dev), y.float().to(dev)
    n, m, d = p.shape

    torch.manual_seed(cfg.seed)
    decoder = B2TaskDecoder(
        num_slots=m, d_model=d, nhead=4, dim_feedforward=256, num_layers=2, num_tasks=cfg.num_tasks
    ).to(dev)
    opt = torch.optim.AdamW(decoder.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)

    val_inputs = None
    if val is not None:
        vp, vr = val["p"].to(dev), val["r"].to(dev)
        vx, vt = sample_reference_inputs(vp, vr, cfg.k_max, torch.Generator().manual_seed(cfg.seed + 1))
        val_inputs = (vx, vt, val["task_id"].to(dev), val["y"].float().to(dev))

    history: Dict[str, List[float]] = {"train_bce": [], "val_bce": [], "temperature": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0
    for _ in range(cfg.max_epochs):
        decoder.train()
        order = torch.randperm(n, generator=gen).to(dev)
        epoch_loss = 0.0
        for s in range(0, n, cfg.batch_size):
            idx = order[s : s + cfg.batch_size]
            x, slot_type = sample_reference_inputs(p[idx], r[idx], cfg.k_max, gen)
            logits = decoder(x, slot_type, task_id[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * idx.numel()
        history["train_bce"].append(epoch_loss / n)

        if val_inputs is not None:
            decoder.eval()
            v = _mean_bce(decoder, *val_inputs)
            history["val_bce"].append(v)
            if not cfg.early_stop:
                continue
            if v < best_val - 1e-4:
                best_val, best_state, bad_epochs = v, copy.deepcopy(decoder.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break

    if best_state is not None:
        decoder.load_state_dict(best_state)
    decoder.eval()
    for prm in decoder.parameters():
        prm.requires_grad_(False)
    if cfg.calibrate:
        temperature = fit_temperature(decoder, *val_inputs)
        history["temperature"].append(temperature)
        return TemperatureScaled(decoder, temperature).eval(), history
    return decoder, history


def pick_candidates(
    residual_norms: torch.Tensor, n_cand: int, generator: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Choose candidate slots for one row: half by residual magnitude, half uniform, then fill.

    Returns slot indices (n_cand,) and their source codes (SOURCE_NORM / UNIFORM / FILL).
    """
    m = residual_norms.numel()
    n_cand = min(n_cand, m)
    half = n_cand // 2
    chosen: List[int] = []
    source: List[int] = []
    for s in torch.topk(residual_norms, half).indices.tolist():
        chosen.append(s)
        source.append(SOURCE_NORM)
    for s in torch.randperm(m, generator=generator)[: n_cand - half].tolist():
        if s not in chosen:
            chosen.append(s)
            source.append(SOURCE_UNIFORM)
    if len(chosen) < n_cand:
        for s in torch.randperm(m, generator=generator).tolist():
            if s not in chosen:
                chosen.append(s)
                source.append(SOURCE_FILL)
                if len(chosen) == n_cand:
                    break
    return torch.tensor(chosen, dtype=torch.long), torch.tensor(source, dtype=torch.long)


def pick_background(num_slots: int, candidate: int, k_max: int, generator: torch.Generator) -> torch.Tensor:
    """Draw K - 1 residual slots uniformly from the positions other than `candidate`."""
    others = torch.randperm(num_slots - 1, generator=generator)[: k_max - 1]
    return others + (others >= candidate).long()


@torch.no_grad()
def compute_swap_deltas(
    decoder: nn.Module,
    p: torch.Tensor,
    r: torch.Tensor,
    task_id: torch.Tensor,
    y: torch.Tensor,
    k_max: int = 8,
    n_cand: int = 8,
    seed: int = 17,
    batch_rows: int = 256,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Score every row with a frozen decoder and return Delta for its candidate slots.

    Output tensors (on CPU), N rows and C = n_cand candidates:
      cand (N, C) slot index, source (N, C), background (N, C, K - 1),
      loss_p (N, C) BCE with p_i, loss_r (N, C) BCE with r_i, delta (N, C) = loss_p - loss_r.
    """
    dev = torch.device(device)
    decoder = decoder.to(dev).eval()
    n, m, d = p.shape
    gen = torch.Generator().manual_seed(seed)
    norms = r.norm(dim=-1).cpu()

    n_cand = min(n_cand, m)
    cand = torch.empty(n, n_cand, dtype=torch.long)
    source = torch.empty(n, n_cand, dtype=torch.long)
    background = torch.empty(n, n_cand, k_max - 1, dtype=torch.long)
    for row in range(n):
        cand[row], source[row] = pick_candidates(norms[row], n_cand, gen)
        for j in range(n_cand):
            background[row, j] = pick_background(m, int(cand[row, j]), k_max, gen)

    bg_mask = torch.zeros(n, n_cand, m, dtype=torch.bool)
    bg_mask.scatter_(2, background, True)
    with_r = bg_mask.clone()
    with_r.scatter_(2, cand.unsqueeze(-1), True)

    loss_p = torch.empty(n, n_cand)
    loss_r = torch.empty(n, n_cand)
    for s in range(0, n, batch_rows):
        e = min(s + batch_rows, n)
        pb, rb = p[s:e].to(dev), r[s:e].to(dev)
        tb = task_id[s:e].to(dev).repeat_interleave(n_cand)
        yb = y[s:e].float().to(dev).repeat_interleave(n_cand)
        for mask, out in ((bg_mask[s:e], loss_p), (with_r[s:e], loss_r)):
            t = mask.to(dev)
            x = torch.where(t[..., None], rb[:, None], pb[:, None])  # (b, C, M, D)
            logits = decoder(x.reshape(-1, m, d), t.reshape(-1, m).float(), tb).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            out[s:e] = bce.view(e - s, n_cand).cpu()

    return {
        "cand": cand,
        "source": source,
        "background": background,
        "loss_p": loss_p,
        "loss_r": loss_r,
        "delta": loss_p - loss_r,
    }


def cross_fitted_swap_deltas(
    p: torch.Tensor,
    r: torch.Tensor,
    task_id: torch.Tensor,
    y: torch.Tensor,
    fold: torch.Tensor,
    cfg: RefDecoderConfig = RefDecoderConfig(),
    val: Optional[Dict[str, torch.Tensor]] = None,
    n_cand: int = 8,
    device: str = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[int, nn.Module], Dict[int, Dict[str, List[float]]]]:
    """Fit a reference decoder on each fold and score the rows of the other fold.

    Returns the Delta table for all rows (as in compute_swap_deltas, plus `scored_by`: the fold the
    scoring decoder was fit on), the two frozen decoders and their training histories.
    """
    fold = torch.as_tensor(fold, dtype=torch.long)
    if sorted(fold.unique().tolist()) != [0, 1]:
        raise ValueError("fold must contain exactly the values 0 and 1")

    n = p.shape[0]
    table: Dict[str, torch.Tensor] = {}
    decoders: Dict[int, nn.Module] = {}
    histories: Dict[int, Dict[str, List[float]]] = {}
    scored_by = torch.full((n,), -1, dtype=torch.long)

    for fit_fold in (0, 1):
        fit = (fold == fit_fold).nonzero().squeeze(-1)
        score = (fold == 1 - fit_fold).nonzero().squeeze(-1)
        dec, hist = train_reference_decoder(
            p[fit], r[fit], task_id[fit], y[fit], replace(cfg, seed=cfg.seed + fit_fold), val=val, device=device
        )
        # Labels of the scored fold are used only now, after the decoder is frozen.
        part = compute_swap_deltas(
            dec, p[score], r[score], task_id[score], y[score],
            k_max=cfg.k_max, n_cand=n_cand, seed=cfg.seed + 100 + fit_fold, device=device,
        )
        for key, val_t in part.items():
            if key not in table:
                table[key] = torch.empty((n,) + tuple(val_t.shape[1:]), dtype=val_t.dtype)
            table[key][score] = val_t
        scored_by[score] = fit_fold
        decoders[fit_fold] = dec
        histories[fit_fold] = hist

    table["scored_by"] = scored_by
    return table, decoders, histories


def mode_inputs(
    p: torch.Tensor, r: torch.Tensor, mode: int, k_max: int, generator: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Put every row in one input kind: predictive-only, raw-only, or 1..K random slots replaced by r."""
    n, m, _ = p.shape
    if mode == MODE_PREDICTIVE:
        return p, torch.zeros(n, m, device=p.device)
    if mode == MODE_RAW:
        return p + r, torch.zeros(n, m, device=p.device)
    k = torch.randint(1, k_max + 1, (n,), generator=generator)
    rank = torch.rand(n, m, generator=generator).argsort(dim=1).argsort(dim=1)
    replaced = (rank < k[:, None]).to(p.device)
    return torch.where(replaced[..., None], r, p), replaced.float()


def expected_calibration_error(logits: torch.Tensor, y: torch.Tensor, n_bins: int = 10) -> float:
    """Gap between confidence and accuracy, averaged over 10 confidence bins (0 = calibrated)."""
    prob = torch.sigmoid(logits.float())
    conf = torch.maximum(prob, 1.0 - prob)
    correct = ((prob > 0.5).float() == y.float()).float()
    bins = ((conf - 0.5) * 2 * n_bins).long().clamp(0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            ece += float(sel.float().mean()) * abs(float(conf[sel].mean()) - float(correct[sel].mean()))
    return ece


def reference_diagnostics(
    decoder: nn.Module,
    val: Dict[str, torch.Tensor],
    k_max: int = 8,
    seed: int = 0,
    device: str = "cpu",
) -> Dict[str, Dict[str, float]]:
    """Dev BCE, accuracy and calibration error (ECE) of a frozen decoder, per input kind."""
    dev = torch.device(device)
    decoder = decoder.to(dev).eval()
    p, r = val["p"].to(dev), val["r"].to(dev)
    task_id, y = val["task_id"].to(dev), val["y"].float().to(dev)
    gen = torch.Generator().manual_seed(seed)
    out: Dict[str, Dict[str, float]] = {}
    for mode, name in MODE_NAMES.items():
        x, slot_type = mode_inputs(p, r, mode, k_max, gen)
        logits = _logits(decoder, x, slot_type, task_id)
        out[name] = {
            "bce": F.binary_cross_entropy_with_logits(logits, y).item(),
            "acc": ((logits > 0).float() == y).float().mean().item(),
            "ece": expected_calibration_error(logits.cpu(), y.cpu()),
        }
    return out


def query_probe_fake(decoder: nn.Module, data: Dict[str, Any], device: str = "cpu") -> Dict[str, float]:
    """Does the decoder read the query? Fake data only.

    Rows that ask c get p in every slot except the cue slot, which holds r (r there carries b, not
    c). A decoder that reads the query answers c from the context slot; one that ignores the query
    answers b. Returns accuracy against c and agreement with b (b of the same clip is one row up).
    """
    dev = torch.device(device)
    rows = (data["task_id"] == 1).nonzero().squeeze(-1)
    cue = data["cue_slot"]
    x = data["p"][rows].clone()
    x[:, cue] = data["r"][rows, cue]
    slot_type = torch.zeros(x.shape[:2])
    slot_type[:, cue] = float(TYPE_RESIDUAL)
    logits = _logits(decoder.to(dev).eval(), x.to(dev), slot_type.to(dev), data["task_id"][rows].to(dev))
    pred = (logits > 0).float().cpu()
    return {
        "acc_c": float((pred == data["y"][rows]).float().mean()),
        "agree_b": float((pred == data["y"][rows - 1]).float().mean()),
    }


def delta_records(table: Dict[str, torch.Tensor], row_ids: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Flatten the Delta table to one record per (row, candidate slot)."""
    n, c = table["delta"].shape
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        for j in range(c):
            rows.append(
                {
                    "row": row_ids[i] if row_ids is not None else i,
                    "slot": int(table["cand"][i, j]),
                    "source": SOURCE_NAMES[int(table["source"][i, j])],
                    "background": " ".join(str(int(b)) for b in table["background"][i, j]),
                    "loss_p": round(float(table["loss_p"][i, j]), 6),
                    "loss_r": round(float(table["loss_r"][i, j]), 6),
                    "delta": round(float(table["delta"][i, j]), 6),
                    "scored_by": int(table["scored_by"][i]) if "scored_by" in table else -1,
                }
            )
    return rows


def save_delta_csv(table: Dict[str, torch.Tensor], path: str | Path, row_ids: Optional[Sequence[str]] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = delta_records(table, row_ids)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    return path


def summarize_fake(table: Dict[str, torch.Tensor], data: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Mean Delta per (query, slot group) on fake data, with the number of candidates in each group."""
    cand, delta = table["cand"], table["delta"]
    q = data["task_id"][:, None].expand_as(cand)
    groups = {
        "cue": cand == data["cue_slot"],
        "context": cand == data["context_slot"],
        "distractor": torch.isin(cand, torch.tensor(data["distractor_slots"])),
    }
    groups["other"] = ~(groups["cue"] | groups["context"] | groups["distractor"])
    out: Dict[str, Dict[str, float]] = {}
    for qid, qname in ((0, "ask_b"), (1, "ask_c")):
        for gname, gmask in groups.items():
            sel = gmask & (q == qid)
            count = int(sel.sum())
            out[f"{qname}/{gname}"] = {
                "n": count,
                "mean_delta": float(delta[sel].mean()) if count else float("nan"),
            }
    return out


def main() -> None:
    from b2_pilot.fake_slots import make_fake_slots

    ap = argparse.ArgumentParser(description="Cross-fitted Delta on fake slots (no real z/p needed).")
    ap.add_argument("--n-clips", type=int, default=400)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--csv", default=None, help="optional path to save the Delta table")
    ap.add_argument("--no-early-stop", action="store_true", help="train every reference decoder for max_epochs")
    ap.add_argument("--calibrate", action="store_true", help="fit a temperature on dev after training (not in the proposal)")
    args = ap.parse_args()

    train = make_fake_slots(n_clips=args.n_clips, seed=17)
    dev = make_fake_slots(n_clips=max(args.n_clips // 4, 50), seed=18)
    fold = grouped_folds(train["scene_id"])
    val = {k: dev[k] for k in ("p", "r", "task_id", "y")}
    cfg = RefDecoderConfig(early_stop=not args.no_early_stop, calibrate=args.calibrate)
    table, decoders, hist = cross_fitted_swap_deltas(
        train["p"], train["r"], train["task_id"], train["y"], fold, cfg=cfg, val=val, device=args.device,
    )
    for f, h in hist.items():
        temp = f"{h['temperature'][0]:.2f}" if h["temperature"] else "1 (off)"
        diag = reference_diagnostics(decoders[f], val, k_max=cfg.k_max, device=args.device)
        probe = query_probe_fake(decoders[f], dev, device=args.device)
        print(f"ref decoder fit on fold {f}: epochs={len(h['train_bce'])} train_bce={h['train_bce'][-1]:.3f} T={temp}")
        print("  dev bce/ece: " + "  ".join(f"{k} {v['bce']:.3f}/{v['ece']:.3f}" for k, v in diag.items())
              + f" | query probe: acc_c={probe['acc_c']:.3f} agree_b={probe['agree_b']:.3f}")
    print(f"{'query/slots':<22}{'n':>6}{'mean delta':>12}")
    for name, s in summarize_fake(table, train).items():
        print(f"{name:<22}{s['n']:>6}{s['mean_delta']:>12.3f}")
    if args.csv:
        row_ids = [f"{sid}_q{int(q)}" for sid, q in zip(train["scene_id"], train["task_id"])]
        print("saved", save_delta_csv(table, args.csv, row_ids))


if __name__ == "__main__":
    main()
