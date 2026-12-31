"""Task 10 (Ngày 2 · Báo dự toán GPU): Wall-time & VRAM estimate vs 100 GPU-hour Pilot cap.

Grounded directly in team-measured GPU timings:
  - Colab L4 (PyTorch 2.14.1+cu130, FP16 AMP, commit `c3c5c37`):
      * Locked `Block 3` early-exit (`MinorityDistractorB2Renderer`, 5 distractors): `0.011 s/clip`
        (`2.6 s` for `240` clips), peak VRAM `< 6 GB`.
      * Fallback `Block 12` full-depth: `0.030 s/clip`, peak VRAM `< 10 GB`.
  - Colab T4 (Minh Tuấn, Task 14–15 `swap_delta.py`, commits `47cdadf` / `b244fdc`):
      * `2,400` rows: `10.8 s` (early-stop) / `18.7 s` (30 epochs), peak VRAM `296 MB`.
  - Manifest `manifests/b2_grouped_split_1200_300_400.json`:
      * `1,900` scenes (`1,200` train / `300` dev / `400` test), `2,854` deduplicated observed clips
        + `1,900` shared masked clips = `4,754` encoder passes; `7,600` clip-query rows (`4,800` train).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List


TOTAL_PILOT_GPU_CAP_HOURS: float = 100.0
PEAK_VRAM_CAP_GB: float = 22.0


@dataclass(frozen=True)
class MeasuredBenchmarks:
    """Empirical GPU benchmarks collected across `Khang` (L4) and `MinhTuan` (T4) branches."""

    # V-JEPA 2.1 ViT-B/16 384 (FP16 AMP, batch=16 on Colab L4)
    l4_block3_sec_per_clip: float = 0.011
    l4_block12_sec_per_clip: float = 0.030
    l4_block3_peak_vram_gb: float = 5.6
    l4_block12_peak_vram_gb: float = 9.4
    t4_slowdown_factor: float = 2.5

    # Downstream Transformer / Swap-Delta (`2,400` rows on Colab T4)
    t4_swap_delta_early_stop_sec: float = 10.8
    t4_swap_delta_full30_sec: float = 18.7
    t4_swap_delta_peak_vram_mb: float = 296.0
    # Scaled to full Pilot (`4,800` train rows + dev + evaluation + dataloader overhead)
    t4_full_pilot_train_run_sec: float = 45.0
    l4_full_pilot_train_run_sec: float = 20.0

    # Manifest counts (`b2_grouped_split_1200_300_400.json`)
    train_scenes: int = 1200
    dev_scenes: int = 300
    test_scenes: int = 400
    unique_observed_clips: int = 2854
    shared_masked_clips: int = 1900

    # Realistic Colab session & engineering overhead multipliers
    session_overhead_hours_per_stage: float = 0.35
    conservative_rerun_multiplier: float = 3.0

    @property
    def total_scenes(self) -> int:
        return self.train_scenes + self.dev_scenes + self.test_scenes

    @property
    def total_encoder_passes(self) -> int:
        return self.unique_observed_clips + self.shared_masked_clips

    @property
    def total_clip_query_rows(self) -> int:
        return 4 * self.total_scenes  # (high/low pred) x (high/low util)


@dataclass(frozen=True)
class PilotStageBudget:
    """Single stage row comparing primary & conservative GPU-hour estimates against stage cap."""

    stage: str
    task_ids: str
    description: str
    n_cases: int
    n_configs: int
    wall_time_per_run_sec: float
    primary_compute_hours: float
    primary_total_hours: float
    conservative_total_hours: float
    stage_cap_hours: float
    peak_vram_gb: float

    @property
    def utilization_primary_pct(self) -> float:
        return 100.0 * self.primary_total_hours / self.stage_cap_hours if self.stage_cap_hours > 0 else 0.0

    @property
    def utilization_conservative_pct(self) -> float:
        return 100.0 * self.conservative_total_hours / self.stage_cap_hours if self.stage_cap_hours > 0 else 0.0

    @property
    def within_cap(self) -> bool:
        return (
            self.primary_total_hours <= self.stage_cap_hours
            and self.conservative_total_hours <= self.stage_cap_hours
            and self.peak_vram_gb < PEAK_VRAM_CAP_GB
        )


def compute_gpu_budget_plan(bench: MeasuredBenchmarks = MeasuredBenchmarks()) -> Dict[str, Any]:
    """Compute stage-by-stage GPU wall-time, rerun buffer, and VRAM compliance vs 100 GPU-h cap."""
    b3_l4_s = bench.l4_block3_sec_per_clip
    b12_t4_s = bench.l4_block12_sec_per_clip * bench.t4_slowdown_factor
    n_enc = bench.total_encoder_passes  # 4,754 passes
    run_l4_s = bench.l4_full_pilot_train_run_sec
    run_t4_s = bench.t4_full_pilot_train_run_sec
    ov = bench.session_overhead_hours_per_stage
    rr = bench.conservative_rerun_multiplier

    def _make_stage(
        stage: str,
        task_ids: str,
        description: str,
        n_cases: int,
        n_configs: int,
        primary_sec: float,
        conservative_sec: float,
        stage_cap_hours: float,
        peak_vram_gb: float,
        primary_overhead_h: float = ov,
        conservative_overhead_h: float = 0.0,
    ) -> PilotStageBudget:
        prim_comp_h = primary_sec / 3600.0
        prim_tot_h = prim_comp_h + primary_overhead_h
        cons_tot_h = (conservative_sec * rr) / 3600.0 + (
            conservative_overhead_h if conservative_overhead_h > 0 else primary_overhead_h * 4.0
        )
        return PilotStageBudget(
            stage=stage,
            task_ids=task_ids,
            description=description,
            n_cases=n_cases,
            n_configs=n_configs,
            wall_time_per_run_sec=round(primary_sec / max(1, n_configs), 2),
            primary_compute_hours=round(prim_comp_h, 4),
            primary_total_hours=round(prim_tot_h, 2),
            conservative_total_hours=round(cons_tot_h, 2),
            stage_cap_hours=stage_cap_hours,
            peak_vram_gb=peak_vram_gb,
        )

    stages: List[PilotStageBudget] = [
        _make_stage(
            stage="Ngày 1–2",
            task_ids="8, 9, 10",
            description="Xác nhận checkpoint V-JEPA 2.1, smoke test 128 clip (cue-flip + VRAM), dự toán GPU",
            n_cases=128,
            n_configs=3,
            primary_sec=128 * b3_l4_s * 3 + 120.0,  # cue-flip + profile + locality sweep
            conservative_sec=128 * b12_t4_s * 6 + 600.0,
            stage_cap_hours=8.0,
            peak_vram_gb=bench.l4_block3_peak_vram_gb,
            primary_overhead_h=0.50,
            conservative_overhead_h=2.00,
        ),
        _make_stage(
            stage="Ngày 3–4",
            task_ids="11, 12, 13",
            description="Chốt renderer (5 distractor), cache 4,754 passes Block 3, PCA-128/Ridge, Task 13 probes",
            n_cases=n_enc,
            n_configs=2,  # observed + masked cache + probe suite
            primary_sec=n_enc * b3_l4_s + 480.0 + 90.0,  # encode + render/IO + Task 13 probes
            conservative_sec=n_enc * b12_t4_s + 1800.0 + 600.0,  # fallback Block 12 on T4 + full MLP probes
            stage_cap_hours=14.0,
            peak_vram_gb=bench.l4_block3_peak_vram_gb,
            primary_overhead_h=0.60,
            conservative_overhead_h=2.50,
        ),
        _make_stage(
            stage="Ngày 5–7",
            task_ids="14, 15, 16",
            description="D_ref 2-fold (--calibrate), paired swap Δ (p→r & p→z), baselines & oracle trên dev",
            n_cases=bench.train_scenes * 4,  # 4,800 train clip-query rows
            n_configs=4,  # 2 folds × (residual + raw) + baselines/oracle
            primary_sec=4 * run_l4_s + 60.0,
            conservative_sec=4 * run_t4_s * 2 + 600.0,
            stage_cap_hours=16.0,
            peak_vram_gb=0.35,
            primary_overhead_h=0.60,
            conservative_overhead_h=2.80,
        ),
        _make_stage(
            stage="Ngày 8–10",
            task_ids="17, 18, 19",
            description="Train B2 (dynamic-K & exact-K), 3 learned controls (raw, bottleneck, task-only), khóa dev",
            n_cases=bench.train_scenes * 4,
            n_configs=9,  # 9 methods / variants + dev threshold locking
            primary_sec=9 * run_l4_s * 2 + 120.0,  # dynamic/exact + 3 controls + tuning
            conservative_sec=9 * run_t4_s * 4 + 1200.0,
            stage_cap_hours=22.0,
            peak_vram_gb=0.45,
            primary_overhead_h=0.75,
            conservative_overhead_h=4.00,
        ),
        _make_stage(
            stage="Ngày 11–12",
            task_ids="20, 21",
            description="Held-out test 2 seeds (17, 43), paired bootstrap (B=2,000), ablations & payload audit",
            n_cases=bench.test_scenes * 4,  # 1,600 test rows
            n_configs=18,  # 9 methods × 2 seeds + 4 ablations/audits
            primary_sec=18 * run_l4_s + 4 * run_l4_s + 60.0,
            conservative_sec=22 * run_t4_s * 2 + 900.0,
            stage_cap_hours=20.0,
            peak_vram_gb=0.45,
            primary_overhead_h=0.75,
            conservative_overhead_h=3.60,
        ),
        _make_stage(
            stage="Ngày 13–14",
            task_ids="22, 23",
            description="Budget stress test (M=16, K=4) / native V-JEPA predictor pilot & decision memo",
            n_cases=n_enc,
            n_configs=2,
            primary_sec=n_enc * bench.l4_block12_sec_per_clip + 6 * run_l4_s + 180.0,
            conservative_sec=n_enc * b12_t4_s + 10 * run_t4_s + 900.0,
            stage_cap_hours=8.0,
            peak_vram_gb=bench.l4_block12_peak_vram_gb,
            primary_overhead_h=0.50,
            conservative_overhead_h=2.00,
        ),
    ]

    # Reserve stage (matching sheet: dự phòng rerun 12 giờ)
    reserve_stage = PilotStageBudget(
        stage="Dự phòng",
        task_ids="—",
        description="Rerun sự cố, tái trích xuất nếu đổi renderer/block, hoặc nâng floor/full seed checks",
        n_cases=n_enc,
        n_configs=3,
        wall_time_per_run_sec=round(n_enc * b3_l4_s + 9 * run_l4_s, 2),
        primary_compute_hours=0.0,
        primary_total_hours=0.0,
        conservative_total_hours=11.00,
        stage_cap_hours=12.0,
        peak_vram_gb=bench.l4_block12_peak_vram_gb,
    )
    all_stages = stages + [reserve_stage]

    primary_sum = round(sum(s.primary_total_hours for s in stages), 2)
    conservative_sum = round(sum(s.conservative_total_hours for s in all_stages), 2)
    cap_sum = round(sum(s.stage_cap_hours for s in all_stages), 2)
    max_vram_gb = max(s.peak_vram_gb for s in all_stages)

    # Contingency floor (800 / 200 / 300) scaling ratio
    floor_ratio = (800 + 200 + 300) / bench.total_scenes
    floor_primary_hours = round(primary_sum * floor_ratio, 2)

    all_within_cap = all(s.within_cap for s in all_stages) and (cap_sum == TOTAL_PILOT_GPU_CAP_HOURS)
    return {
        "locked_config": {
            "backbone": "vjepa2_1_vit_base_384 (ema_encoder, 86.83M params, frozen)",
            "extract_block": 3,
            "renderer": "MinorityDistractorB2Renderer (n_distractors=5, marker 16x16 zero-mean ±0.14)",
            "byte_budget_per_clip": 8196,
            "split_manifest": "manifests/b2_grouped_split_1200_300_400.json",
            "total_scenes": bench.total_scenes,
            "total_encoder_passes": bench.total_encoder_passes,
            "total_clip_query_rows": bench.total_clip_query_rows,
        },
        "benchmarks": asdict(bench),
        "stages": [asdict(s) | {
            "utilization_primary_pct": round(s.utilization_primary_pct, 1),
            "utilization_conservative_pct": round(s.utilization_conservative_pct, 1),
            "within_cap": s.within_cap,
        } for s in all_stages],
        "totals": {
            "primary_compute_only_hours": round(sum(s.primary_compute_hours for s in stages), 3),
            "primary_total_hours": primary_sum,
            "primary_utilization_pct": round(100.0 * primary_sum / TOTAL_PILOT_GPU_CAP_HOURS, 1),
            "conservative_total_hours": conservative_sum,
            "conservative_utilization_pct": round(100.0 * conservative_sum / TOTAL_PILOT_GPU_CAP_HOURS, 1),
            "total_cap_hours": cap_sum,
            "headroom_primary_hours": round(TOTAL_PILOT_GPU_CAP_HOURS - primary_sum, 2),
            "headroom_conservative_hours": round(TOTAL_PILOT_GPU_CAP_HOURS - conservative_sum, 2),
            "floor_800_200_300_primary_hours": floor_primary_hours,
            "max_peak_vram_gb": max_vram_gb,
            "vram_cap_gb": PEAK_VRAM_CAP_GB,
            "all_checks_pass": bool(
                all_within_cap
                and primary_sum < TOTAL_PILOT_GPU_CAP_HOURS
                and conservative_sum < TOTAL_PILOT_GPU_CAP_HOURS
                and max_vram_gb < PEAK_VRAM_CAP_GB
            ),
        },
    }


def render_gpu_budget_markdown(plan: Dict[str, Any]) -> str:
    """Render a clean Vietnamese Task 10 report ready for advisor review and Google Docs import."""
    lc = plan["locked_config"]
    b = plan["benchmarks"]
    t = plan["totals"]

    lines = [
        "# Task 10 · Báo cáo Dự toán GPU cho Pilot B2 (`Block 3 + 5 Distractor`)",
        "",
        "- **Dự án:** ICCV 2027 · B2: Budgeted Predictive-Complement Representation",
        "- **Mapping Google Sheet `Research-ICCV2027`:** `Tasks` ID `10` (*Ngày 2 · Báo dự toán GPU*, phụ trách: **Hoàng Khang**)",
        "- **Cấu hình đã chốt:** `vjepa2_1_vit_base_384` (`ema_encoder`, frozen, **`Block 3` early-exit**) + **`MinorityDistractorB2Renderer` (`5` distractor ngẫu nhiên)**, ngân sách biểu diễn **`8,196 bytes/clip`**",
        "- **Kịch bản so sánh:** Trần **`100.0 GPU-hours`** & Peak VRAM **`< 22.0 GB`**",
        "",
        "## 1. Tóm tắt gửi thầy (Executive Summary)",
        "",
        f"> **Kết luận: AN TOÀN TUYỆT ĐỐI dưới trần 100 GPU-hours và 22 GB VRAM.**",
        f"> - **Dự toán chính (Colab L4, `Block 3` early-exit + overhead phiên Colab):** **`{t['primary_total_hours']:.2f} GPU-hours`** (**`{t['primary_utilization_pct']:.1f}%`** trần, dư **`{t['headroom_primary_hours']:.2f} GPU-hours`**; phần tính toán thuần chỉ **`{t['primary_compute_only_hours']:.2f} GPU-hours`**).",
        f"> - **Dự toán bảo thủ (quy đổi T4 chậm `2.5×`, dự phòng `Block 12`, nhân `3×` rerun & cả `11.0h` dự phòng sự cố):** **`{t['conservative_total_hours']:.2f} GPU-hours`** (**`{t['conservative_utilization_pct']:.1f}%`** trần, dư **`{t['headroom_conservative_hours']:.2f} GPU-hours`**).",
        f"> - **Peak VRAM cao nhất:** **`{t['max_peak_vram_gb']:.1f} GB`** (chính ở `Block 3`: **`{b['l4_block3_peak_vram_gb']:.1f} GB`**; downstream Transformer: **`~0.30–0.45 GB`**) — thấp hơn rất xa ngưỡng **`22.0 GB`**.",
        "",
        "## 2. Số liệu đo thực tế làm cơ sở dự toán (Empirical Benchmarks)",
        "",
        "| Hạng mục | Thiết bị / Nguồn đo | Kết quả thực đo | Peak VRAM | Quy đổi toàn Pilot |",
        "| :--- | :--- | :---: | :---: | :--- |",
        f"| **V-JEPA 2.1 `Block 3` early-exit** *(chốt)* | Colab L4, FP16 AMP (`c3c5c37`) | **`{b['l4_block3_sec_per_clip']:.3f} s/clip`** (`2.6 s / 240 clips`) | `~{b['l4_block3_peak_vram_gb']:.1f} GB` | `4,754` passes ≈ **`{lc['total_encoder_passes'] * b['l4_block3_sec_per_clip']:.1f} s`** (`< 1 phút`) |",
        f"| **V-JEPA 2.1 `Block 12`** *(dự phòng / stress)* | Colab L4, FP16 AMP (`c3c5c37`) | `{b['l4_block12_sec_per_clip']:.3f} s/clip` | `~{b['l4_block12_peak_vram_gb']:.1f} GB` | `4,754` passes ≈ **`{lc['total_encoder_passes'] * b['l4_block12_sec_per_clip']:.1f} s`** (`~2.4 phút`) |",
        f"| **Hệ số an toàn trên T4** | Giả định thận trọng | `2.5×` chậm hơn L4 | `< 10 GB` | `Block 3`: `~{b['l4_block3_sec_per_clip'] * b['t4_slowdown_factor']:.3f} s/clip` (`~{lc['total_encoder_passes'] * b['l4_block3_sec_per_clip'] * b['t4_slowdown_factor']:.0f} s`) |",
        f"| **`swap_delta.py` (Task 14–15, `2,400` dòng)** | Colab T4 (`MinhTuan`, `b244fdc`) | `10.8 s` (early-stop) / `18.7 s` (30 ep) | `296 MB` | `4,800` dòng train ≈ **`~{b['t4_full_pilot_train_run_sec']:.0f} s`** / run trên T4 (`~{b['l4_full_pilot_train_run_sec']:.0f} s` L4) |",
        "",
        "### Quy mô dữ liệu chuẩn (`manifests/b2_grouped_split_1200_300_400.json`)",
        f"- **Tổng số scene:** `{lc['total_scenes']:,}` (`1,200` train = `600/600` 2 fold / `300` dev / `400` test, `0%` trùng lặp `scene_id`).",
        f"- **Tổng số lượt encode:** `{b['unique_observed_clips']:,}` observed clips (dedup) + `{b['shared_masked_clips']:,}` shared masked clips = **`{lc['total_encoder_passes']:,}` passes**.",
        f"- **Tổng số dòng clip-query:** **`{lc['total_clip_query_rows']:,}` dòng** (`4,800` train / `1,200` dev / `1,600` test).",
        "",
        "## 3. Bảng Dự toán Chi tiết: `Wall time × Số case × Số config` vs Trần `100 GPU-hours`",
        "",
        "| Chặng | Tasks ID | Số case | Số config | Compute thuần (h) | Dự toán chính L4 (h) | Bảo thủ T4 + 3× rerun (h) | Trần chặng (h) | Peak VRAM | Đạt? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in plan["stages"]:
        ok = "PASS" if s["within_cap"] else "FAIL"
        lines.append(
            f"| **{s['stage']}** | `{s['task_ids']}` | `{s['n_cases']:,}` | `{s['n_configs']}` | "
            f"`{s['primary_compute_hours']:.3f}` | **`{s['primary_total_hours']:.2f}`** (`{s['utilization_primary_pct']:.1f}%`) | "
            f"`{s['conservative_total_hours']:.2f}` (`{s['utilization_conservative_pct']:.1f}%`) | `{s['stage_cap_hours']:.1f}` | "
            f"`{s['peak_vram_gb']:.1f} GB` | **{ok}** |"
        )

    lines += [
        f"| **TỔNG CỘNG** | `8–23` | — | — | **`{t['primary_compute_only_hours']:.3f}`** | **`{t['primary_total_hours']:.2f}`** (`{t['primary_utilization_pct']:.1f}%`) | **`{t['conservative_total_hours']:.2f}`** (`{t['conservative_utilization_pct']:.1f}%`) | **`{t['total_cap_hours']:.1f}`** | **`{t['max_peak_vram_gb']:.1f} GB`** | **{'PASS' if t['all_checks_pass'] else 'FAIL'}** |",
        "",
        "*Ghi chú: Dự toán chính đã cộng overhead mở phiên Colab, tải checkpoint `1.55 GiB`, ghi cache Google Drive (`0.50–0.75 h` mỗi chặng). Dự toán bảo thủ nhân `3×` thời gian compute trên T4 (kèm phương án fallback `Block 12`), cộng overhead `2.0–4.0 h` mỗi chặng và giữ riêng `11.0 h` dự phòng sự cố.*",
        "",
        "## 4. Vì sao chuyển sang `Block 3 + 5 distractor` lại tối ưu cả chất lượng lẫn GPU?",
        "1. **Đạt đủ 3/3 cổng kiểm chứng trước khi huấn luyện** (theo `slides/colab_evidence_analysis.tex`, GPU L4, `120 train / 60 dev`):",
        "   - `Predictive Gap G = +18.3` (`≥ 5.0` ngưỡng Gate #1).",
        "   - Tính cục bộ sạch: `Marker = 100.0%` vs `MaxKhác = 55.7%` (không bị lan ra khắp 32 slot như `Block 12`).",
        "   - Đảo chiều bẫy chuẩn phần dư: `||r_dst||₂ = 12.67` lớn gấp `2.7×` `||r_mkr||₂ = 4.69` ⇒ `Residual-norm Top-8` bị đánh lừa (`45.0%`, `Recall@8 = 0.0%`) so với `Oracle K=1 = 93.3%`.",
        "2. **Nhanh hơn `2.7×` và tiết kiệm ~`40%` VRAM so với `Block 12`:** dừng sớm sau 3/12 tầng RoPE-Attention (`0.011 s/clip` vs `0.030 s/clip`, `~5.6 GB` vs `~9.4 GB`).",
        "",
        "## 5. Phương án dự phòng (Contingency Plan)",
        f"- Nếu gặp giới hạn thời gian hoặc cần chạy lại toàn bộ renderer mới: thu gọn về **sàn tối thiểu `800 / 200 / 300` scenes** (`1,300 / 1,900 = 68.4%` quy mô) ⇒ dự toán chính còn **`{t['floor_800_200_300_primary_hours']:.2f} GPU-hours`**.",
        f"- Vì tổng chi phí thật của Pilot chỉ chiếm **`{t['primary_utilization_pct']:.1f}%`** (chính) tới **`{t['conservative_utilization_pct']:.1f}%`** (bảo thủ) của trần `100 GPU-hours`, nhóm còn dư **`{t['headroom_conservative_hours']:.2f}–{t['headroom_primary_hours']:.2f} GPU-hours`** để mở rộng sang **native V-JEPA 2.1 predictor (Task 26)**, **backbone thứ 2 (Task 27)** và **full `TAP-Vid-DAVIS` (Task 25)** sau khi có quyết định `GO`.",
        "",
        "## 6. Tham chiếu mã nguồn & bằng chứng",
        "- Renderer chốt (`MinorityDistractorB2Renderer`, 5 distractor): `src/b2_foundations/locality_renderer.py` (nhánh `Khang`, `c3c5c37`)",
        "- Slide bằng chứng 3/3 cổng `Block 3`: `slides/colab_evidence_analysis.tex`",
        "- Code dự toán tự động: `src/b2_pilot/gpu_budget.py` (chạy: `PYTHONPATH=src python3 -m b2_pilot.gpu_budget`)",
        "- Benchmark Task 14–15 T4: `src/b2_pilot/swap_delta.py` (nhánh `MinhTuan`, `b244fdc`)",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute & export Task 10 GPU budget estimate.")
    ap.add_argument("--out-md", default="docs/task10_gpu_budget_estimate.md", help="Output markdown path")
    args = ap.parse_args()

    plan = compute_gpu_budget_plan()
    md = render_gpu_budget_markdown(plan)
    out = Path(args.out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")

    t = plan["totals"]
    print(f"Wrote {out} ({len(md):,} chars)")
    print(
        f"Primary: {t['primary_total_hours']:.2f} / {t['total_cap_hours']:.1f} GPU-h ({t['primary_utilization_pct']:.1f}%) | "
        f"Conservative: {t['conservative_total_hours']:.2f} GPU-h ({t['conservative_utilization_pct']:.1f}%) | "
        f"Max VRAM: {t['max_peak_vram_gb']:.1f} GB < {t['vram_cap_gb']:.1f} GB | PASS={t['all_checks_pass']}"
    )


if __name__ == "__main__":
    main()
