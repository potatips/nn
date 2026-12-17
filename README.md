# ICCV 2027 · B2: Budgeted Predictive-Complement Representation (Nền tảng P1 trên CPU)

Repository này triển khai toàn bộ **7 task nền tảng của giai đoạn `P1. Nền tảng & Đọc paper` (`Tasks` ID `1–7`)** trong kế hoạch nghiên cứu **B2 · Budgeted Predictive-Complement Representation** hướng tới hội nghị ICCV 2027 — thực hiện hoàn toàn trên **CPU** trên nhánh `Khang` trước khi đặt GPU slot.

---

## 1. Ánh xạ với Google Sheet `Research-ICCV2027` (`P1. Nền tảng & Đọc paper`)

| Task ID | Tên công việc | Kết quả triển khai trong repo | Notebook CPU | Báo cáo / Slide | Kiểm thử |
| :---: | --- | --- | --- | --- | --- |
| **1** | **Buổi 1 · Tensor và training** | [`task1_toy_pipeline.py`](src/b2_foundations/task1_toy_pipeline.py) — Trace full tensor shapes `8×384×384 → 4×24×24 → 32×128 → 272 → 1`, byte budget `8,196 bytes/clip`, vòng lặp `AdamW`, finite-diff gradcheck (`float64`) | [`task1_tensor_and_training.ipynb`](notebooks/task1_tensor_and_training.ipynb) | [`task1_tensor_and_training.md`](docs/task1_tensor_and_training.md) | [`test_task1_pipeline.py`](tests/test_task1_pipeline.py) |
| **2** | **Buổi 2 · Thí nghiệm có đối chứng** | [`task2_controlled_experiments.py`](src/b2_foundations/task2_controlled_experiments.py) — Simulator 2×2 & failure case trang 4, bảng Strongest Alternatives, Grouped Split Manifest [`b2_grouped_split_1200_300_400.json`](manifests/b2_grouped_split_1200_300_400.json), tiêu chí dừng GO/NO-GO | [`task2_controlled_experiments.ipynb`](notebooks/task2_controlled_experiments.ipynb) | [`task2_controlled_experiments.md`](docs/task2_controlled_experiments.md) | [`test_task2_experiments.py`](tests/test_task2_experiments.py) |
| **3** | **Buổi 3 · Metrics và đọc paper** | [`task3_metrics_and_bootstrap.py`](src/b2_foundations/task3_metrics_and_bootstrap.py) — Kiểm chứng metric tính tay (BA, $G$, Recovery, DiD, $\Delta_i$, cue-flip), Paired Scene Bootstrap qua seeds `17` & `43`, bộ đánh giá GO/PIVOT/INCONCLUSIVE/NO-GO | [`task3_metrics_and_bootstrap.ipynb`](notebooks/task3_metrics_and_bootstrap.ipynb) | [`task3_metrics_and_bootstrap.md`](docs/task3_metrics_and_bootstrap.md), [`buoi3_failure_mechanism_decisive_control.md`](slides/buoi3_failure_mechanism_decisive_control.md) & [`b2_p1_tasks1_3_summary.tex`](slides/b2_p1_tasks1_3_summary.tex) | [`test_task3_metrics.py`](tests/test_task3_metrics.py) |
| **4** | **Đọc ViT, V-JEPA 2 và V-JEPA 2.1** | [`task4_vjepa21_arch.py`](src/b2_foundations/task4_vjepa21_arch.py) — Hiện thực hóa `VJEPA21ViTB16Encoder` (`86,833,152` params, `0` trainable, 3D RoPE `d=h=w=20` + `interpolate_rope=True`, `img_temporal_dim_size=1`) & `VJEPA21PredictorSpec` (`22,874,752` params, `ema_encoder`, `1664`-d teacher), trace 8f (`6,703.33 ms`) vs 16f (`17,710.80 ms`), hình [`task4_vjepa21_feature_map_8f.png`](outputs/figures/task4_vjepa21_feature_map_8f.png) | [`task6_cpu_readiness_b2.ipynb`](notebooks/task6_cpu_readiness_b2.ipynb) *(Phụ lục Task 4)* | [`task4_5_paper_reading_notes.md`](docs/task4_5_paper_reading_notes.md) & [`task6_cpu_readiness_b2.md`](docs/task6_cpu_readiness_b2.md) | [`test_task4_vjepa21_arch.py`](tests/test_task4_vjepa21_arch.py) |
| **5** | **Đọc closest work: Braco, ApET, PAT-VCM, Var-JEPA** | Phân tích chuyên sâu 4 bài báo 2026 (`Braco`, `PAT-VCM`, `ApET`, `Var-JEPA`), bảng đối chiếu 6 trục & chiến lược bảo vệ Novelty `Risk #7` (paired swap $\Delta_i$ ở fixed budget `8,196 bytes/clip` vs `Task-only selector`, `Residual-norm Top-K`, `Learned bottleneck`, `Payload audit`) | — *(Đọc paper)* | [`task4_5_paper_reading_notes.md`](docs/task4_5_paper_reading_notes.md) | — |
| **6** | **Notebook CPU readiness B2** | [`task6_cpu_readiness.py`](src/b2_foundations/task6_cpu_readiness.py) — `DraftB2ClipRenderer` (tái sử dụng cho 128-clip smoke test Task 9), Exact Cue-Flip Check (`16` cặp, `outside_mask_max_diff = 0.0`, toy & V-JEPA 2.1 PASS), bảng 4 ô 2×2 ($G = 39.16$, B2 recovery `126.61%`), swap tính tay $\Delta = \ln(0.65/0.30) = 0.7732$ + dummy `[64, 32, 128]`, Byte-Budget Calculator & Paired Bootstrap, tự động fallback 1-click Colab & checklist cuối (Cell 12) | [`task6_cpu_readiness_b2.ipynb`](notebooks/task6_cpu_readiness_b2.ipynb) · [Colab](https://colab.research.google.com/github/potatips/nn/blob/Khang/notebooks/task6_cpu_readiness_b2.ipynb) | [`task6_cpu_readiness_b2.md`](docs/task6_cpu_readiness_b2.md) | [`test_task6_cpu_readiness.py`](tests/test_task6_cpu_readiness.py) |
| **7** | **Ready-to-run check với thầy** | [`task7_ready_to_run.py`](src/b2_foundations/task7_ready_to_run.py) — Hồ sơ pre-GPU đủ 7 hạng mục: problem 2 câu (VI/EN), inference diagram (`8,196 B/clip`), ranh giới train-only zero-leakage (`verify_zero_leakage_boundary`), CPU example có đáp án, failure case trang 4 + câu hỏi `--calibrate` (`MinhTuan/b244fdc`), config plan 100 GPU-hours & bảng GO/PIVOT/INCONCLUSIVE/NO-GO, hình [`task7_inference_and_train_only_diagram.png`](outputs/figures/task7_inference_and_train_only_diagram.png) & [`task7_gpu_budget_and_gonogo.png`](outputs/figures/task7_gpu_budget_and_gonogo.png) | [`task6_cpu_readiness_b2.ipynb`](notebooks/task6_cpu_readiness_b2.ipynb) *(CPU example)* | [`task7_ready_to_run_check.md`](docs/task7_ready_to_run_check.md) & [`task7_ready_to_run_check.tex`](slides/task7_ready_to_run_check.tex) | [`test_task7_ready_to_run.py`](tests/test_task7_ready_to_run.py) |

- **Tài liệu xuất bản trên Google Workspace (`NN` Drive Folder):**
  - [Google Doc · B2 · P1 Paper Reading Notes (ID 4 & ID 5)](https://docs.google.com/document/d/1icHxe6x8O_UJrgSp925h-kecIVXzQZTEqbmQDMoQe90/edit)
  - [Google Colab · `task6_cpu_readiness_b2.ipynb` (ID 6)](https://drive.google.com/file/d/14aQOhuG_KbQ4CsUlxnPu3eFhRSbmcuKv/view?usp=drivesdk) ([Mở trực tiếp từ GitHub trên Colab](https://colab.research.google.com/github/potatips/nn/blob/Khang/notebooks/task6_cpu_readiness_b2.ipynb))
  - [Google Doc · B2 · P1 Task 7 Ready-to-Run Check (Pre-GPU Gate, ID 7)](https://docs.google.com/document/d/1JAHsbX9u8QIhDaaKdceeFWIk059eUrLDl7Deh5283aU/edit?usp=drivesdk)
  - [Google Sheet · `Research-ICCV2027`](https://docs.google.com/spreadsheets/d/1Rl3V92aT19NRl5NXYo97MtjYx6DRK_jqhiZyzDZ6E2g/edit)

---

## 2. Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/b2_foundations/
│   ├── __init__.py
│   ├── task1_toy_pipeline.py
│   ├── task2_controlled_experiments.py
│   ├── task3_metrics_and_bootstrap.py
│   ├── task4_vjepa21_arch.py
│   ├── task6_cpu_readiness.py
│   └── task7_ready_to_run.py
├── notebooks/
│   ├── task1_tensor_and_training.ipynb
│   ├── task2_controlled_experiments.ipynb
│   ├── task3_metrics_and_bootstrap.ipynb
│   └── task6_cpu_readiness_b2.ipynb
├── docs/
│   ├── task1_tensor_and_training.md
│   ├── task2_controlled_experiments.md
│   ├── task3_metrics_and_bootstrap.md
│   ├── task4_5_paper_reading_notes.md
│   ├── task6_cpu_readiness_b2.md
│   └── task7_ready_to_run_check.md
├── slides/
│   ├── b2_p1_tasks1_3_summary.tex
│   ├── buoi3_failure_mechanism_decisive_control.md
│   └── task7_ready_to_run_check.tex
├── manifests/
│   └── b2_grouped_split_1200_300_400.json
├── outputs/figures/
│   ├── task2_failure_comparison.png
│   ├── task3_interaction_4cell.png
│   ├── task3_paired_bootstrap_ci.png
│   ├── task4_vjepa21_feature_map_8f.png
│   ├── task6_renderer_cue_flip.png
│   ├── task7_gpu_budget_and_gonogo.png
│   └── task7_inference_and_train_only_diagram.png
└── tests/
    ├── test_task1_pipeline.py
    ├── test_task2_experiments.py
    ├── test_task3_metrics.py
    ├── test_task4_vjepa21_arch.py
    ├── test_task6_cpu_readiness.py
    └── test_task7_ready_to_run.py
```

---

## 3. Hướng dẫn cài đặt & chạy kiểm chứng trên CPU

### Cài đặt phụ thuộc
```bash
pip install -r requirements.txt
```

### Chạy từng module trực tiếp
```bash
PYTHONPATH=src python3 -m b2_foundations.task1_toy_pipeline
PYTHONPATH=src python3 -m b2_foundations.task2_controlled_experiments
PYTHONPATH=src python3 -m b2_foundations.task3_metrics_and_bootstrap
PYTHONPATH=src python3 -m b2_foundations.task4_vjepa21_arch
PYTHONPATH=src python3 -m b2_foundations.task6_cpu_readiness
PYTHONPATH=src python3 -m b2_foundations.task7_ready_to_run
```

### Chạy lại toàn bộ 4 Jupyter Notebook in-place
```bash
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/task1_tensor_and_training.ipynb \
  notebooks/task2_controlled_experiments.ipynb \
  notebooks/task3_metrics_and_bootstrap.ipynb \
  notebooks/task6_cpu_readiness_b2.ipynb
```

### Chạy bộ kiểm thử `pytest` (`23/23 PASSED`)
```bash
PYTHONPATH=src pytest -v
```
Gồm 6 tệp kiểm thử: `test_task1_pipeline.py` (5), `test_task2_experiments.py` (4), `test_task3_metrics.py` (4), `test_task4_vjepa21_arch.py` (3), `test_task6_cpu_readiness.py` (3) và `test_task7_ready_to_run.py` (4).


