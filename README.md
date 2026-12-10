# ICCV 2027 · B2: Budgeted Predictive-Complement Representation (Nền tảng P1 trên CPU)

Repository này triển khai **3 task nền tảng đầu tiên (`Tasks` ID `1, 2, 3`, tương ứng `Mốc nộp nội bộ` ID `1`)** trong kế hoạch nghiên cứu **B2 · Budgeted Predictive-Complement Representation** hướng tới hội nghị ICCV 2027 — thực hiện hoàn toàn trên **CPU** trên nhánh `Khang`.

---

## 1. Ánh xạ với Google Sheet `Research-ICCV2027` (`P1. Nền tảng & Đọc paper`)

| Task ID | Tên công việc | Kết quả triển khai trong repo | Notebook CPU | Báo cáo / Slide | Kiểm thử |
| :---: | --- | --- | --- | --- | --- |
| **1** | **Buổi 1 · Tensor và training** | [`task1_toy_pipeline.py`](src/b2_foundations/task1_toy_pipeline.py) — Trace full tensor shapes `8×384×384 → 4×24×24 → 32×128 → 272 → 1`, byte budget `8,196 bytes/clip`, vòng lặp `AdamW`, finite-diff gradcheck (`float64`) | [`task1_tensor_and_training.ipynb`](notebooks/task1_tensor_and_training.ipynb) | [`task1_tensor_and_training.md`](docs/task1_tensor_and_training.md) | [`test_task1_pipeline.py`](tests/test_task1_pipeline.py) |
| **2** | **Buổi 2 · Thí nghiệm có đối chứng** | [`task2_controlled_experiments.py`](src/b2_foundations/task2_controlled_experiments.py) — Simulator 2×2 & failure case trang 4, bảng Strongest Alternatives, Grouped Split Manifest [`b2_grouped_split_1200_300_400.json`](manifests/b2_grouped_split_1200_300_400.json), tiêu chí dừng GO/NO-GO | [`task2_controlled_experiments.ipynb`](notebooks/task2_controlled_experiments.ipynb) | [`task2_controlled_experiments.md`](docs/task2_controlled_experiments.md) | [`test_task2_experiments.py`](tests/test_task2_experiments.py) |
| **3** | **Buổi 3 · Metrics và đọc paper** | [`task3_metrics_and_bootstrap.py`](src/b2_foundations/task3_metrics_and_bootstrap.py) — Kiểm chứng metric tính tay (BA, $G$, Recovery, DiD, $\Delta_i$, cue-flip), Paired Scene Bootstrap qua seeds `17` & `43`, bộ đánh giá GO/PIVOT/INCONCLUSIVE/NO-GO | [`task3_metrics_and_bootstrap.ipynb`](notebooks/task3_metrics_and_bootstrap.ipynb) | [`task3_metrics_and_bootstrap.md`](docs/task3_metrics_and_bootstrap.md) & [`buoi3_failure_mechanism_decisive_control.md`](slides/buoi3_failure_mechanism_decisive_control.md) | [`test_task3_metrics.py`](tests/test_task3_metrics.py) |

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
│   └── task3_metrics_and_bootstrap.py
├── notebooks/
│   ├── task1_tensor_and_training.ipynb
│   ├── task2_controlled_experiments.ipynb
│   └── task3_metrics_and_bootstrap.ipynb
├── docs/
│   ├── task1_tensor_and_training.md
│   ├── task2_controlled_experiments.md
│   └── task3_metrics_and_bootstrap.md
├── slides/
│   └── buoi3_failure_mechanism_decisive_control.md
├── manifests/
│   └── b2_grouped_split_1200_300_400.json
├── outputs/figures/
│   ├── task2_failure_comparison.png
│   ├── task3_interaction_4cell.png
│   └── task3_paired_bootstrap_ci.png
└── tests/
    ├── test_task1_pipeline.py
    ├── test_task2_experiments.py
    └── test_task3_metrics.py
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
```

### Chạy lại toàn bộ 3 Jupyter Notebook in-place
```bash
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/task1_tensor_and_training.ipynb \
  notebooks/task2_controlled_experiments.ipynb \
  notebooks/task3_metrics_and_bootstrap.ipynb
```

### Chạy bộ kiểm thử `pytest`
```bash
PYTHONPATH=src pytest -v
```
