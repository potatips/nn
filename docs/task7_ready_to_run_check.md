# Task 7 · Hồ Sơ Ready-to-Run Check Trước Khi Đặt GPU Slot (B2 · ICCV 2027)

- **Mapping bảng tính `Research-ICCV2027`:** `Tasks` ID `7` (*Ready-to-run check với thầy*) & `Mốc nộp nội bộ` ID `3` (*Điều kiện bắt buộc để đặt GPU slot*)
- **Kho mã nguồn & Tài liệu kiểm chứng:**
  - Module kiểm chứng tổng hợp Task 7: [`src/b2_foundations/task7_ready_to_run.py`](../src/b2_foundations/task7_ready_to_run.py)
  - Kiểm thử đơn vị Task 7: [`tests/test_task7_ready_to_run.py`](../tests/test_task7_ready_to_run.py)
  - Notebook CPU Readiness (Task 6): [`notebooks/task6_cpu_readiness_b2.ipynb`](../notebooks/task6_cpu_readiness_b2.ipynb) ([Mở trên Google Colab](https://colab.research.google.com/github/potatips/nn/blob/Khang/notebooks/task6_cpu_readiness_b2.ipynb) · [Google Drive ID 6](https://drive.google.com/file/d/14aQOhuG_KbQ4CsUlxnPu3eFhRSbmcuKv/view?usp=drivesdk))
  - Slide trình bày buổi check với thầy: [`slides/task7_ready_to_run_check.tex`](../slides/task7_ready_to_run_check.tex)
  - Sơ đồ & Biểu đồ xác minh: [`task7_inference_and_train_only_diagram.png`](../outputs/figures/task7_inference_and_train_only_diagram.png), [`task7_gpu_budget_and_gonogo.png`](../outputs/figures/task7_gpu_budget_and_gonogo.png)

---

## 1. Problem trong 2 câu (2-Sentence Problem Statement)

- **Tiếng Việt:**
  > Khi một dấu hiệu bất ngờ nằm trong vùng bị che của video quyết định đáp án, bộ dự báo thuần túy bỏ sót tín hiệu đó, còn cách chọn các ô có sai số dự báo lớn nhất lại bị chuyển động nền vô ích đánh lừa nên tiêu tốn hạn mức biểu diễn cố định. B2 giải quyết bằng cách học chọn tối đa $K = 8$ ô phần dư $r_i = z_i - p_i$ dựa trên mức giảm loss thực tế của từng tác vụ qua hoán đổi ghép cặp ($\Delta_i$) trong đúng ngân sách **8,196 bytes mỗi clip**.

- **English:**
  > When an unexpected masked cue determines the downstream answer, predictive-only representations miss it while error-norm Top-$K$ heuristics waste a fixed token budget on high-residual background distractors. B2 learns a lightweight slot allocator via paired swap supervision ($\Delta_i$) to replace at most $K = 8$ slots with task-useful residuals $r_i = z_i - p_i$ inside a strict **8,196-byte-per-clip** bottleneck.

---

## 2. Inference Diagram & Chuỗi Tensor (8,196 bytes/clip)

![Inference Architecture & Train-Only Firewall](../outputs/figures/task7_inference_and_train_only_diagram.png)

### Luồng Suy luận Chi tiết (Runtime / Held-Out Legal)

```mermaid
flowchart LR
    Clip["Clip gốc<br/>(B, 3, 8, 384, 384)"] --> EncObs["Frozen V-JEPA 2.1 ViT-B/16<br/>(86.83M params, 0 train)"]
    Clip --> Mask["Center Pixel Mask<br/>frames 4..7, [64, 320)^2"]
    Mask --> EncMsk["Same Frozen V-JEPA 2.1<br/>(Mean-filled masked clip)"]
    EncObs --> PoolZ["Last 2 slices -> 4x4 pool -> PCA-128<br/>z_i in (B, 32, 128)"]
    EncMsk --> PoolC["Last 2 slices -> 4x4 pool -> PCA-128<br/>c_i in (B, 32, 128)"]
    PoolC --> Ridge["Frozen Ridge P<br/>p_i = W c_i + b in (B, 32, 128)"]
    PoolZ --> Res["Residual r_i = z_i - p_i<br/>(tính on-the-fly)"]
    Ridge --> Res
    Ridge --> Alloc["SlotAllocator MLP<br/>[p_i, r_i, e_q] (272 -> 128 -> 1)"]
    Res --> Alloc
    Alloc --> Budget["Payload cố định 8,196 B/clip<br/>M=32 x 128 FP16 + 32 type bits<br/>(chọn <= K=8 slot r_i, còn lại p_i)"]
    Budget --> Dec["2-layer Transformer Decoder<br/>(B, 33, 128) -> logit (B, 1)"]
```

| Bước | Tên bước | Hình dạng Tensor (`B` = batch) | Ghi chú triển khai & Đóng băng |
| :---: | :--- | :---: | :--- |
| 1 | `raw_clip` | `(B, 3, 8, 384, 384)` | `float32`, ImageNet normalized cho V-JEPA 2.1 |
| 2 | `vit_b16_tubelets` | `(B, 4, 24, 24, 768)` | Tubelet `2`, patch `16` → `2,304` tokens (`ema_encoder`, frozen) |
| 3 | `mask_slice_crop` | `(B, 2, 16, 16, 768)` | `4` frame cuối (`t = 2, 3`), vùng trung tâm `[64, 320)×[64, 320)` |
| 4 | `pooled_slots_raw` | `(B, 32, 768)` | Adaptive pool `4×4` mỗi slice → `M = 32` slots |
| 5 | `pca_projection` | `(B, 32, 128)` | PCA-128 fit trên `train`, đóng băng và dùng chung cho `z` và `c` |
| 6 | `ridge_prediction` | `(B, 32, 128)` | Ridge `P` fit trên `train`; `r_i = z_i - p_i` tính khi cần, **không lưu đĩa riêng** |
| 7 | `allocator_input` | `(B, 32, 272)` | Ghép `[p_i (128), r_i (128), e_q (16)]` |
| 8 | `allocator_scores` | `(B, 32)` | Shared MLP `272 → 128 → 1`, chọn top-`K` (`K ≤ 8`) với điều kiện chọn dương |
| 9 | `decoder_sequence` | `(B, 33, 128)` | `1` task query token + `32` slots (`p_i` hoặc `r_i`) + slot-type bit `s_i` (`8,196 B/clip`) |
| 10 | `decoder_logits` | `(B, 1)` | Transformer Decoder `2` lớp (`width=128, 4 heads, FFN=256`) → logit nhị phân |

---

## 3. Train-Only Inputs & Ranh giới Chống Rò Rỉ (Zero-Leakage Firewall)

Hàm `verify_zero_leakage_boundary()` trong [`task7_ready_to_run.py`](../src/b2_foundations/task7_ready_to_run.py) kiểm chứng tính rời rạc tuyệt đối giữa 3 vùng dữ liệu sau:

| Vùng dữ liệu | Danh sách biến / artifact | Mục đích & Phạm vi được phép truy cập |
| :--- | :--- | :--- |
| **1. Inference-Legal Inputs** *(Runtime / Dev / Test)* | `clip_frames_tchw`, `masked_clip_frames_tchw`, `frozen_vjepa21_z`, `frozen_vjepa21_p`, `residual_r_on_the_fly`, `task_id`, `selected_slot_type_bitmap` | Toàn bộ những gì Allocator và Decoder được phép nhìn thấy khi đánh giá trên `dev` và `test`. |
| **2. Train-Only Artifacts** *(Cấm tuyệt đối ở Test)* | `ground_truth_label_y`, `scene_grouped_fold_id` (`Fold 0/1: 600/600`), `frozen_pca_128_fit`, `frozen_ridge_p_fit`, `two_fold_reference_decoders_d_ref`, `paired_swap_targets_delta_p_to_r` ($\Delta_i$), `paired_swap_targets_delta_p_to_z` ($\Delta_i^{\text{raw}}$), `allocator_huber_targets`, `optional_dev_temperature_T` | Chỉ dùng trên `train` (riêng `dev` dùng cho early-stopping và chọn control / calibration nếu bật). Không bao giờ được dùng nhãn để chọn slot khi suy luận! |
| **3. Never-Model-Visible Metadata** *(Chỉ phục vụ Audit & Sinh dữ liệu)* | `scene_id`, `predictability_factor`, `utility_factor`, `context_hint_h`, `marker_bit_b`, `independent_signal_c`, `cue_patch_local`, `marker_bbox`, `distractor_slots_rc` | Bị tách hẳn khỏi mọi input của mô hình ở cả `train`, `dev` lẫn `test`; chỉ dùng sau khi suy luận xong để tính bảng 4 ô và kiểm toán. |

### Khóa chống rò rỉ theo `scene_id`
- Manifest [`manifests/b2_grouped_split_1200_300_400.json`](../manifests/b2_grouped_split_1200_300_400.json) (`SHA-256: a90e1fff536febab...`): `1,200` train scenes (`Fold 0: 600`, `Fold 1: 600`) / `300` dev scenes / `400` test scenes (`3,800` clip variants, `7,600` clip-query rows).
- **Cross-split overlap = `0`**, **Cross-fold overlap = `0`**. Nếu chia ngẫu nhiên theo dòng clip-query (naive split), có tới **`97.37%` (`1,149 / 1,180`)** `scene_id` của tập `test` bị rò rỉ vào `train`!
- Trong `D_ref` 2-fold (Task 14): `D_ref(Fold 0)` chấm điểm chéo cho `Fold 1` và ngược lại, nên không có dòng nào bị chấm bởi decoder đã thấy nhãn của chính nó. Tập `test` được **khóa hoàn toàn** cho tới sau Task 19.

---

## 4. CPU Example Có Đáp Án (Verified Deterministic Walkthrough)

Toàn bộ ví dụ số sau có thể chạy lại 1 lệnh qua `PYTHONPATH=src python3 -m b2_foundations.task7_ready_to_run` hoặc trong [`task6_cpu_readiness_b2.ipynb`](../notebooks/task6_cpu_readiness_b2.ipynb):

### 4.1 Kiến trúc `vjepa2_1_vit_base_384` trên CPU (`seed = 17`)
- **Tham số:** `86,833,152` (`86.83M`, `0` trainable), `checkpoint_key = "ema_encoder"`, `img_temporal_dim_size = 1`, `interpolate_rope = True`.
- **8-frame trace:** `(1, 3, 8, 384, 384) → (1, 2304, 768) → (1, 4, 24, 24, 768) → (1, 32, 768)` chạy trong `~6.70 s` trên CPU; Post-LN norm mọi token đạt chính xác `‖z‖₂ = 27.7128 (= √768)`. (Cấu hình `16 frames` cũng tương thích sạch: `(1, 4608, 768) → (1, 8, 24, 24, 768)`, `~17.71 s`).

### 4.2 Exact Cue-Flip Check (`16` cặp `b = 0` vs `b = 1` trên `9` cue slots)
- `outside_mask_max_diff = 0.0` (tuyệt đối bằng `0` ngoài vùng `[64, 320)×[64, 320)` trên frames `4..7`).
- `min_marker_margin_px = 20 px ≥ 16 px` (`1` patch an toàn từ biên mask); `distractor_max_diff = 0.0`.
- `masked_clip_max_diff = 0.0`; sau khi qua encoder đóng băng:
  - Toy encoder + PCA-Ridge: `toy_masked_feature_max_diff = 0.0 ≤ 1e-5` (khi bỏ mask: `min_diff = 5.0168`).
  - V-JEPA 2.1 ViT-B/16 CPU: `vjepa21_masked_feature_max_diff = 0.0 ≤ 1e-5` (khi bỏ mask: `max_diff = 1.8368`).

### 4.3 Phép Hoán Đổi Tính Tay (Trang 4 Proposal) & Dummy Decoder `[64, 32, 128]`
- Cho clip có nhãn thật `y = 1`, xác suất trước và sau khi thay slot $i$ ($p_i \to r_i$): $\hat{P}(b=1 \mid p_i) = 0.30$, $\hat{P}(b=1 \mid r_i) = 0.65$:
  $$\Delta_i = \text{BCE}(0.30, 1) - \text{BCE}(0.65, 1) = (-\ln 0.30) - (-\ln 0.65) = \ln\!\left(\frac{0.65}{0.30}\right) = \mathbf{0.773189888}$$
- Chạy `SlotAllocator (272 → 128 → 1)` và `B2TaskDecoder` trên tensor giả `(64, 32, 128)`:
  - `Allocator Huber loss`: `0.01496 → 0.00410` (20 bước `AdamW`), `max_selected_slots = 8 ≤ K = 8`.
  - `Decoder BCE loss`: `0.71853 → 0.31060`, đạt **`100.00%`** train accuracy.

### 4.4 Bảng 4 Ô Factorial CPU (`n_train = 240, n_test = 240, K = 8`) & Byte-Budget / Bootstrap
- **Predictive Gap $G$:** `89.58 − 50.42 = 39.16` điểm; **`Residual-norm Top-K`:** `48.33` BA (`0.00%` cue recall); **`B2 Paired-Swap`:** **`100.00` BA** (`126.61%` gap recovery, `100.00%` mismatch recall, trung bình `5.18` slots/clip, `0.00` tụt giảm trên `Lo-Util`).
- **Byte-Budget cố định:** Chuẩn B2 (`M=32, K=8, D=128, FP16`): `32 × 128 × 2 + 4 = 8,196 bytes/clip` (`8.004 KB`); Stress test (`M=16, K=4, D=128, FP16`): `16 × 128 × 2 + 2 = 4,098 bytes/clip`.
- **Scoring & Paired Bootstrap (`20-scene toy` + 4 kịch bản `N=300/40`):**
  - 20-scene toy: `G = 40.0`, `Recovery(B2) = 75.0%`, `Margin = +15.0`, `DiD = +30.0`.
  - 4 kịch bản quyết định: `go` (`+9.50`, 95% CI `[+6.02, +12.97]` → **`GO`**), `pivot` (`-9.83`, `[-13.22, -6.33]` → **`PIVOT`**), `inconclusive` (`+7.50`, `[-1.40, +17.43]` → **`INCONCLUSIVE`**), `no_go` (`-0.67`, `[-4.35, +3.01]` → **`NO-GO`**).

---

## 5. Failure Case & Các Bẫy Kỹ Thuật Cần Chặn Trước GPU

### 5.1 Failure Case Cốt Lõi (Ví dụ Trang 4 Proposal B2)
Với `h = 0, b = 1, M = 32, K = 8`:
- **Cue slot thật (`slot #7`):** chứa marker $b=1$ nhưng biến thiên pixel nhỏ → chuẩn phần dư nhỏ **`‖r_7‖₂ = 1.20`**, nhưng $\Delta_7 = \ln(0.65 / 0.30) = \mathbf{+0.7732}$.
- **10 Distractor slots (`slots [1, 3, 5, 9, 12, 16, 21, 25, 28, 30]`):** chuyển động nền mạnh nên **`‖r_j‖₂ ∈ [4.10, 4.82]`**, nhưng vô ích với nhãn $y$ ($\Delta_j = 0.0$).
- **Kết quả đối chiếu:**
  - `Predictive-only`: không thấy marker bị che → dự đoán theo `h = 0` (`P(b=1) = 0.30`) → **SAI**.
  - `Residual-norm Top-K`: bị hút toàn bộ 8 suất vào 8 distractor lớn nhất (`[30, 28, 25, 21, 16, 12, 9, 5]`) → bỏ sót hoàn toàn `slot #7` (`P = 0.30`) → **SAI**.
  - **`B2 Paired-Swap`:** bỏ qua độ lớn thô của distractor, chọn đúng `slot #7` (`P = 0.65`) → **ĐÚNG**.

### 5.2 Bốn Bẫy Kỹ Thuật trong Pilot & Phương Án Kiểm Soát

| Rủi ro / Bẫy | Cơ chế gây hỏng kết luận | Cách chặn đã khóa trong B2 |
| :--- | :--- | :--- |
| **1. Rò rỉ scene qua naive split** | Cùng `scene_id` xuất hiện cả ở `train` và `test` (`97.37%` rò rỉ trong thử nghiệm Task 2) → model học thuộc nền scene. | Grouped split tuyệt đối theo `scene_id` (`manifests/b2_grouped_split_1200_300_400.json`), `0` overlap giữa split và giữa 2 fold của `D_ref`. |
| **2. Rò rỉ kênh phụ qua bitmap** | Allocator mã hóa đáp án vào vị trí 0/1 của `slot_mask` thay vì nội dung $r_i$. | Bắt buộc chạy **Payload Audit**: `Bitmap-only` (zero payload), `Permuted residual`, và `Exact-K`. |
| **3. Shortcut tọa độ cố định** | Nếu marker $b$ đặt cố định 1 vị trí, baseline `Fixed Top-K` thắng mà không cần học. | `DraftB2ClipRenderer` đặt marker theo hàm băm `scene_id` trên lưới `4×4` (khẳng định `Fixed Top-K` thất bại). |
| **4. Calibration của `D_ref` *(Cần thầy duyệt)*** | **Phát hiện thực nghiệm ngày 17/12 (nhánh `MinhTuan`, commit `b244fdc`):** Khi chạy `swap_delta.py` trên dữ liệu giả 2.400 clip, `D_ref` dừng sớm theo recipe mặc định có xu hướng bỏ qua `task_id` (độ chính xác theo câu hỏi chỉ `65–71%`); còn nếu train đủ `30` epoch, `D_ref` lại quá tự tin khiến $\Delta_i$ bị đẩy lệch thành `-0.713` khi hỏi `c` ở slot giấu `b`. | Thêm tùy chọn `--calibrate` (temperature scaling trên `dev`, $T \approx 3.7$): slot giấu `b` khi hỏi `b` đạt `+0.673` (khớp lý thuyết `~0.69`), khi hỏi `c` về `-0.040`, độ chính xác câu hỏi tăng lên **`97.5%`** (dev loss thông thường không bắt được lỗi này). Mặc định vẫn giữ recipe gốc — **xin thầy chốt có bật `--calibrate` ở Task 14 hay không**. |

---

## 6. Config Plan, Phân Công & Ngân Sách 100 GPU-Hours

### 6.1 Siêu Tham Số Đã Khóa (Locked Pilot Config)

| Nhóm cấu hình | Giá trị đã khóa | Ghi chú & Phương án dự phòng |
| :--- | :--- | :--- |
| **Backbone** | `vjepa2_1_vit_base_384` (`ema_encoder`, frozen, `86.83M`, `768-d`) | `8 frames` (`4×24×24`). Nếu Task 8 checkpoint bắt buộc `16 frames` → dùng `16 frames` cho **mọi** phương pháp (`Risk #9`). |
| **Mask & Pooling** | Frames `4..7`, center `[64, 320)²`, marker `[80, 304)` (`margin ≥ 16 px`), pool `4×4` | `M = 32` slots (`2×4×4`), `PCA-128` + `Ridge P` fit trên `train` rồi đóng băng; `r_i = z_i - p_i` tính động. |
| **Budget** | Chuẩn `M = 32, K = 8, D = 128, FP16` (**`8,196 B/clip`**) | Stress test tùy chọn (Ngày 13–14): `M = 16, K = 4, D = 128, FP16` (`4,098 B/clip`). |
| **Splits** | `1,200` train (`Fold 0: 600, Fold 1: 600`) / `300` dev / `400` test (`scene_id` grouped) | Sàn tối thiểu nếu thiếu giờ GPU: `800 / 200 / 300`. Tập `test` khóa chặt tới sau Task 19. |
| **Training Recipe** | `AdamW`: decoder `lr=3e-4`, allocator `lr=1e-3`, `wd=1e-2`, `bs=64`, `max_epochs=30`, `patience=5` | Allocator: `HuberLoss(delta=1.0)` trên tối đa `8` ứng viên/dòng (`4` norm + `4` uniform, nền `7` slots `r`). |
| **Seeds & Bootstrap** | `2` confirmatory seeds: **`17` & `43`**; Paired scene bootstrap `B = 2,000` resamples | Mọi đánh giá chính tính trên `pooled = 0.5 × (seed17 + seed43)`. |
| **Matched Controls** | `Predictive-only`, `Raw-only`, `Fixed`, `Random`, `Residual-norm`, `Learned raw`, `Learned bottleneck`, **`Task-only selector`** *(quyết định)*, `Oracle (dev)`, `Payload audit` | Chọn **strongest matched control** trên `dev` trước khi mở khóa `test` tại Task 20. |

### 6.2 Phân Công Thực Hiện Pilot (`Phân công B2`)

| Thành viên | Câu hỏi phụ trách | Tasks ID | Code viết chung |
| :--- | :--- | :---: | :--- |
| **Thanh Toàn** | Dữ liệu có đúng, và vấn đề có thật không? | `8, 9, 11, 12, 16, 21` | Đọc dữ liệu, trích xuất `z` và `p` |
| **Minh Tuấn** | Allocator B2 có chọn đúng slot có ích không? | `13, 14, 15, 17, 22` | `Decoder`, 2-fold `D_ref` & tính $\Delta$ |
| **Hoàng Khang** | B2 có thật sự hơn các cách khác không? | `10, 18, 19, 20` | Dự toán GPU, learned controls, scoring & bootstrap |

### 6.3 Kế Hoạch Trần 100 GPU-Hours Theo Chặng

![100 GPU-Hour Plan & GO/NO-GO Gates](../outputs/figures/task7_gpu_budget_and_gonogo.png)

| Chặng | Nội dung chính | Tasks ID | Trần chặng (GPU-h) | Trần lũy kế (GPU-h) |
| :--- | :--- | :---: | :---: | :---: |
| **Ngày 1–2** | Xác nhận checkpoint `vjepa2_1_vit_base_384`, smoke test 128 clips, báo dự toán GPU | `8, 9, 10` | `8` | `8` |
| **Ngày 3–4** | Chốt renderer + split, cache `z/p`, fit PCA/Ridge, sanity probes (`≥80%` BA) | `11, 12, 13` | `14` | `22` |
| **Ngày 5–7** | Train `D_ref` 2-fold, tạo $\Delta_i$ (`p→r` & `p→z`), simple baselines & oracle | `14, 15, 16` | `16` | `38` |
| **Ngày 8–10** | Train Allocator/Decoder B2 (`dynamic-K` & `exact-K`), 3 learned controls, khóa dev | `17, 18, 19` | `22` | `60` |
| **Ngày 11–12** | Chạy `test` 2 seeds (`17, 43`), paired bootstrap 95% CI, ablations & payload audit | `20, 21` | `20` | `80` |
| **Ngày 13–14** | Budget stress test (`M=16, K=4`) / native predictor + Decision Memo ngày 14 | `22, 23` | `8` | `88` |
| **Dự phòng** | Rerun / sửa lỗi / tái kiểm tra | — | `12` | **`100`** |

---

## 7. Bảng Tiêu Chí GO / PIVOT / INCONCLUSIVE / NO-GO & Cổng Dừng Sớm

### 7.1 Sáu Ngưỡng Đánh Giá Chính Thức (Trang 7 Proposal & Tab `GO-NO-GO B2`)

| # | Chỉ số đánh giá | Phạm vi kiểm tra | Ngưỡng bắt buộc để `GO` | Nếu không đạt |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Predictive Gap `G`** (`BA_pred(hi,hi) − BA_pred(lo,hi)`) | Cả 2 seed (`17` & `43`) | **`≥ 5.0` điểm** | **`NO-GO`** (task không cần residual) |
| **2** | **Gap Recovery** (`100 × (BA_B2 − BA_pred) / G`) | Cả 2 seed (`17` & `43`) | **`≥ 30.0%`** | **`PIVOT`** |
| **3** | **B2 − Strongest Matched Control** (chọn trên `dev`) | Cả 2 seed (`17` & `43`) | **`≥ +1.0` điểm** | **`PIVOT`** (thu hẹp claim / diagnostic) |
| **4** | **Cận dưới 95% Paired Bootstrap CI** (pooled 2 seeds) | Pooled `17 & 43` (`B=2,000`) | **`> 0.0` điểm** | **`INCONCLUSIVE`** (nếu cắt 0) hoặc **`PIVOT`** (nếu `< 0`) |
| **5** | **Mức giảm trên Low-Utility** (`BA_pred(lo,lo) − BA_B2(lo,lo)`) | Cả 2 seed (`17` & `43`) | **`≤ 1.0` điểm** | **`PIVOT`** (vi phạm guardrail an toàn) |
| **6** | **Payload Audit** (`Bitmap-only`, `Permuted residual`, `Exact-K`) | Tập `test` | **Sạch (`Có`)** | Ẩn type bit & audit lại; nếu vẫn do bitmap → **`PIVOT / NO-GO`** |

### 7.2 Bốn Quyết Định Kết Thúc Pilot & Cổng Dừng Sớm Trước Ngày 5

| Quyết định / Cổng | Điều kiện kích hoạt cụ thể | Hành động bắt buộc |
| :--- | :--- | :--- |
| **Gate Ngày 1–2 (`Tasks 8–10`)** | Sai shape `4×24×24`, rò rỉ pixel khi cue-flip (`diff > 0`), Peak VRAM `≥ 22 GB`, hoặc dự toán vượt `100` GPU-h | Sửa/đồng bộ `16f`, sửa mask, hoặc cắt về sàn `800/200/300` trước khi cache feature lớn |
| **Gate Ngày 4 (`Task 13`)** | Full-observed probe `< 80%` BA ở `low predictability`, hoặc masked prediction `≠ chance` | **`NO-GO` NGAY** — không chạy `D_ref` hay train allocator |
| **`GO` (Ngày 14)** | Đạt đủ **6/6** ngưỡng ở Bảng 7.1 trên cả 2 seed (`17, 43`) | Mở `P5`: TAP-Vid-DAVIS, native V-JEPA predictor, backbone thứ 2 |
| **`PIVOT` (Ngày 14)** | `G ≥ 5` nhưng `Task-only` / `Learned raw` / `Learned bottleneck` ngang hoặc thắng B2, hoặc gain do bitmap | Thu hẹp claim về *learned allocation* hoặc chuyển thành bài *diagnostic* |
| **`INCONCLUSIVE` (Ngày 14)** | Điểm trung bình dương nhưng pooled 95% CI cắt qua `0.0` | Không được claim `GO`; tăng quy mô lên `1,200 / 300 / 400` & kiểm tra độ ổn định |
| **`NO-GO` (Ngày 14)** | `G < 5.0`, sanity probe `< 80%`, rò rỉ mask, hoặc oracle headroom biến mất | **DỪNG đề tài B2** ngay lập tức |

---

## 8. Checklist Xin Thầy Duyệt Để Đặt GPU Slot

| Hạng mục kiểm tra | Trạng thái | Bằng chứng xác minh |
| :--- | :---: | :--- |
| **1. Problem trong 2 câu (VI & EN)** | **Sẵn sàng** | Mục 1 & `PROBLEM_STATEMENT_VI/EN` (`count_sentences == 2`) |
| **2. Inference diagram (`8,196 B/clip`)** | **Sẵn sàng** | Mục 2 & [`task7_inference_and_train_only_diagram.png`](../outputs/figures/task7_inference_and_train_only_diagram.png) |
| **3. Train-only inputs & Zero-leakage firewall** | **Sẵn sàng** | Mục 3 & `verify_zero_leakage_boundary() == PASS` (`0` overlap) |
| **4. CPU example có đáp án** | **Sẵn sàng** | Mục 4, `task7_ready_to_run.py` & [`task6_cpu_readiness_b2.ipynb`](../notebooks/task6_cpu_readiness_b2.ipynb) |
| **5. Failure case & Câu hỏi `--calibrate` (`D_ref`)** | **Sẵn sàng (chờ thầy chốt `--calibrate`)** | Mục 5 (ví dụ trang 4 + phát hiện commit `b244fdc` trên `MinhTuan`) |
| **6. Config plan & Ngân sách `100` GPU-hours** | **Sẵn sàng** | Mục 6 & [`task7_gpu_budget_and_gonogo.png`](../outputs/figures/task7_gpu_budget_and_gonogo.png) |
| **7. Bảng GO / PIVOT / INCONCLUSIVE / NO-GO** | **Sẵn sàng** | Mục 7 (`6` ngưỡng khóa & `4` cổng dừng sớm) |
