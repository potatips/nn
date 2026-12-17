# Báo cáo Task 4 & Task 6 · Notebook CPU Readiness B2 & Kiểm chứng Kiến trúc V-JEPA 2.1

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/potatips/nn/blob/Khang/notebooks/task6_cpu_readiness_b2.ipynb)

- **Mapping bảng tính `Research-ICCV2027`:** `Tasks` ID `4` (Architecture verification `vjepa2_1_vit_base_384`) & ID `6` (`Notebook CPU Readiness B2`)
- **Chạy 1-click trên Google Colab (CPU runtime):** Cell 1 của notebook tự động kiểm tra thư mục cục bộ và fallback sang clone nhánh `Khang` của `potatips/nn` khi chạy trên Colab — chỉ cần bấm **Runtime → Run all** (không cần GPU).
- **Mã nguồn, Notebook, Kiểm thử & Hình ảnh:**
  - Task 4 Architecture Module: [`task4_vjepa21_arch.py`](../src/b2_foundations/task4_vjepa21_arch.py)
  - Task 6 Readiness Module: [`task6_cpu_readiness.py`](../src/b2_foundations/task6_cpu_readiness.py)
  - Notebook đã chạy in-place trên CPU (13 cells + checklist PASS/FAIL): [`task6_cpu_readiness_b2.ipynb`](../notebooks/task6_cpu_readiness_b2.ipynb) ([Google Drive ID 6](https://drive.google.com/file/d/14aQOhuG_KbQ4CsUlxnPu3eFhRSbmcuKv/view?usp=drivesdk))
  - Kiểm thử đơn vị: [`test_task4_vjepa21_arch.py`](../tests/test_task4_vjepa21_arch.py), [`test_task6_cpu_readiness.py`](../tests/test_task6_cpu_readiness.py)
  - Hình vẽ xác minh: [`task4_vjepa21_feature_map_8f.png`](../outputs/figures/task4_vjepa21_feature_map_8f.png), [`task6_renderer_cue_flip.png`](../outputs/figures/task6_renderer_cue_flip.png)

---

## 1. Phần A (Thanh Toàn) · Draft Renderer, Exact Cue-Flip Check & Bảng 4 Ô

### 1.1 `DraftB2ClipRenderer` (tái sử dụng cho smoke test 128 clips ở Task 9)
- Sinh clip RGB `float32` kích thước `(3, 8, 384, 384)` trong `[0, 1]` từ `(scene_id, h, b, c)`:
  - **Vùng mask:** 4 frame cuối (`4..7`), `16 × 16` patches trung tâm (`rows 4..19, cols 4..19` = pixel `[64, 320) × [64, 320)`), khớp hoàn toàn `apply_center_pixel_mask`.
  - **Ngữ cảnh `h` và tín hiệu `c`:** Đặt hoàn toàn ngoài vùng mask — `h` tại `[8..56, 8..56]` và `c` tại `[328..376, 328..376]`.
  - **Marker nhị phân `b ∈ {0, 1}`:** Box `36 × 36` nằm trọn trong `[80, 304)` (khoảng cách an toàn tới biên mask `min_marker_margin_px = 20 px ≥ 16 px = 1 patch`) trên frame `4..7`, đặt tại slot phụ thuộc `scene_id` trong lưới `4 × 4` gộp slot để ngăn baseline vị trí cố định (`Fixed Top-K`).
  - **Moving Distractors:** `6–10` khối chuyển động tương phản cao ở các slot khác trong `[64, 320)`, rời rạc hoàn toàn với slot của marker `b`.
- **Smoke batch 128 clips (`render_batch_for_smoke_test`):** `(128, 3, 8, 384, 384)`, `torch.float32`, dải giá trị `[0.020, 0.980]`, cân bằng `h = 64/128`, `b = 64/128`, số distractor mỗi clip `6..10`.

### 1.2 Kết quả Exact Cue-Flip Check (`16` cặp `b=0` vs `b=1`, `9` cue slots khác nhau)

| Chỉ tiêu kiểm chứng | Giá trị đo trên CPU | Ngưỡng yêu cầu | Kết quả |
| :--- | :---: | :---: | :---: |
| `outside_mask_max_diff` | `0.0` | `== 0.0` (chính xác tuyệt đối) | **PASS** |
| `inside_mask_min_diff` / `max_diff` | `0.920` / `0.920` | `> 0.1` | **PASS** |
| `min_marker_margin_px` | `20 px` (`[84, 300) ⊂ [80, 304)`) | `≥ 16 px` | **PASS** |
| `distractor_max_diff` | `0.0` | `== 0.0` (không chạm distractor) | **PASS** |
| `masked_clip_max_diff` | `0.0` | `== 0.0` | **PASS** |
| `toy_masked_feature_max_diff` | `0.0` | `≤ 1e-5` | **PASS** |
| `toy_observed_feature_min_diff` | `5.0168` | `> 0.0` (đọc được marker khi chưa mask) | **PASS** |
| `vjepa21_masked_feature_max_diff` | `0.0` | `≤ 1e-5` | **PASS** |
| `vjepa21_observed_feature_max_diff` | `1.8368` | `> 0.0` | **PASS** |

![Task 6 Renderer Cue-Flip Verification](../outputs/figures/task6_renderer_cue_flip.png)

### 1.3 Bảng 4 ô `predictability × utility` (`n_train = 240`, `n_test = 240`, `K = 8`)

| Phương pháp | `Hi-Pred / Hi-Util` | `Lo-Pred / Hi-Util` | `Hi-Pred / Lo-Util` | `Lo-Pred / Lo-Util` | Cue Recall (%) | Mismatch Recall (%) | Số slot TB | Utility DiD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Predictive-only` | `89.58` | `50.42` | `100.00` | `100.00` | `0.00` | `0.00` | `0.00` | `0.00` |
| `Random Top-K` | `89.58` | `61.25` | `88.75` | `85.83` | `21.25` | `23.33` | `8.00` | `25.00` |
| `Residual-norm Top-K` | `61.67` | `48.33` | `100.00` | `100.00` | `0.00` | `0.00` | `8.00` | `-2.09` |
| **`B2 Paired-Swap`** | **`100.00`** | **`100.00`** | **`100.00`** | **`100.00`** | **`80.42`** | **`100.00`** | **`5.18`** | **`49.58`** |
| `Raw-only (all z)` | `100.00` | `100.00` | `100.00` | `100.00` | `100.00` | `100.00` | `32.00` | `49.58` |

- **Predictive Gap `G`:** `89.58 − 50.42 = 39.16` điểm (`≥ 5`); **B2 Gap Recovery:** `126.61%` (chỉ dùng `5.18` slots/clip, đạt `100.00%` mismatch recall và `0.00` sụt giảm trên `Lo-Util`).

---

## 2. Phần B (Minh Tuấn) · Hand-Worked Swap (`Δ`) & Dummy Decoder `[64, 32, 128]`

- **Kiểm chứng Trang 4:** Với `y = 1`, `P(b=1 | p_i) = 0.30`, `P(b=1 | r_i) = 0.65`:
  `Δ_i = BCE(0.30, 1) − BCE(0.65, 1) = ln(0.65 / 0.30) = 0.773189888`.
- **Single failure case:** `cue_slot = 7` (`‖r_7‖₂ = 1.20 < max_distractor = 4.82`) bị `Residual-norm Top-K` bỏ sót (chọn `[30, 28, 25, 21, 16, 12, 9, 5]`), còn `B2` chọn `[7]` (`P = 0.65`, dự đoán đúng).
- **Chạy thử `SlotAllocator (272 → 128 → 1)` & `B2TaskDecoder` trên tensor `[64, 32, 128]`:**
  - Tensor shapes xác minh: `p, r: (64, 32, 128)` → `allocator_scores: (64, 32)` → `slot_mask: (64, 32)` (`avg = 8.0, max = 8 ≤ K=8`) → `mixed_slots: (64, 32, 128)` → `decoder_logits: (64, 1)`.
  - `Allocator Huber loss`: `0.01496 → 0.00410` (20 bước `AdamW`).
  - `Decoder BCE loss`: `0.71853 → 0.31060` (`100.00%` train accuracy).

---

## 3. Phần C (Hoàng Khang) · Byte-Budget Calculator & Dummy Scoring / Bootstrap

### 3.1 Bảng tính Representation Byte-Budget (`D = 128`)

| Cấu hình | `M` | `K` | `D` | Dtype | Vector (B) | Type bits (B) | Tổng (bytes/clip) | KB / clip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2 Standard (FP16)** | `32` | `8` | `128` | `FP16` | `8,192` | `4` | **`8,196`** | `8.004` |
| B2 Full Precision (FP32) | `32` | `8` | `128` | `FP32` | `16,384` | `4` | `16,388` | `16.004` |
| B2 Quantized (INT8) | `32` | `8` | `128` | `INT8` | `4,096` | `4` | `4,100` | `4.004` |
| Stress Test (`M=16, K=4`) | `16` | `4` | `128` | `FP16` | `4,096` | `2` | **`4,098`** | `4.002` |
| Expanded Slots (`M=64, K=16`) | `64` | `16` | `128` | `FP16` | `16,384` | `8` | `16,392` | `16.008` |

### 3.2 Paired Scene Bootstrap (`seeds 17 & 43`, `1,000` resamples) & 4 Kịch bản Quyết định

| Kịch bản | Số scene `N` | Verdict | Pooled Margin (`B2 − Ctrl`) | 95% Paired CI | Giảm độ rộng CI vs Unpaired |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `go` | `300` | **`GO`** | `+9.50` | `[+6.02, +12.97]` | `28.35%` |
| `pivot` | `300` | **`PIVOT`** | `-9.83` | `[-13.22, -6.33]` | `25.37%` |
| `inconclusive` | `40` | **`INCONCLUSIVE`** | `+7.50` | `[-1.40, +17.43]` | `36.20%` |
| `no_go` | `300` | **`NO-GO`** | `-0.67` | `[-4.35, +3.01]` | `34.69%` |

---

## 4. Phụ lục (Task 4) · Kiểm chứng Kiến trúc `vjepa2_1_vit_base_384` trên CPU

- **Encoder (`VJEPA21ViTB16Encoder`):** Khớp 100% mã nguồn `facebookresearch/vjepa2` (`img_size=384, patch_size=16, tubelet_size=2, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True, LayerNorm(eps=1e-6), GELU, 3D separable RoPE d=h=w=20 + interpolate_rope=True (15/23), img_temporal_dim_size=1, checkpoint_key="ema_encoder"`). Tổng tham số **`86,833,152` (`86.83M`)**, `0` trainable, chạy deterministic CPU init (`eval() + torch.no_grad()`, không tải `.pt`).
- **Predictor (`VJEPA21PredictorSpec`):** `predictor_embed_dim=384, depth=12, num_heads=12, num_mask_tokens=8, n_output_distillation=1, return_all_tokens=True, teacher_embed_dim=1664, out_embed_dim=1664` (`22,874,752` tham số).
- **Xác nhận 8-frame vs 16-frame:** Không có ràng buộc nào cấm `num_frames = 8` trên `vjepa2_1_vit_base_384`:
  - **8 frames:** `(1, 3, 8, 384, 384) → (1, 2304, 768) → (1, 4, 24, 24, 768) → (1, 32, 768)` (`rope_t ∈ 0..3`), thời gian CPU trong notebook **`6,703.33 ms` (`6.70 s`)**.
  - **16 frames:** `(1, 3, 16, 384, 384) → (1, 4608, 768) → (1, 8, 24, 24, 768) → (1, 32, 768)` (`rope_t ∈ 0..7`), thời gian CPU trong notebook **`17,710.80 ms` (`17.71 s`)**.

### Thống kê từng tubelet slice (`t = 0..3` trên 8 frames)

| Slice `t` | Khung hình | Vùng mask | Post-LN `‖z‖₂` (`norms_block[-1]`) | Pre-LN `‖h‖₂` (block 11) | Channel Mean / Std |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `frames 0..1` | `False` | `27.7128 ± 0.0000` (`= √768`) | `25.1853 ± 4.1398` | `+0.000000` / `1.0000` |
| `1` | `frames 2..3` | `False` | `27.7128 ± 0.0000` (`= √768`) | `24.8178 ± 4.1354` | `+0.000000` / `1.0000` |
| `2` | `frames 4..5` | `True` | `27.7128 ± 0.0000` (`= √768`) | `24.6035 ± 4.2538` | `+0.000000` / `1.0000` |
| `3` | `frames 6..7` | `True` | `27.7128 ± 0.0000` (`= √768`) | `24.4266 ± 4.3196` | `+0.000000` / `1.0000` |

![Task 4 V-JEPA 2.1 8-Frame Feature Map](../outputs/figures/task4_vjepa21_feature_map_8f.png)

---

## 5. Kết quả Kiểm thử Đơn vị (`pytest`)

Chạy lệnh `PYTHONPATH=src /home/antigravity/.venvs/nn/bin/pytest -v`:
- **Tổng số test:** `19/19 PASSED` trong `157.47s (0:02:37)` (`test_task1_pipeline.py`: 5, `test_task2_experiments.py`: 4, `test_task3_metrics.py`: 4, `test_task4_vjepa21_arch.py`: 3, `test_task6_cpu_readiness.py`: 3).

---

## 6. Checklist Tổng hợp Cuối Notebook (Cell 12)

Cell cuối của [`task6_cpu_readiness_b2.ipynb`](../notebooks/task6_cpu_readiness_b2.ipynb) tự động kiểm khẳng 6 điều kiện sau và khẳng định `OVERALL TASK 6 CPU READINESS: PASS (READY FOR TASK 7 TEACHER CHECK)`:
1. `DraftB2ClipRenderer` 128-clip smoke batch `(128, 3, 8, 384, 384)` cân bằng `h = 64/128`, `b = 64/128`.
2. `Exact Cue-Flip Check` (`16` cặp, `outside_mask_max_diff == 0.0`, Toy & V-JEPA 2.1 `masked_feature_max_diff <= 1e-5`, `min_marker_margin_px >= 16`).
3. Bảng 4 ô `2×2`: `G >= 5.0`, `B2 gap recovery >= 30%`, `Residual-norm Top-K` thất bại trên `Lo-Pred/Hi-Util` (`< 60.0`), `B2` đạt `>= 90.0`.
4. Phép hoán đổi trang 4 (`Δ = ln(0.65/0.30) = 0.773189888`), failure case trang 4, dummy `[64, 32, 128]` (`max_selected_slots <= 8`, Huber & BCE loss giảm).
5. Byte-Budget (`8,196 B/clip` chuẩn FP16, `4,098 B/clip` stress test) & 4 kịch bản Paired Bootstrap (`GO / PIVOT / INCONCLUSIVE / NO-GO`).
6. Phụ lục Task 4 (`vjepa2_1_vit_base_384` `86,833,152` params, `0` trainable, 8f & 16f trace PASS).


