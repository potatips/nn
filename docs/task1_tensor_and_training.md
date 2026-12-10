# Báo cáo Task 1 · Buổi 1: Tensor và Training trên CPU (B2)

- **Mapping bảng tính `Research-ICCV2027`:** `Tasks` ID `1` (`P1. Nền tảng & Đọc paper` · Hạn `10/12/2026`)
- **Mục tiêu:** *In shapes qua từng step của toy pipeline, chạy forward pass và gradient check nhỏ trên CPU* (tham khảo *Dive into Deep Learning* & Proposal B2 trang 4–5).
- **Mã nguồn & Notebook:**
  - Module: [`task1_toy_pipeline.py`](../src/b2_foundations/task1_toy_pipeline.py)
  - Notebook đã chạy trên CPU: [`task1_tensor_and_training.ipynb`](../notebooks/task1_tensor_and_training.ipynb)
  - Kiểm thử đơn vị: [`test_task1_pipeline.py`](../tests/test_task1_pipeline.py)

---

## 1. Kiến trúc & Bảng Tensor Shapes qua từng bước

Pipeline mẫu trên CPU chạy với batch `B = 2` clip (`8 frames @ 384 × 384`), đóng băng encoder và PCA/Ridge, chỉ huấn luyện **Slot Allocator** và **2-layer Transformer Task Decoder**:

| Bước | Tên tensor | Shape (Toy `enc_dim=192`) | Shape (V-JEPA 2.1 ViT-B/16 `D=768`) | Ghi chú |
| --- | --- | --- | --- | --- |
| 1 | `raw_clip` | `(2, 3, 8, 384, 384)` | `(2, 3, 8, 384, 384)` | Clip quan sát đầu vào (`float32`) |
| 2 | `masked_clip` | `(2, 3, 8, 384, 384)` | `(2, 3, 8, 384, 384)` | Mean-fill vùng mask trung tâm `16×16` patches ở 4 frame cuối; pixel ngoài mask giữ nguyên 100% (`max diff = 0.00e+00`) |
| 3–4 | `obs_tubelet_grid` / `msk_tubelet_grid` | `(2, 4, 24, 24, 192)` | `(2, 4, 24, 24, 768)` | `Conv3d` tubelet `2 × 16 × 16` → `2,304` tokens/clip (frozen) |
| 5–6 | `obs_pooled` / `msk_pooled` | `(2, 32, 192)` | `(2, 32, 768)` | Pool `4 × 4` trên 2 temporal slices cuối trong mask → `M = 32` slots |
| 7–8 | `pca_observed_z` / `pca_context_c` | `(2, 32, 128)` | `(2, 32, 128)` | Shared PCA `→ 128` chiều fit trên tập train rồi freeze |
| 9 | `ridge_pred_p` | `(2, 32, 128)` | `(2, 32, 128)` | Frozen Ridge $P(c_i) = c_i W^\top + b$ |
| 10 | `residual_r` | `(2, 32, 128)` | `(2, 32, 128)` | Phần dư $r_i = z_i - p_i$ trong cùng không gian 128 chiều ($\max |p + r - z| = 5.96 \times 10^{-8}$) |
| 11 | `allocator_concat` | `(2, 32, 272)` | `(2, 32, 272)` | Ghép `[p_i (128), r_i (128), e_q (16)]` |
| 12 | `allocator_scores` | `(2, 32)` | `(2, 32)` | Shared MLP `272 → 128 → 1` dự báo swap gain $\hat{\Delta}_i$ |
| 13 | `slot_type_mask_s` | `(2, 32)` | `(2, 32)` | Bit mask chọn tối đa $K = 8$ slots có điểm dương (`dynamic-K` hoặc `exact-K`) |
| 14 | `mixed_slots_x` | `(2, 32, 128)` | `(2, 32, 128)` | Mỗi slot giữ $p_i$ (`s_i = 0`) hoặc thay bằng $r_i$ (`s_i = 1`) |
| 15 | `decoder_seq` | `(2, 33, 128)` | `(2, 33, 128)` | Ghép 1 task query token lên đầu + `M = 32` slot tokens (kèm type embedding + positional embedding) |
| 16–17 | `decoder_query_out` | `(2, 128)` | `(2, 128)` | Đầu ra của 2-layer Transformer (`4` heads, `FFN=256`) tại vị trí query token `[:, 0, :]` |
| 18 | `binary_logits` | `(2, 1)` | `(2, 1)` | Linear classification head cho bài toán nhị phân |

### Tính toán Representation Byte Budget (`M = 32, D = 128, FP16`)
$$\text{Payload / clip} = (M \times D \times 2\text{ bytes}) + \lceil M / 8 \rceil = (32 \times 128 \times 2) + 4 = 8{,}192 + 4 = \mathbf{8{,}196\text{ bytes/clip}}$$

---

## 2. Phân tách Tham số Đóng băng vs Huấn luyện & Vòng lặp Training (D2L)

- **Đóng băng (`requires_grad = False`, 0 trainable params):**
  - `ToyFrozenVideoEncoder` (`0` trainable params)
  - `FrozenPCARidgePredictor` (`0` trainable params; fit 1 lần bằng SVD + giải hệ phương trình chuẩn Ridge trên features tập train rồi khoá)
- **Huấn luyện (`requires_grad = True`):**
  - `SlotAllocator`: `35,105` tham số (`AdamW`, `lr = 1e-3`, `weight_decay = 1e-2`, `HuberLoss`)
  - `B2TaskDecoder`: `269,697` tham số (`AdamW`, `lr = 3e-4`, `weight_decay = 1e-2`, `BCEWithLogitsLoss`)

Trong `run_toy_training_demo(steps=30, batch_size=32, seed=17)`:
- **Allocator Huber loss** giảm từ `0.0124` xuống `0.0009`.
- **Decoder BCE loss** giảm từ `0.8230` xuống `0.0805` (**`100.00%` accuracy** trên tập toy).

---

## 3. Kiểm chứng Gradient (`float64` Finite-Difference Check)

Hàm `run_finite_difference_gradcheck` dùng sai phân hữu hạn trung tâm bậc hai $\frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}$ ($\epsilon = 10^{-6}$, `torch.float64`) để đối chiếu với `autograd` cho mọi tensor tham số của:
1. `SlotAllocator` với `HuberLoss` (và `torch.autograd.gradcheck` toàn phần trên bản compact).
2. `B2TaskDecoder` với `BCEWithLogitsLoss` trên tổ hợp mềm $x_i = (1 - g_i) p_i + g_i r_i$, $g_i \in (0, 1)$, kiểm tra cả trọng số Transformer lẫn độ nhạy theo cổng mềm $g$.

**Kết quả kiểm chứng:**
- `passed = True` (`alloc_exhaustive_gradcheck = True`, `decoder_exhaustive_gradcheck = True`)
- `max_abs_err = 2.27e-10`
- `max_rel_err = 1.11e-06` (`< 1e-5`)

> **Ý nghĩa cho B2:** Phép kiểm tra gradient qua $g_i$ liên tục minh hoạ trực tiếp vì sao lựa chọn top-$K$ rời rạc không truyền gradient chuẩn xác được trực tiếp nếu không xấp xỉ straight-through, từ đó giải thích vì sao B2 huấn luyện `SlotAllocator` bằng **supervised paired swap gain $\Delta_i$** trên `HuberLoss`.
