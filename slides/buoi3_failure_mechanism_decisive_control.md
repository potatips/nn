---
marp: true
theme: default
paginate: true
title: "B2 · Budgeted Predictive-Complement Representation (Failure → Mechanism → Decisive Control)"
---

# B2 · Budgeted Predictive-Complement Representation
### ICCV 2027 Pilot · Buổi 3: Failure → Mechanism → Decisive Control

- **Định hướng nghiên cứu:** B2 (Observed video understanding dưới fixed representation budget)
- **Backbone mục tiêu:** Frozen V-JEPA 2.1 ViT-B/16 (`8 × 384 × 384` → `4 × 24 × 24`)
- **Budget chuẩn:** `M = 32` slots × `128` FP16 dims + `32` type bits = **`8,196 bytes/clip`** (thay tối đa `K = 8` slots)
- **Pilot 14 ngày:** 1 GPU 24 GB · Trần `100 GPU-hours` · Confirmatory seeds `17` & `43`

---

## 2. Bài toán & Phạm vi (Problem Statement)

1. **Vấn đề trong 2 câu:** Một dấu hiệu bất ngờ xuất hiện trong video (marker nhị phân $b$) có thể quyết định hoàn toàn câu trả lời của task, trong khi phần lớn prediction error lại đến từ chuyển động nền vô ích cho task. **B2 học xem slot nào đáng dành cho observed residual $r_i = z_i - p_i$** bằng cách đo trực tiếp task loss thay đổi bao nhiêu khi hoán đổi từng slot ($\Delta_i$), rồi kiểm tra lợi ích ở cùng representation budget.
2. **Phạm vi pilot:**
   - **Observed video understanding:** Clip đã được ghi nhận đầy đủ; cả hai nhánh dùng chung temporal cutoff.
   - **Cơ chế phân nhánh:** Nhánh *Predictive* chỉ che vùng mask để kiểm chứng giả thuyết; mọi nhánh chia sẻ một PCA-128 và Ridge head đóng băng.
   - **Huấn luyện:** Allocator và Decoder là *supervised task adaptation* dưới cùng slot budget.

---

## 3. FAILURE · Vì sao Predictive-only & Residual-norm Top-K thất bại?

### Ví dụ trang 4 (`h = 0`, marker thật `b = 1`, `M = 32`, `K = 8`)
- `Predictive-only`: chỉ thấy hint ngữ cảnh $h = 0$ → $\hat{P}(b=1 \mid p_i) = 0.30$ → đoán sai `b = 0`.
- `Residual-norm Top-K`: ưu tiên top-8 slot có $\|r_i\|_2$ lớn nhất → chọn trúng **8 distractor slots** ($\|r\| \approx 4.1\text{–}4.8$), bỏ qua cue slot ($\|r\| = 1.20$) → vẫn chỉ giữ $p_i$ → **FAIL (`b = 0`)**.
- `B2 Allocator`: dự báo $\Delta_i = \ln(0.65 / 0.30) \approx \mathbf{0.773}$ tại cue slot và $\Delta_j \approx 0$ tại distractors → chọn cue slot → $\hat{P}(b=1 \mid r_i) = 0.65$ → **PASS (`b = 1`)**.

![Synthetic 2x2 Failure Comparison](../outputs/figures/task2_failure_comparison.png)

---

## 4. MECHANISM · Kiến trúc & Thuật toán B2

```mermaid
flowchart LR
    Clip["Clip 8x384x384 (cùng cutoff)"] --> Obs["Observed branch: E -> pool 4x4 -> PCA-128 -> z"]
    Clip --> Pred["Predictive branch: Mean-fill mask -> E -> PCA-128 -> Ridge P(c) -> p"]
    Obs --> Res["Residual r = z - p (cùng basis 128-d)"]
    Pred --> Res
    Pred --> Alloc["Slot Allocator MLP 272->128->1 nhận (p_i, r_i, e_q), chọn <= K=8 slots (score > 0)"]
    Res --> Alloc
    Alloc --> Dec["2-layer Transformer Decoder (M=32 slots, mỗi slot là p hoặc r) -> binary logit"]
```

### Quy trình huấn luyện 4 bước (không rò rỉ nhãn)
1. **Fit 2-fold reference decoders** ($D_{\text{ref}}$) trên fold chéo theo `scene_id` (predictive-only, raw-only, random legal swaps).
2. **Tạo paired swap targets $\Delta_i$** (tối đa 8 candidate/clip: 4 uniform + 4 residual-norm, cùng background $S_{-i}$ có $K-1$ slot):
   $$\Delta_i = \text{BCE}(D_{\text{ref}}(S_{-i}, p_i, q), y) - \text{BCE}(D_{\text{ref}}(S_{-i}, r_i, q), y)$$
3. **Fit Allocator** bằng Huber loss với $\Delta_i$ đã chuẩn hoá scale.
4. **Freeze policy & train final decoders** (`AdamW`: decoder `3e-4`, allocator `1e-3`, weight decay `1e-2`, `batch=64`, tối đa 30 epochs, patience 5).

---

## 5. Thiết kế Factorial 2 × 2 & Grouped Splits Chống Rò Rỉ

| Factor | High | Low |
| --- | --- | --- |
| **Predictability** | $b = h$ ở **90%** clip (cân bằng bit trong match/mismatch) | $b \perp h$ (**50%** Bayes accuracy từ hint $h$) |
| **Utility** | Query hỏi $b$ (đảo marker $b$ làm đổi nhãn) | Query hỏi signal ngữ cảnh $c$ (đảo $b$ giữ nguyên nhãn) |

- **Grouped Split Manifest (`1,200 train / 300 dev / 400 test` scene seeds):**
  - Nhóm chặt theo `scene_id`: `0` rò rỉ giữa `train / dev / test` và giữa `fold 0 / fold 1` (chia ngẫu nhiên theo clip rò rỉ **~97.4%** scene test vào train!).
  - `3,800` clip variants (`2,854` unique pixel cache keys) · `7,600` clip-query rows.
- **Sanity checks bắt buộc:**
  - *Exact cue-flip pairs:* pixel ngoài mask giữ nguyên (`max diff = 0`), masked prediction trùng trong dung sai số.
  - *Probe check:* context probe đọc được $h$; full-observed probe ở `low predictability` phải đạt **$\ge 80\%$ BA**.

---

## 6. DECISIVE CONTROLS · Đối chứng cùng Budget & Payload Audit

| Nhóm đối chứng | Cấu hình & Budget | Giả thuyết kiểm tra (nếu ngang/thắng B2 thì sao?) |
| --- | --- | --- |
| **Task-only residual selector** *(Quyết định)* | Cùng MLP `272→128→1`, cùng $K$, train bằng **BCE qua straight-through top-K** | Cô lập giá trị riêng của **paired swap supervision $\Delta_i$**. Nếu ngang B2 → **PIVOT** thu hẹp claim về learned allocation. |
| **Learned raw replacement** | Hoán đổi $p_i \to z_i$ dùng $\Delta^{\text{raw}}_i$, cùng hidden/budget | Kiểm tra giá trị riêng của **residual $r_i = z_i - p_i$** so với raw $z_i$. |
| **Learned bottleneck** | Per-slot projection thấy cả $[p, z]$ trước khi xuất đúng $M$ token (BCE) | Kiểm tra compression tổng quát so với slot allocation có điều kiện. |
| **Fixed / Random / Norm Top-K** | Cùng $r$, cùng $K=8$ | Chống shortcut vị trí cố định và khẳng định error-norm thất bại. |
| **Payload audit (bắt buộc)** | `Bitmap-only` (zero payload), `Permuted residual`, `Exact-K` | Chứng minh lợi ích đến từ **nội dung vector $r_i$**, không phải rò rỉ kênh phụ qua slot-type bit mask! |

---

## 7. Metrics, Interaction & Paired Scene-Level Bootstrap

- **Primary metric:** Balanced Accuracy (0–100), Predictive Gap $G$, Gap Recovery (%), Utility DiD, Cue-flip consistency.
- **Bootstrap ghép cặp (Paired Scene-Level Bootstrap):** Resample **cùng tập `scene_id`** (`B = 2,000`) đồng thời cho mọi phương pháp và **cả hai seed xác nhận (`17` và `43`)**, khử phương sai giữa scene và thu hẹp 95% CI.

| Biểu đồ tương tác 4 ô (Toy Seed 17 & 43) | 95% Paired CI & 4 Kịch bản Quyết định |
| :---: | :---: |
| ![4-cell Interaction](../outputs/figures/task3_interaction_4cell.png) | ![Paired Bootstrap CI](../outputs/figures/task3_paired_bootstrap_ci.png) |

---

## 8. Tiêu chí Dừng & Ra Quyết Định (GO / PIVOT / INCONCLUSIVE / NO-GO)

| Quyết định | Điều kiện kích hoạt | Hành động |
| --- | --- | --- |
| **GO** | Cả 2 seed có $G \ge 5$, recovery $\ge 30\%$, B2 > strongest control $\ge 1$ điểm, pooled 95% CI > `0`, low-util drop $\le 1$ điểm, payload audit sạch | Chuyển sang P5: TAP-Vid-DAVIS, native V-JEPA predictor, backbone thứ 2 |
| **PIVOT** | $G \ge 5$ nhưng `Task-only` / `Learned raw` / `Learned bottleneck` ngang/thắng B2, hoặc gain do bitmap | Thu hẹp claim về learned allocation hoặc chuyển thành paper diagnostic |
| **INCONCLUSIVE** | Điểm trung bình tốt nhưng pooled 95% CI cắt qua `0` | Không được claim GO; mở rộng quy mô từ sàn `800/200/300` lên `1200/300/400` |
| **NO-GO (Dừng)** | $G < 5$, full-observed probe $< 80\%$, rò rỉ mask khi cue-flip, hoặc oracle headroom biến mất | **DỪNG đề tài B2** ngay trước khi tốn GPU cho mở rộng |

---

## 9. Vị thế so với Closest Work & Bước tiếp theo

| Closest Work | Đã làm gì? | Điểm mới cần chứng minh của B2 |
| --- | --- | --- |
| **Braco** (2026) | Spatial residual tokens | B2 chọn residual theo **utility từng task** với **paired swap $\Delta_i$** ở fixed budget |
| **ApET** (2026) | Approximation error chọn token | Error lớn (distractor) thất bại; paired task loss vượt trội |
| **PAT-VCM** (2026) | Task-aware auxiliary tokens | B2 phân bổ slot trực tiếp (`8,196 bytes/clip`), chứng minh vượt `task-only` + `learned bottleneck` |
| **Var-JEPA** | Latent uncertainty | Giải quyết câu hỏi khác (uncertainty vs budgeted task complement) |

### Lộ trình tiếp theo (`Tasks 4–7` → Pilot Day 1)
1. **Task 4–5:** Đọc sâu ViT / V-JEPA 2 / V-JEPA 2.1 và lập bảng so sánh Braco, ApET, PAT-VCM, Var-JEPA.
2. **Task 6–7:** Hoàn thiện Notebook CPU Readiness B2 & buổi *Ready-to-run check* với thầy trước khi đặt GPU slot (`14/12/2026`).
