# Báo cáo Task 2 · Buổi 2: Thí nghiệm Có Đối Chứng, Grouped Splits & Tiêu Chí Dừng (B2)

- **Mapping bảng tính `Research-ICCV2027`:** `Tasks` ID `2` (`P1. Nền tảng & Đọc paper` · Hạn `11/12/2026`)
- **Mục tiêu:** *Synthetic example cho failure, bảng strongest alternatives, grouped split manifest; giải thích kết quả nào khiến nhóm dừng* (Proposal B2 trang 4–7).
- **Mã nguồn, Notebook, Manifest & Hình:**
  - Module: [`task2_controlled_experiments.py`](../src/b2_foundations/task2_controlled_experiments.py)
  - Notebook đã chạy trên CPU: [`task2_controlled_experiments.ipynb`](../notebooks/task2_controlled_experiments.ipynb)
  - Grouped Split Manifest đóng băng: [`b2_grouped_split_1200_300_400.json`](../manifests/b2_grouped_split_1200_300_400.json)
  - Kiểm thử đơn vị: [`test_task2_experiments.py`](../tests/test_task2_experiments.py)
  - Biểu đồ: [`task2_failure_comparison.png`](../outputs/figures/task2_failure_comparison.png)

---

## 1. Synthetic Example cho Failure Mode (Trang 4 & Thí nghiệm 4 Ô trên CPU)

### 1.1 Ví dụ đơn clip trang 4 (`h = 0`, marker thật `b = 1`, `M = 32`, `K = 8`)
- **`Predictive-only`:** chỉ nhìn thấy hint $h = 0$ trong vùng context $\Rightarrow \hat{P}(b=1 \mid p_i) = 0.30 \Rightarrow$ đoán sai `b = 0`.
- **`Residual-norm Top-K`:** xếp hạng 32 slot theo $\|r_i\|_2$. Do 10 distractor slots (chuyển động nền vô ích cho task) có $\|r_j\|_2 \in [4.10, 4.82]$ lớn hơn nhiều so với target cue slot #7 ($\|r_7\|_2 = 1.20$), baseline này chọn trúng **8 distractor slots** và bỏ qua hoàn toàn slot #7 $\Rightarrow$ vẫn dự đoán `b = 0` (**THẤT BẠI**).
- **`B2 Paired-Swap Allocator`:** ước lượng lợi ích hoán đổi theo task $\Delta_i$: mọi distractor đều có $\Delta_j \approx 0.0$, trong khi slot #7 có $\Delta_7 = \ln(0.65 / 0.30) \approx \mathbf{0.7732} \Rightarrow$ chọn slot #7, nâng $\hat{P}(b=1) = 0.65 \Rightarrow$ đoán đúng `b = 1` (**THÀNH CÔNG**).

### 1.2 Kết quả thí nghiệm mô phỏng 4 ô (`predictability × utility`, `n_train = 240`, `n_test = 240`, `K = 8`)

| Phương pháp | `Hi-Pred / Hi-Util` | `Lo-Pred / Hi-Util` (Mục tiêu) | `Hi-Pred / Lo-Util` | `Lo-Pred / Lo-Util` (Guardrail) | Cue Recall (%) | Mismatch Recall ($b \ne h$, %) | Số slot trung bình |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Predictive-only` | 89.58 | **50.42** | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 |
| `Random Top-K` | 89.58 | 61.25 | 88.75 | 85.83 | 21.25 | 23.33 | 8.00 |
| `Residual-norm Top-K` | 61.67 | **48.33** | 100.00 | 99.58 | **0.00** | **0.00** | 8.00 |
| **`B2 (Paired-Swap)`** | **100.00** | **100.00** | **100.00** | **100.00** | **80.42** | **100.00** | **5.18** |
| `Raw-only (all z)` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 32.00 |

- **Predictive Gap ($G$):** $89.58 - 50.42 = \mathbf{39.16}$ điểm ($\ge 5$ điểm).
- **Chứng minh giả thuyết:** `Residual-norm Top-K` đạt `0.00%` recall ở cue slot (chỉ đạt `48.33` BA trên `Lo-Pred / Hi-Util`), trong khi `B2` đạt **`100.00%` recall trên các ca bất ngờ (`b != h`)** chỉ với trung bình **`5.18` slot/clip** và không làm sụt `Low-Util` (`100.00` BA, drop `= 0.00`).

![Synthetic Failure Comparison](../outputs/figures/task2_failure_comparison.png)

---

## 2. Bảng Strongest Alternatives (Matched-Budget Controls · Section 4)

| Phương pháp | Budget & Kiến trúc | Tín hiệu giám sát (Supervision) | Giả thuyết kiểm tra | Ý nghĩa nếu ngang hoặc thắng B2 |
| --- | --- | --- | --- | --- |
| **Predictive-only** | `M = 32` slots, `128-d` (100% $p$) | BCE trên nhãn task $y$ | Đo Predictive Gap $G = \text{BA}(\text{hi}) - \text{BA}(\text{lo})$ | **NO-GO** nếu $G < 5$ điểm (task không cần residual) |
| **Raw-only** | `M = 32` slots, `128-d` (100% $z$, 1 lượt) | BCE trên nhãn task $y$ | Trần trên full-observed ở cùng bottleneck | Tham chiếu trần; B2 hướng tới giữ hiệu quả predictive mà vẫn đóng gap |
| **Fixed Top-K** | `M = 32`, $\le K=8$ slot vị trí cố định | BCE trên nhãn task $y$ | Kiểm tra cue có dịch chuyển thật trong vùng mask không | Nếu thắng $\Rightarrow$ renderer bị shortcut vị trí, phải sửa data |
| **Random Top-K** | `M = 32`, $K = 8$ slot ngẫu nhiên | BCE trên nhãn task $y$ | Mức cơ sở chọn ngẫu nhiên & làm policy cho reference decoder | **NO-GO** nếu học chọn slot không hơn chọn ngẫu nhiên |
| **Residual-norm Top-K** | `M = 32`, $K = 8$ slot có $\|r_i\|_2$ lớn nhất | Error norm không giám sát + BCE decoder | Khẳng định prediction error lớn $\ne$ hữu ích cho task | **NO-GO**: heuristic error-norm đủ dùng, không cần B2 |
| **Learned raw replacement** | `M = 32`, $K = 8$ slot thay $p_i \to z_i$ | Paired $\Delta^{\text{raw}}_i$ riêng (cùng capacity) | Cô lập giá trị của phần dư $r_i = z_i - p_i$ so với raw $z_i$ | **PIVOT**: giữ cơ chế allocator nhưng dùng raw $z_i$ thay cho $r_i$ |
| **Learned bottleneck** | `M = 32` token chiếu từ $[p, z]$ | BCE trực tiếp (không paired swap) | So sánh generic compression với slot allocation | **PIVOT** thành bài diagnostic: compression tổng quát đuổi kịp B2 |
| **Task-only residual selector** *(Quyết định)* | Cùng MLP `272→128→1`, cùng $K$ | BCE end-to-end qua straight-through top-$K$ | **Baseline quyết định:** cô lập đóng góp của paired swap $\Delta_i$ | **PIVOT**: thu hẹp claim về *learned allocation* |
| **Oracle swap** *(dev only)* | Greedy true-label $\Delta$ trên dev | Dùng nhãn thật $y$ (upper bound) | Ước lượng headroom lý thuyết của việc hoán đổi slot | **NO-GO** nếu oracle headroom biến mất sau sanity checks |
| **Payload audit** (`Bitmap-only`, `Permuted`, `Exact-K`) | Giữ slot-type mask $s$, zero hoặc hoán vị $r$ | Audit rò rỉ kênh phụ | Chứng minh lợi ích đến từ nội dung vector $r_i$, không phải mẫu bit 0/1 | Phải ẩn type bit và audit lại trước khi claim bất kỳ kết quả nào |

---

## 3. Grouped Split Manifest (`1,200 / 300 / 400`) & Chống Rò Rỉ Dữ Liệu

Manifest đóng băng tại [`b2_grouped_split_1200_300_400.json`](../manifests/b2_grouped_split_1200_300_400.json) (`SHA-256: a90e1fff536febab...`):

- **Quy mô:** `1,200` train scenes (`fold 0: 600`, `fold 1: 600` cho reference decoders chéo fold) / `300` dev scenes / `400` test scenes = **`1,900` scenes** $\Rightarrow$ `3,800` clip variants (`2,854` unique pixel cache keys sau deduplication khi `b_high == b_low`) $\Rightarrow$ `7,600` clip-query rows.
- **Kiểm tra cân bằng tầng (Stratified 20-scene blocks):**
  - `High predictability`: đúng **`90.0%`** `b == h`, cân bằng bit `0/1` chính xác **`50.0%`** trong cả match và mismatch strata.
  - `Low predictability`: đúng **`50.0%`** `b == h` ($b \perp h$, Bayes accuracy từ hint $= 50.0\%$).
  - Signal độc lập $c$: cân bằng **`50.0%`**, trực giao với $h$.
- **Kiểm tra chống rò rỉ:**
  - `cross_split_scene_overlap = 0` (`train`, `dev`, `test` hoàn toàn tách biệt theo `scene_id`).
  - `train_fold_scene_overlap = 0` (`fold 0` và `fold 1` hoàn toàn tách biệt theo `scene_id`).
  - `model_visible_fields` chỉ gồm `["clip_features_p_r_z", "task_id"]`; tách rời hoàn toàn `scene_id`, nhãn factor `predictability`/`utility`, $h$, $b$, $c$ và render metadata.
- **Thử nghiệm phản chứng (Naive clip-level split):** Nếu chia ngẫu nhiên theo dòng clip-query thay vì nhóm theo `scene_id`, tới **`97.37%` (`1,149 / 1,180`)** `scene_id` trong tập test bị rò rỉ xuất hiện trong tập train!

---

## 4. Kết quả nào khiến nhóm dừng? (Stopping Criteria Matrix)

| Quyết định | Dấu hiệu / Điều kiện cụ thể | Giải thích cơ chế | Hành động bắt buộc |
| --- | --- | --- | --- |
| **NO-GO (Dừng đề tài B2)** | Predictive gap $G < 5$ điểm ở 1 trong 2 seed, hoặc biến mất khi sửa mask/cue | `Predictive-only` tự giải được bài toán (hoặc mask bị lọt tín hiệu); không tồn tại bài toán cho residual | Kiểm tra lại cue-flip & mask bounds 1 lần; nếu $G < 5$ hoặc oracle headroom $\approx 0 \Rightarrow$ **DỪNG pilot B2** |
| **NO-GO (Lỗi sanity check)** | Full-observed probe $< 80\%$ BA ở low predictability, hoặc masked prediction đổi khi cue-flip | Backbone không đọc được marker dù quan sát đủ clip, hoặc vùng mask không cô lập được cue | **DỪNG** toàn bộ pipeline trước khi chạy GPU allocator/decoder |
| **NO-GO (Bitmap leakage)** | `Bitmap-only` (zero payload) gần bằng B2, hoặc `Permuted residual` không làm giảm BA | Allocator truyền đáp án qua mẫu vị trí bit 0/1 của slot mask thay vì nội dung $r_i$ | Ẩn type bit & audit mask-pattern-only decoder; nếu vẫn chỉ do bitmap $\Rightarrow$ **KHÔNG được claim B2** |
| **PIVOT (Thu hẹp / đổi hướng)** | $G \ge 5$ nhưng `Task-only selector` / `Learned raw` / `Learned bottleneck` ngang/thắng B2 (margin $< 1$ điểm) | Khoảng trống predictive là có thật, nhưng paired swap supervision $\Delta_i$ hoặc $r_i$ chưa vượt trội | Thu hẹp claim về *learned allocation* hoặc chuyển thành bài diagnostic |
| **INCONCLUSIVE** | Điểm trung bình dương nhưng pooled paired 95% CI cắt qua `0.0` | Phương sai theo scene còn lớn hơn hiệu ứng đo được | Không được chốt GO; tăng quy mô từ sàn `800/200/300` lên `1200/300/400` và kiểm tra độ ổn định |
| **GO (Đi tiếp P5)** | Cả 2 seed (`17, 43`): $G \ge 5$, recovery $\ge 30\%$, B2 > strongest control $\ge 1$ điểm, pooled 95% CI > `0`, low-util drop $\le 1$ điểm, payload audit sạch | Tất cả giả thuyết lõi của B2 được xác nhận ở `8,196 bytes/clip` | Chuyển sang `P5`: TAP-Vid-DAVIS, native V-JEPA predictor, backbone thứ 2 |
