# Báo cáo Task 3 · Buổi 3: Metrics tính tay, Paired Bootstrap & Closest Work (B2)

- **Mapping bảng tính `Research-ICCV2027`:** `Tasks` ID `3` (`P1. Nền tảng & Đọc paper` · Hạn `12/12/2026`)
- **Mục tiêu:** *Tính metric bằng tay, bootstrap paired toy trên CPU, slide failure → mechanism → decisive control* (Proposal B2 trang 6–7).
- **Mã nguồn, Notebook, Slide & Hình:**
  - Module: [`task3_metrics_and_bootstrap.py`](../src/b2_foundations/task3_metrics_and_bootstrap.py)
  - Notebook đã chạy trên CPU: [`task3_metrics_and_bootstrap.ipynb`](../notebooks/task3_metrics_and_bootstrap.ipynb)
  - Slide thuyết trình: [`buoi3_failure_mechanism_decisive_control.md`](../slides/buoi3_failure_mechanism_decisive_control.md)
  - Kiểm thử đơn vị: [`test_task3_metrics.py`](../tests/test_task3_metrics.py)
  - Hình vẽ: [`task3_interaction_4cell.png`](../outputs/figures/task3_interaction_4cell.png), [`task3_paired_bootstrap_ci.png`](../outputs/figures/task3_paired_bootstrap_ci.png)

---

## 1. Công thức & Kiểm chứng Metric Tính Tay

### 1.1 Các công thức cốt lõi (thang 0–100)

1. **Balanced Accuracy (BA):**
   $$\text{BA} = 50 \times \left(\frac{\text{TP}}{\text{TP} + \text{FN}} + \frac{\text{TN}}{\text{TN} + \text{FP}}\right)$$
   *Vì sao dùng BA thay cho raw accuracy?* Với tập lệch lớp `16` dương / `4` âm và mô hình đoán toàn `1`: raw accuracy = `16/20 = 80.0%`, nhưng `TPR = 1.0`, `TNR = 0.0` $\Rightarrow \text{BA} = \mathbf{50.0\%}$ (đúng mức đoán ngẫu nhiên).

2. **Predictive Gap ($G$):** đo độ sụt giảm của `Predictive-only` khi chuyển từ `high` sang `low predictability` trên ô `high utility`:
   $$G = \text{BA}_{P}(\text{high\_pred}, \text{high\_util}) - \text{BA}_{P}(\text{low\_pred}, \text{high\_util})$$

3. **Gap Recovery (%)** trên ô mục tiêu (`low predictability`, `high utility`) khi $G > 0$:
   $$\text{Recovery}(\text{Method}) = 100 \times \frac{\text{BA}_{\text{Method}} - \text{BA}_{P}}{G}$$

4. **Utility Interaction (Difference-in-Differences · DiD):** chứng minh phần tăng đến đúng lúc query cần cue (`high utility`) chứ không phá vỡ query ngữ cảnh (`low utility`):
   $$\text{DiD} = (\text{BA}_{\text{B2}}^{\text{hi\_util}} - \text{BA}_{P}^{\text{hi\_util}}) - (\text{BA}_{\text{B2}}^{\text{lo\_util}} - \text{BA}_{P}^{\text{lo\_util}})$$

5. **Paired Swap Gain ($\Delta_i$):** dùng trực tiếp để tạo nhãn train cho `SlotAllocator`:
   $$\Delta_i = \text{BCE}(D_{\text{ref}}(S_{-i}, p_i, q), y) - \text{BCE}(D_{\text{ref}}(S_{-i}, r_i, q), y)$$

6. **Cue-Flip Consistency:** trên các cặp clip chỉ đảo marker $b$ trong vùng mask:
   - Ô `high utility` (hỏi $b$): tỷ lệ dự đoán **đảo theo** (%).
   - Ô `low utility` (hỏi $c$): tỷ lệ dự đoán **giữ nguyên** (%).

---

### 1.2 Kiểm chứng bằng tay trên 3 bộ số

#### Ví dụ A · Bảng 20 scene toy (kiểm từng phân số TP/FP/TN/FN)
Giả sử 20 scene (`10` nhãn $y=1$, `10` nhãn $y=0$):

| Phương pháp & Ô | TP | FN | TN | FP | TPR | TNR | BA tính tay | BA Python |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Predictive-only` (`high_pred, high_util`) | 9 | 1 | 9 | 1 | 0.90 | 0.90 | **90.0** | `90.0` |
| `Predictive-only` (`low_pred, high_util`) | 5 | 5 | 5 | 5 | 0.50 | 0.50 | **50.0** | `50.0` |
| `Strongest control` (`low_pred, high_util`) | 7 | 3 | 6 | 4 | 0.70 | 0.60 | **65.0** | `65.0` |
| `B2` (`low_pred, high_util`) | 8 | 2 | 8 | 2 | 0.80 | 0.80 | **80.0** | `80.0` |
| `Predictive-only` (`low_pred, low_util`) | 10 | 0 | 9 | 1 | 1.00 | 0.90 | **95.0** | `95.0` |
| `B2` (`low_pred, low_util`) | 9 | 1 | 10 | 0 | 0.90 | 1.00 | **95.0** | `95.0` |

Từ bảng trên tính tay trực tiếp:
- $G = 90.0 - 50.0 = \mathbf{40.0}$ điểm
- $\text{Recovery}(\text{B2}) = 100 \times (80.0 - 50.0) / 40.0 = \mathbf{75.0\%}$
- $\text{Recovery}(\text{Control}) = 100 \times (65.0 - 50.0) / 40.0 = \mathbf{37.5\%}$
- $\text{Margin (B2 - Control)} = 80.0 - 65.0 = \mathbf{+15.0}$ điểm
- $\text{DiD} = (80.0 - 50.0) - (95.0 - 95.0) = \mathbf{30.0}$ điểm

#### Ví dụ B · Phép hoán đổi trang 4 Proposal B2
Với $y = 1$, $\hat{P}(b=1 \mid p_i) = 0.30$ và $\hat{P}(b=1 \mid r_i) = 0.65$:
$$\Delta_i = (-\ln 0.30) - (-\ln 0.65) = \ln\left(\frac{0.65}{0.30}\right) = \mathbf{0.773189888} \approx 0.77$$

#### Ví dụ C · Số liệu giả định Hình 5 (trang 7 Proposal B2)
Với `BA_pred(high)=78.0`, `BA_pred(low)=70.0`, `BA_ctrl(low)=72.8`, `BA_B2(low)=74.8`:
- $G = 78.0 - 70.0 = \mathbf{8.0}$ điểm (ngưỡng $\ge 5$)
- $\text{Recovery}(\text{B2}) = 100 \times (74.8 - 70.0) / 8.0 = \mathbf{60.0\%}$ (ngưỡng $\ge 30\%$)
- $\text{Margin} = 74.8 - 72.8 = \mathbf{+2.0}$ điểm (ngưỡng $\ge 1.0$)

---

## 2. Paired Scene-Level Bootstrap qua 2 Confirmatory Seeds (`17` & `43`)

Theo đúng Proposal B2 trang 6 (*"Resample cùng scene IDs giữa hai training seeds"*), trong mỗi lần lặp bootstrap $b \in \{1, \dots, 2000\}$:
1. Rút mẫu có hoàn lại $N$ chỉ số `scene_id` một lần duy nhất.
2. Tính lại toàn bộ chỉ số cho `Predictive-only`, `Strongest Control`, và `B2` trên **cùng tập `scene_id` đó** cho cả seed `17` lẫn seed `43`, rồi gộp `pooled = 0.5 * (seed17 + seed43)`.
3. Lấy phân vị 2.5% và 97.5% làm khoảng tin cậy 95%.

**Tại sao phải ghép cặp theo `scene_id`?** Vì độ khó từng scene tương quan dương giữa các phương pháp và giữa hai seed. Resample ghép cặp khử phương sai chung giữa scene, thu hẹp đáng kể độ rộng 95% CI so với unpaired bootstrap (chạy minh hoạ thực tế trong `compare_paired_vs_unpaired_bootstrap`).

### Kết quả 4 kịch bản quyết định tự động (`evaluate_go_no_go`)

| Kịch bản | Pooled 95% CI của `(B2 - Control)` | Kết luận | Lý do |
| --- | --- | --- | --- |
| `go` (`N=300`) | `[+6.02, +12.97]` | **`GO`** | Đạt đủ cả 2 seed ($G \ge 5$, recovery $\ge 30\%$, margin $\ge 1$, CI > 0, low-util drop $\le 1$, audit sạch) |
| `pivot` (`N=300`) | `[-13.22, -6.33]` | **`PIVOT`** | $G \ge 5$ nhưng control mạnh nhất thắng dứt khoát B2 (`ci_high < 0`) |
| `inconclusive` (`N=40`) | `[-3.89, +2.96]` | **`INCONCLUSIVE`** | CI 95% ghép cặp cắt qua `0.0`, chưa đủ độ tin cậy phân biệt B2 với control |
| `no_go` (`N=300`) | `[-4.35, +3.01]` | **`NO-GO`** | Predictive gap $G < 5$ điểm — predictive-only không sụt giảm đáng kể |

---

## 3. Tóm tắt Closest Work & Điểm mới cần bảo vệ của B2

| Bài báo | Cơ chế chính | Điểm khác biệt cốt lõi của B2 |
| --- | --- | --- |
| **Braco** (2026) | Dùng spatial residual tokens | B2 học phân bổ slot **theo task** dưới fixed budget qua **paired swap gain $\Delta_i$** |
| **ApET** (2026) | Chọn token dựa trên approximation error | Lỗi dự báo lớn (distractor) chưa chắc hữu ích cho task; B2 chứng minh error-norm thất bại |
| **PAT-VCM** (2026) | Dùng task-aware auxiliary tokens | B2 hoán đổi trực tiếp residual vào slot cố định $M$ và đối chứng `task-only selector` + `payload audit` |
| **Var-JEPA** | Mô hình hoá latent uncertainty | Trả lời câu hỏi khác (uncertainty modelling) thay vì budgeted task-conditioned residual allocation |
