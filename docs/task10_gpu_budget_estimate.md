# Task 10 · Báo cáo Dự toán GPU cho Pilot B2 (`Block 3 + 5 Distractor`)

- **Dự án:** ICCV 2027 · B2: Budgeted Predictive-Complement Representation
- **Mapping Google Sheet `Research-ICCV2027`:** `Tasks` ID `10` (*Ngày 2 · Báo dự toán GPU*, phụ trách: **Hoàng Khang**)
- **Cấu hình đã chốt:** `vjepa2_1_vit_base_384` (`ema_encoder`, frozen, **`Block 3` early-exit**) + **`MinorityDistractorB2Renderer` (`5` distractor ngẫu nhiên)**, ngân sách biểu diễn **`8,196 bytes/clip`**
- **Kịch bản so sánh:** Trần **`100.0 GPU-hours`** & Peak VRAM **`< 22.0 GB`**

## 1. Tóm tắt gửi thầy (Executive Summary)

> **Kết luận: AN TOÀN TUYỆT ĐỐI dưới trần 100 GPU-hours và 22 GB VRAM.**
> - **Dự toán chính (Colab L4, `Block 3` early-exit + overhead phiên Colab):** **`4.33 GPU-hours`** (**`4.3%`** trần, dư **`95.67 GPU-hours`**; phần tính toán thuần chỉ **`0.64 GPU-hours`**).
> - **Dự toán bảo thủ (quy đổi T4 chậm `2.5×`, dự phòng `Block 12`, nhân `3×` rerun & cả `11.0h` dự phòng sự cố):** **`37.72 GPU-hours`** (**`37.7%`** trần, dư **`62.28 GPU-hours`**).
> - **Peak VRAM cao nhất:** **`9.4 GB`** (chính ở `Block 3`: **`5.6 GB`**; downstream Transformer: **`~0.30–0.45 GB`**) — thấp hơn rất xa ngưỡng **`22.0 GB`**.

## 2. Số liệu đo thực tế làm cơ sở dự toán (Empirical Benchmarks)

| Hạng mục | Thiết bị / Nguồn đo | Kết quả thực đo | Peak VRAM | Quy đổi toàn Pilot |
| :--- | :--- | :---: | :---: | :--- |
| **V-JEPA 2.1 `Block 3` early-exit** *(chốt)* | Colab L4, FP16 AMP (`c3c5c37`) | **`0.011 s/clip`** (`2.6 s / 240 clips`) | `~5.6 GB` | `4,754` passes ≈ **`52.3 s`** (`< 1 phút`) |
| **V-JEPA 2.1 `Block 12`** *(dự phòng / stress)* | Colab L4, FP16 AMP (`c3c5c37`) | `0.030 s/clip` | `~9.4 GB` | `4,754` passes ≈ **`142.6 s`** (`~2.4 phút`) |
| **Hệ số an toàn trên T4** | Giả định thận trọng | `2.5×` chậm hơn L4 | `< 10 GB` | `Block 3`: `~0.027 s/clip` (`~131 s`) |
| **`swap_delta.py` (Task 14–15, `2,400` dòng)** | Colab T4 (`MinhTuan`, `b244fdc`) | `10.8 s` (early-stop) / `18.7 s` (30 ep) | `296 MB` | `4,800` dòng train ≈ **`~45 s`** / run trên T4 (`~20 s` L4) |

### Quy mô dữ liệu chuẩn (`manifests/b2_grouped_split_1200_300_400.json`)
- **Tổng số scene:** `1,900` (`1,200` train = `600/600` 2 fold / `300` dev / `400` test, `0%` trùng lặp `scene_id`).
- **Tổng số lượt encode:** `2,854` observed clips (dedup) + `1,900` shared masked clips = **`4,754` passes**.
- **Tổng số dòng clip-query:** **`7,600` dòng** (`4,800` train / `1,200` dev / `1,600` test).

## 3. Bảng Dự toán Chi tiết: `Wall time × Số case × Số config` vs Trần `100 GPU-hours`

| Chặng | Tasks ID | Số case | Số config | Compute thuần (h) | Dự toán chính L4 (h) | Bảo thủ T4 + 3× rerun (h) | Trần chặng (h) | Peak VRAM | Đạt? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ngày 1–2** | `8, 9, 10` | `128` | `3` | `0.035` | **`0.53`** (`6.6%`) | `2.55` (`31.9%`) | `8.0` | `5.6 GB` | **PASS** |
| **Ngày 3–4** | `11, 12, 13` | `4,754` | `2` | `0.173` | **`0.77`** (`5.5%`) | `4.80` (`34.3%`) | `14.0` | `5.6 GB` | **PASS** |
| **Ngày 5–7** | `14, 15, 16` | `4,800` | `4` | `0.039` | **`0.64`** (`4.0%`) | `3.60` (`22.5%`) | `16.0` | `0.3 GB` | **PASS** |
| **Ngày 8–10** | `17, 18, 19` | `4,800` | `9` | `0.133` | **`0.88`** (`4.0%`) | `6.35` (`28.9%`) | `22.0` | `0.5 GB` | **PASS** |
| **Ngày 11–12** | `20, 21` | `1,600` | `18` | `0.139` | **`0.89`** (`4.5%`) | `6.00` (`30.0%`) | `20.0` | `0.5 GB` | **PASS** |
| **Ngày 13–14** | `22, 23` | `4,754` | `2` | `0.123` | **`0.62`** (`7.8%`) | `3.42` (`42.8%`) | `8.0` | `9.4 GB` | **PASS** |
| **Dự phòng** | `—` | `4,754` | `3` | `0.000` | **`0.00`** (`0.0%`) | `11.00` (`91.7%`) | `12.0` | `9.4 GB` | **PASS** |
| **TỔNG CỘNG** | `8–23` | — | — | **`0.641`** | **`4.33`** (`4.3%`) | **`37.72`** (`37.7%`) | **`100.0`** | **`9.4 GB`** | **PASS** |

*Ghi chú: Dự toán chính đã cộng overhead mở phiên Colab, tải checkpoint `1.55 GiB`, ghi cache Google Drive (`0.50–0.75 h` mỗi chặng). Dự toán bảo thủ nhân `3×` thời gian compute trên T4 (kèm phương án fallback `Block 12`), cộng overhead `2.0–4.0 h` mỗi chặng và giữ riêng `11.0 h` dự phòng sự cố.*

## 4. Vì sao chuyển sang `Block 3 + 5 distractor` lại tối ưu cả chất lượng lẫn GPU?
1. **Đạt đủ 3/3 cổng kiểm chứng trước khi huấn luyện** (theo `slides/colab_evidence_analysis.tex`, GPU L4, `120 train / 60 dev`):
   - `Predictive Gap G = +18.3` (`≥ 5.0` ngưỡng Gate #1).
   - Tính cục bộ sạch: `Marker = 100.0%` vs `MaxKhác = 55.7%` (không bị lan ra khắp 32 slot như `Block 12`).
   - Đảo chiều bẫy chuẩn phần dư: `||r_dst||₂ = 12.67` lớn gấp `2.7×` `||r_mkr||₂ = 4.69` ⇒ `Residual-norm Top-8` bị đánh lừa (`45.0%`, `Recall@8 = 0.0%`) so với `Oracle K=1 = 93.3%`.
2. **Nhanh hơn `2.7×` và tiết kiệm ~`40%` VRAM so với `Block 12`:** dừng sớm sau 3/12 tầng RoPE-Attention (`0.011 s/clip` vs `0.030 s/clip`, `~5.6 GB` vs `~9.4 GB`).

## 5. Phương án dự phòng (Contingency Plan)
- Nếu gặp giới hạn thời gian hoặc cần chạy lại toàn bộ renderer mới: thu gọn về **sàn tối thiểu `800 / 200 / 300` scenes** (`1,300 / 1,900 = 68.4%` quy mô) ⇒ dự toán chính còn **`2.96 GPU-hours`**.
- Vì tổng chi phí thật của Pilot chỉ chiếm **`4.3%`** (chính) tới **`37.7%`** (bảo thủ) của trần `100 GPU-hours`, nhóm còn dư **`62.28–95.67 GPU-hours`** để mở rộng sang **native V-JEPA 2.1 predictor (Task 26)**, **backbone thứ 2 (Task 27)** và **full `TAP-Vid-DAVIS` (Task 25)** sau khi có quyết định `GO`.

## 6. Tham chiếu mã nguồn & bằng chứng
- Renderer chốt (`MinorityDistractorB2Renderer`, 5 distractor): `src/b2_foundations/locality_renderer.py` (nhánh `Khang`, `c3c5c37`)
- Slide bằng chứng 3/3 cổng `Block 3`: `slides/colab_evidence_analysis.tex`
- Code dự toán tự động: `src/b2_pilot/gpu_budget.py` (chạy: `PYTHONPATH=src python3 -m b2_pilot.gpu_budget`)
- Benchmark Task 14–15 T4: `src/b2_pilot/swap_delta.py` (nhánh `MinhTuan`, `b244fdc`)
