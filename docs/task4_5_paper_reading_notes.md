# Ghi chú Đọc Paper Nền tảng & Closest Work · B2 (Tasks ID 4 & ID 5)

- **Dự án & Mốc nghiên cứu:** **ICCV 2027 · B2 (Budgeted Predictive-Complement Representation)** · Giai đoạn `P1. Nền tảng & Đọc paper` · Theo dõi trên [Google Sheet `Research-ICCV2027`](https://docs.google.com/spreadsheets/d/1Rl3V92aT19NRl5NXYo97MtjYx6DRK_jqhiZyzDZ6E2g/edit) (`Tasks` ID `4` & ID `5`).
- **Kho mã nguồn & Tài liệu liên kết:** Repository [`potatips/nn` (nhánh `Khang`)](https://github.com/potatips/nn/tree/Khang) · Mô-đun kiến trúc Task 4 [`src/b2_foundations/task4_vjepa21_arch.py`](https://github.com/potatips/nn/blob/Khang/src/b2_foundations/task4_vjepa21_arch.py) · Notebook CPU Readiness Task 6 [`notebooks/task6_cpu_readiness_b2.ipynb`](https://github.com/potatips/nn/blob/Khang/notebooks/task6_cpu_readiness_b2.ipynb) · Báo cáo thực nghiệm CPU [`docs/task6_cpu_readiness_b2.md`](https://github.com/potatips/nn/blob/Khang/docs/task6_cpu_readiness_b2.md) · Kiểm thử đơn vị [`tests/test_task4_vjepa21_arch.py`](https://github.com/potatips/nn/blob/Khang/tests/test_task4_vjepa21_arch.py).

Tài liệu này hợp nhất đầy đủ hai phần nghiên cứu lý thuyết và đối chiếu mã nguồn của giai đoạn P1 cho đề tài B2: **(1) Phần nền tảng Backbone (Tasks ID 4 · Mục 1–4)** phân tích bộ ba **ViT → V-JEPA 2 → V-JEPA 2.1**, đối chiếu trực tiếp mã nguồn chính thức `facebookresearch/vjepa2` cho `vjepa2_1_vit_base_384` (`86,833,152` tham số encoder, `22,874,752` tham số predictor) cùng kết quả kiểm chứng thực thi 8 khung hình trên CPU; và **(2) Phần Closest Work & Bảo vệ Novelty (Tasks ID 5 · Mục 5–8)** phân tích chuyên sâu 4 công trình năm 2026 (**Braco**, **PAT-VCM**, **ApET**, **Var-JEPA**) kèm ma trận đối chiếu và chiến lược bảo vệ tính mới trước reviewer ICCV 2027 (Risk #7).

---

## 1. Bài báo 1 · Vision Transformer (ViT): "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"

### 1.1 Thông tin chung
- **Tác giả:** Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby (Google Research, Brain Team).
- **Năm & Hội nghị:** Bản arXiv v1 công bố tháng 10/2020; bản camera-ready xuất bản chính thức tại **ICLR 2021** (cập nhật v2 tháng 06/2021).
- **Liên kết nguồn chính thức:** [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (arXiv:2010.11929)](https://arxiv.org/abs/2010.11929), [Bản HTML đầy đủ (arXiv:2010.11929v2)](https://arxiv.org/html/2010.11929v2), và [Mã nguồn Google Research Vision Transformer](https://github.com/google-research/vision_transformer).

### 1.2 Đầu vào (Input)
- **Tensor ảnh thô:** Ảnh RGB 2D có dạng `x ∈ ℝ^(H×W×C)` (hay `(B, C, H, W)` trong PyTorch với `C = 3`). Độ phân giải tiêu chuẩn khi pre-train là `224 × 224` và khi fine-tune ở độ phân giải cao là `384 × 384` (hoặc `512 × 512` / `518 × 518` cho ImageNet ở Bảng 2).
- **Cơ chế cắt patch 2D:** Ảnh được chia thành các ô vuông không chồng lấp kích thước `(P, P)` với `P ∈ {14, 16, 32}` (cấu hình chuẩn của B2 kế thừa `P = 16`). Ảnh được định dạng lại thành chuỗi `N` patch phẳng `x_p ∈ ℝ^(N × (P²·C))`, trong đó `N = H·W / P²`. Cụ thể:
  - Ở `224 × 224`, `P = 16`: `N = 14 × 14 = 196` tokens (mỗi patch phẳng có `16 × 16 × 3 = 768` phần tử).
  - Ở `384 × 384`, `P = 16`: `N = 24 × 24 = 576` tokens.
- **Chiến lược masking:** Bài báo chính huấn luyện **học có giám sát (supervised classification)** trên ImageNet-1k (`1.3M` ảnh), ImageNet-21k (`14M` ảnh), và JFT-300M (`303M` ảnh) mà **không che patch**. Tuy nhiên, tại Mục 4.6 và Phụ lục B.1.2, nhóm tác giả thử nghiệm sơ bộ bài toán tự giám sát *masked patch prediction* tương tự BERT (che ngẫu nhiên một phần patch và dự đoán giá trị màu trung bình 3-bit), giúp `ViT-B/16` đạt `79.9%` trên ImageNet (`+2%` so với train từ đầu, nhưng vẫn kém `4%` so với supervised pre-training).

### 1.3 Đầu ra (Output)
- **Chuỗi biểu diễn theo lớp:** Transformer Encoder nhận vào chuỗi `(B, N + 1, D)` gồm `1` token phân loại `[class]` học được (`z₀⁰ = x_class`) ghép trước `N` patch embeddings. Qua toàn bộ `L` lớp, hình dạng tensor được giữ nguyên bất biến là `(B, N + 1, D)`.
- **Đầu ra phân loại & mật độ:** Vector trạng thái ở vị trí `[class]` tại lớp cuối sau LayerNorm, `y = LN(z_L⁰) ∈ ℝ^D`, đóng vai trò biểu diễn toàn ảnh để đưa qua đầu phân loại (MLP `1` tầng ẩn `tanh` khi pre-train, hoặc lớp tuyến tính `D × K` khởi tạo 0 khi fine-tune cho `K` lớp). Các token patch `z_L¹ … z_L^N` bảo toàn biểu diễn không gian kích thước `N × D`, là tiền đề cho các mô hình dense/SSL về sau.

Bảng dưới đây tóm tắt 3 cấu hình biến thể chuẩn được định nghĩa trong Bảng 1 của bài báo ViT gốc (lưu ý `MLP size = 4 × D`).

| Biến thể | Số lớp (`L`) | Chiều ẩn (`D`) | Chiều ẩn MLP | Số heads (`num_heads`) | Chiều mỗi head (`d_head`) | Tham số |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-Base** | `12` | `768` | `3,072` | `12` | `64` | `~86M` |
| **ViT-Large** | `24` | `1,024` | `4,096` | `16` | `64` | `~307M` |
| **ViT-Huge** | `32` | `1,280` | `5,120` | `16` | `80` | `~632M` |

Ba cấu hình trên được thiết kế trực tiếp theo chuẩn BERT; trong đó, cấu hình `ViT-Base` (`L = 12, D = 768, 12 heads, MLP = 3,072`) là khung xương chuẩn xác mà `vjepa2_1_vit_base_384` kế thừa cho bộ mã hóa không-thời gian.

### 1.4 Kiến trúc & Cơ chế cốt lõi
- **Chiếu tuyến tính patch (Linear Patch Projection):** Biến đổi từng patch phẳng qua ma trận `E ∈ ℝ^((P²·C) × D)` (tương đương một lớp `Conv2d` có `kernel_size = P, stride = P`).
- **Position Embeddings tuyệt đối 1D & Nội suy 2D:** Chuỗi đầu vào cộng thêm vector vị trí học được `E_pos ∈ ℝ^((N+1)×D)`. Tại Phụ lục D.4, tác giả kiểm chứng rằng 1D embedding học được đạt hiệu quả tương đương 2D-aware embedding vì mạng tự học được cấu trúc tô-pô hàng/cột qua tương đồng cosine. Khi fine-tune ở độ phân giải cao hơn (`224 → 384`), giữ nguyên `P = 16` và thực hiện **nội suy 2D (2D bicubic interpolation)** lên `E_pos` theo tọa độ lưới mới.
- **Khối Transformer Pre-LN:** Mỗi block `ℓ = 1 … L` áp dụng LayerNorm trước mỗi khối con (`Pre-LN`) và kết nối dư:
  - `z'_ℓ = MSA(LN(z_{ℓ−1})) + z_{ℓ−1}`
  - `z_ℓ = MLP(LN(z'_ℓ)) + z'_{ℓ}` (với 2 lớp tuyến tính và hàm kích hoạt `GELU`).
- **Giảm thiểu Inductive Bias & Mô hình Hybrid:** Khác với CNN vốn mã hóa cứng tính bất biến dịch chuyển (translation equivariance) và tính cục bộ (locality) ở mọi tầng, ViT chỉ có bước cắt patch ban đầu và các tầng MLP là cục bộ, trong khi Multi-Head Self-Attention (MSA) kết nối **toàn cục ngay từ lớp 1** (Hình 7 cho thấy một số head chú ý toàn ảnh ngay từ lớp đầu tiên). Bài báo cũng thử nghiệm mô hình Hybrid (ResNet50 cải tiến với GroupNorm + Weight Standardization xuất feature map `14×14` làm đầu vào `1×1` patch cho ViT): Hybrid nhỉnh hơn ở ngân sách tính toán nhỏ, nhưng khoảng cách biến mất ở quy mô lớn.
- **Kết quả thực nghiệm cột mốc:** Khi pre-train trên JFT-300M, `ViT-H/14` đạt `88.55%` trên ImageNet, `90.72%` ImageNet-ReaL, `94.55%` CIFAR-100, và `77.63%` trên bộ 19 tác vụ VTAB, đồng thời tiêu tốn ít tài nguyên huấn luyện hơn hẳn CNN cùng tầm (`2.5k` TPUv3-core-days so với `9.9k` của BiT-L ResNet152×4 và `12.3k` của EfficientNet-L2 Noisy Student).

### 1.5 Điểm mạnh
1. **Đơn giản & Chuẩn hóa cao:** Tái sử dụng gần như nguyên vẹn kiến trúc Transformer NLP tiêu chuẩn, tận dụng tối đa hạ tầng tối ưu hóa ma trận và mở rộng (scaling) trên GPU/TPU.
2. **Tỷ lệ Hiệu năng / Chi phí vượt trội ở quy mô lớn:** Theo Hình 5 của bài báo, ViT tốn ít compute pre-train hơn CNN khoảng `2–4×` để đạt cùng độ chính xác chuyển giao khi không bị nghẽn cổ chai dữ liệu.
3. **Trường tiếp nhận toàn cục sớm (Global Receptive Field):** Cho phép liên kết các vùng xa nhau trong ảnh ngay từ tầng nông nhất, không cần chồng hàng chục tầng tích chập.
4. **Tính phổ quát liên miền:** Trở thành bộ xương chuẩn cho toàn bộ hệ sinh thái SSL hiện đại (MAE, DINOv2/v3, I-JEPA, V-JEPA 2, V-JEPA 2.1).

### 1.6 Điểm yếu / Hạn chế
1. **Phụ thuộc dữ liệu lớn do thiếu inductive bias:** Khi huấn luyện trên tập vừa/nhỏ (chỉ ImageNet-1k ~1.3M ảnh), ViT dễ overfit và kém ResNet cùng kích thước vài phần trăm; lợi thế chỉ đảo chiều rõ từ ngưỡng `14M–300M` mẫu.
2. **Độ phức tạp bậc hai `O(N²)` theo số token:** Tăng gấp đôi độ phân giải ngang và dọc làm số patch `N` tăng `4×` và chi phí attention tăng `~16×`, gây áp lực lớn về bộ nhớ khi mở rộng lên ảnh độ phân giải cao hoặc video nhiều khung hình.
3. **Biểu diễn vị trí tuyệt đối cứng & Đơn phương thức 2D:** `E_pos` 1D học cứng kém linh hoạt với chiều dài chuỗi biến đổi (đặc biệt trục thời gian `T` trong video), và kiến trúc gốc ưu tiên vector `[CLS]` cho phân loại toàn cục hơn là bảo toàn cấu trúc không gian dày đặc (dense features) cho phân đoạn hay ước lượng độ sâu.

### 1.7 Liên hệ trực tiếp với B2
- **Khung tham số chuẩn của `vjepa2_1_vit_base_384`:** Cấu hình encoder của B2 sử dụng trực tiếp các thông số kiến trúc của `ViT-Base/16`: `depth = 12`, `embed_dim = 768`, `num_heads = 12`, `mlp_ratio = 4.0` (`3,072` chiều ẩn), `GELU`, `qkv_bias = True`, và Pre-LN `LayerNorm`.
- **Áp lực độ phức tạp `O(N²)` và lý do tồn tại của B2:** Tại độ phân giải `384 × 384`, chỉ riêng 1 khung hình đã tạo `24 × 24 = 576` tokens; với 8 khung hình của B2 (`4 × 24 × 24 = 2,304` tokens) hoặc 64 khung hình (`18,432` tokens), việc đưa toàn bộ token dày đặc vào mô hình tác vụ downstream là quá đắt đỏ. Đây chính là động lực trực tiếp để B2 đóng băng backbone ViT-B/16 và nén xuống ngân sách biểu diễn cố định chỉ **`M = 32` slots × `128` chiều (`8,196 bytes/clip`)** cho decoder 2 lớp nhẹ.

## 2. Bài báo 2 · V-JEPA 2: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"

### 2.1 Thông tin chung
- **Tác giả:** Mahmoud Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Mojtaba Komeili, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, Artem Zholus, Sergio Arnaud, Abha Gejji, Ada Martin, Francois Robert Hogan, Daniel Dugas, Piotr Bojanowski, Vasil Khalidov, Patrick Labatut, Francisco Massa, Marc Szafraniec, Kapil Krishnakumar, Yong Li, Xiaodong Ma, Sarath Chandar, Franziska Meier, Yann LeCun, Michael Rabbat, Nicolas Ballas (Meta FAIR & Mila).
- **Năm & arXiv:** Công bố tháng 06/2025 (`arXiv:2506.09985`).
- **Liên kết nguồn chính thức:** [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (arXiv:2506.09985)](https://arxiv.org/abs/2506.09985), [Bản HTML đầy đủ (arXiv:2506.09985v1)](https://arxiv.org/html/2506.09985v1), và [Kho mã nguồn chính thức `facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2).

### 2.2 Đầu vào (Input)
- **Video clip 5D & Đồng nhất ảnh tĩnh:** Đầu vào có shape `(B, 3, T_f, H, W)`. Trong giai đoạn pre-train chính, mỗi clip có `T_f = 16` khung hình ở `256 × 256`; ở giai đoạn cooldown, độ dài tăng lên `T_f = 64` khung hình (`16` giây ở `4 fps`) và độ phân giải tăng lên `384 × 384`. Đối với dữ liệu ảnh tĩnh (`1M` ảnh ImageNet trong `VideoMix22M`), V-JEPA 2 **nhân bản ảnh lặp lại `16` lần theo trục thời gian** để xử lý như một video tĩnh qua cùng pipeline 3D.
- **3D Tubelet `2 × 16 × 16` (`PatchEmbed3D`):** Video được chia bằng `Conv3d` không chồng lấp với kernel và stride `(tubelet_size = 2, patch_size = 16, patch_size = 16)`, tạo lưới không-thời gian `(T_f / 2) × (H / 16) × (W / 16)`. Ví dụ:
  - Clip `16 × 256 × 256` → lưới `8 × 16 × 16 = 2,048` tokens.
  - Clip `64 × 384 × 384` → lưới `32 × 24 × 24 = 18,432` tokens.
- **Chiến lược Masking (Multiblock 3D):** Kế thừa từ V-JEPA v1 (`src/masks/multiseq_multiblock3d.py`), kết hợp nhiều khối che không-thời gian (điển hình 8 khối nhỏ tỷ lệ không gian `~0.15` và 2 khối lớn tỷ lệ `~0.7`, trải dài suốt trục thời gian `temporal_scale = 1.0`, tổng tỷ lệ che `~90%`). Bộ mã hóa ngữ cảnh `E_θ(x)` **chỉ nhận tập token nhìn thấy** (`apply_masks` loại bỏ token bị che trước khi qua các lớp Transformer), trong khi bộ mã hóa đích `E_{θ̄}(y)` xử lý toàn bộ clip gốc.

### 2.3 Đầu ra (Output)
- **Encoder `E_θ` & Target Encoder `E_{θ̄}`:** Không dùng token `[CLS]`; đầu ra là chuỗi token ngữ cảnh `(B, N_ctx, D)` cho `E_θ(x)` và toàn bộ `(B, N, D)` cho `E_{θ̄}(y)` (với `D = 1,024` cho ViT-L, `1,280` cho ViT-H, `1,408` cho ViT-g). Kiểm tra trực tiếp mã nguồn `app/vjepa/train.py` (dòng 432) xác nhận đích dự đoán từ `target_encoder` được chuẩn hóa theo từng token bằng **LayerNorm không tham số**: `h = [F.layer_norm(hi, (hi.size(-1),)) for hi in h]`.
- **Predictor `P_ϕ(Δ_y, E_θ(x))`:** Kiến trúc ViT gọn kiểu ViT-Small (`12` lớp, `384` chiều ẩn, `~22M` tham số) nhận token ngữ cảnh ghép với learnable mask tokens `Δ_y` mang vị trí bị che, rồi xuất dự đoán `(B, |M|, D)` chỉ tại các vị trí bị che `i ∈ M`. Hàm mục tiêu dùng chuẩn `ℓ₁`:
  `minimize_{θ, ϕ, Δ_y}  ‖ P_ϕ(Δ_y, E_θ(x)) − sg(E_{θ̄}(y)) ‖₁` (chỉ tính trên tập masked `M`).
- **Hậu huấn luyện `V-JEPA 2-AC` (Giai đoạn 2):** Đóng băng hoàn toàn encoder V-JEPA 2 (`ViT-g`) và huấn luyện predictor tự hồi quy có điều kiện hành động (`~300M` tham số, `24` lớp, `16` heads, chiều `1,024`, `GELU`, dùng `ACRoPEAttention` và mặt nạ *block-causal*) để dự đoán biểu diễn frame tương lai dựa trên chuỗi biểu diễn quá khứ, trạng thái end-effector 7-DoF và hành động điều khiển.

### 2.4 Kiến trúc & Cơ chế cốt lõi
- **3D Separable RoPE (`RoPEAttention`):** Thay thế absolute 3D sin-cos của V-JEPA v1 bằng Rotary Position Embedding 3 chiều áp dụng trực tiếp trên Query và Key trong từng tầng attention. Chiều mỗi head (`d_head`) được chia thành 3 phân đoạn xấp xỉ bằng nhau cho trục thời gian (`d_dim`), chiều cao (`h_dim`), và chiều rộng (`w_dim`) theo công thức `2 · ⌊(d_head / 3) / 2⌋`, phần dư nhỏ còn lại giữ nguyên không xoay. 3D RoPE giúp ổn định huấn luyện ở quy mô 1 tỷ tham số và hỗ trợ mở rộng độ dài clip/độ phân giải. *(Ghi chú từ mã nguồn `src/models/utils/modules.py` dòng 43–44: bản V-JEPA 2 gốc tồn tại lỗi lặp tần số `emb_sin.repeat(1,1,1,2)` ghi nhận ở PR #15 nhưng được giữ để tương thích checkpoint đã phát hành).*
- **4 Trụ cột Mở rộng (Scaling Ingredients):**
  1. **Mở rộng & chọn lọc dữ liệu (`VideoMix22M`):** Tăng từ `2M` lên `22M` mẫu (`>1M` giờ video) gồm SSv2 (`168K`, trọng số `0.056`), Kinetics 400/600/700 (`733K`, `0.188`), HowTo100M (`1.1M`, `0.318`), YT-Temporal-1B đã qua lọc cụm theo phân phối đích (`Curated-YT1B`, `19M`, `0.188`, riêng bước curation tăng `+1.4` điểm trung bình), và ImageNet (`1M`, `0.250`).
  2. **Mở rộng mô hình (`300M → 1B`):** Từ `ViT-L/16` (`300M`, `L=24, D=1024, heads=16`), `ViT-H/16` (`600M`, `L=32, D=1280, heads=16`) đến `ViT-g/16` (`~1B` / `1,013M`, `L=40, D=1408, heads=22, mlp=6144`).
  3. **Lịch học Warmup–Constant–Decay & Cố định EMA:** Kéo dài lên `252K` bước (`12K` warmup + `228K` constant + `12K` cooldown) và bỏ lịch ramp-up của EMA/weight decay.
  4. **Huấn luyện phân giải lũy tiến (Progressive Resolution):** Train `16×256×256` trong pha chính và chỉ nâng lên `64×384×384` ở `12K` bước cooldown cuối, đạt mức **tăng tốc `8.4×`** (giảm từ ước tính `~60` GPU-years xuống `~7.1` GPU-years).
- **Thành tựu chính:** Đạt `77.3%` top-1 trên Something-Something v2 (hiểu chuyển động tinh vi qua attentive probe), `39.7 Recall@5` trên Epic-Kitchens-100 action anticipation (`+44%` tương đối so với SOTA trước đó), kết hợp LLM 8B đạt `84.0` PerceptionTest và `76.9` TempCompass; còn `V-JEPA 2-AC` hậu huấn luyện trên chỉ `62` giờ video robot DROID không nhãn (tính action từ hiệu trạng thái end-effector 7 chiều) cho phép điều khiển zero-shot tay máy Franka (65–80% pick-and-place, quy hoạch CEM nhanh hơn `15×` so với mô hình sinh video Cosmos trên RTX 4090).

Bảng dưới đây đối chiếu nhanh 3 quy mô encoder chính thức được công bố trong họ V-JEPA 2.

| Biến thể V-JEPA 2 | Số tham số | Số lớp (`L`) | Chiều ẩn (`D`) | Số heads | Chiều ẩn MLP | Độ phân giải phát hành |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-L/16** | `~300M` | `24` | `1,024` | `16` | `4,096` | `256 × 256` |
| **ViT-H/16** | `~600M` | `32` | `1,280` | `16` | `5,120` | `256 × 256` |
| **ViT-g/16** | `~1B` | `40` | `1,408` | `22` | `6,144` | `256 × 256` & `384 × 384` |

Cả 3 encoder trên đều dùng chung thiết kế predictor nhỏ kiểu ViT-S (`384`-d) trong giai đoạn pre-train tự giám sát, và chỉ phiên bản `ViT-g` được dùng làm xương sống cho `V-JEPA 2-AC`.

### 2.5 Điểm mạnh
1. **Học động lực học & dự báo vượt trội không cần nhãn:** Dự đoán trong không gian tiềm ẩn loại bỏ nhiễu pixel không dự đoán được (chuyển động ngẫu nhiên của lá cây, nền), vượt trội các mô hình sinh video khi quy hoạch (nhanh hơn `15×` trên V-JEPA 2-AC).
2. **Mạnh về chuyển động tinh vi (Fine-grained Motion):** Vượt xa các bộ mã hóa ảnh như DINOv2 trên SSv2 (`75.3%–77.3%` so với `50.7%` ở cùng giao thức).
3. **3D RoPE + Progressive Resolution:** Mở khóa xử lý chuỗi video dài 64 khung hình `384×384` với chi phí GPU giảm `8.4×`.

### 2.6 Điểm yếu / Hạn chế
1. **Đặc trưng cục bộ dày đặc bị sụp đổ (Fragmented Dense Features):** Như chính nhóm Meta phát hiện sau đó (Mục 2.2 bài báo V-JEPA 2.1), vì `ℒ_predict` chỉ đặt lên token bị che `M`, các token nhìn thấy `C` không chịu áp lực bảo toàn thông tin vị trí cục bộ và thoái hóa thành "bộ tổng hợp toàn cục" (tương tự register tokens). Hệ quả: khi linear-probe trên `ViT-g` (`1B`), V-JEPA 2 chỉ đạt `22.2 mIoU` trên ADE20K và `0.682 RMSE` trên NYUv2 — rất kém cho định vị cục bộ.
2. **Thiếu phiên bản nhỏ gọn (ViT-B):** Checkpoint nhỏ nhất của V-JEPA 2 là `ViT-L 300M`, nặng gấp `~3.5×` so với `ViT-B 86.8M`.
3. **Token hóa ảnh tĩnh kém hiệu quả:** Nhân bản ảnh thành clip 16 frame gây lãng phí tính toán và tạo thiên kiến thời gian giả.
4. **Hạn chế của `V-JEPA 2-AC`:** Nhạy cảm với góc đặt camera cố định, chân trời quy hoạch (horizon) ngắn, và cần cung cấp ảnh mục tiêu (image subgoals).

### 2.7 Liên hệ trực tiếp với B2
- **Kế thừa khung không-thời gian & chuẩn hóa:** B2 sử dụng đúng nguyên lý tubelet `2 × 16 × 16`, 3D separable RoPE và cách tính phần dư `rᵢ = zᵢ − pᵢ` trong không gian biểu diễn tiềm ẩn của V-JEPA 2.
- **Lý do B2 phải nâng cấp từ V-JEPA 2 lên V-JEPA 2.1:** Bài toán chẩn đoán của B2 yêu cầu tách biệt chính xác một marker nhỏ nằm gọn trong vùng che trung tâm (`16×16` patches, thậm chí chỉ thuộc `1` trong `16` ô pooled `4×4`) khỏi `6–10` distractor chuyển động mạnh xung quanh. Nếu các token của encoder bị "nhòe cục bộ" giống hiện tượng `22.2 mIoU` của V-JEPA 2, đặc trưng `zᵢ` ở slot mục tiêu sẽ bị trộn lẫn với nền toàn cục và không thể tách tín hiệu `b ∈ {0, 1}` sạch. Do đó, V-JEPA 2.1 là điều kiện tiên quyết về chất lượng đặc trưng cục bộ cho B2.

## 3. Bài báo 3 · V-JEPA 2.1: "V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning"

### 3.1 Thông tin chung
- **Tác giả:** Lorenzo Mur-Labadia, Matthew Muckley, Amir Bar, Mido Assran, Koustuv Sinha, Mike Rabbat, Yann LeCun, Nicolas Ballas, Adrien Bardes (FAIR at Meta & Universidad de Zaragoza).
- **Năm & arXiv:** Công bố bản v1 ngày 15/03/2026, cập nhật bản v3 ngày 11/06/2026 (`arXiv:2603.14482`).
- **Liên kết nguồn chính thức:** [V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning (arXiv:2603.14482)](https://arxiv.org/abs/2603.14482), [Bản HTML đầy đủ (arXiv:2603.14482v3)](https://arxiv.org/html/2603.14482v3), và [Mã nguồn chính thức `facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2).

### 3.2 Đầu vào (Input)
- **Đầu vào đa phương thức bản địa (Native Video + Image):**
  - Video 5D `(B, 3, T_f, H, W)`: pha chính `16 × 256 × 256` (`135K` iterations), pha cool-down `64 × 384 × 384` (`12K` iterations). Ở tác vụ downstream như Ego4D Short-Term Anticipation (Mục 3.1), mô hình cũng nhận trực tiếp clip **`8 frames @ 384 × 384`** (`0.5` giây) cùng ảnh cuối độ phân giải cao.
  - Ảnh tĩnh `T_f = 1` (`256 × 256` ở pha 1, `512 × 512` ở cool-down): **không còn nhân bản thành 16 khung** nhờ `img_temporal_dim_size = 1`.
- **Tiền xử lý pixel (`app/vjepa_2_1/transforms.py` & `evals/`):** Resize song tuyến tính không antialias (`INTER_LINEAR`), cắt trung tâm `384 × 384`, chuẩn hóa theo thống kê ImageNet `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`.
- **Multi-Modal Tokenizer (`PatchEmbed3D`):**
  - Nhánh video (`T_f > 1`): `self.patch_embed` dùng `Conv3d(3, D, kernel=(2, 16, 16), stride=(2, 16, 16))` + cộng `self.video_mod_embed` `(1, 1, D)`.
  - Nhánh ảnh (`T_f == img_temporal_dim_size == 1`): `self.patch_embed_img` dùng `Conv3d(3, D, kernel=(1, 16, 16), stride=(1, 16, 16))` + cộng `self.img_mod_embed` `(1, 1, D)` (khởi tạo `N(0, 1e−6)`).
- **Chiến lược Masking:** Kế thừa Multiblock 3D cho video (`8` khối `spatial_scale=0.15` + `2` khối `0.70`, toàn trục thời gian `1.0` trong `configs/train_2_1/`) và Multiblock 2D cho ảnh (`10` khối `0.15`). Điểm mới cốt lõi nằm ở **cách tính mất mát trên cả vùng che `M` lẫn vùng không che `C`**.

### 3.3 Đầu ra (Output)
- **Encoder `E_θ` (`app/vjepa_2_1/models/vision_transformer.py`):**
  - Chuỗi token lưới phẳng theo thứ tự row-major `(t, h, w)` — `idx = t·(H_p·W_p) + h·W_p + w` — không có `[CLS]` token (`cls_token = None`) và không có register tokens (`n_registers = 0`).
  - **Chế độ suy luận chuẩn (`training=False`, `return_hierarchical=False`):** Xuất tensor `(B, N, D)` đi qua `self.norms_block[-1](x)` (tức `LayerNorm(D, eps=1e-6)` ở lớp cuối). Với `vjepa2_1_vit_base_384` trên clip 8 khung hình `384×384`, đầu ra là `(B, 2304, 768)`.
  - **Chế độ phân cấp đa tầng (`training=True` hoặc `return_hierarchical=True` / `out_layers`):**
    - Trên các mô hình lớn tự chưng cất (`ViT-g`, `ViT-G`, `n_output_distillation = 4`): nối 4 tầng được chuẩn hóa độc lập theo kênh thành `(B, N, 4·D)` (ví dụ `(B, N, 5632)` cho ViT-g hoặc `(B, N, 6656)` cho ViT-G).
    - Trên các mô hình chưng cất (`vjepa2_1_vit_base_384`, `vjepa2_1_vit_large_384`, `n_output_distillation = 1`): `out_layers_distillation = [11]` (hoặc `[23]` cho ViT-L), nên ngay cả khi `training=True`, `hier` vẫn chỉ chứa lớp cuối `(B, N, 768)`.
- **Predictor `P_ϕ` (`app/vjepa_2_1/models/predictor.py`):** Với `return_all_tokens = True`, xuất cặp `(x_pred, x_context)` qua hai đầu chiếu tuyến tính riêng biệt (`predictor_proj` cho vị trí che và `predictor_proj_context` cho vị trí ngữ cảnh).
  - Ở pre-training `ViT-g` / `ViT-G`: xuất `(B, N_tgt/ctx, 4·D)` cho 4 mức giám sát sâu.
  - Ở bản chưng cất `vjepa2_1_vit_base_384`: chiếu ra không gian teacher ViT-G (`teacher_embed_dim = 1664`, `n_output_distillation = 1`), nên `x_pred` và `x_context` có chiều **`1,664`** (chứ không phải `768`).
- **Dense Targets:** Trong `app/vjepa_2_1/train.py` (dòng 591–611), mỗi khối `embed_dim` từ `target_encoder` đều qua `F.layer_norm(..., (embed_dim,))` không tham số trước khi tính `ℓ₁` loss.

### 3.4 Kiến trúc & Cơ chế cốt lõi
V-JEPA 2.1 khắc phục triệt để hiện tượng mất cấu trúc cục bộ của V-JEPA 2 thông qua 4 đổi mới cốt lõi kết hợp quy trình chưng cất:

1. **Dense Predictive Loss (`ℒ_dense = ℒ_predict + ℒ_ctx`):**
   - Thay vì chỉ giám sát token bị che `M`, V-JEPA 2.1 áp dụng mất mát `ℓ₁` lên **toàn bộ token** (cả masked `M` lẫn visible context `C`):
     - `ℒ_predict = (1 / |M|) ∑_{i ∈ M} ‖ P_ϕ(E_θ(x), Δ_y)_i − sg(E_{θ̄}(y)_i) ‖₁`
     - `ℒ_ctx = (1 / |C|) ∑_{i ∈ C} λ_i · ‖ P_ϕ(E_θ(x), Δ_y)_i − sg(E_{θ̄}(y)_i) ‖₁`
   - **Trọng số khoảng cách & Warmup (`masks_dist.py`, `modules.py`):** Để tránh nghiệm tầm thường "copy trực tiếp ngữ cảnh" làm hỏng ngữ nghĩa toàn cục, bài báo đặt trọng số tỷ lệ nghịch căn bậc hai của khoảng cách Euclid 3D nhỏ nhất tới vùng mask: `λ_i = λ / √(d_min(i, M))`, với `λ = 0.5` và lịch warmup tuyến tính từ bước `15,000 → 30,000` (`Lambda_LinearWarmupHold`). Trong mã nguồn `compute_mask_distance`, `d_min` là `torch.cdist(..., p=2)` trên lưới tọa độ `(t, h, w)`.
   - **Tác động (Bảng 1 & 2):** Thêm `ℒ_ctx` đưa ADE20K tăng vọt `22.2 → 33.8 mIoU` và NYUv2 giảm `0.682 → 0.474 RMSE`, nhưng làm giảm phân loại hành động SSv2 từ `72.8% → 62.5%` (vì áp lực khớp đặc trưng lớp cuối dày đặc xung đột với trừu tượng toàn cục).

2. **Deep Self-Supervision (Giám sát tự thân đa tầng sâu):**
   - Để giải quyết xung đột giữa ngữ nghĩa toàn cục và chi tiết cục bộ, V-JEPA 2.1 lấy đầu ra từ 3 block trung gian cộng block cuối (`[2,5,8,11]` với depth=12; `[5,11,17,23]` với depth=24; `[9,19,29,39]` với depth=40; `[11,23,37,47]` với depth=48), chuẩn hóa từng tầng bằng `norms_block[k]`, nối theo kênh (`4·D`), rồi qua MLP 2 lớp nén xuống `predictor_embed_dim = 384`. Predictor có 4 điểm xuất tương ứng để tính `ℒ_predict + ℒ_ctx` trên cả 4 cấp độ.
   - **Tác động:** Khôi phục hoàn toàn hiểu chuyển động (`SSv2: 62.5% → 72.1%`, `IN1K: 72.6% → 80.8%`), đồng thời đẩy tiếp dense segmentation (`ADE20K: 33.8 → 38.6 mIoU`) và đưa thông tin cục bộ lên tới tận lớp cuối (giảm nhu cầu nối nhiều lớp ở downstream).

3. **Multi-Modal Tokenizers & VisionMix-163M:**
   - Thay thế VideoMix-22M bằng **VisionMix-163M**: thay ImageNet 1M bằng `142M` ảnh chọn lọc `LVD-142M`, giữ `19M` video `Curated-YT1B` (tăng trọng số `0.188 → 0.720`) và tăng trọng số video tương tác góc nhìn thứ nhất `SSv2` (`0.056 → 0.170`, giảm `Kinetics` `0.188 → 0.010`). Huấn luyện phân tán tách biệt rank ảnh và rank video (`50/50`, `128` video clips + `2,304` ảnh mỗi global batch), tổng hợp gradient mỗi bước.

4. **Scaling lên ViT-G (2B) + High-Res Cool-down & Chưng cất từ ViT-G:**
   - Mở rộng lên `ViT-G/16` (`~2B` tham số, `depth = 48`, `embed_dim = 1,664`, `26` heads, `mlp_ratio = 64/13`) và chạy cool-down `12K` bước ở `64 × 384 × 384` (video) và `512 × 512` (ảnh), tắt trọng số khoảng cách (`weight_distance_loss: false`). Kết quả SOTA toàn diện: `77.7%` SSv2, `85.5%` IN1K, `47.9 mIoU` ADE20K, `0.307 RMSE` NYUv2 (vượt DINOv3 ViT-7B `0.309`), `85.0 mIoU` Pascal VOC, `72.7 𝒥&ℱ` YouTube-VOS, `7.71 mAP` Ego4D STA (`+35%`), `40.8 Recall@5` EK100, `5.687 ATE` TartanDrive (`10×` nhanh hơn NWM), và `+20%` thành công nắm vật trên robot Franka thực.
   - **Model Distillation (Mục 2.3.6) cho `ViT-B` và `ViT-L`:** Đóng băng `ViT-G` (`embed_dim = 1,664`) làm target teacher thay cho EMA; chỉ tính loss ở **lớp cuối** của teacher (`n_output_distillation = 1`, không dùng deep self-supervision); dùng predictor `12` blocks với lớp linear cuối khớp `1,664` chiều; và duy trì một bản sao EMA (Polyak averaging) của chính student encoder không tham gia loss để xuất ra làm mô hình phát hành cuối dưới khóa **`checkpoint_key = "ema_encoder"`**.
   - **Cải tiến kỹ thuật RoPE trong mã nguồn 2.1:** `app/vjepa_2_1/models/utils/modules.py` sửa lỗi lặp tần số của V-JEPA 2 bằng `repeat_interleave(2, dim=-1)` và bật `interpolate_rope = True` (nhân tọa độ `h_mask, w_mask` với `(pretrained_grid_size − 1) / (H_patches − 1) = 15 / 23` cho ảnh/video `384 × 384`).

Bảng sau tóm tắt các mốc tiến hóa thực nghiệm trong V-JEPA 2.1 (theo Bảng 1 và Bảng mô hình của bài báo) cùng danh sách 4 biến thể phát hành chính thức.

| Cấu hình / Mô hình | Tham số | IN1K Acc (%) | SSv2 Acc (%) | NYUv2 RMSE (↓) | ADE20K mIoU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V-JEPA 2 baseline (`ViT-L`) | `300M` | `82.2` | `72.8` | `0.682` | `22.2` |
| + Dense Context Loss (`λ=0.5`, weighted, warmup) | `300M` | `72.6` | `62.5` | `0.474` | `33.8` |
| + Deep Self-Supervision (4 tầng) | `300M` | `80.8` | `72.1` | `0.463` | `38.6` |
| + VisionMix-163M + Multi-Modal Tokenizer | `300M` | `81.6` | `72.6` | `0.415` | `41.4` |
| V-JEPA 2.1 `ViT-g` (pre-train + cooldown `384px`) | `1B` | `84.8` | `76.9` | `0.350` | `47.8` |
| **V-JEPA 2.1 `ViT-G` (chủ lực + cooldown `384px`)** | `2B` | **`85.5`** | **`77.7`** | **`0.307`** | **`47.9`** |
| **V-JEPA 2.1 `ViT-B/16` (distilled từ `ViT-G`)** | `86.8M` | — | — | — | — |

Lưu ý đối với hai mô hình chưng cất `ViT-B/16` (`86.8M` tham số thực tế, ~80M làm tròn) và `ViT-L/16` (`300M`): bài báo chứng minh cơ chế chưng cất từ teacher `ViT-G` bảo toàn chất lượng dense + global xuống cấu hình gọn nhẹ để chạy hiệu quả ở Mục 3.10, và đây là phiên bản duy nhất trong họ V-JEPA 2.x cung cấp kích thước `ViT-B/16` ở độ phân giải `384 × 384`.

### 3.5 Điểm mạnh
1. **Hợp nhất Biểu diễn Toàn cục & Cục bộ Dày đặc:** Là bộ mã hóa video SSL đầu tiên đạt SOTA đồng thời trên cả nhận diện/dự báo hành động (SSv2, EK100, Ego4D STA) lẫn các tác vụ hình học/định vị cục bộ (NYUv2 depth, ADE20K/VOC segmentation, robot grasping).
2. **Sẵn có `ViT-B/16 (384px)` chưng cất từ `ViT-G`:** Cho phép B2 khai thác tri thức hình học và động lực học của teacher 2B với chỉ `~86.8M` tham số encoder.
3. **Lưới token thuần khiết & Hỗ trợ linh hoạt `8`–`64` frames:** Không có `[CLS]` hay register tokens làm lệch phép pooling lưới `24 × 24`; `3D RoPE` nội suy hỗ trợ mượt từ `1` frame ảnh, `8` frame (như Ego4D STA), `16` frame tới `64` frame.

### 3.6 Điểm yếu / Hạn chế
1. **Không có cơ chế chọn lọc theo tác vụ dưới ngân sách cố định:** Toàn bộ clip `8 × 384 × 384` vẫn sinh `2,304` token (`× 768` chiều), và chưa phân tách giữa phần dự đoán được (`pᵢ`) với phần dư bất ngờ (`rᵢ = zᵢ − pᵢ`) cho từng câu hỏi `q` ở đầu ra.
2. **Độ lệch không gian predictor ở bản chưng cất:** Như đã xác minh ở `src/hub/backbones.py` và `predictor.py`, `predictor` đi kèm `vjepa2_1_vit_base_384` chiếu ra `1,664` chiều (không gian `ViT-G` teacher) chứ không phải `768` chiều của `ViT-B` — do đó không thể trực tiếp lấy hiệu `z_ViTB − pred_out` nếu không có phép chiếu trung gian.
3. **Lỗi cấu hình nhỏ ở kho mã nguồn gốc (`vjepa2`):** `src/hub/backbones.py` hiện đặt mặc định `VJEPA_BASE_URL` trỏ về `localhost:8300` (thay vì URL công khai, nên khi triển khai Task 8 trên GPU cần tải trực tiếp [checkpoint `vjepa2_1_vitb_dist_vitG_384.pt`](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt)), và `app/vjepa_2_1/train.py` (dòng 117–124) chưa thêm nhánh `vit_base` vào bảng tra cứu `embed_dim_encoder` (xem thêm [Issue #149 trên facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2/issues/149)).

### 3.7 Liên hệ trực tiếp với B2 & Kiểm chứng thông số `vjepa2_1_vit_base_384`

Phần này ghi lại toàn bộ thông số đã được kiểm chứng trực tiếp từ 5 tệp nguồn chính thức trong [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2): [`src/hub/backbones.py`](https://github.com/facebookresearch/vjepa2/blob/main/src/hub/backbones.py), [`app/vjepa_2_1/models/vision_transformer.py`](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_2_1/models/vision_transformer.py), [`app/vjepa_2_1/models/predictor.py`](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_2_1/models/predictor.py), [`app/vjepa_2_1/models/utils/modules.py`](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_2_1/models/utils/modules.py), [`app/vjepa_2_1/models/utils/patch_embed.py`](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_2_1/models/utils/patch_embed.py), và [`app/vjepa_2_1/train.py`](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_2_1/train.py).

Bảng dưới đây liệt kê đầy đủ các thông số xác minh của `vjepa2_1_vit_base_384` dùng cho cấu hình B2.

| Thành phần | Thuộc tính | Giá trị xác minh từ mã nguồn | Nguồn & Dòng tham chiếu |
| :--- | :--- | :--- | :--- |
| **Checkpoint** | Tên hub & file | `vjepa2_1_vit_base_384` → `vjepa2_1_vitb_dist_vitG_384.pt` | `src/hub/backbones.py:21,288` |
| **Checkpoint** | Khóa tải trọng số | `checkpoint_key = "ema_encoder"` (EMA của student, không phải `"target_encoder"`) | `src/hub/backbones.py:291` |
| **Encoder** | Hàm dựng & tham số | `vit_base`, tổng **`86,833,152`** tham số (khớp thực thi PyTorch CPU) | `vision_transformer.py:441` |
| **Encoder** | Kích thước ảnh / patch / tubelet | `img_size = (384, 384)`, `patch_size = 16`, `tubelet_size = 2` | `backbones.py:214–216,292` |
| **Encoder** | Chiều ẩn / độ sâu / heads | `embed_dim = 768`, `depth = 12`, `num_heads = 12` (`head_dim = 64`) | `vision_transformer.py:444–446` |
| **Encoder** | MLP & Bias & Norm | `mlp_ratio = 4.0` (`3,072`, `GELU`), `qkv_bias = True`, `LayerNorm(eps=1e-6)` | `vision_transformer.py:447–449` |
| **Encoder** | `[CLS]` & Registers | `cls_token = None`, `has_cls_first = False`, `n_registers = 0` | `vision_transformer.py:52–53,180` |
| **Tokenizer** | Đa phương thức (`T=1` vs video) | `img_temporal_dim_size = 1` (`patch_embed_img` tubelet `1` + `img/video_mod_embed`) | `backbones.py:239`, `vit.py:97–107,183` |
| **3D RoPE** | Phân chia chiều & xoay | `use_rope = True`, `uniform_power = False` → `d_dim = h_dim = w_dim = 20` (`4` chiều dư); `repeat_interleave(2)` | `modules.py:36–37,155–157` |
| **3D RoPE** | Nội suy không gian | `interpolate_rope = True`, `pretrained_grid_size = 16` → nhân `h_mask, w_mask` với `15 / 23`; `d_mask` giữ nguyên | `modules.py:166–167,227–233` |
| **Target Layer** | Lớp trích xuất & Norm | `hierarchical_layers = [2,5,8,11]`, `n_output_distillation = 1` → `out_layers_distillation = [11]`; chỉ `norms_block[3]` (`norms_block[-1]`) được train affine | `vit.py:147–153,328–340` |
| **Predictor** | Kiến trúc chưng cất | `predictor_embed_dim = 384`, `depth = 12`, `num_heads = 12`, `num_mask_tokens = 8`, `return_all_tokens = True`, `teacher_embed_dim = 1,664` (`22,874,752` tham số) | `backbones.py:251–297`, `predictor.py:69–187` |

Những thông số trên xác nhận hoàn toàn sự khớp nối với thiết kế B2: encoder không có `[CLS]` hay register tokens làm sai lệch phép spatial pooling, và lưới đầu ra của `PatchEmbed3D` sắp xếp chính xác theo thứ tự `(t, h, w)`.

#### Luồng tensor xác minh của B2 với `vjepa2_1_vit_base_384` (8 frames)
1. **Đầu vào (`raw_clip` & `masked_clip`):** `(B, 3, 8, 384, 384)`. Nhờ `x.shape[2] = 8 ≠ img_temporal_dim_size (1)`, encoder đi qua nhánh video `PatchEmbed3D` (`Conv3d` kernel/stride `(2, 16, 16)`) và cộng `video_mod_embed`.
2. **Thứ tự token sau `PatchEmbed3D`:** `self.proj(x)` cho `(B, 768, 4, 24, 24)` rồi `.flatten(2).transpose(1, 2)` tạo `(B, 2304, 768)` đúng theo thứ tự row-major `(t, h, w)` (`idx = t·576 + h·24 + w`), hoàn toàn đồng bộ với hàm `separate_positions` trong `RoPEAttention`.
3. **Đầu ra encoder chuẩn hóa:** Qua 12 block `RoPEAttention` + `norms_block[-1]` (`LayerNorm(768, eps=1e-6)`), đưa lại về lưới `(B, 4, 24, 24, 768)`.
4. **Cắt vùng mask & gộp slot của B2:** Lấy 2 lát thời gian cuối (`t ∈ {2, 3}`, ứng với 4 frame cuối `4..7`) và vùng không gian trung tâm `16 × 16` patch (`rows 4..19, cols 4..19`, pixel `[64, 320)`), sau đó `adaptive_avg_pool2d(4 × 4)` tạo **`M = 2 × 4 × 4 = 32` slots** dạng `(B, 32, 768)`.
5. **Nén PCA-128 & Predictor Ridge:** Chiếu chung sang `128` chiều (`zᵢ, cᵢ`), dự đoán tuyến tính `pᵢ = P(cᵢ)` và tính phần dư **`rᵢ = zᵢ − pᵢ`** (`8,196 bytes/clip` ở FP16 + 32 type bits).

#### Kiểm chứng Risk #9 (8 frames vs 16 frames)
- **Tính tương thích kỹ thuật tuyệt đối trên 8 frames:** Trong `vision_transformer.py` (dòng 64, 263–274), cờ `handle_nonsquare_inputs = True` cho phép `forward()` tính động `T = 8 // 2 = 4`, `H_patches = 24`, `W_patches = 24` mà **không có bất kỳ ràng buộc cứng hay assertion nào cấm `num_frames = 8`**. Trong `RoPEAttention`, trục thời gian dùng chỉ số nguyên `d_mask ∈ {0, 1, 2, 3}` (nằm trọn trong tiền tố `0..7` đã học ở pha 16 frame và `0..31` ở cooldown 64 frame), còn `interpolate_rope` chỉ co giãn hai trục không gian `(h_mask, w_mask)`. Thực tế chính bài báo V-JEPA 2.1 (Mục 3.1) đã chạy trực tiếp cấu hình `8 frames @ 384 px` trên Ego4D STA, và kiểm thử CPU trên mã nguồn chính thức cũng cho đầu ra sạch `(1, 2304, 768)`.
- **Đánh đổi thiết kế (8 vs 16 frames) cho Risk #9:**
  - **8 frames (`4 × 24 × 24 = 2,304` tokens):** Khi che 4 frame cuối (`t = 2, 3`), nhánh predictive chỉ còn `2` lát thời gian ngữ cảnh trước đó (`t = 0, 1`), nhưng chi phí self-attention giảm **`~4×`** so với 16 frames (`2,304²` vs `4,608²`).
  - **16 frames (`8 × 24 × 24 = 4,608` tokens):** Khớp đúng độ dài pre-train pha 1 (`dataset_fpcs: 16`) và cung cấp tới `6` lát ngữ cảnh (`t = 0..5`), hữu ích nếu chuyển động nền hoặc cue cần ngữ cảnh dài hơn. Nhờ 3D RoPE, B2 có thể bắt đầu ở 8 frames để tối ưu tốc độ trên CPU/GPU và mở rộng lên 16 frames ngay lập tức (không cần đổi kiến trúc) nếu Risk #9 xuất hiện (`G < 5`).

#### Phát hiện về Target Layer & Feature Normalization từ `app/vjepa_2_1/train.py`
1. **Target layer trên bản chưng cất `ViT-B/16`:** Mặc dù `VisionTransformer` khởi tạo `hierarchical_layers = [2, 5, 8, 11]` và 4 `LayerNorm` trong `norms_block`, `vjepa2_1_vit_base_384` có `n_output_distillation = 1` → `out_layers_distillation = [11]`. Do đó **chỉ `norms_block[3]` (`norms_block[-1]`) tại lớp cuối cùng `11` có tham số affine được huấn luyện** (`weight, bias` của 3 lớp `2, 5, 8` giữ nguyên mặc định `1, 0`). Vì vậy ở B2, sử dụng đầu ra mặc định `norms_block[-1](x)` của lớp cuối là lựa chọn đúng đắn và nhất quán nhất với trọng số được chưng cất.
2. **Feature Normalization ở training vs inference:** Trong `app/vjepa_2_1/train.py` (dòng 596–610), nhánh `forward_target` áp dụng `F.layer_norm(hi_k, (embed_dim,))` **không tham số** lên mỗi khối `embed_dim` của target trước khi tính `ℓ₁` loss (`normalize_predictor = False` trong `configs/train_2_1/vitb16/*.yaml`). Khi trích xuất đặc trưng đóng băng ở B2 trên GPU (Task 8), clip đầu vào cần được chuẩn hóa ImageNet (`mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)`) như `app/vjepa_2_1/transforms.py`, tính bằng `float32` (hoặc `float16 + SDPA`; tránh `float16 + eager` vì tràn số attention logits), lấy đầu ra `norms_block[-1](x)`, và áp dụng chuẩn hóa/centering PCA-128 dùng chung trên cả nhánh observed (`z`) và predictive (`c`).

## 4. Tổng hợp So sánh Backbone & Kết quả Kiểm chứng Thực thi trên CPU (Task 4)

### 4.1 Bảng so sánh tổng hợp 3 kiến trúc Backbone (ViT → V-JEPA 2 → V-JEPA 2.1)

Để tổng kết quá trình tiến hóa từ bộ mã hóa ảnh thuần túy tới bộ mã hóa không-thời gian bảo toàn cấu trúc cục bộ dày đặc cho B2, bảng dưới đây đối chiếu 3 bài báo trên 6 trục kỹ thuật then chốt.

| Trục so sánh | ViT (Dosovitskiy et al., 2020/2021) | V-JEPA 2 (Assran et al., 2025) | V-JEPA 2.1 (Mur-Labadia et al., 2026) |
| :--- | :--- | :--- | :--- |
| **Bài toán & Dữ liệu** | Phân loại ảnh 2D có giám sát (ImageNet-21k, JFT-300M) | SSL video (`VideoMix22M`, `>1M` giờ) + hậu huấn luyện robot (`62h` DROID) | SSL video + ảnh hợp nhất (`VisionMix-163M`: `LVD-142M` + `19M` YT-1B) |
| **Token hóa & Đầu vào** | Patch 2D `16×16`; chuỗi `N + 1` (có `[CLS]`) | 3D Tubelet `2×16×16`; ảnh tĩnh nhân bản thành 16 khung; không `[CLS]` | Multi-Modal `PatchEmbed3D`: `2×16×16` (video) & `1×16×16` (ảnh) + modality token |
| **Mã hóa vị trí** | 1D learnable pos-embed + nội suy bicubic 2D khi fine-tune | **3D Separable RoPE** (trục `t, h, w`; có bug lặp tần số PR #15) | **3D Separable RoPE** sửa lỗi `repeat_interleave(2)` + `interpolate_rope=True` |
| **Mục tiêu & Loss** | Cross-Entropy có giám sát trên `z_L⁰` (`[CLS]`) | Masked-only `ℓ₁` loss `‖P_ϕ − sg(E_{θ̄})‖₁` trên vùng che `M` | **Dense Predictive Loss** (`ℒ_predict + ℒ_ctx` trọng số `λ / √d_min`) + **Deep Self-Supervision** 4 tầng |
| **Chất lượng đặc trưng** | Toàn cục tốt; thiếu cấu trúc chuyển động & dense cục bộ yếu | Hiểu chuyển động mạnh (`77.3%` SSv2), nhưng dense cục bộ vỡ mảnh (`22.2` ADE20K, `0.682` NYUv2) | Cân bằng cả hai: `77.7%` SSv2, `47.9` ADE20K, `0.307` NYUv2, `7.71` Ego4D STA |
| **Vai trò trong B2** | Định nghĩa khung `ViT-Base` (`12` lớp, `768`-d, `12` heads) | Định hình cơ chế tubelet `2×16×16`, 3D RoPE, dự đoán không gian ẩn | **Backbone mục tiêu** (`vjepa2_1_vit_base_384`, `ema_encoder`, `86.8M`) cho đặc trưng `4×24×24` sắc nét |

Qua bảng đối chiếu trên, có thể thấy rõ sự chuyển dịch từ ViT (mở đường cho Transformer thị giác thuần túy) sang V-JEPA 2 (học động lực học video bằng dự đoán tiềm ẩn) và cuối cùng là V-JEPA 2.1 (giải quyết điểm mù đặc trưng cục bộ bằng dense context loss, deep self-supervision và chưng cất xuống `ViT-B/16`), cung cấp đúng điều kiện cần để B2 kiểm chứng bài toán phân bổ phần dư có ngân sách cố định (`8,196 bytes/clip`).

### 4.2 Kết quả Kiểm chứng Thông số & Thực thi `VJEPA21ViTB16Encoder` trên CPU

Để xác minh độc lập toàn bộ kiến trúc ở Mục 3.7 mà không cần tải trọng số checkpoint `.pt` về môi trường CPU, mô-đun [`src/b2_foundations/task4_vjepa21_arch.py`](https://github.com/potatips/nn/blob/Khang/src/b2_foundations/task4_vjepa21_arch.py) hiện thực hóa chính xác `VJEPA21ViTB16Encoder` và `VJEPA21PredictorSpec` theo đúng 5 tệp nguồn của `facebookresearch/vjepa2`, khởi tạo tất định (`seed = 17`, `eval()`, `torch.no_grad()`, `requires_grad = False`) và thực thi trực tiếp trong [`notebooks/task6_cpu_readiness_b2.ipynb`](https://github.com/potatips/nn/blob/Khang/notebooks/task6_cpu_readiness_b2.ipynb) (được tổng hợp kèm tại [`docs/task6_cpu_readiness_b2.md`](https://github.com/potatips/nn/blob/Khang/docs/task6_cpu_readiness_b2.md)).

Các chỉ số cấu trúc và luồng tensor đã được kiểm chứng trực tiếp trên CPU cho cấu hình mục tiêu `8 frames` lẫn đối chiếu `16 frames`:

- **Số lượng tham số đóng băng khớp tuyệt đối:** `VJEPA21ViTB16Encoder` có tổng cộng **`86,833,152`** tham số (`86.83M`, **`0`** tham số huấn luyện), còn đặc tả `VJEPA21PredictorSpec` khớp chính xác **`22,874,752`** tham số (`predictor_embed_dim = 384`, `depth = 12`, `num_heads = 12`, `num_mask_tokens = 8`, `n_output_distillation = 1`, `return_all_tokens = True`, `teacher_embed_dim = 1664`, `out_embed_dim = 1664`, `checkpoint_key = "ema_encoder"`).
- **Khả năng chạy 8 khung hình & Chuỗi Tensor Shapes (`supports_8_frames = True`):** Không có bất kỳ ràng buộc kỹ thuật hay `RoPE` assertion nào chặn `num_frames = 8`. Luồng tensor thực đo đi qua lần lượt 6 mốc: `(1, 3, 8, 384, 384)` (`raw_clip`) → `(1, 2304, 768)` (`patch_embed_3d`) → `(1, 2304, 768)` (`transformer_out`, `rope_t ∈ 0..3`) → `(1, 4, 24, 24, 768)` (`grid_4d`) → `(1, 2, 16, 16, 768)` (`mask_slice_crop` ở 2 lát cuối `t ∈ {2, 3}`, vùng trung tâm `rows 4..19, cols 4..19`) → **`(1, 32, 768)`** (`pooled_masked_slots` qua `adaptive_avg_pool2d(4 × 4)`).
- **Đối chiếu tốc độ CPU (8 frames vs 16 frames):** Trong notebook CPU readiness đã chạy in-place, cấu hình `8 frames` hoàn tất suy luận trong **`6,703.33 ms`** (`6.70 s`), trong khi cấu hình `16 frames` (`(1, 3, 16, 384, 384) → (1, 4608, 768) → (1, 8, 24, 24, 768) → (1, 32, 768)`, `rope_t ∈ 0..7`) tiêu tốn **`17,710.80 ms`** (`17.71 s`, chậm hơn `~2.64×` do độ dài chuỗi gấp đôi).
- **Kiểm thử tự động (`pytest`):** Tệp [`tests/test_task4_vjepa21_arch.py`](https://github.com/potatips/nn/blob/Khang/tests/test_task4_vjepa21_arch.py) đạt `3/3 PASSED` (trong tổng `19/19 PASSED` trên toàn repo, xác minh cả chế độ ảnh tĩnh 1 frame `patch_embed_img` xuất `(1, 576, 768)` lẫn kiểm tra exact cue-flip trên feature map của `VJEPA21ViTB16Encoder`).

Bảng dưới đây thống kê chuẩn `ℓ₂` trước và sau lớp chuẩn hóa cuối `norms_block[-1]` trên từng tubelet slice `t = 0..3` của clip 8 khung hình thử nghiệm.

| Slice `t` | Khung hình | Vùng mask (4 frame cuối) | Post-LN `‖z‖₂` (`norms_block[-1]`) | Pre-LN `‖h‖₂` (block 11) | Channel Mean / Std |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `frames 0..1` | `False` | `27.7128 ± 0.0000` (`= √768`) | `25.1853 ± 4.1398` | `+0.000000` / `1.0000` |
| `1` | `frames 2..3` | `False` | `27.7128 ± 0.0000` (`= √768`) | `24.8178 ± 4.1354` | `+0.000000` / `1.0000` |
| `2` | `frames 4..5` | `True` | `27.7128 ± 0.0000` (`= √768`) | `24.6035 ± 4.2538` | `+0.000000` / `1.0000` |
| `3` | `frames 6..7` | `True` | `27.7128 ± 0.0000` (`= √768`) | `24.4266 ± 4.3196` | `+0.000000` / `1.0000` |

Nhờ lớp `LayerNorm(768, eps=1e-6)` không đổi thang biên độ, chuẩn hậu chuẩn hóa `‖z‖₂` ổn định chính xác tại `√768 ≈ 27.7128` trên mọi token, còn chuẩn tiền chuẩn hóa `‖h‖₂` giữ độ phân tán giàu thông tin (`std ≈ 4.14–4.32`) phản ánh khác biệt cục bộ giữa vùng nền, vật gây nhiễu và marker mục tiêu. Hình minh họa dưới đây trực quan hóa toàn bộ 4 lát tubelet đầu vào cùng bản đồ chuẩn `ℓ₂` tiền chuẩn hóa và phép chiếu PCA-3 RGB hậu chuẩn hóa.

![Bản đồ đặc trưng V-JEPA 2.1 ViT-B/16 trên clip 8 khung hình 384×384](../outputs/figures/task4_vjepa21_feature_map_8f.png)

Quan sát bản đồ đặc trưng cho thấy tại `t = 2` và `t = 3` (hai lát thời gian thuộc nửa bị che `[64, 320)`), cả marker tín hiệu lẫn các distractor chuyển động bên trong vùng mask đều được bảo toàn sắc nét theo đúng tọa độ lưới `24 × 24`, xác nhận `vjepa2_1_vit_base_384` phù hợp trực tiếp cho bước cắt vùng trung tâm và gộp `4 × 4` xuống `M = 32` slots ở Task 8 trên GPU.

## 5. Hệ quy chiếu B2 cho Đối chiếu Closest Work (Task 5)

Để đặt 4 công trình vào cùng một mặt phẳng so sánh kỹ thuật, toàn bộ phân tích được neo theo kiến trúc chuẩn và bộ giả thuyết của **B2 (Budgeted Predictive-Complement Representation)** trong bài toán *observed video understanding* dưới ngân sách biểu diễn cố định:

- **Backbone & Trích xuất hai nhánh:** Clip đầu vào 8 frame kích thước `3 × 8 × 384 × 384` đi qua **frozen V-JEPA 2.1 ViT-B/16** (`patch = 16`, `tubelet = 2`, `D = 768`) tạo lưới `4 × 24 × 24 = 2,304` token. Nhánh quan sát (*Observed*) giữ nguyên clip để trích đặc trưng sau lớp gộp `4 × 4` trên 2 lát thời gian cuối (`M = 32` slots); nhánh dự đoán (*Predictive*) che vùng trung tâm `16 × 16` patches ở 4 frame cuối bằng giá trị trung bình ngoài mask để trích ngữ cảnh `c`. Cả hai đi qua một **PCA-128 đóng băng dùng chung** và bộ hồi quy **Ridge đóng băng** `P(c) = p`, thu được phần dư trong cùng cơ sở 128 chiều: `rᵢ = zᵢ − pᵢ`.
- **Ngân sách biểu diễn cố định (Representation Budget):** Mỗi clip chỉ được phép truyền tải tối đa **`M = 32` slots × `128` chiều FP16 + `32` type bits = `8,196 bytes/clip`**, với số lượng slot được phép hoán đổi từ dự đoán `pᵢ` sang phần dư `rᵢ` tối đa là **`K = 8` slots** (tỷ lệ hoán đổi `≤ 25%` số slot).
- **Cơ chế phân bổ có giám sát & Kiến trúc giải mã:** `SlotAllocator` là một MLP chia sẻ (`272 → 128 → 1`, `35,105` tham số huấn luyện) nhận đầu vào `[pᵢ (128), rᵢ (128), e_q (16)]` để dự đoán mức giảm mất mát hoán đổi từng slot theo từng truy vấn `q`. Mô hình giải mã `B2TaskDecoder` là Transformer 2 tầng (`d_model = 128`, `4` heads, `FFN = 256`, `269,697` tham số) nhận `[query_token; 32 slots]` để dự đoán nhãn nhị phân.
- **Tín hiệu giám sát đặc thù (`Paired Swap Supervision`):** Thay vì chỉ học cuối-tới-cuối qua BCE, `SlotAllocator` được huấn luyện bằng Huber loss trên mục tiêu hoán đổi ghép cặp từ các reference decoder chéo fold (`D_ref` fit độc lập theo `scene_id`):
  `Δᵢ = BCE(D_ref(S₋ᵢ, pᵢ, q), y) − BCE(D_ref(S₋ᵢ, rᵢ, q), y)`
- **Thiết kế thực nghiệm & Đối chứng quyết định:** Thiết kế giai thừa `2 × 2` (**Predictability High/Low × Utility High/Low**), kiểm chứng cùng ngân sách với nhóm đối chứng mạnh nhất (`Task-only residual selector`, `Learned raw replacement`, `Learned bottleneck`, `Residual-norm Top-K`), kèm **Payload Audit** (`Bitmap-only`, `Permuted residual`, `Exact-K`) và Paired Scene-Level Bootstrap qua 2 seed xác nhận (`17` và `43`).

## 6. Phân tích Chi tiết 4 Closest Works (2026)

### 6.1 Braco (NeurIPS 2026 Spotlight) — *Phụ trách: Thanh Toàn*

#### 6.1.1 Thông tin chung
- **Tên bài báo:** Beyond Selection: Token Parameterization for Extreme Visual Token Compression
- **Tác giả:** Rui Zhong, Yu Li, Zheyu Yan, Cheng Zhuo (Zhejiang University)
- **Năm & Hội nghị:** 2026 · **NeurIPS 2026 (Spotlight)**
- **Thành viên phụ trách:** **Thanh Toàn**
- **Liên kết tài liệu:** [Beyond Selection: Token Parameterization for Extreme Visual Token Compression (arXiv:2609.35232)](https://arxiv.org/abs/2609.35232) · [Toàn văn HTML (arXiv:2609.35232v2)](https://arxiv.org/html/2609.35232v2) · [Mã nguồn chính thức zrrraa/Braco (GitHub)](https://github.com/zrrraa/Braco) · [Trang dự án Braco](https://zrrraa.github.io/Braco/)

#### 6.1.2 Đầu vào (Input)
- Chuỗi token ảnh không gian thu được từ bộ mã hóa thị giác đóng băng (trong cấu hình chính là CLIP ViT-L/14-336 lấy từ tầng `-2` của LLaVA-1.5-7B): `X = f_vis(I) ∈ ℝ^(L × D_v)` với lưới `L = N² = 24 × 24 = 576` tokens (hoặc lưới độ phân giải cao tới `2,880` tokens trên Vicuna-7B và `729 / 1,024 / 3,645` tokens trên Qwen2.5-3B). Nếu chuỗi chứa token `[CLS]` (`1 + N²`), mô-đun `BracoCompressor._as_square_grid` tự tách bỏ `[CLS]` trước khi tái cấu trúc lưới vuông `N × N`.
- Ngân sách token nén đầu ra cố định `K` tách theo cặp `(C, S)` sao cho `K = K_b + K_r = C² + S` (trong thực nghiệm chính: `K ∈ {4, 9, 16, 25}` tương ứng `(1, 3)`, `(2, 5)`, `(3, 7)`, `(4, 9)`).

#### 6.1.3 Đầu ra (Output)
- Giao diện token thị giác nén nhỏ gọn cố định `Z = [Z_b; Z_r] ∈ ℝ^(K × D_v)` gồm `C²` token khung biến đổi tần số thấp và `S` token phần dư không gian, được chuẩn hóa và chiếu qua projector đa phương thức vào không gian nhúng của LLM (Vicuna-7B hoặc Qwen2.5-3B) để phục vụ suy luận VLM.
- Toàn bộ giao diện đầu ra hoàn toàn **độc lập với câu lệnh văn bản (prompt-independent)**.

#### 6.1.4 Kiến trúc & Cơ chế cốt lõi
Braco đặt lại bài toán nén token cực hạn (`23×–182×`) dưới góc nhìn **tham số hóa token (token parameterization)** thay vì cắt tỉa thuần túy. Một bộ mã hóa tuyến tính hóa tổng quát được biểu diễn dưới dạng `Z = A · P_𝒮 · U_B · X`, trong đó `(B, 𝒮)` quy định không gian con giữ lại (**compressibility**) và ma trận trực giao `A ∈ ℝ^(K × K)` tái tổ chức tọa độ bên trong cùng không gian con đó (**learnability**):

- **Hai hàm mục tiêu lý thuyết (Section 3.2):**
  - *Hàm nén được (Compressibility):* `𝒞(B; 𝒮) = λ · ℰ(B; 𝒮) + (1 − λ) · ℛ(B; 𝒮)`, kết hợp tỷ lệ năng lượng bảo toàn `ℰ(B; 𝒮) = tr(P_𝒮 U_B M U_Bᵀ P_𝒮ᵀ) / tr(M)` (với `M = 𝔼[Xᵢ Xᵢᵀ]`) và độ đọc tuyến tính theo hướng tác vụ `ℛ(B; 𝒮) = 𝔼‖𝚷_{B,𝒮} W⋆‖_M² / 𝔼‖W⋆‖_M²`.
  - *Hàm dễ học (Learnability):* `ℒ_learn(A; K) = (1 / K²) · ℒ_st(A) + β · ℒ_geo(A)`, trong đó `ℒ_st(A) = ‖OffDiag(G(A))‖_F² + γ · ‖diag(G(A)) − (tr(Ḡ) / K)·1‖₂²` điều kiện hóa ma trận Gram `G(A) = A Ḡ Aᵀ` và `ℒ_geo(A) = (1 / 2K)·‖A − A₀‖_F²` giữ tính tương thích hình học.
- **Bộ mã hóa 4 bước triển khai trong [`src/braco/compressor.py`](https://github.com/zrrraa/Braco/blob/master/src/braco/compressor.py):**
  1. *Biến đổi cơ sở & Cắt cụt có cấu trúc:* Dùng phép biến đổi Cosine rời rạc 2D trực chuẩn (`B = D_N`) vì DCT tập trung năng lượng tốt hơn Spatial, Haar và RandOrtho (ở `K = 32`, DCT/Haar giữ `≈ 0.51` năng lượng so với `≈ 0.04` của Spatial). Cắt giữ đúng khối tần số thấp `C × C` (`K_b = C²`).
  2. *Nhúng tọa độ cơ sở (Polar Fourier PE):* Vì hệ số DCT mất định danh không gian cục bộ, Braco cộng thêm vector nhúng độc lập đầu vào theo tọa độ cực chuẩn hóa `(r, θ)` của điểm `(u, v)` qua `8` dải tần số nhị phân (`32` chiều sin/cos bán kính và góc), chiếu tuyến tính không bias và nhân với tham số `polar_scale` (`0.1`).
  3. *Tổ chức tọa độ phụ thuộc ngân sách:* So sánh trực tiếp token hệ số (`coefficients` / `vanilla`) với biến đổi ngược IDCT kích thước `C × C` (`idct`). Trong thí nghiệm tối ưu hóa, khi `K_b = 4` chỉ `vanilla` đạt ngưỡng cross-entropy `< 2.50`, còn tại `K_b = 16` và `K_b = 64` thì `idct` hội tụ nhanh hơn `18%` và `60%`; ở thiết lập mặc định của mã nguồn cho nén cực hạn (`4..25` tokens), hệ thống dùng `--pe true --idct false`.
  4. *Nhánh phần dư không gian thưa (Spatial Residual Branch):* Tác giả chứng minh cận trên năng lượng giữ lại cho tín hiệu thưa `s`-sparse dưới biến đổi kết hợp `U` có coherence `μ`: `max_{|Ω|=m} ‖(U r)_Ω‖₂² ≤ (m · μ² · s / L) · ‖r‖₂²`. Khi `m · μ² · s ≪ L`, việc cắt thông thấp DCT sẽ làm mờ các chi tiết cục bộ hiếm. Do đó, Braco chạy song song một bộ chấm điểm kiểu TokenLearner (`LayerNorm → Linear → GELU → Linear`) cộng thêm prior năng lượng gradient không gian cục bộ (`_spatial_gradient_energy`), chia cho nhiệt độ `τ` (`0.8` khi suy luận; lịch cosine `2.0 → 1.2 → 0.8` khi huấn luyện) và áp dụng **sparsemax** để tạo `S` trọng số tổng hợp `z_r^(s) = (w^(s))ᵀ X`, chuẩn hóa qua `LayerNorm` và nhân `residual_scale` trước khi ghép `[Z_b; Z_r]`.
- **Số liệu thực nghiệm & Tỷ lệ nén đã kiểm chứng (LLaVA-1.5-7B, Table 1, Table 2 & Section 4.3):**
  - Tại `K = 25` (`23×`, `c4s9`): đạt **`95.2%`** độ chính xác chuẩn hóa theo Vanilla 576-token (`GQA = 58.1`, `MMB-EN = 65.4`, `MME = 1705`, `POPE = 82.6`, `SQA = 70.0`, `TextVQA = 52.3`, `MMVet = 30.4`), giảm prefill FLOPs từ `8.67T` xuống `1.37T` (`−84.2%`), latency `41.03 ms` so với `67.25 ms`.
  - Tại `K = 16` (`36×`, `c3s7`): đạt **`94.0%`** Acc (`1.25T` FLOPs, `40.59 ms` — nhanh hơn `~36%` so với QueCC `63.22 ms`); chi phí riêng của mô-đun nén pre-projector chỉ là `1.073 ms`, `1.389 GFLOPs`, `8.731 MB` (**nhanh hơn `16.6×`** về latency và **ít hơn `78.8×`** về FLOPs so với QueCC `17.864 ms` / `109.504 GFLOPs`).
  - Tại `K = 9` (`64×`, `c2s5`): đạt **`93.2%`** Acc (`1.15T` FLOPs, `−86.7%`, `40.22 ms`). Ablation tại `K = 9` khẳng định cấu trúc lai `c2s5` (`93.2%`) vượt trội thuần khung `c3s0` (`89.8%`) và thuần phần dư `c0s9` (`92.0%`).
  - Tại `K = 4` (`144×`, `c1s3`): đạt **`91.2%`** Acc (`1.09T` FLOPs, `40.97 ms`), bám sát QueCC (`91.4%` ở `64.17 ms`).
  - Khả năng mở rộng ảnh lớn: giữ **`98.1%`** Acc tại `2,880` token đầu vào trên Vicuna-7B (`40.57T → 3.45T` FLOPs, `261.08 ms → 44.36 ms`) và **`90.8%`** Acc tại tỷ lệ nén **`182×`** (`3,645` token đầu vào) trên Qwen2.5-3B, vượt xa mức `68.9%` của baseline tương đương.

#### 6.1.5 Điểm mạnh (Strengths)
- Khung lý thuyết chặt chẽ khi tách biệt rõ hai trục *compressibility* (không gian con) và *learnability* (tổ chức tọa độ).
- Bộ nén cực nhẹ (`1.389 GFLOPs`, `1.073 ms` ở 16 tokens), không dùng cross-attention nặng nề bên trong compressor và hoàn toàn độc lập với prompt đầu vào.
- Kết hợp hợp lý giữa nền DCT toàn cục (low-pass) và nhánh phần dư không gian thưa dùng sparsemax để bù đắp chi tiết cục bộ bị cắt bỏ.

#### 6.1.6 Điểm yếu / Hạn chế (Weaknesses)
- **Đòi hỏi huấn luyện lại VLM theo từng ngân sách `K`:** Phải chạy đủ 2 giai đoạn training (`LLaVA-558K` alignment + `LLaVA-665K` instruction tuning cả projector và LLM) cho mỗi cấu hình `(C, S)` riêng biệt; không áp dụng trực tiếp trên chuỗi biểu diễn đóng băng.
- **Thiết kế cho ảnh tĩnh 2D và mù truy vấn:** Lưới 2D-DCT chỉ xử lý ảnh đơn, không mô hình hóa cấu trúc thời gian video hay ranh giới dự đoán/quan sát (`p` vs `z`). Nhánh `residual_scorer` cộng thêm prior gradient không gian cục bộ (`_spatial_gradient_energy`), nên khi gặp video có chuyển động nền tương phản cao vô ích cho tác vụ (distractors), bộ gộp không có cơ chế phân biệt được tín hiệu quyết định theo truy vấn `q`.
- **Không kiểm chứng rò rỉ vị trí/loại slot:** Các token phần dư là tổ hợp lồi tổng hợp từ toàn bộ lưới nên không có bài toán phân bổ slot rời rạc hay kiểm toán kênh phụ bitmap.

#### 6.1.7 So sánh trực tiếp với B2 & Bảo vệ Novelty
Điểm giao thoa bề mặt dễ gây hiểu lầm nhất với reviewer là cả **Braco** và **B2** đều phối hợp **nhánh nền nén thấp tần/dự đoán** với **một số lượng giới hạn các residual tokens**. Tuy nhiên, bản chất kỹ thuật của hai hướng hoàn toàn khác nhau:
- Braco nén 576 token ảnh VLM xuống `4–25` token liên tục nhờ 2D-DCT + TokenLearner pooling phụ thuộc đầu cuối vào loss sinh văn bản của LLM, không dùng thông tin câu hỏi khi chọn phần dư.
- **B2** vận hành trên không gian đặc trưng đóng băng của **V-JEPA 2.1 ViT-B/16** (`PCA-128`), định nghĩa phần dư rõ ràng là **phần bù dự đoán `rᵢ = zᵢ − pᵢ`** trên cùng cơ sở trực giao 128 chiều, và phân bổ slot chọn lọc theo **từng truy vấn `q`** dưới ngân sách byte chặt `8,196 bytes/clip`.
- Quan trọng hơn, B2 không dừng ở việc học bộ chọn đầu cuối (như nhánh residual scorer của Braco), mà chứng minh giá trị độc lập của **giám sát hoán đổi ghép cặp `Δᵢ`** thông qua các đối chứng bắt buộc `Task-only residual selector` và `Learned bottleneck` ở cùng ngân sách.

### 6.2 PAT-VCM (arXiv 2026) — *Phụ trách: Minh Tuấn*

#### 6.2.1 Thông tin chung
- **Tên bài báo:** PAT-VCM: Plug-and-Play Auxiliary Tokens for Video Coding for Machines
- **Tác giả:** Wei Jiang, Wei Wang
- **Năm & Xuất bản:** Tháng 4/2026 · arXiv Preprint (`v1`: 14/04/2026, `v2`: 30/04/2026; 22 trang, 4 hình, 23 bảng)
- **Thành viên phụ trách:** **Minh Tuấn**
- **Liên kết tài liệu:** [PAT-VCM: Plug-and-Play Auxiliary Tokens for Video Coding for Machines (arXiv:2604.13294)](https://arxiv.org/abs/2604.13294) · [Bản tổng hợp kỹ thuật PAT-VCM (Moonlight Literature Review)](https://www.themoonlight.io/en/review/pat-vcm-plug-and-play-auxiliary-tokens-for-video-coding-for-machines)

#### 6.2.2 Đầu vào (Input)
- Video gốc đầu vào `x ∈ ℝ^(B × c × T × H × W)` tại phía mã hóa (encoder-side).
- Luồng bit cơ sở dùng chung `z₀ = Q(E(x))` và video tái tạo thô dùng chung `x̂₀ = D(z₀)` xuất ra từ một codec nền đóng băng (trong thực nghiệm dùng tokenizer **Cosmos DV4×8×8** với bitrate nền `0.0808 bpp`).

#### 6.2.3 Đầu ra (Output)
- Các luồng token phụ trợ nhẹ, gắn thêm linh hoạt (*plug-and-play auxiliary stream* `a_t`) tùy theo từng tác vụ máy `t` ở phía nhận, dùng để:
  1. Cộng phần dư không gian pixel `r_t = G_t(a_t, x̂₀)` tạo video tinh chỉnh `x̂_t = x̂₀ + r_t` trước khi đưa vào mô hình downstream đóng băng `y_t = f_t(x̂_t)`; hoặc
  2. Truyền mã điều khiển/prompt hoặc mã ngữ nghĩa siêu gọn trực tiếp vào đầu suy luận của mô hình đích (phát hiện vật thể, phân đoạn, ước lượng độ sâu, nhận diện ngữ nghĩa, ước lượng tư thế, pháp tuyến bề mặt).

#### 6.2.4 Kiến trúc & Cơ chế cốt lõi
PAT-VCM giải quyết nhược điểm của Video Coding for Machines (VCM) truyền thống vốn gắn chặt toàn bộ bộ mã hóa vào một tác vụ hoặc một mô hình cố định:
- **Codec nền chia sẻ đóng băng (Shared Baseline Codec):** Chuỗi `E → Q → D` được huấn luyện trước bằng hàm mục tiêu rate-distortion chuẩn `ℒ_base = ℒ_recon + β · ℒ_rate + λ · ℒ_quant` rồi **đóng băng hoàn toàn**, cung cấp bản tái tạo thô `x̂₀` chung cho mọi tác vụ.
- **Ba hình thức Auxiliary Tokens gắn thêm theo tác vụ (`a_t`):**
  1. *Visual Residual Tokens:* Bộ mã hóa phụ (`256` kênh ẩn) lượng tử hóa qua **Finite Scalar Quantizer (FSQ)** với các mức `[8, 8, 8, 8]`; ở đầu thu, bộ giải mã tinh chỉnh `G_t` (`128` kênh ẩn) sinh phần dư pixel `r_t = G_t(a_t, x̂₀)` để tái tạo video tinh chỉnh `x̂_t = x̂₀ + r_t`. Hệ thống thiết kế một nhánh phụ chia sẻ hướng phát hiện vật thể (`Det-Aux`) làm tinh chỉnh bậc 1 tái sử dụng được, rồi gắn thêm nhánh chuyên biệt (`Seg-Aux` cho phân đoạn, `Depth-Aux` huấn luyện với scale-invariant log-depth loss cho độ sâu, `CLIP-Aux` cho nhận diện).
  2. *Prompt / Control Tokens:* Không sửa pixel mà truyền mã rời rạc điều khiển cách truy vấn mô hình đích đóng băng (ví dụ codebook `32` điểm gợi ý = **`5 bits/ROI`** để dẫn hướng cho bộ phân đoạn SAM, giúp chất lượng phân đoạn trên video nén thậm chí vượt cả đầu vào chưa nén dưới cùng SAM đóng băng).
  3. *Semantic Tokens:* Encoder tính sẵn kết quả ngữ nghĩa ở mức tác vụ trên ảnh gốc và truyền trực tiếp dưới dạng bit cực gọn (ví dụ **`7 bits/ROI`** cho nhãn lớp trong 80 lớp recognition đạt `100%` đồng thuận lớp; hoặc **`102 bits/người`** cho các khớp xương lượng tử hóa trong ước lượng tư thế, giảm **`78%`** sai số điểm khớp trung bình).
- **Thông số thực nghiệm về Bitrate & Độ trễ:**
  - Bộ giải mã nền Cosmos DV4×8×8 tiêu tốn `773.7 ms/clip` ở mức `0.0808 bpp`.
  - Gắn thêm nhánh chung `Det-Aux` tăng độ trễ thêm `328.2 ms`, và mỗi nhánh visual chuyên biệt cộng thêm khoảng `85 ms/clip`, đưa tổng bitrate lên khoảng `0.1941 bpp` (Cosmos + Det-Aux + 1 nhánh tác vụ thị giác). Ngược lại, prompt/semantic tokens chỉ tốn vài bit trên mỗi ROI nên gần như không ảnh hưởng bitrate tổng.
  - Hạn chế thực nghiệm được chính bài báo ghi nhận: trên tác vụ **Surface Normals**, thiết kế phần dư theo ROI chỉ cải thiện rất ít do mục tiêu dựa trên đạo hàm không gian rất nhạy với sự liên tục biên giữa vùng trong và ngoài ROI.

#### 6.2.5 Điểm mạnh (Strengths)
- Kiến trúc mô-đun *plug-and-play*: giữ nguyên cả codec nền đóng băng lẫn các mô hình downstream đóng băng `f_t`, dễ dàng mở rộng thêm tác vụ mới mà không phải huấn luyện lại toàn bộ codec.
- Phân loại rõ ràng ba kênh thông tin phụ (pixel residual, prompt/control, semantic tokens), chứng minh rằng ở nhiều bài toán (nhận diện, pose, điều khiển SAM), việc truyền thông tin điều khiển/ngữ nghĩa siêu gọn hiệu quả hơn hẳn việc cố tái tạo lại pixel.

#### 6.2.6 Điểm yếu / Hạn chế (Weaknesses)
- **Tái tạo lại không gian pixel nặng nề:** Nhánh chính (Visual Residual Tokens) vẫn phải giải mã video thô `x̂₀` qua Cosmos (`773.7 ms`) và decoder tinh chỉnh `r_t` (`+328.2 ms` và `+85 ms`) để xuất ra pixel `x̂_t` cho mô hình đích, hoàn toàn không làm việc trực tiếp trong không gian latent/representation nén như V-JEPA hay B2.
- **Độ hạt thô theo cấp nhánh tác vụ, không phân bổ theo slot từng clip:** Mỗi tác vụ `t` phải huấn luyện một bộ mã hóa/giải mã phụ riêng (`Seg-Aux`, `Depth-Aux`, `CLIP-Aux`), chứ không học một hàm phân bổ duy nhất biết tự chọn những **slot không-thời gian nào** trong cùng một stream đóng băng cần lấy phần dư theo từng clip và từng câu hỏi `q`.
- **Không kiểm soát ngân sách biểu diễn thống nhất & thiếu đối chứng distractor:** Không giải bài toán hoán đổi có ngân sách slot cố định, không đối chứng trường hợp phần dư có biên độ lớn nhưng vô ích cho tác vụ (distractors), và chưa có kết quả kiểm chứng dạng `Task-only selector` hay `Payload audit`.
- **Trạng thái công bố:** Hiện vẫn là preprint trên arXiv (chưa qua bình duyệt hội nghị top-tier), và kém hiệu quả trên tác vụ nhạy đạo hàm không gian như Surface Normals.

#### 6.2.7 So sánh trực tiếp với B2 & Bảo vệ Novelty
Trong số 4 công trình, **PAT-VCM** có khung thuật ngữ gần B2 nhất ở bề mặt vì cùng dùng khái niệm *"biểu diễn nền dùng chung + token phần dư phụ trợ theo tác vụ (task-aware auxiliary/residual tokens)"*. Tuy nhiên, B2 có 4 điểm khác biệt căn bản bảo vệ vững chắc tính mới:
1. **Không gian biểu diễn vs Không gian giải mã pixel:** PAT-VCM nén/giải mã video về **pixel** qua Cosmos + FSQ (`~0.1941 bpp`, tốn `> 1,180 ms/clip` giải mã) để cấp cho detector/segmentor; B2 giữ nguyên không gian đặc trưng **V-JEPA 2.1 PCA-128** và đặt một ngân sách biểu diễn chuẩn hóa cực nhỏ **`8,196 bytes/clip`** (`M = 32` slots × `128` FP16 + `32` type bits).
2. **Một Slot Allocator điều kiện hóa truy vấn vs Từng nhánh codec riêng theo tác vụ:** PAT-VCM phải gắn/train từng nhánh `G_t` cho từng tác vụ; B2 sử dụng **một MLP duy nhất (`272 → 128 → 1`)** nhận embedding truy vấn `e_q` để chọn tối đa `K = 8` slots cần hoán đổi `pᵢ → rᵢ = zᵢ − pᵢ` ngay trên từng clip.
3. **Tín hiệu giám sát can thiệp từng slot (`Δᵢ`):** PAT-VCM train `G_t` theo loss tổng thể của tác vụ trên toàn ROI; B2 tính trực tiếp lợi ích nhân quả khi hoán đổi từng slot đơn lẻ `Δᵢ = BCE(D_ref(S₋ᵢ, pᵢ, q), y) − BCE(D_ref(S₋ᵢ, rᵢ, q), y)`.
4. **Hệ thống đối chứng khóa chặt mọi phản biện trùng lặp:** Để trả lời câu hỏi *"liệu học chọn/chiếu phần dư từ `[p, z]` theo task BCE như một auxiliary stream đơn giản có ngang B2 không?"*, B2 chạy trực tiếp 3 đối chứng: `Task-only residual selector`, `Learned bottleneck` (chiếu `[p, z]` ra `M` token theo BCE), và `Payload audit` (`Bitmap-only`, `Permuted residual`, `Exact-K`).

### 6.3 ApET (CVPR 2026) — *Phụ trách: Hoàng Khang*

#### 6.3.1 Thông tin chung
- **Tên bài báo:** ApET: Approximation-Error Guided Token Compression for Efficient VLMs
- **Tác giả:** Qiankun Ma, Ziyao Zhang, Haofei Wang, Jie Chen, Zhen Song, Hairong Zheng (Shenzhen Institutes of Advanced Technology CAS, Peng Cheng Laboratory, UCAS, Harbin Institute of Technology, Peking University)
- **Năm & Hội nghị:** 2026 · **CVPR 2026**
- **Thành viên phụ trách:** **Hoàng Khang**
- **Liên kết tài liệu:** [ApET: Approximation-Error Guided Token Compression for Efficient VLMs (arXiv:2602.19870)](https://arxiv.org/abs/2602.19870) · [Toàn văn HTML (arXiv:2602.19870v1)](https://arxiv.org/html/2602.19870v1) · [CVPR 2026 OpenAccess PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Ma_ApET_Approximation-Error_Guided_Token_Compression_for_Efficient_VLMs_CVPR_2026_paper.pdf) · [Mã nguồn chính thức MaQianKun0/ApET (GitHub)](https://github.com/MaQianKun0/ApET)

#### 6.3.2 Đầu vào (Input)
- Tập `N` visual tokens `V = {v₁, …, v_N}` lấy ngay sau vision encoder hoặc tại một tầng trung gian của LLM (ví dụ tầng `16` trên LLaVA-1.5/LLaVA-NeXT, tầng `14` trên Qwen2.5-VL). Cụ thể trong thí nghiệm: `576` tokens trên LLaVA-1.5-7B, `2,880` tokens trên LLaVA-NeXT-7B, `256–2,048` tokens độ phân giải động trên Qwen2.5-VL-7B, và `8 frames × 256 = 2,048` tokens trên Video-LLaVA-7B.
- Phương pháp hoàn toàn **không sử dụng trọng số attention** (`[CLS]` attention hay text-vision cross-attention) và không phụ thuộc câu hỏi văn bản đầu vào.

#### 6.3.3 Đầu ra (Output)
- Tập con token thị giác đã nén có kích thước mục tiêu nhỏ hơn nhiều (`192 / 128 / 64` tokens trên LLaVA-1.5; `640 / 320 / 160` tokens trên LLaVA-NeXT; `20% / 10%` tokens trên Qwen2.5-VL; `256` tokens = `32` tokens/frame trên Video-LLaVA), bao gồm `M` base tokens được giữ nguyên cùng nhóm token có sai số xấp xỉ cao nhất đã gộp thêm thông tin từ các token bị loại qua phép trung bình theo độ tương đồng cosine.

#### 6.3.4 Kiến trúc & Cơ chế cốt lõi
ApET tiếp cận bài toán đánh giá độ quan trọng của visual token từ góc nhìn **lý thuyết thông tin (information-theoretic)** để vừa loại bỏ thiên lệch vị trí (*positional bias* — token ảnh nằm gần cuối chuỗi văn bản thường nhận attention cao giả tạo trong LLM), vừa **tương thích hoàn toàn với FlashAttention**:
- **Cơ sở lý thuyết (Section 3.2):** Mục tiêu tìm tập con `S ⊆ V` tối đa hóa thông tin tương hỗ `I(V; S) = H(V) − H(V | S)`, tức tối thiểu hóa entropy có điều kiện `H(V | S)`. Áp dụng định lý cận dưới sai số tái tạo MSE tối thiểu `ξ`:
  `(1 / 2πe) · exp(2 · H(V | S) / d) ≤ ξ`
  Từ đó suy ra: một token `v` có sai số tái tạo từ tập cơ sở nhỏ thì độ bất định còn lại thấp (mang ít thông tin mới); ngược lại, **sai số tái tạo càng lớn thì token càng chứa nhiều thông tin đặc thù không thể suy diễn từ phần còn lại**.
- **Quy trình 3 bước không cần huấn luyện (Training-Free), xác minh trực tiếp từ mã nguồn [`llava/model/llava_arch.py`](https://github.com/MaQianKun0/ApET/blob/main/llava/model/llava_arch.py) và [`video-llava/videollava/model/llava_arch.py`](https://github.com/MaQianKun0/ApET/blob/main/video-llava/videollava/model/llava_arch.py):**
  1. *Chọn tập cơ sở `B` (`M = 10` tokens):* Thử 3 cách lấy mẫu (`Random`, `DPC` Density Peak Clustering, `FPS` Farthest Point Sampling) và chọn **FPS** làm mặc định do cân bằng tốt độ chính xác và chi phí tính toán.
  2. *Tính sai số xấp xỉ tuyến tính (`V ≈ B A`):* Giải hệ phương trình bình phương tối thiểu có chính quy hóa nhỏ trực tiếp trên đặc trưng `float32`:
     `G = B · Bᵀ + 10⁻⁵ · I` (kích thước `M × M`), rồi giải `G · A = B · Vᵀ` bằng `torch.linalg.solve`, tính lại đặc trưng xấp xỉ `V̂ = Aᵀ · B`, và gán điểm quan trọng bằng chuẩn `ℓ₂`:
     `ξ = Δv = ‖v − v'‖₂`
  3. *Xếp hạng & Gộp token (`Token Merging`):* Giữ lại `M` base tokens + các token có `‖v − v'‖₂` lớn nhất (qua `torch.topk`); mỗi token có sai số nhỏ bị loại được gán về token giữ lại có **cosine similarity lớn nhất** rồi thực hiện gộp trung bình (`average merging`).
- **Kết quả thực nghiệm & Tốc độ đã kiểm chứng:**
  - *Ảnh (LLaVA-1.5-7B, Table 1 & Table 7):* Giữ `64` tokens (giảm **`88.9%`**) đạt **`95.2%`** hiệu năng gốc trên 9 benchmark (vượt VisionZip `92.7%` tới `+2.5%`); tổng thời gian suy luận trên A100 (POPE) tăng tốc `1.46×` (`14:47 → 10:08`), prefill nhanh hơn `1.38×` (`86.9 ms → 62.8 ms`, `8.82 → 2.09 TFLOPs`).
  - *Ảnh độ phân giải cao (LLaVA-NeXT-7B, Table 2):* Giữ `640 / 320 / 160` tokens (từ `2,880`, giảm tới `94.4%`) đạt lần lượt `97.6%`, `94.2%`, `90.1%`.
  - *Kiến trúc không hỗ trợ xuất attention (Qwen2.5-VL-7B, Table 3 & Table 7):* Vì FlashAttention trên Qwen2.5-VL không trả về attention map, các phương pháp cũ phải tính lại attention gây chậm, trong khi ApET giữ nguyên FlashAttention đạt `96.3%` (giữ `20%`) và `92.1%` (giữ `10%`), tăng tốc `1.30×` tổng thời gian (`34:14 → 26:18`) và `1.51×` prefill (`158.5 ms → 104.7 ms`).
  - *Video (Video-LLaVA-7B, Table 4):* Nén từ `2,048` (`8 frames × 256`) xuống `256` tokens (`32 tokens/frame`, giảm **`87.5%`**), ApET đạt trung bình **`100.7%` accuracy / `100.4%` score** so với mô hình không nén (TGIF `47.6` vs `46.9`, MSVD `70.4` vs `69.8`, MSRVTT `56.9` vs `57.1`), vượt VisionZip (`94.4%` Acc) `+6.3%`.

#### 6.3.5 Điểm mạnh (Strengths)
- Hoàn toàn **không cần huấn luyện (training-free)**, model-agnostic, giải hệ tuyến tính chỉ trên ma trận `10 × 10` nên chi phí tính toán cực nhỏ.
- Tương thích 100% với **FlashAttention**, mang lại tăng tốc thực tế trên các mô hình hiện đại như Qwen2.5-VL mà các phương pháp dựa trên attention không làm được.
- Loại bỏ hoàn toàn positional bias của attention LLM trong video dài, đồng thời cho thấy việc lọc token dư thừa trong video có tác dụng khử nhiễu nhẹ trên các benchmark VQA chuẩn.

#### 6.3.6 Điểm yếu / Hạn chế (Weaknesses)
- **Mù trước truy vấn và tính hữu ích của tác vụ (Task-agnostic & Query-blind):** ApET giả định rằng *sai số xấp xỉ tuyến tính lớn `‖v − v'‖₂` đồng nghĩa với thông tin hữu ích cho câu trả lời*. Giả định này sụp đổ hoàn toàn khi video chứa các vùng chuyển động nền hoặc vật thể gây nhiễu có tương phản mạnh (**high-norm distractors**): chúng không xấp xỉ tốt được bởi 10 base tokens nên có `‖v − v'‖₂` rất lớn, chiếm trọn ngân sách giữ lại và đẩy văng dấu hiệu mục tiêu có biên độ nhỏ hơn (target cue).
- **Tính ngẫu nhiên trong khởi tạo `fps()`:** Kiểm tra mã nguồn [`llava/model/utils.py`](https://github.com/MaQianKun0/ApET/blob/main/llava/model/utils.py) cho thấy bước đầu của `fps(x, K)` chọn điểm khởi đầu bằng `torch.randint(0, N, (B,))`, khiến tập base tokens `B` và thứ tự sai số có thể biến động giữa các lần chạy.
- **Rủi ro pha loãng tín hiệu mảnh khi Token Merging:** Nếu một token chứa tín hiệu cue nhỏ bị xếp sai số thấp hơn distractors và rơi vào tập bị loại, phép trung bình cosine với token giữ lại gần nhất sẽ làm nhòe tín hiệu mảnh quyết định nhãn tác vụ.

#### 6.3.7 So sánh trực tiếp với B2 & Bảo vệ Novelty
**ApET** chính là đại diện tiêu biểu ngoài cộng đồng VLM cho giả thuyết: *"dùng chuẩn sai số tái tạo tuyến tính phi giám sát (`‖v − v'‖₂`) là đủ để chọn các token mang nhiều thông tin nhất"*. Về mặt cơ chế toán học trong hệ quy chiếu B2, logic của ApET tương ứng trực tiếp với baseline **`Residual-norm Top-K`** (xếp hạng slot theo chuẩn phần dư `‖rᵢ‖₂ = ‖zᵢ − pᵢ‖₂` không cần nhãn `q` hay giám sát `Δᵢ`):
- **Lỗ hổng chung của ApET và `Residual-norm Top-K`:** Cả hai chỉ đo xem một token/slot **khó dự đoán hoặc khó tái tạo tới đâu**, hoàn toàn không đo xem token/slot đó **có làm giảm task loss cho truy vấn `q` hay không**.
- **Bằng chứng bác bỏ trực tiếp từ B2:** Trong ví dụ định lượng trang 4 và mô phỏng 4 ô của B2, khi có 10 distractor slots với `‖r_j‖₂ ∈ [4.10, 4.82]` còn cue slot #7 chỉ có `‖r₇‖₂ = 1.20`, phương pháp chọn theo chuẩn sai số (`Residual-norm Top-K` / tinh thần của ApET) chọn nhầm toàn bộ 8 distractors, đạt **`0.00%` cue recall** và **`48.33` BA** ở ô `Lo-Pred / Hi-Util` (thất bại hoàn toàn). Ngược lại, **B2 Paired-Swap Allocator** nhìn vào `[pᵢ, rᵢ, e_q]` và tối ưu theo `Δᵢ` (`Δ₇ = ln(0.65 / 0.30) ≈ 0.7732` trong khi `Δ_distractor ≈ 0`) đạt **`100.00%` mismatch recall** và **`100.00` BA** chỉ với trung bình `5.18` slots.

### 6.4 Var-JEPA (ICML 2026) — *Phụ trách: Hoàng Khang*

#### 6.4.1 Thông tin chung
- **Tên bài báo:** Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture – Bridging Predictive and Generative Self-Supervised Learning
- **Tác giả:** Moritz Gögl, Christopher Yau (University of Oxford & Health Data Research UK)
- **Năm & Hội nghị:** 2026 · **ICML 2026** (Proceedings of Machine Learning Research, Vol. 306:35490–35513)
- **Thành viên phụ trách:** **Hoàng Khang**
- **Liên kết tài liệu:** [Var-JEPA (PMLR Vol. 306)](https://proceedings.mlr.press/v306/gogl26a.html) · [arXiv:2603.20111](https://arxiv.org/abs/2603.20111) · [Toàn văn HTML (arXiv:2603.20111v2)](https://arxiv.org/html/2603.20111v2) · [OpenReview Forum & Reviews](https://openreview.net/forum?id=pqgHG9xDcb)

#### 6.4.2 Đầu vào (Input)
- Cặp quan sát ngữ cảnh và đích `(x, y)` với `x, y ∈ ℝ^D`. Trong hiện thực hóa chính của bài báo (`Var-T-JEPA`), đầu vào là các vector/chuỗi token đặc trưng từ **dữ liệu bảng không đồng nhất (heterogeneous tabular data)** áp dụng feature-level masking, cùng bộ dữ liệu MNIST (xử lý dạng đặc trưng bảng có nhiễu che lấp điều khiển) và dữ liệu mô phỏng tổng hợp (`SIM`).

#### 6.4.3 Đầu ra (Output)
- Các phân phối hậu nghiệm biến phân dạng Gauss cho 3 biến ẩn: biến ẩn ngữ cảnh `sₓ ∈ ℝ^d`, biến ẩn phụ trợ `z ∈ ℝ^(d_z)` (mã hóa biến thiên ở đích mà ngữ cảnh không giải thích được), và biến ẩn đích `sᵧ ∈ ℝ^d`.
- Khi đánh giá downstream, mô hình trích xuất kỳ vọng hậu nghiệm (`μ`) làm vector biểu diễn, đồng thời dùng hiệp phương sai hậu nghiệm (`Σ`) để cung cấp **ước lượng độ bất định theo từng mẫu (per-sample latent uncertainty)** phục vụ chọn lọc/từ chối mẫu (*selective prediction*). Ngoài ra hệ thống còn xuất hai đường tái tạo quan sát `x` và `y`.

#### 6.4.4 Kiến trúc & Cơ chế cốt lõi
Var-JEPA đặt lại nền tảng lý thuyết cho họ mô hình JEPA: thay vì coi JEPA là một phương pháp *phi sinh (non-generative)* đối lập với các mô hình hợp lý hóa xác suất, tác giả chứng minh cấu trúc kinh điển của JEPA (hai bộ mã hóa ghép cặp + bộ dự đoán `ŝᵧ = g(sₓ, z)`) chính là hình chiếu tất định của một mô hình biến ẩn ghép cặp dưới suy luận biến phân:
- **Mô hình sinh & Hậu nghiệm biến phân (Section 3.1–3.3):**
  - Phân phối đồng thời yếu tố hóa theo đồ thị DAG: `p_θ(x, y, sₓ, z, sᵧ) = p(sₓ) · p(z) · p_θ(x | sₓ) · p_θ(sᵧ | sₓ, z) · p_θ(y | sᵧ)`, trong đó `p(sₓ) = 𝒩(0, I)`, `p(z) = 𝒩(0, I)`, còn **bộ dự đoán JEPA trở thành một tiền nghiệm có điều kiện học được (learned conditional prior)** trên không gian ẩn đích: `p_θ(sᵧ | sₓ, z) = 𝒩(sᵧ; μ_θ^(sᵧ)(sₓ, z), Σ_θ^(sᵧ)(sₓ, z))`.
  - Hậu nghiệm biến phân được yếu tố hóa chống rò rỉ đích: `q_ϕ(sₓ, z, sᵧ | x, y) = q_ϕ(sₓ | x) · q_ϕ(z | sₓ) · q_ϕ(sᵧ | sₓ, z, y)`.
- **Hàm mục tiêu ELBO hợp nhất 5 thành phần (Eq. 9–10):**
  `ℒ_ELBO(x, y; θ, ϕ) = α^rec · ℒ^rec + α^gen · ℒ^gen + α^KL_(sₓ) · KL(q_ϕ(sₓ | x) ‖ p(sₓ)) + α^KL_z · 𝔼[KL(q_ϕ(z | sₓ) ‖ p(z))] + α^KL_(sᵧ) · 𝔼[KL(q_ϕ(sᵧ | sₓ, z, y) ‖ p_θ(sᵧ | sₓ, z))]`
  - Hai số hạng tái tạo (`ℒ^rec` cho `x`, `ℒ^gen` cho `y`) buộc biến ẩn giữ thông tin có nghĩa, ngăn chặn suy biến hằng số.
  - Số hạng `ℒ^KL_(sᵧ)` tách tự nhiên thành phần **mất mát dự đoán (prediction accuracy)** và **entropy hậu nghiệm (ngăn sụp đổ về điểm tất định)**; còn phân rã *ELBO surgery* cho `sₓ, z` (`𝔼_x KL(q_ϕ(sₓ | x) ‖ 𝒩(0,I)) = KL(q_ϕ(sₓ) ‖ 𝒩(0,I)) + I_{q_ϕ}(x; sₓ)`) giải thích vì sao per-sample KL tự động thúc đẩy phân phối tổng hợp tiến tới Gauss đẳng hướng tương tự cơ chế `SIGReg` của LeJEPA, giúp **loại bỏ hoàn toàn nhu cầu dùng EMA target encoder hay các hàm phạt chống sụp đổ tùy biến**.
- **Kết quả thực nghiệm đã kiểm chứng (Table 1, Table 2, Figure 3 & Rebuttal OpenReview):**
  - *Nghiên cứu mô phỏng (Table 1):* Toàn bộ ELBO đạt độ chính xác linear probe `Acc(sₓ) = 0.996 ± 0.002`, `Acc(sᵧ) = 0.993 ± 0.001` và giữ `KL_agg(q(sₓ) ‖ 𝒩(0,I)) = 0.113`, `SIGReg-MSE = 4.0e-4` (tương đương khi cộng thêm SIGReg `0.107`). Ngược lại, bỏ hạng tử tái tạo (Variant G) khiến độ chính xác rơi về gần mức đoán mò (`0.571 / 0.543`), còn bỏ KL trên `sₓ` (Variant E) đẩy `KL_agg` vọt lên `8.374` (suy biến phân phối).
  - *Đánh giá downstream trên dữ liệu bảng (`Var-T-JEPA` trên 5 tập dữ liệu thật Adult `AD`, Covertype `CO`, Electricity `EL`, Credit Card `CC`, Bank Marketing `BM`, cùng MNIST & SIM):* Var-T-JEPA ổn định vượt trội so với T-JEPA tất định ở những bài toán dễ sụp đổ biểu diễn (ví dụ với MLP trên Covertype: `0.408 → 0.679`, trên MNIST: `0.113 → 0.822`; với XGBoost đạt `0.855` AD, `0.809` CO, `0.888` EL, `0.806` CC, `0.904` BM).
  - *Đánh giá chọn lọc nhờ độ bất định:* Khi loại `10% / 20% / 50%` mẫu có latent uncertainty cao nhất, độ chính xác tăng đơn điệu (ví dụ Adult + XGBoost: `0.855 → 0.874 → 0.893 → 0.928`). Trên kiểm soát nhiễu MNIST, latent uncertainty của Var-T-JEPA đạt `Spearman = 0.949` và `AUROC = 0.986` nhận diện mẫu mơ hồ (cao hơn hẳn MC Dropout `0.379 / 0.763` và Deep Ensemble `0.444 / 0.782`).
  - *Chi phí huấn luyện (OpenReview Rebuttal):* Trên tập Adult (100 epochs), Var-T-JEPA có thời gian train tương đương T-JEPA (`1,300.1 s` vs `1,393.4 s`) nhưng **bộ nhớ GPU đỉnh tăng gần gấp đôi (`2,966.5 MB` vs `1,665.1 MB`)** do phải lưu thêm hai bộ decoder và nhánh biến phân.

#### 6.4.5 Điểm mạnh (Strengths)
- Đóng góp nền tảng lý thuyết sáng rõ: chứng minh JEPA có thể được suy diễn nhất quán từ VAE ghép cặp với conditional prior học được, chấm dứt việc dùng EMA/stop-gradient hay regularizer ghép nối.
- Cung cấp thước đo **độ bất định hậu nghiệm nội sinh (native latent uncertainty)** bám sát mức độ mơ hồ thật của dữ liệu (đạt `AUROC = 0.986` trên MNIST), rất hữu ích cho cơ chế từ chối mẫu rủi ro cao (*abstention / selective prediction*).

#### 6.4.6 Điểm yếu / Hạn chế (Weaknesses)
- **Chưa kiểm chứng trên thị giác hay video (đã bị reviewer ICML 2026 chỉ rõ):** Toàn bộ thực nghiệm mới dừng ở dữ liệu bảng (`Var-T-JEPA`), MNIST vector hóa và dữ liệu tổng hợp; phần mở rộng sang I-JEPA và V-JEPA mới là phác thảo định hướng trong Appendix A.4.
- **Đòi hỏi pretraining lại toàn bộ từ đầu với decoder tái tạo quan sát:** Không thể gắn trực tiếp lên một backbone V-JEPA 2.1 đã đóng băng (`86M` params) để chọn lọc biểu diễn; đồng thời làm tăng gấp đôi bộ nhớ GPU và bổ sung tới `5` siêu tham số trọng số mất mát (`α`) kèm lịch KL annealing.
- **Độ bất định là phi tác vụ (Task-agnostic):** Ma trận hiệp phương sai hậu nghiệm `Σ` hoặc biến ẩn `z` chỉ đo xem *đích `y` khó dự đoán từ ngữ cảnh `x` tới mức nào* (tổng hợp mọi biến thiên ngẫu nhiên), **không phân biệt được phương sai đến từ chuyển động nền vô ích (distractor) với phương sai mang nhãn trả lời của truy vấn `q`**.

#### 6.4.7 So sánh trực tiếp với B2 & Bảo vệ Novelty
Sự liên hệ giữa **Var-JEPA** và **B2** nằm ở gốc rễ kiến trúc JEPA và câu hỏi nhận thức luận: *"Khi nào biểu diễn dự đoán từ ngữ cảnh là không đủ (ambiguous/uncertain) và cần bổ sung thông tin quan sát?"* Tuy nhiên, hai công trình giải **hai bài toán tách biệt hoàn toàn**:
- **Mô hình hóa độ bất định khi pretraining (Var-JEPA) vs Phân bổ phần bù có ngân sách (B2):** Var-JEPA tái thiết kế mục tiêu pretraining JEPA trên dữ liệu bảng bằng ELBO có decoder tái tạo đầu vào để học xác suất phân phối ẩn `sₓ, z, sᵧ`. B2 **đóng băng hoàn toàn V-JEPA 2.1 ViT-B/16** lẫn **PCA-128 & Ridge**, làm việc hậu kiểm (*post-hoc*) ngay trên cặp vector tất định `(pᵢ, rᵢ = zᵢ − pᵢ)` với ngân sách cố định `8,196 bytes/clip`.
- **Vì sao Latent Uncertainty của Var-JEPA không thay thế được `SlotAllocator` của B2:** Trong kịch bản `Lo-Pred / Hi-Util` có nhiễu nền, cả vùng distractor lẫn vùng marker `b` đều có độ bất định dự đoán cao (`b ⊥ h` có 50% bất định, còn chuyển động nền hỗn loạn có entropy còn cao hơn). Nếu dùng uncertainty của Var-JEPA để chọn tối đa `K = 8` slots, hệ thống cũng sẽ rơi vào đúng bẫy của `Residual-norm Top-K` (chọn nhầm distractor bất định cao nhưng `Δ_j = 0`). Chỉ có **paired swap gain `Δᵢ` điều kiện hóa theo `e_q`** của B2 mới phân biệt được *bất định hữu ích cho tác vụ* với *bất định nhiễu nền*.

## 7. Phân tích So sánh Xuyên suốt & Bảng Tổng hợp (4 Closest Works vs. B2)

Khi đặt **Braco**, **PAT-VCM**, **ApET**, và **Var-JEPA** cạnh **B2**, có thể nhận thấy bốn công trình năm 2026 này đại diện cho **bốn hướng tiếp cận lân cận nhưng đều bỏ trống mảnh ghép trung tâm của B2**:

1. **Về cấp độ không gian và chi phí tích hợp:** **PAT-VCM** phải quay về không gian pixel thông qua codec tái tạo thô + giải mã phần dư (`~1,187 ms/clip`, `~0.1941 bpp`); **Braco** và **Var-JEPA** đòi hỏi huấn luyện lại mô hình nền (2-stage LLaVA hoặc toàn bộ pretraining ELBO kèm decoder). Chỉ **ApET** và **B2** giữ nguyên backbone lớn đóng băng, trong đó **B2** ép toàn bộ thông tin xuống một giao diện biểu diễn thống nhất **`8,196 bytes/clip`** (`32 × 128 × FP16 + 32 bits`).
2. **Về cơ chế xác định phần thông tin cần bổ sung (*What to complement?*):** **ApET** chọn token hoàn toàn phi giám sát dựa vào chuẩn sai số xấp xỉ tuyến tính (`‖v − v'‖₂`); **Braco** học pooling không gian bằng sparsemax + prior gradient cục bộ trên ảnh tĩnh không theo truy vấn; **Var-JEPA** lượng hóa độ bất định tổng quát không phụ thuộc tác vụ; còn **PAT-VCM** gán cứng nhánh codec riêng cho từng tác vụ ở mức thô. Không một công trình nào thực hiện **lựa chọn rời rạc từng slot phần dư `rᵢ = zᵢ − pᵢ` phụ thuộc truy vấn `e_q`** trên video bị nhiễu nền.
3. **Về tín hiệu giám sát (`Supervision`) và kỷ luật kiểm chứng:** Chưa có công trình nào trong 4 bài trên sử dụng **tín hiệu can thiệp hoán đổi từng slot (`paired swap gain Δᵢ`)** để huấn luyện bộ phân bổ, cũng chưa có bài nào dựng hệ thống đối chứng cô lập giá trị riêng của tín hiệu giám sát (`Task-only selector`), giá trị riêng của phần dư (`Learned raw replacement`), nén tổng quát (`Learned bottleneck`), hay kiểm toán kênh phụ bitmap (`Payload audit`).

Bảng dưới đây đối chiếu trực diện 4 công trình gần nhất với B2 trên 6 tiêu chí cốt lõi phục vụ phần *Related Work* và *Positioning* của bài báo ICCV 2027.

| Bài báo & Phụ trách | Bài toán & Đầu vào / Đầu ra | Cơ chế cốt lõi | Budget & Tín hiệu giám sát | Điểm mạnh / Điểm yếu chính | B2 khác ở đâu (Novelty) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Braco** *(NeurIPS 2026 Spotlight)* · **Phụ trách: Thanh Toàn** | Nén visual token cực hạn cho VLM (`576 → 4..25` tokens, `23×–182×`). Input: lưới token ảnh CLIP `N×N`. Output: `K = C² + S` tokens cho LLM. | 4 bước: 2D-DCT giữ khối tần thấp `C×C` + Polar Fourier PE + tổ chức tọa độ (`coeff` vs `idct`) + nhánh TokenLearner sparsemax spatial residuals kèm prior gradient. | Budget token `K ∈ {4,9,16,25}` (`~91.2–95.2%` Acc). Giám sát: **2-stage VLM alignment + instruction tuning** (BCE ngôn ngữ đầu cuối, không theo query). | **Mạnh:** Lý thuyết compressibility/learnability chặt; compressor siêu nhẹ (`1.07 ms`, `1.39 GFLOPs`). **Yếu:** Cần train lại projector/LLM theo từng `K`; thiết kế cho ảnh 2D; spatial residual thiên về gradient norm, mù với distractor theo query. | B2 chạy trên **video V-JEPA 2.1 PCA-128 đóng băng** (`8,196 bytes/clip`), phần dư là **predictive complement `rᵢ = zᵢ − pᵢ`**, và chọn slot **có điều kiện theo `e_q`** bằng **paired swap `Δᵢ`** (chứng minh vượt `Learned bottleneck` & `Task-only`). |
| **PAT-VCM** *(arXiv:2604.13294, 2026)* · **Phụ trách: Minh Tuấn** | Video Coding for Machines đa tác vụ trên một stream chung. Input: video gốc. Output: stream Cosmos nền + auxiliary stream `a_t` tái tạo pixel `x̂_t` / prompt / semantic bits. | Baseline Cosmos DV4×8×8 đóng băng (`x̂₀`) + gắn thêm 3 loại token phụ: Visual residual (FSQ `[8,8,8,8]` giải mã thành `r_t` pixel), Prompt (`5 bits/ROI`), Semantic (`7–102 bits`). | Bitrate `0.0808 → ~0.1941 bpp`; latency giải mã `~1,187 ms/clip`. Giám sát: **Huấn luyện từng nhánh `G_t` riêng cho từng tác vụ** trên loss mô hình đích đóng băng. | **Mạnh:** Plug-and-play đa tác vụ, giữ nguyên mô hình đích đóng băng. **Yếu:** Giải mã về không gian pixel nặng nề; chia nhánh thô theo tác vụ, không phân bổ slot rời rạc theo từng clip; kém hiệu quả trên tác vụ nhạy biên (surface normals). | B2 giữ hoàn toàn trong **không gian đặc trưng PCA-128** ở budget cố định **`8,196 bytes/clip`** (`≤ 8` swaps), dùng **1 MLP duy nhất (`272→128→1`)** nhận `e_q` để chọn slot qua **`Δᵢ`**; kiểm soát bằng `Task-only selector`, `Learned bottleneck` và `Payload audit`. |
| **ApET** *(CVPR 2026)* · **Phụ trách: Hoàng Khang** | Nén visual token không dùng attention cho VLM ảnh & video. Input: `N` tokens sau encoder / tầng giữa LLM (`576` hoặc `2,048`). Output: `K` tokens đã lọc & gộp (`−87.5%` video). | Chọn `M = 10` base tokens bằng FPS; giải hệ tuyến tính `(B Bᵀ + 10⁻⁵ I) A = B Vᵀ` để tính `V̂ = Aᵀ B`; xếp hạng giữ token có **lỗi xấp xỉ `‖v − v'‖₂` lớn nhất** + average merging theo cosine. | Giữ `64` token ảnh (`95.2%` Acc) hoặc `256` token video (`100.7%` Acc). Giám sát: **Hoàn toàn training-free & phi giám sát** (chỉ dùng `ℓ₂` reconstruction error). | **Mạnh:** Không cần train, tương thích 100% FlashAttention, khử positional bias. **Yếu:** Mù trước query `q`; khi có distractor biên độ cao (`‖r‖₂` lớn nhưng `Δ=0`), thuật toán giữ nhầm toàn bộ distractor; khởi tạo `fps()` ngẫu nhiên. | ApET chính là đối chiếu khái niệm với **`Residual-norm Top-K`**: B2 chứng minh error-norm lớn ≠ hữu ích cho tác vụ (`0%` cue recall khi gặp distractor `‖r‖₂ = 4.1–4.8` vs cue `1.20`), trong khi `Δᵢ` của B2 đạt `100%` mismatch recall. |
| **Var-JEPA** *(ICML 2026, PMLR 306)* · **Phụ trách: Hoàng Khang** | Tái thiết lập JEPA dưới dạng suy luận biến phân ghép cặp. Input: cặp `(x, y)` (bảng `Var-T-JEPA`, MNIST, SIM). Output: hậu nghiệm Gauss `(sₓ, z, sᵧ)` + latent uncertainty + tái tạo `(x, y)`. | Biến predictor JEPA thành conditional prior `p_θ(sᵧ | sₓ, z)`; tối ưu **5-term ELBO** (tái tạo `x, y` + 3 KL) thay thế EMA/SIGReg, cho phép đo uncertainty từ hiệp phương sai `Σ`. | Không giới hạn byte biểu diễn; chi phí GPU memory gần gấp đôi T-JEPA (`2,966.5` vs `1,665.1 MB`). Giám sát: **Self-supervised ELBO pretraining** từ đầu (chưa thử ảnh/video). | **Mạnh:** Lý thuyết nối JEPA–VAE đẹp, chống collapse tự nhiên, uncertainty đạt `AUROC 0.986` trên MNIST. **Yếu:** Mới thử ở dữ liệu bảng; bắt buộc train lại từ đầu kèm decoder pixel/input; uncertainty là phi tác vụ. | B2 **đóng băng V-JEPA 2.1** để giải bài toán **budgeted task complement** (`8,196 bytes/clip`) bằng `Δᵢ` phụ thuộc `e_q`, tách được bất định hữu ích cho task khỏi nhiễu nền mà uncertainty phi tác vụ không phân biệt được. |
| **B2 (Đề xuất ICCV 2027)** | Observed video understanding dưới fixed budget. Input: `8×384×384` (obs `z` & masked pred `p` qua V-JEPA 2.1 + PCA-128/Ridge). Output: `32` slots (`≤ 8` là `rᵢ`, còn lại `pᵢ`) → logit nhị phân. | `SlotAllocator` MLP (`272→128→1`) nhận `[pᵢ, rᵢ, e_q]`, chọn `≤ K=8` slots có điểm dương để thay `pᵢ → rᵢ = zᵢ − pᵢ`, đưa qua `B2TaskDecoder` 2-layer Transformer. | **`8,196 bytes/clip`** (`32 × 128` FP16 + `32` type bits, `K ≤ 8`). Giám sát: **Paired swap gain `Δᵢ`** từ 2-fold `D_ref` trên Huber loss + `BCEWithLogitsLoss` cho decoder. | **Mạnh:** Cô lập nhân quả 2×2 + giải đúng bài toán distractor (`100%` mismatch recall ở `5.18` slots) + kiểm chứng chặt chống rò rỉ. **Rủi ro cần chứng minh:** Đảm bảo thắng `Task-only selector` & qua `Payload audit` trên dữ liệu thật GPU. | **Novelty cốt lõi:** Cơ chế học phân bổ phần dư dự đoán **giám sát trực tiếp bằng can thiệp hoán đổi `Δᵢ` có điều kiện tác vụ** dưới ngân sách byte cố định, được bảo chứng bởi hệ đối chứng chuẩn mực. |

Từ bảng tổng hợp trên có thể rút ra luận điểm phân ranh giới rõ rệt: cả bốn công trình năm 2026 đều dừng ở việc nén/tinh chỉnh biểu diễn theo **cấu trúc tín hiệu cục bộ hoặc mục tiêu tổng quát không qua can thiệp từng slot**, trong khi chưa một hệ thống nào giải quyết kịch bản **bất ngờ ngữ cảnh (`b ≠ h`) bị che mờ bởi nhiễu nền biên độ lớn** dưới ngân sách biểu diễn nghiêm ngặt.

## 8. Chiến lược Bảo vệ Novelty cho B2 trước Reviewer ICCV 2027 (Risk #7)

Trong hồ sơ rủi ro của B2, **Risk #7** là nguy cơ reviewer ICCV 2027 bác bỏ tính mới với nhận định: *"Ý tưởng giữ một nhánh nền và bổ sung phần dư/token theo tác vụ đã xuất hiện trong Braco, PAT-VCM hay ApET; còn việc đánh giá độ bất định vùng dự đoán đã có Var-JEPA — B2 chỉ là sự lắp ghép các kỹ thuật có sẵn."* Để khóa chặt phản biện này ngay từ thiết kế thực nghiệm, nhóm triển khai chiến lược bảo vệ 5 mũi nhọn gắn trực tiếp với từng công trình và từng **decisive control**:

1. **Chặn lập luận "ApET / Error-norm / Uncertainty là đủ" (đối diện ApET & Var-JEPA) bằng `Residual-norm Top-K` & Ô mục tiêu `Lo-Pred / Hi-Util`:**
   - **Lập luận bảo vệ:** ApET (dựa trên `‖v − v'‖₂`) và latent uncertainty kiểu Var-JEPA đều đo *mức độ khó dự đoán/tái tạo* mà không xét *tính hữu ích cho truy vấn `q`*.
   - **Bằng chứng bắt buộc:** Khi tồn tại các vùng nhiễu nền chuyển động mạnh (`distractors` với `‖r_j‖₂ ∈ [4.10, 4.82] ≫ ‖r_cue‖₂ = 1.20`), `Residual-norm Top-K` thất bại hoàn toàn (`0.00%` cue recall, `48.33` BA trên mô phỏng 4 ô), chứng minh bằng thực nghiệm rằng *prediction error lớn không đồng nghĩa với task utility*. Đồng thời, ô đối chứng `Lo-Pred / Lo-Util` (guardrail, yêu cầu drop `≤ 1` điểm) chứng minh B2 chỉ lấy phần dư khi thực sự cần thiết cho truy vấn mà không làm hỏng tác vụ ngữ cảnh.

2. **Chặn lập luận "Chỉ cần học chọn residual end-to-end như Braco hay auxiliary branch của PAT-VCM" bằng `Task-only residual selector`:**
   - **Lập luận bảo vệ:** Đây là **đối chứng quyết định (Decisive Control)** quan trọng nhất của B2. Cả Braco (học trọng số sparsemax qua loss VLM cuối) và các cơ chế chọn/gating thông thường đều tối ưu trực tiếp loss cuối.
   - **Bằng chứng bắt buộc:** `Task-only residual selector` dùng **y hệt kiến trúc MLP `272 → 128 → 1`**, cùng ngân sách `K = 8` và cùng decoder, chỉ thay thế giám sát `Δᵢ` bằng **BCE end-to-end qua straight-through top-K**. Nếu B2 vượt `Task-only selector ≥ 1` điểm trên cả 2 seed (`17, 43`) với `pooled paired 95% CI > 0`, B2 chứng minh được **giám sát can thiệp hoán đổi ghép cặp `Δᵢ` (paired swap supervision)** là nguồn gốc thực sự của khả năng tìm đúng slot tín hiệu mảnh, chứ không phải bản thân phép chọn top-K hay cấu trúc residual. (Nếu `Task-only` ngang hoặc thắng B2, quy trình kích hoạt ngay quyết định **PIVOT** thu hẹp claim theo đúng kỷ luật khoa học.)

3. **Chặn lập luận "Dùng thẳng đặc trưng quan sát `zᵢ` hay học một lớp chiếu nén `[p, z]` như Braco/PAT-VCM sẽ tốt hơn" bằng `Learned raw replacement` & `Learned bottleneck`:**
   - **Lập luận bảo vệ:** Reviewer có thể chất vấn sự cần thiết của phép trừ phần dư `rᵢ = zᵢ − pᵢ` (so với thay thẳng `zᵢ` vào slot) hoặc việc chọn slot rời rạc (so với chiếu trực tiếp cặp `[p, z]` thành `M = 32` token như các bottleneck nén hiện đại).
   - **Bằng chứng bắt buộc:** `Learned raw replacement` (dùng cùng MLP và ngân sách `K = 8` để chọn hoán đổi `pᵢ → zᵢ` bằng `Δ_raw`) cô lập giá trị riêng của **predictive complement `rᵢ`** trong cơ sở chung PCA-128; còn `Learned bottleneck` (chiếu trực tiếp `[p, z]` thành `32` token 128-d qua BCE) chứng minh phân bổ slot có điều kiện vượt trội phép nén chung ở cùng byte budget `8,196 bytes/clip`.

4. **Chặn lập luận "Mô hình gian lận qua mặt nạ vị trí `32 type bits`" bằng `Payload Audit` & `Fixed Top-K`:**
   - **Lập luận bảo vệ:** Trong phân bổ rời rạc theo slot, decoder có thể lợi dụng chính mẫu bit `0/1` (`s ∈ {0, 1}^32`) để đoán đáp án như một kênh phụ (side-channel), tương tự việc truyền *prompt/control token* của PAT-VCM mà không dùng thực chất nội dung vector phần dư `rᵢ`.
   - **Bằng chứng bắt buộc:** B2 bắt buộc vượt qua 3 bài kiểm tra kiểm toán dữ liệu gửi đi (`Payload Audit`): (i) **`Bitmap-only`** (giữ nguyên bit mask `s` nhưng gán `rᵢ = 0`) phải sụt về mức `Predictive-only`; (ii) **`Permuted residual`** (giữ nguyên `s` nhưng hoán vị các vector `rᵢ` giữa các vị trí được chọn) phải làm mất lợi ích hiệu năng; (iii) **`Exact-K`** (ép mọi clip chọn đúng `K = 8` slot để triệt tiêu tín hiệu đếm số lượng slot) và **`Fixed Top-K`** (khóa cứng tọa độ cố định, kiểm tra sự dịch chuyển thật của cue trong vùng mask `[80, 304)`).

5. **Khóa chặt tính xác thực thực nghiệm bằng `Grouped Split` & `Paired Scene-Level Bootstrap`:**
   - Mọi so sánh đối chứng đều chạy trên manifest chia tách theo `scene_id` (`1,200 train / 300 dev / 400 test`, `0` rò rỉ giữa `train/dev/test` và `fold 0/1`, tránh bẫy rò rỉ `97.37%` scene khi chia ngẫu nhiên theo clip), xác nhận độ nhạy tối thiểu (`Predictive Gap G ≥ 5`, `Gap Recovery ≥ 30%`) và độ tin cậy thống kê qua `2,000` lần bootstrap ghép cặp trên cả hai seed `17` và `43`. Nhờ vậy, ngay cả khi đối diện đồng thời bốn công trình rất mạnh của năm 2026, đóng góp của B2 vẫn giữ được ranh giới lý thuyết và thực nghiệm sắc nét, không thể quy giản về bất kỳ công trình nào trong bốn bài báo trên.

---

*Tài liệu tổng hợp nhóm nghiên cứu ICCV 2027 B2 (Tasks ID 4 & ID 5) · Đồng bộ cùng mã nguồn `potatips/nn` (nhánh `Khang`) và kết quả kiểm chứng CPU readiness.*
