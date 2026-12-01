# Nhật ký Chẩn đoán & Tối ưu Hóa GPU (S1 Optimise)

Tài liệu ghi nhận quá trình chẩn đoán nút thắt cổ chai từ dữ liệu profiling và thực hiện từng thay đổi đơn biến trên [lab/s1/pipeline.py](../../lab/s1/pipeline.py) với phần cứng `NVIDIA GeForce GTX 1650 with Max-Q Design` (`4096 MiB` VRAM, `sm_75`, driver `610.62`, `PyTorch 2.14.1+cu126`, `cuDNN 9.10.2`). Toàn bộ số liệu lấy trực tiếp từ các tệp JSON trong `results/s1/` và [results/s1.json](../../results/s1.json).

---

## 1. Chẩn đoán nút thắt cổ chai ở Baseline (trước khi sửa code)

Trước khi thay đổi bất kỳ tham số hay đoạn mã nào trong `pipeline.py`, lượt chạy chuẩn `baseline` ([bench_baseline.json](../../results/s1/bench_baseline.json)) và lượt đo profiler `profile_baseline` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)) cho các số liệu sau:

### 1.1. Phân rã thời gian Training (`profile_baseline`)

- **Cấu hình baseline:** `IMAGE_SIZE = 64`, `BATCH_SIZE = 16`, `INFER_BATCH = 16`, `NUM_WORKERS = 0`.
- **Số liệu tổng hợp training:** `639.86 img/s`, thời gian 1 epoch (`10,000` ảnh, `625` bước): `15.63 s`, `loss_tail_mean = 1.8484`.
- **Số liệu từ `profile_baseline_summary.json` (trung vị mỗi step trên `cuda`):**
  - `data_wait_ms` (chờ DataLoader CPU): **`3.94 ms`** (~15.4% thời gian step).
  - `compute_ms` (`move+compute`, copy H2D + forward + backward + optimizer + sync): **`21.67 ms`** (~84.6% thời gian step).
- **Phân tích bảng Kineto profiler (`profile_baseline`):**
  - `Self CPU = 1.107 s` so với `Self CUDA = 691.102 ms` cho thấy CPU dành nhiều thời gian điều phối kernel hơn bản thân thời gian tính toán trên GPU.
  - Với `BATCH_SIZE = 16`, mỗi epoch phải lặp `625` lần chuỗi: đọc/resize PIL, copy tensor nhỏ `float32`, phóng hàng chục kernel ResNet-18, `SGD.step()` cập nhật từng tham số, và gọi `loss.item()` ép đồng bộ CPU↔GPU ở mỗi bước. Nút thắt chính ở giai đoạn đầu **không phải thiếu dữ liệu (data starvation)** mà là **chi phí phóng kernel, đồng bộ và cập nhật optimizer trên batch nhỏ (`16`)**.

### 1.2. Phân rã thời gian Inference (`bench_baseline.json`)

- **Số liệu tổng hợp inference:** `1619.18 img/s` cho `2,000` ảnh test (`125` batch × `16` ảnh), `p50 = 6.18 ms`, `p95 = 6.76 ms`, `cold_start_s = 0.154 s`, `agreement = 1.0000`.
- **Phân tích thời gian pass 2 (`bench.py`):**
  - Tổng thời gian pass 2 đo wall-clock: `2000 / 1619.1833 = 1235.2 ms`.
  - Tổng thời gian GPU trong `infer_step` (`sum(per_batch_ms)`): **`781.9 ms`** (`63.3%`).
  - Thời gian ngoài `infer_step` (`1235.2 - 781.9`): **`453.3 ms`** (`36.7%`), gồm vòng lặp `ParcelImages.__getitem__` trên CPU (`Image.fromarray` → `.resize((64, 64), BILINEAR)` bằng PIL → `ToTensor` → `Normalize` từng ảnh) và copy H2D không ghim bộ nhớ (`pin_memory=False`) cho lượng dữ liệu `float32` kích thước `2000 × 3 × 64 × 64 × 4 B ≈ 98.3 MB`.
- **Hệ quả định luật Amdahl:** Khi chỉ tăng batch hoặc tăng tốc GPU mà giữ nguyên phần tiền xử lý PIL + H2D `float32` trên CPU (`~450–1000 ms`), tốc độ inference bị trần lý thuyết chặn lại và không thể vượt mốc `2.0×` (`≥ 3238.37 img/s`).

---

## 2. Bảng tổng hợp các lượt đo S1

| Tag | Thay đổi duy nhất | Train (img/s) | Train × | Epoch (s) | Tail Loss | Infer (img/s) | Infer × | Batch | p50 (ms) | p95 (ms) | Cold (s) | Agreement | Trạng thái / Ghi chú |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | Mặc định ban đầu (`B=16, IB=16, W=0`) | 639.86 | 1.00× | 15.63 | 1.8484 | 1619.18 | 1.00× | 16 | 6.18 | 6.76 | 0.154 | 1.0000 | Mốc tham chiếu chuẩn |
| `train-b32` | `BATCH_SIZE: 16 → 32` | 779.34 | 1.22× | 12.83 | 1.7074 | 1415.04 | 0.87× | 16 | 6.28 | 8.22 | 0.142 | 1.0000 | Đạt tối ưu train |
| `infer-b32` | `INFER_BATCH: 16 → 32` | 827.45 | 1.29× | 12.09 | 1.7845 | 2037.41 | 1.26× | 32 | 8.27 | 8.50 | 0.148 | 1.0000 | Tăng batch nhẹ chưa đủ 2.0× |
| `workers-2` | `NUM_WORKERS: 0 → 2` | 481.76 | 0.75× | 20.76 | 1.7156 | 252.93 | 0.16× | 32 | 8.28 | 11.23 | 7.746 | 1.0000 | **Không giúp ích** (revert về `0`) |
| `infer-b250` | `INFER_BATCH: 32 → 250` | 516.00 | 0.81× | 19.38 | 1.7495 | 1357.09 | 0.84× | 250 | 58.58 | 62.85 | 0.485 | 1.0000 | Lộ nút thắt PIL CPU (`1003.1 ms`) |
| `infer-amp` | `autocast("cuda", float16)` trong `infer_step` | 490.98 | 0.77× | 20.37 | 1.7424 | 724.00 | 0.45× | 250 | 236.29 | 247.18 | 0.781 | 0.9995 | **Không giúp ích** trên `TU117` (revert) |
| `infer-gpu-prep` | Tiền xử lý `uint8` + `pin_memory` + resize/norm trên GPU | 502.21 | 0.78× | 19.91 | 1.7332 | 2634.55 | 1.63× | 250 | 86.54 | 90.85 | 0.375 | 0.9965 | Giảm thời gian ngoài GPU còn `64.7 ms` |
| `infer-cudnn` | Bật `cudnn.benchmark = True` khi inference | 531.56 | 0.83× | 18.81 | 1.7277 | **3907.06** | **2.41×** | 250 | 57.84 | 60.59 | 2.320 | 0.9975 | **Đạt mục tiêu — Export `s1.json`** |

---

## 3. Phân tích chi tiết từng lượt thay đổi

### Lượt 1 · `train-b32` ([bench_train-b32.json](../../results/s1/bench_train-b32.json))
- **Nút thắt mục tiêu:** Thời gian step training bị chi phối bởi chi phí CPU launch `625` lần cho batch nhỏ `16` (`Self CPU = 1.107 s`, `compute_ms = 21.67 ms` so với `data_wait_ms = 3.94 ms`).
- **Thay đổi duy nhất:** Tăng `BATCH_SIZE` từ `16` lên `32`.
- **Số đo trước / sau:**
  - Train: `639.86 → 779.34 img/s` (`1.22×`), thời gian epoch `15.63 s → 12.83 s`, `steps`: `625 → 313`, `loss_tail_mean`: `1.8484 → 1.7074`.
  - Infer: `1619.18 → 1415.04 img/s` (`0.87×`, `p95`: `6.76 → 8.22 ms`, `cold`: `0.154 → 0.142 s`, `agreement = 1.0000`).
- **Giải thích:** Giảm một nửa số lần gọi `forward`, `backward`, `SGD.step()` và `.item()` trên CPU giúp giảm gần một nửa chi phí đồng bộ và phóng kernel mỗi epoch trong khi vẫn giữ dung lượng VRAM dưới 4 GiB và `loss_tail_mean` tốt hơn mốc guard (`≤ 2.1256`).

### Lượt 2 · `infer-b32` ([bench_infer-b32.json](../../results/s1/bench_infer-b32.json))
- **Nút thắt mục tiêu:** Chi phí launch kernel trên `125` batch kích thước `16` khi inference (`sum(per_batch_ms) = 781.9 ms`).
- **Thay đổi duy nhất:** Tăng `INFER_BATCH` từ `16` lên `32`.
- **Số đo trước / sau (so với `train-b32`):**
  - Train: `779.34 → 827.45 img/s` (`1.29×` so với baseline), `loss_tail_mean = 1.7845`.
  - Infer: `1415.04 → 2037.41 img/s` (`1.26×` so với baseline), `p50`: `6.28 → 8.27 ms`, `p95`: `8.22 → 8.50 ms`, `cold`: `0.142 → 0.148 s`, `agreement = 1.0000`.
- **Giải thích:** Số batch inference giảm từ `125` xuống `63` (`62 × 32 + 1 × 16`), giảm `sum(per_batch_ms)` từ `827.3 ms` xuống `521.1 ms`. Tuy nhiên phần thời gian ngoài `infer_step` (CPU PIL + H2D `float32`) vẫn chiếm `460.5 ms` (`46.9%` tổng thời gian pass 2 `981.6 ms`), khiến tốc độ dừng ở `1.26×`, dưới ngưỡng `2.0×`.

### Lượt 3 · `workers-2` ([bench_workers-2.json](../../results/s1/bench_workers-2.json)) — Thay đổi không giúp ích #1
- **Nút thắt mục tiêu:** Kiểm chứng giả thuyết liệu tách tiền xử lý PIL `ParcelImages` sang `2` worker tiến trình nền có giúp chồng lấp CPU data loading (`460.5 ms` ở inference) với GPU compute hay không.
- **Thay đổi duy nhất:** Đặt `NUM_WORKERS` từ `0` lên `2`.
- **Số đo trước / sau (so với `infer-b32`):**
  - Train: `827.45 → 481.76 img/s` (`0.75×` so với baseline), epoch `12.09 → 20.76 s`, `loss_tail_mean = 1.7156`.
  - Infer: `2037.41 → 252.93 img/s` (`0.16×` so với baseline), `p50`: `8.27 → 8.28 ms`, `p95`: `8.50 → 11.23 ms`, **`cold`: `0.148 → 7.746 s`**, `agreement = 1.0000`.
- **Giải thích nguyên nhân thất bại (Windows `spawn`):**
  1. Trên Windows, `multiprocessing` chỉ hỗ trợ start method **`spawn`** (không có `fork`). Mỗi lần tạo `DataLoader` (trong `run_train`, pass 1 cold start và pass 2 timed của `run_infer`), PyTorch phải khởi chạy 2 tiến trình Python mới tinh, import lại toàn bộ `torch`, `torchvision`, `numpy`, `PIL` và khởi tạo lại `ParcelImages` (tải lại `data/cifar10k.npz` độc lập trong từng worker).
  2. Hậu quả nhìn thấy trực tiếp trong JSON: `cold_start_s` vọt từ **`0.148 s` lên `7.746 s`** (gấp `52×`), tổng thời gian pass 2 tăng lên **`7907.4 ms`** trong khi GPU `sum(per_batch_ms)` chỉ là **`768.5 ms`** — tức **`7138.9 ms` (90.3% thời gian)** bị đốt vào việc khởi động worker và truyền tensor `float32` qua pipe IPC giữa các tiến trình; hai batch đầu của pass 2 còn ghi nhận latency tăng vọt lên `115.32 ms` và `108.52 ms` (đẩy `p95` lên `11.23 ms`).
  - **Hành động:** Trả `NUM_WORKERS` về `0`.

### Lượt 4 · `infer-b250` ([bench_infer-b250.json](../../results/s1/bench_infer-b250.json))
- **Nút thắt mục tiêu:** Giảm số lần gọi kernel trên toàn tập test (`2,000` ảnh) xuống tối thiểu với kích thước batch chia hết chính xác (`2000 / 250 = 8` batch đều, không có tail batch lẻ).
- **Thay đổi duy nhất:** Tăng `INFER_BATCH` từ `32` lên `250`.
- **Số đo trước / sau (so với `infer-b32`):**
  - Train: `516.00 img/s` (`0.81×`, `loss_tail_mean = 1.7495`).
  - Infer: `2037.41 → 1357.09 img/s` (`0.84×` so với baseline), `p50`: `8.27 → 58.58 ms`, `p95`: `8.50 → 62.85 ms`, `cold`: `0.148 → 0.485 s`, `agreement = 1.0000`.
- **Giải thích:** Dù thời gian GPU `sum(per_batch_ms)` thực sự giảm từ `521.1 ms` xuống **`470.6 ms`**, tổng thời gian pass 2 lại tăng từ `981.6 ms` lên **`1473.7 ms`** vì thời gian ngoài `infer_step` phình lên **`1003.1 ms`**. Khi batch là `250`, CPU phải thực hiện đồng bộ 250 ảnh PIL nối tiếp nhau và cấp phát/copy unpinned `float32` `~12.3 MB/batch` trước mỗi `infer_step`, làm lộ rõ CPU preprocessing là nút thắt tuyệt đối cần loại bỏ trước khi tối ưu GPU.

### Lượt 5 · `infer-amp` ([bench_infer-amp.json](../../results/s1/bench_infer-amp.json)) — Thay đổi không giúp ích #2
- **Nút thắt mục tiêu:** Kiểm chứng xem tính toán nửa chính xác (`FP16` via `torch.amp.autocast`) có giúp giảm thời gian GPU `470.6 ms` ở batch `250` như trên GPU có Tensor Core hay không.
- **Thay đổi duy nhất:** Bọc `return model(x)` trong `infer_step` bằng `with torch.amp.autocast("cuda", dtype=torch.float16):`.
- **Số đo trước / sau (so với `infer-b250`):**
  - Train: `490.98 img/s` (`0.77×`, `loss_tail_mean = 1.7424`).
  - Infer: `1357.09 → 724.00 img/s` (`0.45×` so với baseline), `p50`: `58.58 → 236.29 ms`, `p95`: `62.85 → 247.18 ms`, `cold`: `0.485 → 0.781 s`, `agreement = 0.9995`.
- **Giải thích nguyên nhân thất bại trên `GTX 1650 Max-Q` (`TU117`):**
  1. Mặc dù cùng compute capability `sm_75` như Tesla T4 (`TU104`), nhân **`TU117` trên GTX 1650 Max-Q không được trang bị Tensor Core**. Do đó, `FP16` không có đường ống tăng tốc ma trận chuyên dụng.
  2. Dưới `cuDNN 9.10.2`, các kernel tích chập `FP16` fallback trên CUDA core thường và chi phí chèn toán tử ép kiểu `fp32 ↔ fp16` ở ranh giới các lớp `Conv2d`/`BatchNorm2d` làm tổng thời gian `sum(per_batch_ms)` tăng gấp `4×`, từ `470.6 ms` lên **`1883.7 ms`**.
  - **Hành động:** Revert `autocast` khỏi `infer_step` để quay về `FP32`.

### Lượt 6 · `infer-gpu-prep` ([bench_infer-gpu-prep.json](../../results/s1/bench_infer-gpu-prep.json))
- **Nút thắt mục tiêu:** Loại bỏ `1003.1 ms` chi phí CPU PIL resize (`32×32 → 64×64`), chuẩn hóa ảnh từng phần tử và copy H2D unpinned `float32` (`98.3 MB`) ở ngoài `infer_step`.
- **Thay đổi duy nhất:** Thêm `RawParcelBatches` cung cấp các tensor `uint8` kích thước gốc `(B, 32, 32, 3)` đã cắt sẵn theo batch, bật `pin_memory=True` trong `infer_loader()`, và chuyển thao tác chuyển đổi `uint8 → float32`, `F.interpolate(..., size=(64, 64), mode="bilinear", align_corners=False)` và chuẩn hóa `(x - mean) / std` (cache tensor `mean`/`std` trên GPU) vào bên trong `infer_step()`. Phần train (`ParcelImages`, `train_loader`, `train_one_epoch`) giữ nguyên.
- **Số đo trước / sau (so với `infer-b250`):**
  - Train: `502.21 img/s` (`0.78×`, `loss_tail_mean = 1.7332`).
  - Infer: `1357.09 → 2634.55 img/s` (**`1.63×`** so với baseline), `p50`: `58.58 → 86.54 ms`, `p95`: `62.85 → 90.85 ms`, `cold`: `0.485 → 0.375 s`, `agreement = 0.9965` (`≥ 0.980`).
- **Giải thích:** Lượng dữ liệu truyền qua PCIe cho 2,000 ảnh giảm **`16×`** (từ `98.3 MB` `float32` `64×64` xuống còn `6.14 MB` `uint8` `32×32` trên bộ nhớ pinned cho DMA bất đồng bộ). Thời gian ngoài `infer_step` giảm từ `1003.1 ms` xuống chỉ còn **`64.7 ms`** (`-93.5%`). Phần chênh lệch làm tròn bilinear giữa PIL `uint8` và `F.interpolate` `float32` vẫn giữ `agreement = 0.9965` (chỉ lệch 7/2000 mẫu, vượt xa ngưỡng `0.980`). Thời gian GPU `sum(per_batch_ms)` ở lượt này là `694.5 ms` (gồm cả kernel resize/normalize mới đưa lên GPU), đặt toàn bộ nút thắt còn lại vào hiệu năng thực thi kernel trên GPU.

### Lượt 7 · `infer-cudnn` ([bench_infer-cudnn.json](../../results/s1/bench_infer-cudnn.json))
- **Nút thắt mục tiêu:** `cuDNN` mặc định (`benchmark = False`) dùng thuật toán heuristic chung cho các lớp tích chập `64×64` ở batch `250`, chưa chọn thuật toán tối ưu nhất cho hình dạng tensor cố định của ResNet-18 trên `TU117`, khiến `sum(per_batch_ms)` chiếm `694.5 ms` / `759.1 ms` (`91.5%` pass 2).
- **Thay đổi duy nhất:** Đặt `torch.backends.cudnn.benchmark = False` trong `build_model()` (tránh autotune ở bước train hay làm nhiễu cache kế hoạch cuDNN) và bật `torch.backends.cudnn.benchmark = True` trong `prepare_for_inference(model, device)` khi thiết bị là `cuda`.
- **Số đo trước / sau (so với `infer-gpu-prep`):**
  - Train: `531.56 img/s` (`0.83×`, `loss_tail_mean = 1.7277`).
  - Infer: `2634.55 → 3907.06 img/s` (**`2.41×`** so với baseline, vượt ngưỡng mục tiêu `2.00×`), `p50`: `86.54 → 57.84 ms`, `p95`: `90.85 → 60.59 ms`, `cold`: `0.375 → 2.320 s`, `agreement = 0.9975` (`≥ 0.980`).
- **Giải thích:** Tại pass 1 (cold start), `cuDNN` đo thử nhiều thuật toán tích chập (`implicit_gemm`, `winograd`, v.v.) cho các kích thước tầng cố định của batch `250` và lưu kế hoạch tối ưu nhất, làm `cold_start_s` tăng thêm `~1.94 s` (`0.375 → 2.320 s`). Đổi lại ở pass 2 (trạng thái ổn định), `sum(per_batch_ms)` giảm mạnh từ `694.5 ms` xuống **`466.8 ms`** (thời gian ngoài `infer_step` chỉ còn `45.1 ms`, tổng pass 2 `511.9 ms`), đẩy throughput đạt **`3907.06 img/s`** (`2.41×`).

---

## 4. Lý do lựa chọn bản Export cuối cùng (`results/s1.json`) và các đánh đổi

- **Tag được export:** `infer-cudnn` ([results/s1.json](../../results/s1.json)), đạt **`X_gpu_img_s = 3907.06 img/s`** (`2.41×` so với baseline `1619.18 img/s`), `batch = 250`, `p50_ms = 57.84 ms`, `p95_ms = 60.59 ms`, `T_cold_s = 2.320 s`, `agreement = 0.9975`, và ở phần train vẫn bảo toàn tốc độ đỉnh ở `infer-b32` (`827.45 img/s`, `1.29×`) với `loss_tail_mean = 1.7277 ≤ 1.15 × 1.8484 = 2.1256` trên mọi lượt đo.
- **Đánh đổi Throughput vs. p95 Latency (phục vụ thiết kế S3):**
  - Ở `baseline` (`batch = 16`), throughput thấp (`1619 img/s`) nhưng `p95 = 6.76 ms`. Ở `infer-cudnn` (`batch = 250`), throughput tăng `2.41×` lên `3907 img/s` trong khi `p95` tăng lên `60.59 ms` — vẫn nằm rất an toàn dưới ngưỡng SLO `200 ms` (chỉ chiếm `~30.3%` ngân sách latency, còn dư `~139 ms` cho mạng và hàng đợi). Nếu hệ thống ở S3 cần biên độ trễ chặt hơn cho hàng đợi, có thể cấu hình kích thước batch nhỏ hơn (ví dụ `128`) với đánh đổi throughput giảm nhẹ.
- **Thành phần của `T_cold_s = 2.320 s`:**
  - Bao gồm: (1) nạp `state_dict` ResNet-18 từ CPU lên GPU và gọi `.eval()` trong `prepare_for_inference`, (2) nạp batch `uint8` đầu tiên từ pinned host memory lên GPU, và (3) chạy pass 1 đầu tiên kích hoạt `cuDNN benchmark` autotuning cho toàn bộ hình dạng tầng của `INFER_BATCH = 250` trước `torch.cuda.synchronize()`.
