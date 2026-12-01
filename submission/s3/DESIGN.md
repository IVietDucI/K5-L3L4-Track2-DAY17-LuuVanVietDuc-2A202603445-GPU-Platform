# Thiết kế Scale 100× · LogiX-VN Parcel Sorting Vision (S3)

> Tài liệu giải thích thiết kế đi kèm `submission/s3/design.yaml` và 3 tệp manifest trong `submission/s3/manifests/`. Toàn bộ thông số tính toán đối chiếu trực tiếp với số đo thực nghiệm tại `results/s1.json` và `results/s2.json`.

## 1. Ứng dụng và tải (1× → 100×)

- **Bài toán:** Phân loại ảnh kiện hàng theo thời gian thực trên băng chuyền tự động tại các trạm phân loại của **LogiX-VN**. Mỗi ảnh cắt từ camera kiện hàng (định dạng `uint8`, kích thước `32×32×3 = 3.072 byte`) tương ứng **1 request**.
- **Quy đổi tải 1× → 100×:**
  - **1 trạm (1×):** Gồm 4 làn băng chuyền tốc độ cao, mỗi làn đạt đỉnh 30 kiện/giây → tổng tải đỉnh 1 trạm là `4 × 30 = 120 RPS`.
  - **100 trạm (100×):**
    - **Peak RPS ($\lambda_{\text{peak}}$):** `12.000 RPS` (giai đoạn flash-sale / ca dỡ hàng buổi tối).
    - **Average RPS ($\lambda_{\text{avg}}$):** `4.000 RPS` (tỷ lệ `peak_to_avg = 3,0`), tương đương `345,6 triệu` kiện hàng/ngày.
- **SLO độ trễ đầu cuối (`p95 ≤ 200 ms`):** Cần gạt khí nén phân làn đặt cách camera `40 cm` trên băng chuyền chạy `2,0 m/s`, cho quỹ thời gian cứng là `0,40 / 2,0 = 200 ms`. Tổng độ trễ đầu cuối gồm: mạng/ingest (`15 ms`) + micro-batching & xếp hàng (`~24,4 ms`) + suy luận GPU (`60,59 ms` theo S1) ≈ `100 ms` ở trạng thái ổn định, giữ biên an toàn `~100 ms` cho dao động mạng và biến thiên hàng đợi.

## 2. Phân tích nút thắt từ bằng chứng S1 và S2

- **Nút thắt tiền xử lý & băng thông PCIe (từ S1 — `results/s1.json` & `OPTIMISE.md`):**
  - Ở `baseline` (ResNet-18, `batch = 16`, resize PIL trên CPU), `36,7%` thời gian inference bị nghẽn bởi CPU và truyền `98,3 MB` `float32` qua PCIe (`1.619 img/s`). Khi chuyển sang truyền `uint8` đã pin (`6,14 MB`, giảm 16× băng thông), đẩy resize/normalize lên GPU và bật `cudnn.benchmark` ở `batch = 250` (`infer-cudnn`), thông lượng tăng lên **`3.907,06 img/s` (`2,41×`)**, `p95 = 60,59 ms`, `T_cold_s = 2,3197 s`.
  - Hệ quả thiết kế: Tầng CPU `ingest-gateway` **không** giải nén sang `float32` hay resize ảnh, mà chỉ kiểm tra độ dài/CRC32 và đẩy thẳng payload `uint8` gọn nhẹ vào hàng đợi để tầng GPU tự tiền xử lý.
- **Nút thắt autoscale theo CPU & hiệu quả song song (từ S2 — `results/s2.json` & `FINDINGS.md`):**
  - Với `T_cold_s = 2,320 s`, chính sách `policy_cpu` không kịp scale khi tải tăng đột biến (`scale_changes = 0`), đẩy `p95_wait_s` lên **`136,00 s`** (`94,56%` vi phạm SLO, tổng chi phí `23.579,4`). Trong khi đó, `policy_queue` scale trực tiếp theo độ sâu hàng đợi giữ `p95_wait_s = 2,00 s`, `0,00%` vi phạm SLO và giảm tổng chi phí **58,2×** (còn `405,0`).
  - Ở tầng CPU: tác vụ IO (`w3_remote_call`) đạt `7,02×–7,13×` với `async`/`threads` và băm CRC32/SHA256 (`w2_checksum`) đạt `5,67×` với `threads`, trong khi chia shard bằng `zlib.crc32` đạt mất cân bằng chỉ `1,0233×`. Do đó `ingest-gateway` sử dụng I/O bất đồng bộ và phân vùng khóa bằng CRC32.

## 3. Tính toán Sizing (khớp `submission/s3/design.yaml`)

Áp dụng công thức với mức sử dụng mục tiêu $\rho = 0{,}70$ (dự phòng 30% biên cho dao động tải), Định luật Little $L = \lambda \cdot \text{share} \cdot W$, và lượng request dồn trong thời gian khởi động lạnh $\lambda \cdot \text{share} \cdot T_{\text{cold}}$:

| Tầng | Nút thắt | `share` | Thông lượng 1 replica `X` (RPS) | $\rho$ | `replicas_min` | `replicas_peak` | Độ trễ `W` (s) | `in_flight` $L = \lambda W$ | `T_cold` (s) | Request đến trong `T_cold` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ingest-gateway` | IO | 1,0 | 1.500 | 0,70 | 3 | **12** `ceil(11,43)` | 0,015 | **180** | 1,00 | 12.000 |
| `gpu-infer` | GPU | 1,0 | 3.907,06 | 0,70 | 2 | **5** `ceil(4,39)` | 0,085 | **1.020** | 2,32 | **27.836** |

- **Lưu ý tham chiếu GPU:** Thông lượng `3.907,06 img/s` đo trên **GTX 1650 Max-Q 4 GB** (`sm_75`, không có Tensor Core) được dùng làm **mốc bảo thủ (conservative baseline)** cho GPU đích **NVIDIA T4 (16 GB, có Tensor Core)** trong thiết kế. Trước khi vận hành thực tế trên T4, cần chạy lại `s1 bench` trên T4 để đo lại `X_gpu_img_s` (kỳ vọng cao hơn với FP16 Tensor Core), `p95_ms` và `T_cold_s` (gồm cả thời gian pull image và warmup) nhằm hiệu chỉnh lại `replicas_peak`.
- **Biên dự phòng HPA (`maxReplicas = 8`):** Dù `replicas_peak = 5` đủ tải `12.000 RPS` ở $\rho = 0{,}70$, HPA đặt trần `8` pod để xả nhanh lượng tồn đọng lên tới `27.836` kiện phát sinh trong `2,32 s` khởi động lạnh khi sóng dỡ hàng tăng đột ngột.

## 4. Kiến trúc hệ thống và tín hiệu scale

```mermaid
flowchart LR
    CAM["100 Trạm / 400 Camera<br/>12.000 RPS peak"] --> ING["Tầng 1: ingest-gateway<br/>(Deployment CPU, 3–12 pods)<br/>Validate 3KB uint8 + CRC32"]
    ING --> Q["Redis Streams Queue<br/>(logix-parcels)<br/>Đệm burst & xuất queue_depth"]
    Q --> GPU["Tầng 2: gpu-infer<br/>(Deployment NVIDIA T4, 2–8 pods)<br/>Micro-batch 64/250 + ResNet-18"]
    GPU --> CHUTE["Bộ điều khiển cần gạt<br/>(SLO p95 <= 200 ms)"]
    Q -. "External Metric: queue_depth" .-> HPA["HPA v2 (Prometheus Adapter / KEDA)<br/>Target AverageValue = 250"]
    HPA -. "Scale 2..8 pods" .-> GPU
```

- **Tín hiệu scale tầng `ingest-gateway`:** Scale theo `concurrency` (số request đang xử lý đồng thời, mục tiêu quanh 70% tải), khởi động nhanh (`~1,0 s`).
- **Tín hiệu scale tầng `gpu-infer`:** Scale theo external metric **`queue_depth`** của hàng đợi `logix-parcels` (với giả định cụm cài đặt Prometheus Adapter hoặc KEDA để xuất metric hàng đợi vào Kubernetes External Metrics API), phản ánh đúng kết luận của S2.

## 5. GPU, chia sẻ tài nguyên và quota

- **Loại và số lượng GPU:** **NVIDIA T4** (16 GB VRAM), cấp phát **`1` GPU chuyên biệt (`dedicated`) cho mỗi replica** (`nvidia.com/gpu: 1`).
- **Lý do không chia sẻ GPU (no time-slicing / MIG) ở giờ cao điểm:** Workload phân loại kiện hàng có SLO cứng `200 ms` và chạy batch cố định `250` ảnh. Dùng time-slicing gây tranh chấp ngữ cảnh CUDA và làm nhảy vọt độ trễ `p99`; T4 cũng không hỗ trợ phần cứng MIG (chỉ có từ Ampere A100/A30 trở lên).
- **Quota khi dùng chung cụm với các nhóm khác:** Áp dụng `ResourceQuota` cho namespace `logix-sorting` giới hạn tối đa `8` GPU (`requests.nvidia.com/gpu: "8"`), gắn `PriorityClass` mức cao cho tải production và cô lập node GPU bằng taint/toleration hoặc `nodeSelector: nvidia.com/gpu.product: NVIDIA-T4` để job huấn luyện offline không chiếm mất GPU khi HPA cần scale-out.

## 6. Bộ Manifest Kubernetes (`submission/s3/manifests/`)

| Tệp manifest | Đối tượng | Cấu hình cốt lõi |
| --- | --- | --- |
| `deployment-infer.yaml` | `Deployment/logix-gpu-infer` | `replicas: 2`, `nvidia.com/gpu: 1` (số nguyên ở cả `requests` & `limits`), `nodeSelector` chọn `NVIDIA-T4`, cổng `8080` (`http-infer`) và `9090` (`metrics`), `readinessProbe` `/ready:8080` (`initialDelaySeconds: 3`, `periodSeconds: 2`), `livenessProbe` `/healthz:8080`. |
| `service-infer.yaml` | `Service/logix-gpu-infer` | `ClusterIP` khớp selector `app: logix-gpu-infer`, `tier: gpu-inference`; ánh xạ cổng `80 → 8080` và `9090 → 9090`. |
| `hpa-infer.yaml` | `HorizontalPodAutoscaler/logix-gpu-infer-hpa` | `autoscaling/v2`, `minReplicas: 2`, `maxReplicas: 8`, scale theo External metric `queue_depth` (`queue: logix-parcels`, `AverageValue: "250"` — tương ứng 1 batch đầy/pod), `scaleUp` nhanh (`stabilizationWindowSeconds: 0`, tối đa +3 pod/15s), `scaleDown` thận trọng (`stabilizationWindowSeconds: 30`, tối đa −1 pod/30s). |

- **Vai trò của `readinessProbe`:** Endpoint `/ready` chỉ trả `200 OK` sau khi pod đã nạp xong trọng số ResNet-18 lên VRAM **và** chạy warmup `cudnn.benchmark` cho cả 2 kích thước bucket cố định (`64` và `250`). Điều này ngăn Kubernetes đẩy lưu lượng vào pod trong `2,32 s` khởi động lạnh và loại bỏ hiện tượng nghẽn `~2 s` khi cuDNN dò thuật toán lần đầu.

## 7. Phân tích sự cố đặc thù (Failure Modes)

| # | Sự cố (What) | Metric phát hiện (Detect) | Phản ứng hệ thống (Respond) |
| --- | --- | --- | --- |
| 1 | **Chói đèn LED, bụi che ống kính hoặc nhòe chuyển động băng chuyền** làm giảm chất lượng ảnh `32×32`, nguy cơ phân loại sai máng kiện hàng. | `mean(max_softmax_confidence) < 0,55` theo từng làn hoặc `logix_lane_low_confidence_ratio > 0,15` trong 60 giây liên tiếp. | Đẩy kiện có độ tin cậy `< 0,60` sang máng ngoại lệ (quét mã vạch / xử lý thủ công) và bắn cảnh báo kèm `camera_lane_id` cho đội bảo trì trạm. |
| 2 | **Sóng dỡ hàng tăng đột biến** nhanh hơn tốc độ khởi động pod GPU mới (`λ · T_cold = 27.836` kiện trong `2,32 s`). | `queue_depth > 2.500` hoặc `logix_queue_oldest_age_ms > 110 ms` trong khi số pod `Ready` thấp hơn `desiredReplicas` của HPA. | HPA scale-out chủ động theo `queue_depth` tới `maxReplicas = 8`, cài DaemonSet pre-pull image GPU trên node sẵn sàng, và tách luồng các kiện đọc được mã vạch 1D/2D sang bộ định tuyến tất định (bypass GPU). |
| 3 | **Micro-batch đuôi không đủ `250` ảnh** kích hoạt `cudnn.benchmark` dò lại thuật toán ngay lúc chạy (`~2 s` stall), phá vỡ SLO `200 ms`. | `logix_gpu_batch_infer_duration_ms` p99 `> 150 ms` trùng thời điểm `logix_infer_batch_size` nằm ngoài các kích thước đã warmup. | Tự động pad các micro-batch hết thời gian chờ về đúng 2 kích thước bucket cố định (`64` hoặc `250`) đã được pre-warm trước khi `/ready` đạt. |
| 4 | **Khung hình `uint8` bị lỗi/cắt cụt từ camera PoE hỏng** gây lỗi kích thước tensor hoặc hỏng cả batch 250 kiện trên GPU. | `logix_ingest_frame_crc_errors_total > 0` hoặc tốc độ ghi vào dead-letter stream tăng đột biến tại một làn/gateway. | Kiểm tra cứng độ dài `3.072 byte` và mã `CRC32` ngay tại `ingest-gateway` trước khi đưa vào hàng đợi; cô lập khung hình lỗi sang dead-letter stream và đẩy duy nhất kiện đó sang máng ngoại lệ. |

## 8. Chi phí và đánh đổi

- **Đơn giá tham chiếu:** NVIDIA T4 trên cloud khoảng **`$0,50 / GPU-giờ`**.
- **Chi phí GPU theo kịch bản tải (`345,6 triệu` kiện/ngày):**
  - **Mức tối thiểu (2 replica × 24h):** `48 GPU-giờ/ngày` = **`$24,00/ngày`**.
  - **Trần cao điểm liên tục (5 replica × 24h):** `120 GPU-giờ/ngày` = **`$60,00/ngày`**.
  - **Hồ sơ thực tế 24h có autoscale theo `queue_depth` (~68 GPU-giờ/ngày):** **`$34,00/ngày`**, tương đương **`~$0,0001 / 1.000 request`** (`$34,00 / 345.600k request`).
- **Phương án rẻ hơn & đánh đổi:**
  - *Phương án:* Giữ 2 pod nền chạy trên node **On-Demand** (`48 GPU-giờ/ngày`, đảm bảo độ sẵn sàng liên tục), còn các pod mở rộng cao điểm (`replica 3..8`) chạy trên **Spot/Preemptible T4** (giảm ~60–70% đơn giá, còn `~$0,17/GPU-giờ`), giúp giảm chi phí phần mở rộng cao điểm từ `~$10/ngày` xuống `~$3,4/ngày` (tổng còn `~$27,4/ngày`).
  - *Đánh đổi:* Node Spot có rủi ro bị thu hồi đột ngột (cảnh báo trước 30–120 giây). Nếu thu hồi xảy ra đúng lúc sóng dỡ hàng, hàng đợi có thể tăng đột biến trong thời gian pod thay thế khởi động lại; cần kết hợp fallback tự động sang On-Demand khi hết capacity Spot và duy trì máng ngoại lệ cho kiện có mã vạch.
