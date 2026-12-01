# Phân tích kết quả Phần ② (S2) · Từ ma trận song song đến cụm tự scale

> Nguồn số liệu: `submission/s2/predictions.yaml` (commit `3307b55`), `results/s2/matrix.json`, `results/s2/scale_w1_processes.json`, `results/s2/shard.json`, `results/s2/autoscale_cpu_sim.json`, `results/s2/autoscale_queue_sim.json` và `results/s1.json` (`T_cold_s = 2.320 s`).

## 1. Dự đoán so với thực đo (`matrix.json`, `n_workers = 8`)

| Workload | Tuần tự (s) | Chế độ | Thực đo (s) | Speed-up đo | Speed-up dự đoán | Chênh lệch (Đo − Dự đoán) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `w1_route_cost` (Python thuần) | 1,9757 | `threads` | 2,0085 | 0,98× | 1,00× | −0,02× |
| `w1_route_cost` (Python thuần) | 1,9757 | `processes` | 0,8824 | 2,24× | 5,00× | −2,76× |
| `w1_route_cost` (Python thuần) | 1,9757 | `async` | 1,9739 | 1,00× | 1,00× | +0,00× |
| `w2_checksum` (C / `sha256`) | 1,5556 | `threads` | 0,2744 | 5,67× | 5,50× | +0,17× |
| `w2_checksum` (C / `sha256`) | 1,5556 | `processes` | 0,6540 | 2,38× | 4,50× | −2,12× |
| `w2_checksum` (C / `sha256`) | 1,5556 | `async` | 1,6142 | 0,96× | 2,00× | −1,04× |
| `w3_remote_call` (IO-bound) | 6,5472 | `threads` | 0,9188 | 7,13× | 7,00× | +0,13× |
| `w3_remote_call` (IO-bound) | 6,5472 | `processes` | 1,4329 | 4,57× | 5,00× | −0,43× |
| `w3_remote_call` (IO-bound) | 6,5472 | `async` | 0,9323 | 7,02× | 7,50× | −0,48× |

### Phân tích các ô khớp và các ô lệch lớn
- **Các ô sát dự đoán:**
  - `w1_route_cost` với `threads` (`0,98×`) và `async` (`1,00×`): mã Python thuần bị khóa bởi Global Interpreter Lock (GIL), chỉ một luồng thực thi bytecode tại một thời điểm nên không tăng tốc (thêm nhẹ chi phí chuyển ngữ cảnh ở `threads`).
  - `w2_checksum` với `threads` (`5,67×` vs. `5,50×`): hàm băm `sha256` triển khai bằng C giải phóng GIL trong lúc tính toán, cho phép 8 thread tận dụng đa nhân với chi phí tạo luồng thấp và dùng chung bộ nhớ.
  - `w3_remote_call` với `threads` (`7,13×`) và `async` (`7,02×`): tác vụ chủ yếu chờ mạng nên cả `threads` (nhả GIL khi chờ socket) và `async` (`asyncio.Semaphore(8)`) đều chồng lấp tốt thời gian chờ IO, tiến gần mốc `8×`.
- **Các ô lệch lớn hơn dự đoán:**
  - `w1_route_cost` (`2,24×` vs. `5,00×`) và `w2_checksum` (`2,38×` vs. `4,50×`) ở chế độ `processes`: thời gian chạy tuần tự gốc khá ngắn (`1,98 s` và `1,56 s`), trong khi Windows tạo tiến trình bằng cơ chế **`spawn`** (khởi chạy lại interpreter Python, import lại module cho từng worker, cộng thêm chi phí serialize/pickle dữ liệu qua IPC). Khoản chi phí cố định này chiếm phần lớn tổng thời gian khi `n = 8`, kéo speed-up xuống thấp hơn nhiều so với kỳ vọng thuần đa nhân.
  - `w2_checksum` ở chế độ `async` (`0,96×` vs. `2,00×`): dự đoán ban đầu đánh giá nhầm rằng hàm C nhả GIL sẽ giúp `async` chạy song song. Thực tế, event loop của `asyncio` vẫn chỉ chạy trên **một OS thread duy nhất** và hàm băm CPU không có điểm `await` nhường quyền, nên các tác vụ vẫn thực thi tuần tự kèm thêm nhẹ overhead của coroutine (`0,96×`).

## 2. Đường scaling W1 và Định luật Amdahl (`scale_w1_processes.json`)

| Số worker `n` | Thời gian đo (s) | Speed-up `S(n) = T(1)/T(n)` | Hiệu suất `S(n)/n` | Phần tuần tự tức thời `s(n)` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2,2698 | 1,000× | 100,0% | — |
| 2 | 1,3872 | 1,636× | 81,8% | 0,2224 |
| 4 | 0,9162 | 2,477× | 61,9% | 0,2049 |
| 8 | 0,8282 | 2,740× | 34,3% | 0,2742 |

- **Ước lượng hệ số tuần tự Amdahl `s`** (theo mô hình $S(n) = \frac{1}{s + (1-s)/n}$):
  - Khớp bình phương tối thiểu phi tuyến trực tiếp trên `n = 1, 2, 4, 8`: **`s = 0,2562`** (trần tăng tốc tiệm cận $1/s \approx 3,90\times$).
  - Hồi quy tuyến tính nghịch đảo ($\frac{1}{S(n)} - \frac{1}{n} = s(1 - \frac{1}{n})$): **`s = 0,2413`** (trần tiệm cận $1/s \approx 4,15\times$).
- **Giải thích sai lệch so với mô hình Amdahl lý tưởng:**
  - Hiệu suất giảm từ `81,8%` (`n = 2`) xuống `61,9%` (`n = 4`) và tụt mạnh còn `34,3%` tại `n = 8`; phần tuần tự ước lượng `s(n)` không giữ hằng số mà tăng từ `0,2049` (`n = 4`) lên `0,2742` (`n = 8`).
  - Nguyên nhân chính là mô hình Amdahl giả định chi phí tuần tự cố định, trong khi thực tế trên Windows **`spawn`** phát sinh thêm chi phí khởi tạo process và truyền thông IPC tăng dần theo `n`, cộng với tranh chấp tài nguyên CPU/cache (hyper-threading và thermal/power throttling trên laptop) khi mở rộng lên 8 tiến trình.

## 3. Chia shard và So sánh chính sách autoscale (`shard.json`, `autoscale_*_sim.json`)

### 3.1. Kiểm chứng chia shard (`n = 4`, 6.000 kiện hàng)

| Rank | Số kiện xử lý | Chỉ số tổng hợp | Giá trị |
| ---: | ---: | --- | ---: |
| 0 | 1.535 | Tổng số kiện xử lý đúng 1 lần | 6.000 |
| 1 | 1.474 | Trùng lặp (`duplicates`) | 0 |
| 2 | 1.464 | Thất lạc (`missing`) | 0 |
| 3 | 1.527 | Hệ số mất cân bằng (`max / mean`) | **1,0233×** (≤ 1,25×) |
| — | — | Tổng thời gian (`wall_s`) | 2,1326 s |

Việc chuyển từ `hash()` mặc định của Python (thay đổi seed theo từng tiến trình) và khóa theo trạm sang băm xác định **`zlib.crc32`** trên mã kiện hàng đầy đủ đảm bảo tính bất biến giữa các process `spawn`, loại bỏ hoàn toàn mất/trùng kiện và đạt độ cân bằng tải `1,0233×`.

### 3.2. So sánh `policy_cpu` (A) và `policy_queue` (B)

Cùng điều kiện mô phỏng: `seed = 1917`, tổng cộng `1.729` tác vụ, sử dụng thời gian khởi động lạnh **`T_cold_s = 2,320 s`** trích từ `results/s1.json` và hàm chi phí $\text{cost} = \text{worker\_seconds} + 0{,}2 \times \text{late\_task\_seconds}$ (phạt thời gian chờ vượt ngưỡng SLO `2,0 s`):

| Chỉ số | `policy_cpu` (A) | `policy_queue` (B) | Nhận xét |
| --- | ---: | ---: | --- |
| `p95_wait_s` | 136,00 s | **2,00 s** | Giảm 68×, đạt đúng ngưỡng SLO 2,0 s |
| Tỷ lệ vi phạm SLO (`> 2,0 s`) | 94,56% | **0,00%** | Không còn tác vụ chờ quá ngưỡng |
| `late_task_seconds` | 116.802,0 s | **0,0 s** | Loại bỏ hoàn toàn phạt trễ |
| `worker_seconds` | 219,0 | 405,0 | Tăng +84,9% tài nguyên tính toán |
| Số lần đổi scale (`scale_changes`) | 0 | 9 | Phản ứng kịp thời theo backlog |
| **Tổng chi phí (`cost`)** | 23.579,4 | **405,0** | **Giảm 58,2× tổng chi phí** |

Trên bộ 6 seed chấm điểm công khai, tỷ số chi phí `policy_queue / reference_cost` đạt **`0,58× – 0,87×`** (tất cả đều thấp hơn nhiều so với ngưỡng tối đa `1,25×`).

### 3.3. Lý do chọn chính sách theo hàng đợi (`policy_queue`)
- `policy_cpu` phản ứng dựa trên mức sử dụng CPU tổng hợp nên không kịp phát hiện sự tích tụ hàng đợi khi có đợt tải tăng đột biến (burst) trong điều kiện `T_cold_s = 2,320 s`; kết quả là số replica giữ nguyên (`scale_changes = 0`), hàng đợi phình lớn khiến `p95_wait_s` lên tới `136,00 s` và chi phí phạt trễ áp đảo (`23.579,4`).
- `policy_queue` tính toán số replica mục tiêu trực tiếp từ độ sâu hàng đợi (backlog), năng lực các worker đã sẵn sàng (`Ready`), số worker đang khởi động (`booting`) và độ trễ khởi động lạnh `T_cold_s`, đồng thời tránh scale-down quá sớm khi tải dao động ngắn. Dù tốn thêm `186 worker-seconds` tài nguyên so với `policy_cpu`, chính sách này triệt tiêu hoàn toàn vi phạm SLO (`0,00%`), giữ `p95_wait_s = 2,00 s` và hạ tổng chi phí xuống còn `405,0`.
