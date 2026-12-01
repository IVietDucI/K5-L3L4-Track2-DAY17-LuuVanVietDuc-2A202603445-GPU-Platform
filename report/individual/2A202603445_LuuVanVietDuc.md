# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Lưu Văn Việt Đức
- **MSSV:** `2A202603445`
- **Lớp:** `[Điền tên lớp, ví dụ: K5 · L3/L4 · Track 2]`
- **Email:** `[Điền email LMS của bạn]`
- **Link repo bài nộp:** `https://github.com/IVietDucI/K5-L3L4-Track2-DAY17-LuuVanVietDuc-2A202603445-GPU-Platform`
- **Ngày học Day 17 theo lịch lớp:** `[Điền ngày học Day 17, ví dụ: 02/12/2026]`
- **Môi trường S1 và laptop S2:** Cùng một máy laptop Windows 11 (CPU 16 luồng logic, Python `3.13.17` trong `.venv`), GPU local **NVIDIA GeForce GTX 1650 with Max-Q Design** (4 GB VRAM, driver `610.62`, kiến trúc Turing `TU117`, compute capability `sm_75`), cài đặt `torch==2.14.1+cu126` và `torchvision==0.29.1`.
- **Nguồn S1:** Sử dụng 100% số đo chạy thật trên GPU local (`valid: true` tại \[suspicious link removed\]), không dùng fixture dự phòng. Lý do: máy có sẵn GPU NVIDIA được PyTorch CUDA 12.6 nhận diện trực tiếp, chạy qua phép thử ResNet-18 trên CUDA (`torch.Size([1, 10])`) và hoàn tất toàn bộ chuỗi đo S1.

## 2. Tóm tắt cách làm

- **Lộ trình thực hiện:**
  1. **CP1 (Chuẩn bị):** Thiết lập `.venv`, cài `torch==2.14.1+cu126` + `torchvision==0.29.1`, xác minh GPU và môi trường laptop (`results/env.json`, `results/local.json`, `suggested_n_workers = 8`), tải dữ liệu `data/cifar10k.npz` (10.000 ảnh train / 2.000 ảnh test) và khai báo MSSV `2A202603445` trong `submission/student.txt`.
  2. **CP2 (S1 — Một GPU):** Đo `baseline` và `profile_baseline` trước khi sửa mã nguồn; xác định nút thắt ở `move+compute` (batch nhỏ `16`) và bước tiền xử lý PIL trên CPU + copy `float32` (`36,7%` thời gian inference pass 2); thử từng thay đổi độc lập (mỗi tag 1 biến, commit riêng), loại bỏ các bước không giúp ích (`workers-2`, `infer-amp`), chốt cấu hình `infer-cudnn` (`2,41×` inference, `agreement = 0,9975`) và xuất `results/s1.json`.
  3. **CP3–CP4 (S2 — Cụm worker trên laptop):** Điền và commit 9 dự đoán trong `submission/s2/predictions.yaml` (`commit 3307b55`) trước khi chạy `matrix`; sửa `demo_spawn.py` và `executors.py` để đạt 12/12 ô; đo đường scaling W1 (`n = 1, 2, 4, 8`) và fit Amdahl; sửa `shard.py` bằng `zlib.crc32` đạt imbalance `1,0233×`; triển khai `policy_queue` dùng `T_cold_s = 2,320 s` từ S1 và so sánh với `policy_cpu`.
  4. **CP5 (S3 — Thiết kế scale 100×):** Sử dụng trực tiếp thông số đo từ `results/s1.json` và `results/s2.json` để thiết kế hệ thống phân loại kiện hàng **LogiX-VN** quy mô 100 trạm (`12.000 RPS` đỉnh, SLO `p95 ≤ 200 ms`), viết `design.yaml`, 3 tệp manifest Kubernetes và tài liệu giải thích `DESIGN.md`.
- **Trạng thái hoàn thành:** Đạt đủ **CP1 → CP5** (`run.py status`: `14/14`; `run.py s3 check`: `19/19`; `11/11` test starter đạt; `FROZEN.sha256` nguyên vẹn).
- **Giới hạn bằng chứng:** Số đo S1 thu trên **GTX 1650 Max-Q 4 GB** (không có Tensor Core) nên đóng vai trò mốc bảo thủ cho thiết kế S3 trên GPU đích **NVIDIA T4**; trước khi triển khai thực tế trên T4 cần đo lại thông lượng, `p95` và `T_cold_s` trên phần cứng đích.

## 3. Kết quả và bằng chứng

### S1 — GPU

- **Tài liệu & kết quả xuất:** \[suspicious link removed\], \[suspicious link removed\], \[suspicious link removed\], \[suspicious link removed\].
- **Baseline & Profile:**
  - Raw benchmark baseline: \[suspicious link removed\] (`640 img/s` train, `1.619 img/s` infer, `p95 = 6,76 ms`, `cold = 0,2 s`, `agreement = 1,000`).
  - Profile summary: \[suspicious link removed\] (`waiting for data = 3,9 ms` vs. `move+compute = 21,7 ms`; Kineto `Self CPU = 1,107 s`, `Self CUDA = 691,102 ms`).
- **Các tag tối ưu đã đo (mỗi tag 1 thay đổi):**
  - `train-b32` (\[suspicious link removed\]): Train `779 img/s` (`1,22×`), Infer `1.415 img/s`.
  - `infer-b32` (\[suspicious link removed\]): Train `827 img/s` (`1,29×`), Infer `2.037 img/s` (`1,26×`).
  - `workers-2` (\[suspicious link removed\]): Train `482 img/s` (`0,75×`), Infer `253 img/s` (`0,16×`, `cold = 7,7 s`).
  - `infer-b250` (\[suspicious link removed\], commit `3e77907`): Infer `1.357 img/s` (`0,84×`), làm lộ rõ thời gian chờ CPU PIL/H2D (`1.003,1 ms`).
  - `infer-amp` (\[suspicious link removed\], commit `60d6807`, revert tại `d441c00`): Infer `724 img/s` (`0,45×`).
  - `infer-gpu-prep` (\[suspicious link removed\], commit `3e6c7ab`): Infer `2.635 img/s` (`1,63×`, `agreement = 0,9965`).
  - **`infer-cudnn` (tag được export — commit `0686923` & `e7c85e0`):** \[suspicious link removed\] → Infer **`3.907,06 img/s` (`2,41×` ≥ sàn `2,0×`)**, `p50 = 57,84 ms`, `p95 = 60,59 ms`, `T_cold_s = 2,320 s`, `agreement = 0,9975`, `loss_tail_mean = 1,728`.
- **Thay đổi không giúp ích (giải thích bằng số đo thực tế):**
  - `workers-2`: Inference tụt từ `2.037` xuống `253 img/s` (`0,16×`), `cold_start_s` vọt từ `0,148 s` lên `7,746 s` do nút thắt ban đầu không nằm ở đọc dữ liệu (`3,9 ms`) và Windows dùng `spawn` tốn chi phí khởi tạo process + tải lại dữ liệu + IPC lớn hơn rất nhiều so với lợi ích song song.
  - `infer-amp`: Inference tụt từ `1.357` xuống `724 img/s` (`0,45×`) do GPU `TU117` (`GTX 1650 Max-Q`) không có Tensor Core phần cứng, khiến `cuDNN 9.10.2` phải chạy kernel FP16 dự phòng kết hợp ép kiểu `fp32 ↔ fp16`.

### S2 — Cụm worker

- **Tài liệu & kết quả xuất:** \[suspicious link removed\], \[suspicious link removed\], \[suspicious link removed\].
- **Commit dự đoán trước khi đo:** Commit **`3307b55`** (`S2: predictions`) lưu `submission/s2/predictions.yaml` (`n_workers: 8`, đủ 9 dự đoán và lý do) trước thời điểm chạy `matrix` (`predictions_mtime <= time`, đạt `3/3`).
- **Các bằng chứng chính:**
  - `demo_spawn` & `matrix` (commit `932660c`): `demo_spawn.py` chạy sạch dưới `spawn` (`[0, 1, 4, 9, 16, 25, 36, 49]`); \[suspicious link removed\] đạt **12/12 ô** (`w1 threads 0,98×`, `w1 processes 2,24×`, `w2 threads 5,67×`, `w2 async 0,96×`, `w3 threads 7,13×`, `w3 async 7,02×`).
  - Scaling W1 (\[suspicious link removed\]): `S(1)=1,000×`, `S(2)=1,636×` (`81,8%`), `S(4)=2,477×` (`61,9%`), `S(8)=2,740×` (`34,3%`); fit phi tuyến Amdahl `s = 0,2562` (trần `~3,90×`).
  - Chia shard (commit `79949de`, \[suspicious link removed\]): 6.000 kiện trên 4 worker (`1.535 / 1.474 / 1.464 / 1.527`), `0` trùng, `0` mất, imbalance **`1,0233×`** (`≤ 1,25×`).
  - So sánh hai policy autoscale (commit `0650afd`, \[suspicious link removed\] vs. \[suspicious link removed\], `T_cold_s = 2,320 s`): `policy_queue` hạ `p95_wait_s` từ `136,00 s` xuống **`2,00 s`**, vi phạm SLO từ `94,56%` xuống **`0,00%`**, chi phí từ `23.579,4` xuống **`405,0`** (giảm `58,2×`), đạt `0,58×–0,87×` mốc tham chiếu trên 6 seed công khai.

### S3 — Thiết kế scale

- **Ứng dụng được chọn:** **LogiX-VN Parcel Sorting Vision** (scale 100× từ 1 trạm lên 100 trạm phân loại kiện hàng, `12.000 RPS` đỉnh, `4.000 RPS` trung bình, SLO `p95 ≤ 200 ms`).
- **Tài liệu & manifest (commit `ff79e52` + commit `DESIGN.md`):**
  - Thông số tính toán (`19/19` check đạt): \[suspicious link removed\].
  - Giải thích đầy đủ 8 câu hỏi thiết kế (Mục 1 → Mục 8): \[suspicious link removed\].
  - Bộ 3 tệp manifest cho tầng GPU inference:
    - \[suspicious link removed\] (`Deployment/logix-gpu-infer`, `nvidia.com/gpu: 1`, `readinessProbe` `/ready:8080`).
    - \[suspicious link removed\] (`Service/logix-gpu-infer`, `ClusterIP`, `80 → 8080`).
    - \[suspicious link removed\] (`HPA v2`, `minReplicas: 2`, `maxReplicas: 8`, external metric `queue_depth`).
- **Phần Bonus (+1 điểm GPU local verification ladder):** Tự thiết lập `.venv` với `PyTorch 2.14.1+cu126` + `torchvision 0.29.1` trên Windows + NVIDIA Driver `610.62`, xác minh nhận `GTX 1650 Max-Q` (`sm_75`) qua `run.py check env` (\[suspicious link removed\]) và chạy thử suy luận ResNet-18 trên CUDA (`torch.Size([1, 10])`) trước khi thực hiện toàn bộ S1.

## 4. Quyết định kỹ thuật

- **Loại bỏ FP16 `autocast` và chuyển tiền xử lý `uint8` lên GPU + `cudnn.benchmark` (S1 — commits `d441c00`, `3e6c7ab`, `0686923`):** Thay vì áp dụng máy móc AMP, phép đo thực tế cho thấy `TU117` không có Tensor Core nên FP16 làm chậm xuống `0,45×`. Đánh đúng vào nút thắt PCIe/CPU bằng pinned `uint8` (`98,3 MB → 6,14 MB`) kết hợp `cudnn.benchmark` đưa thông lượng lên `3.907,06 img/s` (`2,41×`).
- **Băm `zlib.crc32` trên mã kiện đầy đủ thay cho `hash()` mặc định (S2 — commit `79949de`):** Loại bỏ lỗi lệch khóa giữa các tiến trình `spawn` (vốn dùng `PYTHONHASHSEED` ngẫu nhiên) và giảm imbalance xuống `1,0233×`.
- **Autoscale theo `queue_depth` thay vì CPU (S2 & S3 — commits `0650afd`, `ff79e52`):** Chứng minh trực tiếp từ S2 rằng khi có `T_cold_s = 2,320 s`, chỉ số CPU phản ứng quá muộn (`p95 = 136 s`), nên tầng `gpu-infer` trong S3 scale qua HPA v2 theo `queue_depth` kèm biên `maxReplicas = 8`.
- **Con số bảo vệ trong vấn đáp 2 phút:** **`replicas_peak = 5` (pod GPU)** cho tầng `gpu-infer` trong \[suspicious link removed\]:
  - *Nguồn & công thức:* Tính từ $\lceil \lambda_{\text{peak}} \cdot \text{share} / (X \cdot \rho) \rceil = \lceil 12.000 \times 1{,}0 / (3.907{,}06 \times 0{,}70) \rceil = \lceil 4{,}39 \rceil = 5$, trong đó $X = 3.907{,}06$ ảnh/giây đo thật tại `results/s1.json` (`bench_infer-cudnn.json`), $\lambda_{\text{peak}} = 12.000$ RPS (100 trạm × 4 làn × 30 kiện/giây), $\rho = 0{,}70$ (không đơn vị).
  - *Tác động khi đầu vào đổi:* Nếu tải đỉnh tăng gấp đôi lên `24.000 RPS`, cần `ceil(8,78) = 9` pod (phải nâng trần `HPA maxReplicas` và `ResourceQuota`). Ngược lại, nếu triển khai thật trên NVIDIA T4 có Tensor Core giúp thông lượng $X$ tăng gấp đôi lên `~7.800 ảnh/giây`, `replicas_peak` giảm xuống còn `ceil(2,20) = 3` pod, kéo giảm trực tiếp GPU-giờ/ngày và chi phí vận hành.

## 5. Khó khăn và cách xử lý

- **Lỗi mã hóa hiển thị trên PowerShell Windows:** Khi chạy lệnh CLI có ký tự Unicode bị lỗi encoding → đặt `$env:PYTHONUTF8 = '1'` trong phiên PowerShell, mọi lệnh chạy và xuất bảng bình thường.
- **Tải bộ CIFAR-10 từ máy chủ gốc chậm:** Đã tải từ mirror PaddlePaddle, kiểm tra checksum khớp rồi chạy `run.py s1 data` tạo `data/cifar10k.npz` đủ 10.000 ảnh train / 2.000 ảnh test cân bằng 10 lớp.
- **Treo lệnh kiểm tra inline `spawn` trên Windows:** Khi kiểm thử `ProcessPoolExecutor` qua lệnh inline `python -c` thiếu guard `if __name__ == "__main__":` trên Windows dễ bị treo vòng lặp đẻ tiến trình → bỏ kiểm thử inline, sửa đúng chuẩn trong `demo_spawn.py` / `executors.py` và kiểm chứng trực tiếp bằng `run.py s2 spawn` và `run.py s2 matrix` (đạt 12/12 ô).
- **Khác biệt phân biệt chữ hoa/thường tên tệp `DESIGN*` giữa Windows và Linux:** Trên Windows, `S3.glob("DESIGN*")` khớp nhầm cả `design.yaml` → chủ động tạo riêng tệp \[suspicious link removed\] viết hoa đúng chuẩn để đảm bảo đạt kiểm tra trên môi trường chấm Linux.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 và Rubric (`run.py grade` & `run.py status`):**
  - `run.py status`: **14/14** hạng mục đạt.
  - `run.py s3 check`: **19/19** kiểm tra nhất quán đạt.
  - **Điểm phần script ước tính (`run.py grade` — chưa gồm điểm TA):** **`67/67`** (`S1: 25/25`, `S2: 30/30`, `S3: 12/12`; lưu ý ngưỡng speed-up GPU đang ở trạng thái thực hành tạm thời theo thông báo của grader).
  - **Phần điểm TA chấm & vấn đáp (`33` điểm + tối đa `10` điểm bonus):** Chưa chấm; đã chuẩn bị đầy đủ tài liệu phân tích (`STACK.md`, `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md`), lịch sử commit theo từng mốc và bằng chứng bonus GPU local (+1).
- **Khai báo sử dụng công cụ AI (theo `RULES.md`):**
  - *Công cụ đã dùng:* Trợ lý AI (Gemini và coding agent cục bộ).
  - *Mục đích:* Tra cứu tương thích CUDA 12.6 / PyTorch trên Windows, hỗ trợ gỡ lỗi và đề xuất cấu trúc mã nguồn cho `lab/s1/pipeline.py` và `lab/s2/*.py`, kiểm tra cú pháp YAML cho 3 tệp manifest Kubernetes, và gợi ý khung trình bày tài liệu.
  - *Phần tự kiểm chứng:* Toàn bộ lệnh đo (`s1 bench`, `s1 profile`, `s2 matrix`, `s2 scale`, `s2 shard`, `s2 autoscale`, `s3 check`, `grade`) được chạy thật trên máy cá nhân với MSSV `2A202603445`, không chỉnh sửa tay số đo hay tệp khóa `FROZEN.sha256`, tự điền và commit dự đoán S2 (`3307b55`) trước khi đo, và đã tự rà soát, chỉnh sửa nội dung các tệp phân tích và báo cáo để đảm bảo nắm rõ nguồn, đơn vị và ý nghĩa từng con số cho phần vấn đáp.

## 7. Tài liệu tham khảo

- PyTorch — Previous Versions & CUDA 12.6 Wheel Index (`torch==2.14.1`, `torchvision==0.29.1`): https://pytorch.org/get-started/previous-versions/ và https://download.pytorch.org/whl/cu126/ (tham khảo chọn cặp phiên bản PyTorch/torchvision tương thích Python 3.13 trên Windows).
- Kubernetes Documentation — Schedule GPUs (`nvidia.com/gpu` integer resource limits): https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/ (tham khảo cấu hình `deployment-infer.yaml`).
- Kubernetes Documentation — Configure Liveness, Readiness and Startup Probes: https://kubernetes.io/docs/concepts/workloads/pods/probes/ (tham khảo thiết kế `readinessProbe` chờ warmup cho tầng inference).
- Bộ dữ liệu CIFAR-10 (bản sao lưu mirror PaddlePaddle, đã đối chiếu checksum trước khi chạy `run.py s1 data`).