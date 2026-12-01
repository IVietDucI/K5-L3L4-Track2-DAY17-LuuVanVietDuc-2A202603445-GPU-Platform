# Ngăn xếp Phần cứng – Phần mềm GPU (S1 Stack)

Tài liệu này mô tả ngăn xếp thực thi trên máy đo S1 dựa trên thông số ghi nhận trong [results/env.json](../../results/env.json) và phân tích các ràng buộc tương thích ở ranh giới giữa Driver, CUDA Runtime và kiến trúc GPU.

## 1. Sơ đồ ngăn xếp từ phần cứng đến ứng dụng

```mermaid
flowchart TB
  APP["Tầng Ứng dụng & Benchmark<br/>lab/s1/pipeline.py ↔ lab/s1/bench.py (FROZEN)"]
  FW["Tầng Framework & Thư viện Python<br/>Python 3.13.17 · PyTorch 2.14.1+cu126 · torchvision 0.29.1"]
  CUDA["Tầng CUDA Runtime & Math Libraries (trong wheel PyTorch)<br/>CUDA Runtime 12.6 (cudart) · cuDNN 9.10.2 (91002) · cuBLAS"]
  DRV["Tầng Driver Hệ điều hành<br/>NVIDIA Display Driver 610.62 (WDDM / nvcuda.dll · CUDA Driver API)<br/>Windows 11 AMD64 · 16 logical CPUs"]
  HW["Tầng Phần cứng GPU<br/>NVIDIA GeForce GTX 1650 with Max-Q Design<br/>4096 MiB GDDR · Kiến trúc Turing TU117 · Compute Capability 7.5 (sm_75)"]

  APP --> FW --> CUDA --> DRV --> HW
```

### Bảng tổng hợp các tầng trên máy đo

| Tầng | Thành phần cụ thể (từ `results/env.json`) | Vai trò trong pipeline S1 |
|---|---|---|
| Phần cứng GPU | `NVIDIA GeForce GTX 1650 with Max-Q Design`, `4096 MiB` VRAM, `capability: [7, 5]` (`sm_75`, kiến trúc Turing `TU117`) | Thực thi các kernel CUDA `FP32`/`FP16` (lưu ý `TU117` không có Tensor Core như `TU104` trên Tesla T4); lưu trữ tensor trọng số, activation và batch ảnh trong VRAM 4 GiB. |
| CPU & Host OS | `Windows 11`, `AMD64`, `cpu_count: 16` | Chạy tiến trình Python chính, đọc dữ liệu `cifar10k.npz`, khởi tạo `spawn` worker (nếu `NUM_WORKERS > 0`), thực hiện tiền xử lý CPU (nếu có) và điều phối copy H2D/D2H qua PCIe. |
| NVIDIA Driver | Driver `610.62` (`nvcuda.dll` trên Windows WDDM) | Quản lý thiết bị vật lý, cấp phát bộ nhớ GPU, lập lịch context và cung cấp **CUDA Driver API** làm cầu nối ổn định cho các bản CUDA Runtime. |
| CUDA Runtime & Math Libs | `torch_cuda: "12.6"`, `cudnn: 91002` (cuDNN `9.10.2`), cuBLAS | Đóng gói sẵn trong wheel PyTorch; cung cấp `cudart`, các hàm cấp phát/stream/event và các kernel tích chập/tối ưu hóa cho ResNet-18. |
| Framework & Pipeline | `Python 3.13.17`, `torch 2.14.1+cu126`, `torchvision 0.29.1`, [lab/s1/pipeline.py](../../lab/s1/pipeline.py) | Xây dựng đồ thị tính toán PyTorch, autograd, optimizer `SGD`, DataLoader và gọi hàm thực thi trong [lab/s1/bench.py](../../lab/s1/bench.py). |

---

## 2. Trả lời các câu hỏi tương thích Stack

### Câu hỏi 1: Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Cơ chế phân tầng:** Wheel PyTorch (`+cu126`) mang theo **CUDA Runtime (`cudart`)** và các thư viện toán học ở không gian người dùng (user-space), còn hệ điều hành cài đặt **NVIDIA Driver** (`nvcuda.dll` trên Windows hoặc `libcuda.so` trên Linux) cung cấp **CUDA Driver API**. CUDA yêu cầu phiên bản Driver phải đạt tối thiểu mức mà CUDA Runtime đòi hỏi (tương thích ngược của Driver với Runtime cũ hơn, không có chiều ngược lại nếu thiếu gói tương thích riêng).
- **Lỗi xảy ra:** Khi wheel PyTorch đóng gói CUDA Runtime mới hơn mức driver hiện tại hỗ trợ, quá trình khởi tạo CUDA thất bại ngay lúc gọi `torch.cuda.is_available()` (trả về `False`) hoặc khi khởi tạo thiết bị CUDA (`.to("cuda")`), kèm mã lỗi CUDA Driver/Runtime **`cudaErrorInsufficientDriver` (mã lỗi 35)** với thông báo điển hình từ PyTorch/CUDA:
  - `CUDA driver version is insufficient for CUDA runtime version`
  - hoặc `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx ...`
- **Vị trí lỗi trong ngăn xếp:** Lỗi nằm ở **ranh giới giữa tầng CUDA Runtime (đóng gói trong wheel PyTorch) và tầng CUDA Driver API (NVIDIA Display Driver của hệ điều hành)** trong bước bắt tay kiểm tra phiên bản (`cuInit` / `cudaGetDeviceCount`). Trên Windows và GPU dòng GeForce, không có gói *CUDA Forward Compatibility* như trên Linux datacenter, nên cách khắc phục duy nhất là nâng cấp NVIDIA Driver hoặc cài wheel PyTorch build cho phiên bản CUDA thấp hơn tương thích với driver hiện có.

### Câu hỏi 2: Một image chỉ build cho `sm_90` chạy trên GPU của máy này sẽ ra sao?

- **Bối cảnh kiến trúc:** GPU của máy này là `GTX 1650 with Max-Q Design` thuộc kiến trúc Turing với compute capability **`7.5` (`sm_75`)**, trong khi **`sm_90`** là kiến trúc Hopper (ví dụ H100). Một image/wheel chỉ biên dịch cho `sm_90` tức là `TORCH_CUDA_ARCH_LIST` chỉ chứa mã máy **SASS** cho `sm_90` (và nhiều nhất là mã trung gian PTX `compute_90`), không chứa SASS cho `sm_75` và không có PTX thuộc thế hệ `<= 7.5`.
- **Hệ quả kỹ thuật và thông báo lỗi:**
  1. **Không tương thích nhị phân (SASS) và không thể JIT ngược (PTX):** Mã SASS biên dịch riêng cho kiến trúc `sm_90` dùng tập lệnh phần cứng của Hopper mà nhân Turing `sm_75` không giải mã được. Đồng thời, cơ chế biên dịch JIT từ PTX của NVIDIA Driver chỉ hỗ trợ **tương thích tiến** (*forward compatibility*: PTX `compute_75` có thể biên dịch lên `sm_90`, nhưng PTX `compute_90` không thể hạ cấp xuống `sm_75`).
  2. **Cảnh báo lúc khởi tạo thiết bị PyTorch:** PyTorch kiểm tra capability của thiết bị (`7.5`) so với danh sách kiến trúc trong binary (`sm_90`) và in cảnh báo tương thích kiểu:
     `NVIDIA GeForce GTX 1650 with Max-Q Design with CUDA capability sm_75 is not compatible with the current PyTorch installation. The current PyTorch install supports CUDA capabilities sm_90.`
  3. **Lỗi thực thi khi chạy kernel đầu tiên:** Ngay khi lệnh đầu tiên phóng kernel CUDA lên GPU (ví dụ phép toán tensor `.to("cuda")` hoặc `conv2d`), bộ nạp fatbin của CUDA Runtime/Driver không tìm thấy kernel SASS hay PTX hợp lệ cho `sm_75` và ném ngoại lệ:
     `RuntimeError: CUDA error: no kernel image is available for execution on the device` (mã lỗi CUDA **`cudaErrorNoKernelImageForDevice`**, mã 209).
- **Vị trí lỗi trong ngăn xếp:** Lỗi phát sinh tại **ranh giới giữa CUDA Runtime fatbin loader / JIT compiler trong driver và tập lệnh phần cứng GPU (ISA `sm_75`)**. Khắc phục bằng cách dùng bản build PyTorch/image có nhúng kiến trúc `sm_75` hoặc PTX `compute_75` (như wheel chuẩn `2.14.1+cu126`).
