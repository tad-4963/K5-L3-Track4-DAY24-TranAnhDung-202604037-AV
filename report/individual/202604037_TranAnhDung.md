# Báo cáo Day 24 · AV · Hợp nhất cảm biến và dự đoán chuyển động

- **Họ tên:** Trần Anh Dũng
- **MSSV:** `202604037`
- **Môi trường:** Python `3.12.7`, NumPy `2.3.3`, pytest `8.4.2` (chạy offline trên CPU)
- **Commit chẩn đoán trước reveal:** `5ae7848` (`docs(av): record diagnosis before reveal`)
- **Mã băm lời giải (`solution_sha`):** `e82364ac9492` (đồng nhất xuyên suốt `check`, `predict A/B/C`, `A`, `B`, `C`, `diagnose`, `reveal`)
- **Tệp kết quả máy sinh:** `src/av/results.json`, `src/av/results/A.csv`, `src/av/results/B.csv`, `src/av/results/C.csv`, `src/av/results/runs.csv`
- **Tổng hợp verifier (`python verify.py --mssv 202604037 --rerun`):** **60/60 mục PASS** (0 `FAIL`, 0 `WARN`) — `NIS/dof = 1.05563` (`[0.6, 1.6]`), `rmse_pos = 0.69909 m` (≤ `0.894`), `mota = 0.75693` (≥ `0.677`), `HOTA = 0.62226` (≥ `0.560`), `IDF1 = 0.80234` (≥ `0.703`), `nis_in_band = 0.96045` (≥ `0.762`), `nees_in_band = 0.65330` (≥ `0.540`), `fde6 = 1.22231 m` (≤ `1.775`), `diagnosis_accuracy = 0.75000` (≥ `0.75`), pytest `30 passed, 1 skipped`, chạy lại A/B/C/diagnose khớp trong dung sai `0.0001`.

> Mọi số liệu thực nghiệm trong báo cáo trích trực tiếp từ tệp JSON/CSV do CLI sinh ra trên kịch bản mô phỏng 2D **FusionNight** (36 s, cao tốc 3 làn đêm mưa, tốc độ ego ~11 m/s) với 4 seed `tuning` và 4 seed `eval` sinh từ MSSV `202604037`. Không suy diễn trực tiếp kết quả mô phỏng sang xe thật.

---

## A · Lag bộ đệm và độ tươi dữ liệu

### 1. Dự đoán ban đầu (ghi trước khi chạy TN A)
- **Thời điểm ghi (`results.json`):** `2026-12-10T11:52:01.509902+07:00` (`sha = 94473eaeaa02`)
- **Nội dung:** Trong mô phỏng FusionNight (36 s, ego 11 m/s), dùng `time stamp` với lag bộ đệm vượt chênh lệch trễ giữa LiDAR (0,10 s) và radar (0,05 s) từ mốc 0,10–0,15 s sẽ giảm số đo bị bỏ (`n_late`) về gần 0, giảm RMSE vị trí và tăng HOTA, NIS trong dải so với `lag = 0` hay dùng giờ đến (`arrival`); còn lag quá lớn (0,25–0,40 s) làm giảm độ tươi do ngoại suy CV xa hơn theo $v \cdot \Delta t$ nên RMSE tăng lại.

### 2. Bảng kết quả (trung bình trên 4 seed mỗi split, kịch bản sạch)

| Split | Nguồn thời gian | Lag (s) | RMSE vị trí (m) | MOTA | HOTA | IDF1 | NIS trong dải | NIS/dof TB | NEES trong dải | Số đo bỏ `n_late` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tuning | `arrival` | 0,15 | 0,659 | 0,803 | 0,657 | 0,852 | 0,960 | 1,094 | 0,607 | 0,0 |
| tuning | `stamp` | 0,00 | 0,616 | 0,830 | 0,716 | 0,852 | 0,961 | 1,072 | 0,767 | 0,0 |
| tuning | **`stamp`** | **0,05** | **0,595** | 0,822 | 0,711 | 0,855 | 0,960 | 1,071 | **0,772** | 0,0 |
| tuning | `stamp` | 0,10 | 0,605 | **0,833** | **0,726** | 0,883 | 0,957 | 1,010 | 0,763 | 0,0 |
| tuning | `stamp` | 0,15 | 0,606 | **0,833** | 0,722 | **0,891** | 0,957 | 1,011 | 0,750 | 0,0 |
| tuning | `stamp` | 0,25 | 0,637 | 0,825 | 0,704 | 0,882 | 0,957 | 1,012 | 0,713 | 0,0 |
| tuning | `stamp` | 0,40 | 0,658 | 0,811 | 0,686 | 0,879 | 0,957 | 1,012 | 0,714 | 0,0 |
| **eval** | **`stamp`** | **0,05** | **0,606** | **0,779** | **0,691** | **0,881** | **0,955** | **1,088** | **0,674** | **0,0** |

- **Tiêu chí chọn trên tuning:** Runner chọn cấu hình có RMSE vị trí trung bình nhỏ nhất trên 4 seed `tuning`, chốt `time_source = 'stamp'`, `lag = 0,05 s` (RMSE = `0,595 m`, giảm `0,064 m` so với `arrival` = `0,659 m`).
- **Kết quả eval tại cấu hình đã chốt (`stamp`, `lag = 0,05 s`):** RMSE = `0,606 m` (≤ ngưỡng `0,894 m`), MOTA = `0,779` (≥ `0,677`), HOTA = `0,691` (≥ `0,560`), IDF1 = `0,881` (≥ `0,703`), NIS trong dải = `0,955` (≥ `0,762`), NIS/dof = `1,088` (trong `[0,6; 1,6]`), NEES trong dải = `0,674` (≥ `0,540`).

### 3. Phép tính định lượng $v \cdot \Delta t$, số đo bị bỏ và đối chiếu dự đoán
- **Phép tính minh họa tại vận tốc ego $v = 11\text{ m/s}$:**
  - Chênh lệch độ trễ danh định giữa cảm biến chậm nhất (LiDAR: `0,10 s`) và nhanh nhất (radar: `0,05 s`) là $\Delta t_{\text{diff}} = 0,05\text{ s}$, tương ứng độ lệch vị trí $v \cdot \Delta t_{\text{diff}} = 11 \times 0,05 = 0,55\text{ m}$. Nếu dùng giờ đến (`arrival`), sai lệch thời điểm tuyệt đối của LiDAR (`0,10 s`) và camera (`0,08 s`) gây lệch hình học $11 \times 0,10 = 1,10\text{ m}$ và $11 \times 0,08 = 0,88\text{ m}$ (chưa kể vận tốc tương đối của xe mục tiêu).
  - Khi tăng `lag` của bộ đệm từ `0,05 s` lên `0,15 s` và `0,40 s`, tracker phải ngoại suy trạng thái CV từ thời điểm $t_k - \text{lag}$ tới $t_k$ trên quãng đường lần lượt $11 \times 0,05 = 0,55\text{ m}$, $11 \times 0,15 = 1,65\text{ m}$ và $11 \times 0,40 = 4,40\text{ m}$. Mọi gia tốc hoặc chuyển làn trong khoảng `lag` không được mô hình CV bắt kịp, khiến RMSE tăng dần từ `0,595 m` (`lag = 0,05 s`) → `0,606 m` (`0,15 s`) → `0,637 m` (`0,25 s`) → `0,658 m` (`0,40 s`), còn NEES trong dải giảm từ `0,772` xuống `0,714`.
- **Liên hệ với `n_late = 0`:** Trên toàn bộ các mức lag (kể cả `lag = 0,00 s`), `n_late = 0,0` do `avsim.runner.run_tracker` chạy theo bước `dt = 0,05 s` (20 Hz) và sắp xếp mọi phép đo sẵn sàng theo `(round(ts, 6), sensor)` trong mỗi bước. Với trễ danh định sạch (radar `0,05 s`, camera `0,08 s`, LiDAR `0,10 s`), khoảng chênh tối đa đúng `0,05 s` = 1 bước chạy nên khi LiDAR/camera có `ts = 0,10 s` đến ở `t = 0,20 s`, thời gian tracker mới ở `0,10 s` (chưa vượt `ts`). Tuy nhiên, tại `lag = 0,00 s` các phép đo cùng mốc không được gom đủ một nhịp đệm nên RMSE (`0,616 m`) và IDF1 (`0,852`) vẫn kém hơn `lag = 0,05–0,15 s`.
- **Đối chiếu dự đoán:** Dự đoán đúng về hai cơ chế chính (`stamp` vượt trội `arrival` về RMSE/HOTA/NEES, và tăng lag quá `0,15 s` làm RMSE tăng do mất độ tươi). Khác với dự đoán ban đầu là điểm tối ưu theo RMSE nằm ở `lag = 0,05 s` (thay vì `0,10–0,15 s`) và `n_late` bằng `0` ngay từ `lag = 0,00 s` nhờ lịch bước 20 Hz; trong khi nếu xét theo HOTA/IDF1 thì `lag = 0,10–0,15 s` vẫn đạt đỉnh (`HOTA = 0,726`, `IDF1 = 0,891`).

---

## B · Dự đoán quỹ đạo và quyết định cảnh báo phanh

### 1. Dự đoán ban đầu (ghi trước khi chạy TN B)
- **Thời điểm ghi (`results.json`):** `2026-12-10T11:53:51.371474+07:00` (`sha = e82364ac9492` trên `solution.py`)
- **Nội dung:** Trên tập FusionNight với horizon 1–6 s, mô hình đa mode (3 mode bám/đổi làn) sẽ có `minFDE` và `brier-minFDE` nhỏ hơn CV và CTRV tại mốc 3–6 s nhờ không bị trung bình hóa khi xe cắt làn, trong khi CV/CTRV dễ miss (`FDE > 2 m`) khi xe chuyển làn; quét $p^*$ trên tuning theo chi phí `4 × bỏ sót + báo giả` sẽ chọn $p^*$ thấp (`0,1–0,2`) do phạt bỏ sót nặng gấp 4 lần báo giả.

### 2. Bảng sai số quỹ đạo theo mô hình và horizon (trung bình trên 4 seed, `lag = 0,05 s`)

| Split | Mô hình | Số dự đoán TB (`n_pred`) | ADE 0,5–6 s (m) | FDE@1 s (m) | FDE@3 s (m) | FDE@6 s (m) | Miss rate (FDE@6 s > 2 m) | minFDE@6 s (m) | brier-minFDE@6 s (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tuning | `cv` | 219,0 | 1,261 | 0,594 | 1,162 | 2,137 | 0,316 | 2,137 | 2,137 |
| tuning | `ctrv` | 219,0 | 2,224 | 0,653 | 1,851 | 4,545 | 0,562 | 4,545 | 4,545 |
| tuning | **`multi` ($M=3$)** | 219,0 | **0,763** | **0,392** | **0,717** | **1,234** | **0,198** | **0,790** | **0,949** |
| eval | `cv` | 219,8 | 1,308 | 0,626 | 1,206 | 2,192 | 0,334 | 2,192 | 2,192 |
| eval | `ctrv` | 219,8 | 2,398 | 0,696 | 1,987 | 4,904 | 0,618 | 4,904 | 4,904 |
| **eval** | **`multi` ($M=3$)** | 219,8 | **0,761** | **0,402** | **0,700** | **1,246** | **0,191** | **0,857** | **1,005** |

*(Quy ước so sánh: `multi` dùng $M = 3$ mode trên lưới horizon 0,5–6,0 s bước 0,5 s; khi đối chiếu với benchmark ngoài như Argoverse 2 thường dùng $K = 6$, cần quy đổi cùng số mode và cùng horizon 6 s vì tăng $M$ luôn làm giảm cơ học `minFDE`.)*

### 3. Bảng chi phí cảnh báo phanh của `multi` theo ngưỡng $p^*$ (`cost = 4 × bỏ sót + báo giả`)

| Split | Ngưỡng $p^*$ | Cảnh báo đúng (trên 4 seed) | Lead time TB (s) | Tổng báo giả (4 seed) | Chi phí TB / seed | Tổng chi phí (4 seed) |
|---|---:|---:|---:|---:|---:|---:|
| tuning | 0,05 | 4 / 4 | 1,88 | 42 | 10,50 | 42,0 |
| tuning | 0,10 | 3 / 4 | 0,27 | 18 | 5,50 | 22,0 |
| tuning | 0,20 | 3 / 4 | 0,27 | 13 | 4,25 | 17,0 |
| **tuning (chọn)** | **0,30** | **3 / 4** | **0,27** | **10** | **3,50** | **14,0** |
| tuning | 0,50 | 0 / 4 | N/A | 5 | 5,25 | 21,0 |
| **eval** | **0,30** | **1 / 4** | **0,10** | **16** | **7,00** | **28,0** |

### 4. Phân tích & đối chiếu dự đoán
- **So sánh 3 mô hình quỹ đạo (cùng điều kiện `lag = 0,05 s`, 4 seed sạch):**
  - Trên `eval`, `multi` đạt `ADE = 0,761 m` và `FDE@6 s = 1,246 m` (≤ ngưỡng `1,775 m`), giảm 42% ADE và 43% FDE@6 s so với `cv` (`1,308 m` / `2,192 m`) và giảm 68% ADE so với `ctrv` (`2,398 m` / `4,904 m`). Miss rate giảm từ `0,334` (`cv`) và `0,618` (`ctrv`) xuống `0,191` (`multi`).
  - `ctrv` tệ hơn `cv` trên cao tốc vì tốc độ quay $\omega$ ước lượng từ cửa sổ 1 s bị nhiễu khi xe chỉ lắc nhẹ trong làn hoặc đang kết thúc đổi làn; nhân với horizon 6 s làm quỹ đạo cong lệch khỏi hình học làn đường. Ngược lại, `multi` neo các mode vào tâm làn theo tọa độ Frenet nên giữ sai số ngang nhỏ ở horizon xa.
- **Đối chiếu $p^* = 0,30$ với mốc $0,20$ và độ hiệu chỉnh xác suất:**
  - Trên `tuning`, cả $p^* = 0,20$ và $p^* = 0,30$ đều đạt `3/4` cảnh báo đúng với cùng `lead time TB = 0,27 s`, nhưng $p^* = 0,30$ giảm tổng báo giả từ `13` xuống `10`, giúp chi phí TB giảm từ `4,25` xuống `3,50` (tổng chi phí `14` vs `17`). Do đó runner chọn $p^* = 0,30$ trên tuning.
  - Tuy nhiên trên `eval`, $p^* = 0,30$ chỉ cảnh báo đúng `1/4` seed (`lead = 0,10 s`, 16 báo giả, chi phí TB `7,00`). Điều này phản ánh hai hạn chế:
    1. **Xác suất viết tay chưa hiệu chỉnh tốt:** Trên `eval`, `brier-minFDE@6 s = 1,005 m` so với `minFDE@6 s = 0,857 m`, chênh lệch $(1 - p_{\text{best}})^2 = 0,148 \Rightarrow p_{\text{best}} \approx 0,62$. Do `prior = (0,8, 0,1, 0,1)` ưu ái mạnh mode giữ làn và chỉ dựa vào vận tốc ngang tức thời $v_d$ (với `v_lat = 0,6 m/s`, `sigma_vd = 0,4 m/s`), xác suất mode cắt làn chỉ vượt `0,30` khi xe đã có $v_d$ khá lớn — làm `lead time` ngắn (`0,10–0,27 s`) và dễ bỏ sót nếu xe cắt làn muộn hoặc chậm; trong khi nhiễu $v_d$ của track vẫn tạo báo giả khi xe dao động gần vạch làn.
    2. **Khác biệt giữa ADE và chi phí cảnh báo phanh:** ADE/FDE đo sai số hình học trung bình trên tất cả track và mọi thời điểm (`n_pred ≈ 220`), nơi phần lớn xe đang đi thẳng nên `multi` có ADE rất thấp (`0,761 m`). Trong khi đó, quyết định phanh chỉ xoay quanh sự kiện hiếm (xe làn bên vượt vạch làn ego trong 3 s với `TTC < 3 s`, cảnh báo hợp lệ trong cửa sổ 3,5 s trước xâm nhập) và phụ thuộc trực tiếp vào độ hiệu chỉnh xác suất $p$ ở giai đoạn đầu chuyển làn.
- **Đối chiếu dự đoán:** Dự đoán đúng về thứ hạng mô hình (`multi` vượt trội `cv` và `ctrv` ở `ADE`, `FDE@3/6 s`, `minFDE`, `brier-minFDE`). Khác với dự đoán ban đầu về ngưỡng $p^*$: trên tuning, $p^* = 0,30$ (không phải `0,1–0,2`) tối ưu chi phí vì ở `0,1–0,2` lượng báo giả tăng mạnh (`18` và `13`) trong khi không giảm được số lần bỏ sót (`3/4` như `0,30`).

---

## C · Chẩn đoán lỗi cảm biến và đánh giá sau reveal

### 1. Dự đoán ban đầu & mốc chứng cứ quy trình
- **Dự đoán ban đầu (`2026-12-10T11:54:24.275654+07:00`):** Trên innovation bỏ-một-cảm-biến của FusionNight, lỗi `dropout` (LiDAR) xuất hiện sớm nhất qua khoảng trống > 1 s giữa hai time stamp; lỗi `bias` (radar/camera) tạo trung bình innovation lệch đều làm GLR bias vượt ngưỡng và làm mất tính trắng của chuỗi innovation; lỗi `latency` (camera) tạo innovation tỷ lệ với đạo hàm theo thời gian $g$ của phép đo nên GLR latency phát hiện được và ước lượng $\hat{\tau}$ bằng quét NIS giúp giảm `pre_nis_mean` và cải thiện MOTA/RMSE sau bù.
- **Mốc commit trước reveal:** `5ae7848` (`docs(av): record diagnosis before reveal`)
- **Thời điểm `diagnose`:** `2026-12-10T11:57:35.886210+07:00`
- **Thời điểm `reveal`:** `2026-12-10T11:59:38.950754+07:00` (`diagnose` < `reveal`, cùng `solution_sha = e82364ac9492`)
- **Chọn cấu hình trên tuning:** Runner chọn `refine_tau = True` (RMSE sau bù trên tuning `0,663 m` thấp hơn `refine_tau = False` là `0,684 m`, độ đúng chẩn đoán `0,75`).

### 2. Bảng đối chiếu trên 4 hàng `eval` (`results/C.csv`, `lag = 0,05 s`, `refine_tau = True`)

| Seed eval | Lỗi thật (sau reveal) | `diagnosis` (top-1) | `applied` (chọn bởi `fit_score`) | `correct` | `onset_error` (s) | $\hat{\tau}$ (s) | `pre_rmse` → `rmse` (m) | `pre_mota` → `mota` | `pre_nis_mean` → `nis_mean` | NIS in-band | NEES in-band | HOTA | IDF1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3880103950621095937` | `lidar bias` (`onset=9,24 s`, `dx=1,6, dy=-1,0`) | `radar bias` (`onset=16,40 s`, `score=252,79`) | `lidar bias` | `False` | `None` | `None` | 0,660 → **0,628** | 0,691 → **0,900** | 1,050 → 1,049 | 0,964 | 0,733 | 0,737 | 0,946 |
| `2641037852789875739` | `radar latency` (`onset=9,53 s`, `+0,40 s`) | `radar latency` (`onset=9,50 s`, `score=112,97`) | `radar latency` | `True` | **0,03** | **0,384** | 0,652 → 0,867 | 0,785 → 0,725 | 1,180 → **1,062** | 0,965 | 0,627 | 0,591 | 0,773 |
| `15202566223254187466` | `camera latency` (`onset=11,02 s`, `+0,50 s`) | `camera latency` (`onset=11,55 s`, `score=27,70`) | `camera latency` | `True` | **0,53** | **0,514** | 0,576 → 0,684 | 0,769 → 0,666 | 1,078 → **1,043** | 0,957 | 0,679 | 0,566 | 0,688 |
| `16248734115055527292` | `camera dropout` (`onset=11,49 s`, 3 cửa sổ) | `camera dropout` (`onset=25,45 s`, `score=2,80`) | `radar bias` | `True` | 13,96 | `None` | 0,535 → 0,714 | 0,872 → 0,789 | 1,045 → 1,075 | 0,957 | 0,410 | 0,653 | 0,832 |
| **Trung bình eval** | — | — | — | **0,750** | — | — | 0,606 → **0,723** | 0,779 → **0,770** | 1,088 → **1,057** | **0,961** | **0,612** | **0,637** | **0,810** |

### 3. Tín hiệu chẩn đoán, phân tích ca đúng/sai và giới hạn dropout
- **Tín hiệu và đoạn code liên quan:**
  - *NIS bỏ từng cảm biến (leave-one-out):* `av_lab/scaffold.py::loo_innovations` chạy 3 tracker ở chế độ `passive=(code,)` (dựng track từ 2 cảm biến còn lại, giám sát cảm biến thứ 3 với `monitor_gate = 60.0`) để tránh cảm biến lỗi kéo track theo nó; sau đó `av_lab/solution.py::diagnose` chuẩn hóa $nn = \nu / \sigma$ và $gn = g / \sigma$, tính tổng tích lũy ngược để tìm GLR `bias` ($|\sum nn|^2 / n_{\text{tail}}$) và GLR `latency` ($(\sum gn \cdot nn)^2 / \sum |gn|^2$ với $\tau \in (0,1; 1,0)\text{ s}$).
  - *Độ trắng innovation:* `av_lab/solution.py::innovation_whiteness` đo tự tương quan mẫu $\rho[k]$ ($k = 1 \dots 20$) so với biên $\pm 1,96/\sqrt{N}$; khi cảm biến có bias hoặc latency, innovation lệch có hệ thống theo thời gian làm $\rho[k]$ vượt biên ở nhiều lag (`white = False`).
  - *Tinh chỉnh độ trễ:* `av_lab/solution.py::estimate_time_offset` quét $\tau \in [0; 0,60]\text{ s}$ qua `scaffold.nis_scan_runner` bằng trung vị NIS/dof và nội suy parabol 3 điểm, cho $\hat{\tau} = 0,384\text{ s}$ (so với `0,40 s` thật) và $\hat{\tau} = 0,514\text{ s}$ (so với `0,50 s` thật).
- **Phân tích lỗi đoán sai và sai thời điểm trên eval:**
  - *Seed `3880103950621095937` (đoán nhầm `radar bias` thay vì `lidar bias`):* Khi LiDAR bị lệch lớn (`dx = 1,6 m, dy = -1,0 m`), trong nhánh leave-one-out bỏ radar, track dựng từ LiDAR + camera bị kéo mạnh về phía LiDAR lỗi nên innovation của radar sạch lại mang độ lệch ngược lớn và tần suất 20 Hz gấp đôi LiDAR tạo `score = 252,79` cao hơn `lidar bias`. Điểm đáng chú ý là bước `run_fixed` thử top-3 giả thuyết và chọn `applied = lidar bias` theo `fit_score`, nhờ đó `mota` tăng mạnh từ `0,691` lên `0,900` và `rmse` giảm từ `0,660 m` xuống `0,628 m`.
  - *Seed `16248734115055527292` (đúng `camera dropout` nhưng `onset_error = 13,96 s`):* Lỗi thật có 3 cửa sổ mất tín hiệu gián đoạn (`[11,49–13,75]`, `[18,49–20,77]`, `[25,49–28,19]`). Code `diagnose` lấy khoảng trống lớn nhất (`argmax(diffs)` = `2,70 s` ở cửa sổ 3, `onset = 25,45 s`) thay vì khoảng trống đầu tiên vượt `1,0 s` (`11,49 s`). Ngoài ra, vì `run_fixed` chỉ thử các ứng viên `bias/latency`, nó áp nhầm ứng viên phụ `radar bias` làm `mota` giảm nhẹ (`0,872 → 0,789`).
  - *Hai seed latency (`2641037852789875739` và `15202566223254187466`):* Chẩn đoán đúng loại lỗi, `onset_error` rất nhỏ (`0,03 s` và `0,53 s`), `nis_mean` đều cải thiện rõ về gần 1 (`1,180 → 1,062` và `1,078 → 1,043`). Tuy nhiên, việc bù latency trong `run_fixed` buộc phải tăng độ trễ bộ đệm thêm $\hat{\tau}$ (`lag + tau_hat ≈ 0,43–0,56 s`), làm giảm mạnh độ tươi khi ngoại suy CV tới $t_k$ (tương tự cơ chế TN A) nên `rmse` sau bù lại cao hơn `pre_rmse` (`0,652 → 0,867 m` và `0,576 → 0,684 m`).
- **Giới hạn của coast và gating với dropout:** Khi một cảm biến mất hẳn tín hiệu (`dropout`), bộ lọc chỉ có thể coast theo mô hình CV tối đa `max_coast = 1,5 s` (hoặc cho tới khi $P_{xx} > 100\text{ m}^2$). Nếu cửa sổ dropout dài hơn `1,5 s` (như `2,26–2,70 s` ở seed 4) và không có cảm biến khác phủ cùng vùng nhìn, track sẽ bị hủy (`prune`) rồi tạo ID mới khi tín hiệu quay lại (gây FN và IDSW); còn nếu hiệp phương sai $P$ phình quá lớn trong lúc coast, cổng $\chi^2$ trở nên quá rộng khiến dễ ghép nhầm clutter/xe lân cận.
- **Đối chiếu dự đoán:** Dự đoán đúng về cơ chế phát hiện `dropout` (gap > 1 s), `latency` (GLR theo $g$ và quét NIS giảm `nis_mean`) và `bias`. Sai ở hai điểm thực nghiệm chỉ ra: (1) khi bù latency lớn (`0,4–0,5 s`) bằng cách tăng lag bộ đệm, cải thiện tính nhất quán (`nis_mean`) đánh đổi trực tiếp bằng mất độ tươi nên RMSE/MOTA không tự động cải thiện; (2) với bias lớn trên cảm biến chính (LiDAR), leave-one-out của cảm biến tần số cao hơn (radar) có thể bị "vạ lây" cho điểm GLR cao hơn nếu không chuẩn hóa theo số mẫu/cấu trúc chéo.

---

## Giới hạn, Bonus và Tái lập

### 1. Ba giới hạn chính và điều kiện áp dụng kết luận
1. **Khoảng cách mô phỏng đến thực tế của nhiễu radar (sim-to-real):** Trong FusionNight, nhiễu radar được mô hình hóa là Gauss độc lập theo từng trục với $\sigma_r = 1,1(0,25 + 0,004r)\text{ m}$, $\sigma_\theta \approx 0,030\text{ rad}$, $\sigma_{\dot{r}} \approx 0,132\text{ m/s}$ (`NOISE_TUNED`), không có nhiễu đa đường (multipath), phản xạ giả (ghost targets) hay tương quan thời gian. Trên radar thực tế như **Continental ARS408-21**, độ chính xác góc và tầm phụ thuộc mạnh vào chế độ tầm gần/tầm xa, góc lệch khỏi trục (azimuth), điều kiện mưa/mặt đường ướt và hiện tượng gộp/tách cụm mục tiêu (extended targets). Do đó ngưỡng GLR và `NIS in-band = 0,96` trong lab chỉ đúng trong giả định nhiễu Gauss sạch của mô phỏng.
2. **Mô hình động học CV và giả định 3 mode bám làn:** Bộ lọc EKF dùng mô hình CV không ước lượng gia tốc hay yaw-rate, và `predict_multimodal` chỉ xét 3 mode dọc/đổi làn dựa trên $v_d$ tức thời với `prior` cố định. Kết luận của TN B chỉ áp dụng cho cao tốc ít tương tác; trong đô thị (rẽ ngã tư, phanh gấp, tương tác nhường đường giữa nhiều xe) cần mô hình học sâu có ngữ cảnh bản đồ và tương tác (như MTR, QCNet, Wayformer).
3. **Bù latency bằng tăng lag bộ đệm và dropout gián đoạn:** `run_fixed` xử lý latency bằng cách kéo dài `lag` bộ đệm thêm $\hat{\tau}$, làm giảm độ tươi quỹ đạo (thấy rõ ở 2 seed eval latency), thay vì dùng retrodiction/OOSM để giữ đầu ra tươi. Ngoài ra, `diagnose` hiện chọn khoảng trống lớn nhất cho `dropout` thay vì khoảng trống đầu tiên vượt 1 s, nên `onset_error` bị trễ khi dropout xảy ra nhiều đợt.

### 2. Bằng chứng phần Bonus đã hoàn thành
Cả 3 hàm bonus trong `src/av/av_lab/solution.py` đã được cài đặt đầy đủ và vượt qua toàn bộ unit test trong `src/av/tests/test_todos.py` (`30 passed, 1 skipped`, không có test bonus nào bị skip):
- **`ci_fuse` (+3):** Hợp nhất hai ước lượng tương quan chưa biết bằng Covariance Intersection trên lưới `n_grid = 101` cực tiểu hóa $\text{trace}(P)$; kiểm chứng `P` đối xứng xác định dương, $\text{trace}(P) \le \min(\text{trace}(P_a), \text{trace}(P_b))$ và bảo toàn tính nhất quán ($P \succeq P_{\text{KF}}$).
- **`oosm_reprocess` (+3):** Chèn phép đo đến muộn vào đúng thứ tự thời gian trong lịch sử `history`, phục hồi snapshot ngay trước vị trí chèn bằng `copy.deepcopy` và chạy lại tuần tự `predict`/`update`, đồng thời báo `ValueError` nếu phép đo không thực sự đến muộn.
- **`cusum` (+3):** Bộ phát hiện trôi một phía $g_k = \max(0, g_{k-1} + s_k - \nu)$ với ngưỡng báo động $h$, vượt qua bài kiểm dịch chuyển bậc thang (báo động tại chỉ số 53, không báo giả trên chuỗi sạch).

### 3. Tái lập và ghi chú sử dụng AI
- **Lệnh kiểm thử & chạy lại:**
  ```powershell
  cd src/av
  python -m pytest -q tests
  python verify.py --mssv 202604037 --rerun
  ```
- **Ghi chú dùng AI:** Sử dụng trợ lý AI để hỗ trợ kiểm tra công thức toán học (Jacobian cực, Joseph form, GLR), rà soát cấu trúc mã nguồn, tự động tổng hợp bảng số liệu từ CSV/JSON và soạn thảo báo cáo; toàn bộ mã nguồn, kết quả thí nghiệm và giải thích đã được kiểm chứng trực tiếp bằng `pytest` và `verify.py`.
