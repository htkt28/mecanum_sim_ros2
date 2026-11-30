# Phương Án Tích Hợp Tay Máy Gắp Phân Loại Khối Hộp Màu Cho Robot Mecanum

Tài liệu lưu trữ phương án thiết kế cơ khí, điện tử và thuật toán tự hành đã thống nhất cho giai đoạn tích hợp cánh tay robot trên nền tảng xe tự hành 4 bánh Mecanum (`ROS 2 Jazzy` + `Raspberry Pi 5` + `ESP32` + `LD14 LiDAR` + `Orbbec Astra Pro`).

---

## 1. Bố Cục Cơ Khí (Giữ Nguyên Khung 2 Tầng Hiện Có)

- **Không dựng thêm Tầng 3:** Tránh hoàn toàn việc 4 cột chống che khuất tia LiDAR và giữ trọng tâm xe thấp, đầm chắc khi phanh hoặc trượt ngang (*strafe*).
- **Vị trí Giá đỡ Tay máy & Camera Orbbec Astra Pro (0% bị che khuất):**
  - **Tầng 1 gốc (`30 × 24 cm`, dày `2 cm`):** `x` từ `-15 cm` đến `+15 cm`, Tầng 2 (`20 × 24 cm`) lùi sát đuôi xe (`-15 cm` đến `+5 cm`).
  - **Giá đỡ cánh tay nối dài phía trước (`7 × 10 cm`):** Lắp chính giữa tâm đầu Tầng 1, nhô ra thêm **`+7 cm`** (`x` từ `+15 cm` đến **`+22 cm`**, ngang `y` từ `-5 cm` đến `+5 cm`). Cánh tay robot **HowToMechatronics 4-DOF `RRRR`** (`Ø9–10 cm`) đặt trên phần giá đỡ này (tâm đế $O_0$ tại `x_xe ≈ +17.0 → +18.5 cm`, cách mặt trước Tầng 2 hơn `12 cm` và cách LiDAR `~18 cm`!).
  - **Khung Camera Orbbec Astra Pro (`17 × 3 × 4 cm`):** Lắp nhô tiếp **`+4 cm`** tính từ mép ngoài giá đỡ tay máy (`x` từ `+22 cm` đến **`+26 cm`**; chiều ngang **`17 cm`** tức `y` từ `-8.5 cm` đến `+8.5 cm`, cao `3 cm`, sâu `4 cm`). Tâm quang học cách gốc $O_0$ khoảng **`cam_dx_m ≈ 0.080 m`, `cam_dz_m ≈ 0.015 m`**, giúp hộp đặt cách đầu camera `5 – 20 cm` rơi trọn vào vùng gắp vàng `14 – 29 cm` của tay máy!
- **Tương tác với LiDAR LD14 ở Tầng 2 (`z ≈ 20.5 cm`):**
  - Giữ nguyên hơn `95%` tầm quét 360°.
  - Khi lắp tay máy thực tế, bật mặt nạ cắt bỏ vùng nhỏ của thân tay máy (`Arm Footprint Mask`) trong `src/mecanum_description/scripts/lidar_scan_filter.py` để Nav2 không nhận nhầm thân tay máy là vật cản.

---

## 2. Cấu Hình Phần Cứng & Sơ Đồ Đấu Nối An Toàn

### 2.1. Cấu hình 5 Servo & Kênh cắm trên `PCA9685`
- **3 khớp chính dưới:** Dùng **`MG996R` bánh răng kim loại** (`180°`).
- **2 khớp cuối trên:** Dùng **`SG90` bánh răng kim loại** (`180°`).
- **Ánh xạ 5 kênh trên `PCA9685` (`{0, 3, 7, 11, 15}`):**
  - **Kênh `0` (`CH0`):** Đế xoay (`Joint 1` — $\theta_1$, `MG996R`)
  - **Kênh `3` (`CH3`):** Khớp Vai (`Joint 2` — $\theta_2$, `MG996R`)
  - **Kênh `7` (`CH7`):** Khớp Khuỷu (`Joint 3` — $\theta_3$, `MG996R`)
  - **Kênh `11` (`CH11`):** Cổ tay gập (`Joint 4` — $\theta_4$, `SG90 kim loại`)
  - **Kênh `15` (`CH15`):** Kẹp gắp (`Gripper` — Đóng/Mở, `SG90 kim loại`)

### 2.2. Sơ đồ Đấu nối Bắc cầu I2C & Cấp nguồn `5V / 8A` (Tốn `0` chân mới trên ESP32)
- **Đấu nối tín hiệu bắc cầu (*Daisy-Chain*):**
  `ESP32 (3V3, GND, SDA=21, SCL=27)` $\longrightarrow$ Đầu 1 `PCA9685` (`0x40`) $\longrightarrow$ Đầu 2 `PCA9685` $\longrightarrow$ `MPU6050` (`0x68`).
- **Đấu nối nguồn động lực Servo tách riêng:**
  - Cọc vít Domino xanh **`V+` / `GND`** trên `PCA9685` cấp bởi **mạch hạ áp `5V / 8A` độc lập**.
  - Bo `ESP32` nhận nguồn sạch qua cáp USB nối với **Raspberry Pi 5** (cách ly hoàn toàn xung dòng của 5 Servo).

---

## 3. Thuật Toán Tự Hành "Gắp 1 – Giao 1" (One-by-One Pick & Deliver)

Không cần chế tạo thêm khay/máng chứa hay cảm biến phụ trên xe; toàn bộ chu trình xử lý thông minh bằng phần mềm ROS 2:

1. **Tìm kiếm & Quy tắc "Bóc vỏ từ ngoài vào trong" (*Nearest-Outer First*):**
   - Xe dùng model **`custom_objects.onnx` (`YOLO11n`, `mAP@0.5 = 99.29%`)** quét các khối hộp màu `4 × 4 cm` dưới sàn.
   - Nếu có nhiều hộp tụ sát nhau một chỗ, thuật toán luôn khóa mục tiêu vào **khối hộp gần mũi xe nhất (nằm ngoài rìa đám hộp)** và ghi nhớ nhãn màu của hộp đó (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`).
2. **Tiếp cận & Gắp thẳng đứng từ trên xuống (*Top-Down Grasp*):**
   - Thân xe dừng cách hộp mục tiêu `15 – 18 cm` (4 bánh Mecanum không chạm vào đám hộp); nếu cần đổi hướng ngón kẹp để lách giữa 2 hộp sát nhau, 4 bánh Mecanum trượt ngang xoay góc tiếp cận quanh hộp.
   - Tay máy 4 bậc `RRRR` hạ kẹp thẳng đứng từ trên cao xuống ($\phi = -90^\circ$).
3. **Tư thế "Ôm Hộp Nép Bên" & Lớp Vật Cản AI (*YOLO Semantic Costmap Layer*):**
   - Sau khi gắp được hộp, khớp đế `Joint 1` xoay gọn sang bên hông **`65° – 75°`** để giữ trọng tâm đầm chắc và nhường **100% tầm nhìn phía trước** cho Camera Astra Pro.
   - Trong suốt quãng đường Nav2 dẫn xe về Trạm, `YOLO11n` tiếp tục phát hiện các khối hộp `4 × 4 cm` khác nằm chắn đường trên sàn (nằm thấp dưới mặt phẳng tia quét LiDAR `20.5 cm`) và bơm tọa độ `(X, Y)` vào **`Local Costmap` của Nav2** (kèm bộ nhớ ngắn hạn trong khung `odom`/`map`) để bộ điều khiển **MPPI Omni** cho xe Mecanum tự động trượt ngang lách qua mượt mà.
4. **Cập Trạm theo Màu & Đặt hàng (Không cần mã ArUco):**
   - Mỗi Trạm đích sử dụng bảng/khay màu tương ứng (**Đỏ, Vàng, Xanh Lá, Xanh Dương**).
   - Nav2 đưa xe tới trước khu vực Trạm (~`35–40 cm`), sau đó Camera Astra Pro dùng bộ lọc màu HSV + Depth để căn chỉnh xe Mecanum trượt ngang khớp chính giữa khay Trạm, đặt hộp xuống rồi quay lại bãi thu gom hộp tiếp theo.

---

## 4. Bảng Tham Số DH Thực Tế & Phương Trình Động Học (4-DOF `RRRR`)

### 4.1. Kích thước đo thực tế trên tay máy
- $l_1 = 9.0\text{ cm}$ (`0.09 m` — chiều cao từ mặt đế $O_0$ lên tâm khớp Vai)
- $a_1 = 2.0\text{ cm}$ (`0.02 m` — độ lệch ngang từ trục xoay Đế $z_0$ tới trục khớp Vai $z_1$)
- $l_2 = 12.0\text{ cm}$ (`0.12 m` — khâu cánh tay trên)
- $l_3 = 12.0\text{ cm}$ (`0.12 m` — khâu cẳng tay)
- $l_4 = 10.0\text{ cm}$ (`0.10 m` — từ trục cổ tay $O_3$ đến tâm khối hộp `4 × 4 cm` khi đang kẹp chặt — *TCP*)

### 4.2. Bảng Standard DH ($\text{Rot}_z(\theta_i)\cdot\text{Trans}_z(d_i)\cdot\text{Trans}_x(a_i)\cdot\text{Rot}_x(\alpha_i)$)

| Khâu $i$ | $\theta_i$ | $d_i$ (cm) | $a_i$ (cm) | $\alpha_i$ |
| :---: | :---: | :---: | :---: | :---: |
| **1** | $\theta_1$ | $l_1 = 9$ | $a_1 = 2$ | $+90^\circ$ |
| **2** | $\theta_2$ | $0$ | $l_2 = 12$ | $0^\circ$ |
| **3** | $\theta_3$ | $0$ | $l_3 = 12$ | $0^\circ$ |
| **4** | $\theta_4$ | $0$ | $l_4 = 10$ | $0^\circ$ |

### 4.3. Động học thuận (Forward Kinematics) trong hệ tọa độ Đế $O_0$
Đặt $\phi = \theta_2 + \theta_3 + \theta_4$ là góc nghiêng của tay kẹp so với mặt phẳng ngang ($\phi = -90^\circ$ tương ứng chụp thẳng đứng từ trên xuống):
$$r = a_1 + l_2\cos\theta_2 + l_3\cos(\theta_2+\theta_3) + l_4\cos\phi$$
$$x = r\cos\theta_1,\qquad y = r\sin\theta_1$$
$$z = l_1 + l_2\sin\theta_2 + l_3\sin(\theta_2+\theta_3) + l_4\sin\phi$$

### 4.4. Động học ngược giải tích (Analytical Inverse Kinematics — Cấu hình Khuỷu nâng *Elbow-Up*)
Cho trước tọa độ tâm hộp $(x, y, z)$ trong hệ $O_0$ và góc chụp $\phi$:
1. **Góc xoay đế:** $\theta_1 = \text{atan2}(y, x)$
2. **Tọa độ tâm cổ tay $O_3$ so với khớp Vai:**
   $$r_w = \sqrt{x^2 + y^2} - a_1 - l_4\cos\phi,\qquad z_w = z - l_1 - l_4\sin\phi$$
3. **Góc khớp Khuỷu ($\theta_3 \le 0$ — khuỷu nâng cao tránh va chạm cản xe):**
   $$\cos\theta_3 = \frac{r_w^2 + z_w^2 - l_2^2 - l_3^2}{2 l_2 l_3},\qquad \theta_3 = -\arccos(\cos\theta_3)$$
4. **Góc khớp Vai & Cổ tay:**
   $$\theta_2 = \text{atan2}(z_w, r_w) - \text{atan2}(l_3\sin\theta_3,\; l_2 + l_3\cos\theta_3)$$
   $$\theta_4 = \phi - \theta_2 - \theta_3$$

### 4.5. Cơ Chế 2 Điểm Home (`HOME 1` → `HOME 2`), Ánh Xạ DH & Khiên Chống Va Chạm 3D
- **Điểm `HOME 1` — Thẳng đứng vuông góc (`{90°, 90°, 90°, 90°, 90°}`):**
  - Khi cấp nguồn / khởi động, mạch băm xung luân phiên từng servo một (chống sụt áp nguồn `5V`) theo trình tự thoát gầm an toàn: **`CH7` duỗi dẫn trước → `CH11` duỗi theo → `CH3` dựng thẳng đứng `90°` → xoay đế `CH0 → 90°` trên trục thẳng đứng → mở kẹp `CH15 → 90°`**, dừng ổn định `0.6 giây` tại đỉnh `z = 43 cm`.
- **Điểm `HOME 2` — Tư thế Hình Vuông thu gọn bên sườn trái (`{170°, 0°, 180°, 0°, CH15_giữ_nguyên}`):**
  - Quy trình chuyển về `HOME 2` (cả sau `HOME 1` khi khởi động lẫn khi thu tay sau khi gắp xong hộp):
    1. *(Nếu tay đang vươn thấp dưới sàn vừa kẹp hộp: tự dựng thẳng `90°` nhấc vật lên cao khỏi sàn & camera trước).*
    2. **`CH0 → 170.0°` đầu tiên:** Đưa toàn bộ cánh tay ra mép ngoài bên hông trái (lệch trước `10°` để cẳng tay lọt trước bánh Mecanum trái).
    3. **`CH15` giữ nguyên trạng thái hiện tại:** Đang mở `90°` giữ `90°`; đang kẹp chặt hộp `35°` giữ nguyên `35°` (không tự mở làm rơi vật).
    4. **Gập tuần tự từ ngọn xuống gốc:** **`CH11 → 0.0°`** *(gập cổ tay vuông góc vào trong)* → **`CH7 → 180.0°`** *(gập khuỷu chúc vuông góc xuống `-12 cm`)* → **`CH3 → 0.0°`** *(hạ vai ngang khép thành Hình Vuông gọn dưới gầm giá đỡ `7 × 10 cm`)*.
- **Công thức ánh xạ chính xác từ góc Động học DH $(\theta_1, \theta_2, \theta_3, \theta_4)$ sang góc Servo:**
  $$\text{CH0} = 90^\circ + \theta_1,\qquad \text{CH3} = \theta_2,\qquad \text{CH7} = 90^\circ - \theta_3,\qquad \text{CH11} = 90^\circ + \theta_4$$
- **Hiệu chuẩn góc chúc Camera & Hành trình Kẹp gắp (`CH15`):**
  - Camera Astra Pro đặt chúc xuống mặt sàn **`cam_pitch_deg = 27.0°`**, định vị chính xác khối hộp `4 × 4 cm` trên mặt sàn liên tục từ `13 cm` đến `30 cm` tính từ tâm `CH0`.
  - **Mở nhả hộp (`GRIP_OPEN_DEG`):** **`90.0°`** | **Đóng kẹp hộp (`GRIP_BOX_DEG`):** **`35.0°`** *(khóa cứng `[35°..92°]` chống cháy/trật răng Servo).*
- **Khiên bảo vệ Động học thuận 3D (`isArmPose3DSafe` ở tần số `200 Hz`):**
  - Bảo vệ toàn diện 6 vùng vật cản 3D: Tầng 2 + LiDAR LD14 phía sau, mặt sàn Tầng 1 `30 × 24 cm`, giá đỡ tay máy `7 × 10 × 2 cm`, cụm Camera Astra `17 × 3 × 4 cm`, 2 bánh Mecanum trước và mặt đất (`z >= -9.5 cm`).


