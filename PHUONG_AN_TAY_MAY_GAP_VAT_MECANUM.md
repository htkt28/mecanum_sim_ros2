# Phương Án Tích Hợp Tay Máy Gắp Phân Loại Khối Hộp Màu Cho Robot Mecanum

Tài liệu lưu trữ phương án thiết kế cơ khí, điện tử và thuật toán tự hành đã thống nhất cho giai đoạn tích hợp cánh tay robot trên nền tảng xe tự hành 4 bánh Mecanum (`ROS 2 Jazzy` + `Raspberry Pi 5` + `ESP32` + `LD14 LiDAR` + `Orbbec Astra Pro`).

---

## 1. Bố Cục Cơ Khí (Giữ Nguyên Khung 2 Tầng Hiện Có)

- **Không dựng thêm Tầng 3:** Tránh hoàn toàn việc 4 cột chống che khuất tia LiDAR và giữ trọng tâm xe thấp, đầm chắc khi phanh hoặc trượt ngang (*strafe*).
- **Vị trí Giá đỡ Tay máy & Camera Orbbec Astra Pro (0% bị che khuất):**
  - **Tầng 1 gốc (`30 × 24 cm`, dày `2 cm`):** `x` từ `-15 cm` đến `+15 cm`, Tầng 2 (`20 × 24 cm`) lùi sát đuôi xe (`-15 cm` đến `+5 cm`).
  - **Giá đỡ cánh tay nối dài phía trước (`7 × 10 cm`):** Lắp chính giữa tâm đầu Tầng 1, nhô ra thêm **`+7 cm`** (`x` từ `+15 cm` đến **`+22 cm`**, ngang `y` từ `-5 cm` đến `+5 cm`). Cánh tay robot **HowToMechatronics 4-DOF `RRRR`** (`Ø9–10 cm`) đặt trên phần giá đỡ này (tâm đế $O_0$ tại `x_xe = +17.0 cm`, `z_sàn = -10.0 cm`, cách mặt trước Tầng 2 `12 cm` và cách LiDAR `~18 cm`).
  - **Giá đỡ thanh ngang `23.5 cm` & Camera Orbbec Astra Pro treo ngược `180°` (`camera_mount:=rear_boom`):**
    - Từ mặt trước cột đứng phía sau bổ sung thanh đỡ ngang dài **`23.5 cm`** song song mặt đất (`z: 46..48 cm`, vươn tới `x_xe = +8.5 cm`), treo ngược Camera **Orbbec Astra Pro (`164.85 × 30 × 40 mm`)** xoay `180°` và chúc xuống **`cam_pitch_deg = 45.0°`** (`cam_yaw_deg = -1.5°`).
    - Tọa độ ngoại tham số chuẩn hóa so với gốc đế tay máy $O_0$: **`cam_dx_m = -0.0977 m`**, **`cam_dy_m = -0.0125 m`**, **`cam_dz_m = +0.3070 m`**, kết hợp bù lệch ngang ngàm kẹp đơn **`grasp_y_offset_m = +0.020 m` (`+2.0 cm`)** giúp kẹp hạ chính xác vào tâm khối hộp `4 × 4 cm`.
    - Vận hành ở chế độ **Hybrid OpenNI2 16-bit IR Depth (`/camera/depth/image_raw`) + V4L2 RGB Shadow-Lift (`Gamma=155, Backlight=2, Brightness=+10, Saturation=118`)** (mở quyền udev 1 lần qua `sudo bash ~/mecanum_sim_ws/enable_astra_udev.sh`), bao quát toàn bộ mặt sàn trước đầu tay máy mà không bị thân tay máy ở `HOME 2` che khuất.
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

### 4.5. Cơ Chế 2 Điểm Home (`HOME 1` → `HOME 2`) Chống Chạm Sàn, Tiếp Cận Odom `20 Hz` & Khiên 3D
- **Điểm `HOME 1` — Thẳng đứng vuông góc (`{90°, 90°, 90°, 90°, CH15}`):**
  - Khi cấp nguồn hoặc đánh thức cánh tay (`W` / `arm_on`), firmware khóa cổ tay **`CH11 = 180°`** ngửa lên trước rồi nhấc riêng khớp Vai **`CH3 → 90°`** khỏi mặt sàn, sau đó mới duỗi **`CH7 → 90°`** trên không (`z > 31 cm`), **`CH11 → 90°`** (`z > 43 cm`) và xoay đế **`CH0 → 90°`** hoàn tất `HOME 1` (không sụt áp, không bao giờ quẹt mỏ kẹp xuống sàn).
- **Điểm `HOME 2` — Tư thế Hình Vuông thu gọn bên sườn phải (`{30°, 8°, 180°, 180°, 90°}`):**
  - Quy trình chuyển từ `HOME 1` về `HOME 2` đi **tuần tự từng khớp một** có dừng nghỉ hoàn toàn `200–300 ms` (`vel = 0`) giữa các bước để tránh va thanh đỡ camera và chống chạm sàn (`min_z_floor >= 7.0 cm`):
    1. **`CH0 → 30.0°`:** Xoay riêng đế sang sườn phải khi 3 khớp trên đang dựng thẳng đứng `90°`.
    2. **`CH3 → 8.0°` (`HOME2_CH3_DEG`):** Hạ vai về đúng phương ngang thực tế (bù xung `540 µs` để kẹp không chúc xuống sàn).
    3. **`CH11 → 180.0°`:** Ngửa riêng cổ tay lên `180°` trước trong khi khuỷu `CH7` vẫn khóa ở `90°`.
    4. **`CH7 → 180.0°`:** Gập riêng khuỷu khép gọn thành Hình Vuông.
    5. **`CH15 → 90.0°`:** Chỉ mở tay gắp sau khi cả 4 khớp `CH0 -> CH3 -> CH11 -> CH7` đã dừng hẳn (nếu đang mang hộp trong chu trình tự động `HOLD_HOME`, giữ chặt `CH15 = 34°` cho tới khi ESP32 xác nhận `#INFO,ARM_HOME_READY` + `0.8 s` ổn định mới mở kẹp).
- **Công thức ánh xạ chính xác từ góc Động học DH $(\theta_1, \theta_2, \theta_3, \theta_4)$ sang góc Servo:**
  $$\text{CH0} = 90^\circ + \theta_1,\qquad \text{CH3} = \theta_2,\qquad \text{CH7} = 90^\circ - \theta_3,\qquad \text{CH11} = 90^\circ + \theta_4$$
- **Tách luồng Thị giác AI (`yolo_bg_worker`) & Điều khiển Tiếp cận Khung gầm `20 Hz` 4 Hướng Chuẩn:**
  - Suy luận `YOLO11n` (`custom_objects.onnx`, `onnx_threads=2`, chia chuẩn `70% Train / 15% Val / 15% Test`, `mAP@0.5 = 96.73%` + cứu hộ vùng tối/ngược sáng `RGB Dominance + HSV`) chạy trên luồng nền riêng, giải phóng hoàn toàn vòng điều khiển bánh xe `_state_machine_tick` chạy đúng **`20 Hz` (`50 ms`)**.
  - Khung gầm Mecanum khóa cứng **4 hướng chuyển động thuần** (Tiến/Lùi `vx`, Trượt ngang `vy`, Xoay `wz` — không đi chéo), đề-pa tức thời qua ngưỡng thắng ma sát nghỉ (`slew_limit_breakaway`: `vx >= 0.072 m/s`, `vy >= 0.082 m/s`, `wz >= 0.058 rad/s`) và chiếu vị trí hộp liên tục theo Odometry `40 Hz` (`lead = 0.06 s`) để phanh mượt ngay trong vùng ngọt IK (`~22 cm`) và chốt gắp chỉ sau `0.35 s + 1 khung tĩnh`.
- **Khiên bảo vệ Động học thuận 3D (`isArmPose3DSafe` ở tần số `200 Hz`):**
  - Bảo vệ toàn diện 7 vùng vật cản 3D: Tầng 2 + LiDAR LD14 phía sau, mặt sàn Tầng 1 `30 × 24 cm`, giá đỡ tay máy `7 × 10 × 2 cm`, cụm Camera Astra treo ngược & thanh đỡ ngang `23.5 cm` phía trên (`z >= 27.5 cm`), 2 bánh Mecanum trước, trụ đế vai và mặt sàn (`z >= -10.0 cm`).

---

## 5. Lệnh Điều Khiển Bật / Tắt / Ngắt Khẩn Cấp Cánh Tay Robot 4-DOF

Hệ thống hỗ trợ bật/tắt cánh tay **không chặn (`Non-Blocking 200 Hz`)** trên ESP32 và ROS 2 (giữ nguyên PID 4 bánh Mecanum `40 Hz` và IMU hoạt động bình thường):

1. **Điều khiển nhanh qua dòng lệnh (trên Laptop hoặc Raspberry Pi 5):**
   ```bash
   ~/mecanum_sim_ws/arm_ctl.sh off        # Gập êm về HOME 2 -> ngắt 16 kênh PWM & khóa OFF
   ~/mecanum_sim_ws/arm_ctl.sh off --now  # Ngắt điện khẩn cấp 0ms tại chỗ & khóa OFF
   ~/mecanum_sim_ws/arm_ctl.sh kill       # Ngắt điện khẩn cấp 0ms tại chỗ & khóa OFF
   ~/mecanum_sim_ws/arm_ctl.sh on         # Mở khóa & khởi động mượt HOME 1 -> HOME 2
   ~/mecanum_sim_ws/arm_ctl.sh toggle     # Đảo trạng thái Bật <-> Tắt
   ~/mecanum_sim_ws/arm_ctl.sh status     # Kiểm tra trạng thái tay máy hiện tại
   ```
   *(Hoặc lệnh ROS 2 trực tiếp: `ros2 run mecanum_description arm_control.py {on|off|kill|toggle|status} [--now]`).*

2. **Tham số khởi chạy `enable_arm` trong `ros2 launch`:**
   ```bash
   ros2 launch mecanum_description box_arm_picker.launch.py enable_arm:=false
   ros2 launch mecanum_description real_robot.launch.py enable_arm:=false
   ```

3. **Nút bấm & Phím nóng trên giao diện Camera HUD (`astra_box_arm_picker.py` / `pi_viewer`):**
   - Nút **`TAY:ON` (xanh lá) / `TAY:OFF` (đỏ)** hoặc phím **`[E]`**: Bật / Tắt an toàn cánh tay.
   - Phím **`[X]`**: Ngắt khẩn cấp `0 ms` toàn bộ xung PWM tại chỗ và khóa cánh tay.



