# 🤖 Mecanum Autonomous Mobile Robot — ROS 2 Jazzy (Gazebo Harmonic & Real Hardware)

[![ROS 2 Distro](https://img.shields.io/badge/ROS_2-Jazzy_Jalisco-blue.svg)](https://docs.ros.org/en/jazzy/)
[![Simulator](https://img.shields.io/badge/Gazebo-Harmonic_(gz--sim8)-orange.svg)](https://gazebosim.org/)
[![Hardware](https://img.shields.io/badge/Hardware-Raspberry_Pi_5_%2B_ESP32-crimson.svg)](https://www.raspberrypi.com/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

Dự án hoàn chỉnh từ **Mô phỏng Bản sao số (Digital Twin trên Gazebo Harmonic)** đến **Triển khai Thực tế ngoài đời thực** cho Robot tự hành đa hướng 4 bánh Mecanum kết cấu 2 tầng, sử dụng **Raspberry Pi 5**, **ESP32 (4× BTS7960 + 4× Encoder JGB37-520)**, **LiDAR 2D LDobot LD14** và **IMU 6 trục MPU6050**.

---

## ✨ Tính năng nổi bật

* **Triển khai song song Mô phỏng & Phần cứng thực (`Sim-to-Real 100%`):** Dùng chung một mô hình URDF 2 tầng, cùng cấu hình hợp nhất cảm biến EKF, SLAM Toolbox và bộ điều khiển tự hành đa hướng Nav2 MPPI.
* **Firmware Thời gian thực trên ESP32 (`40 Hz`):**
  * Đọc xung 4 kênh Encoder Full-Quadrature bằng bộ đếm phần cứng `PCNT` (`1320 xung/vòng`).
  * Điều khiển vòng kín 4 bộ **PID vận tốc độc lập** xuất băm xung kép `20 kHz` qua 4 mạch cầu H **BTS7960** kèm cơ chế phanh an toàn **Watchdog `500 ms`**.
* **Thuật toán ZUPT (*Zero-Velocity Update*) khử trôi Gyro thời gian thực:** Tự động học và triệt tiêu độ trôi điểm 0 của con quay hồi chuyển **MPU6050** mỗi khi 4 bánh xe đứng yên, giữ góc hướng ổn định tuyệt đối `0.0000 rad/s`.
* **Tự động nhận diện cổng USB (`Auto-USB Detection`):** Tự động phân biệt gói dữ liệu của **LiDAR LD14** và **ESP32** trên các cổng `/dev/ttyUSB*` mà không phụ thuộc thứ tự cắm dây.
* **SLAM & Điều hướng đa hướng (Holonomic Nav2):**
  * **SLAM Toolbox (`online_async`):** Tối ưu đồ thị tư thế bằng Google Ceres Solver (`SPARSE_NORMAL_CHOLESKY`).
  * **AMCL (`OmniMotionModel`) & MPPI (`Omni`):** Dự báo song song `2000` quỹ đạo đa hướng giúp xe tiến, lùi, xoay và trượt ngang tránh vật cản mượt mà.

---

## 🏗️ Kiến trúc Hệ thống

```mermaid
flowchart LR
    subgraph HW["Phần Cứng Thực (Pi 5 + ESP32) / Gazebo Sim"]
        ENC["4x Động cơ JGB37-520 + BTS7960<br/>PID 40 Hz + Encoder 1320 PPR"]
        LD14["LiDAR LDobot LD14 (6 Hz)"]
        MPU["IMU MPU6050 + Khử trôi ZUPT"]
    end

    subgraph Fusion["Hợp Nhất Cảm Biến (Pi 5)"]
        EKF["EKF Filter Node (50 Hz)<br/>robot_localization"]
    end

    subgraph Nav["SLAM & Tự Hành Đa Hướng (Laptop / Pi 5)"]
        SLAM["SLAM Toolbox / AMCL Omni"]
        NAVP["Nav2: A* Planner + MPPI Omni"]
    end

    ENC -->|"/wheel/odom (vx, vy) + /joint_states"| EKF
    MPU -->|"/imu/data (yaw, vyaw)"| EKF
    EKF -->|"/odom & TF (odom->base_link)"| SLAM & NAVP
    LD14 -->|"/scan"| SLAM & NAVP
    SLAM -->|"TF (map->odom)"| NAVP
    NAVP -->|"/cmd_vel (vx, vy, wz)"| ENC
```

---

## 📐 Thông số Cơ khí & Sơ đồ Chân ESP32

### 1. Kích thước Khung xe 2 tầng (`robot_core.xacro`)
| Thành phần | Thông số | Giá trị |
| :--- | :--- | :--- |
| **Tầng 1 (Đế dưới)** | Dài × Rộng × Dày / Khoảng sáng tới tâm bánh | `30 × 24 × 2 cm` / `+3.0 cm` |
| **Tầng 2 (Đế trên)** | Dài × Rộng × Dày / Độ cao từ Tầng 1 | `20 × 24 × 1 cm` (sát đuôi xe) / `+8.0 cm` |
| **Bánh xe Mecanum (×4)** | Bán kính $r$ / Đường kính / $L_x + L_y$ | `0.0485 m` / `97 mm` / `0.125 + 0.150 = 0.275 m` |
| **Động cơ & Encoder** | JGB37-520 (`1:30`, `11 PPR`) | `1320 xung/vòng` (Full-Quadrature 4x) |
| **LiDAR LDobot LD14** | Tốc độ quét / Số tia / Tầm đo | `6 Hz` / `383 mẫu` / `0.15 – 8.0 m` |

### 2. Sơ đồ nối chân ESP32 (`esp32_mecanum_firmware/src/main.cpp`)
| Cụm thiết bị | Ký hiệu | Chân GPIO trên ESP32 |
| :--- | :---: | :--- |
| **Bánh 1 — Trái Trước (`IDX_FL`)** | `idx 0` | Encoder `(A=32, B=33)` · BTS7960 `(RPWM=2, LPWM=15)` |
| **Bánh 2 — Phải Trước (`IDX_FR`)** | `idx 1` | Encoder `(A=26, B=25)` · BTS7960 `(RPWM=13, LPWM=14)` |
| **Bánh 3 — Phải Sau (`IDX_RR`)** | `idx 2` | Encoder `(A=16, B=17)` · BTS7960 `(RPWM=22, LPWM=23)` |
| **Bánh 4 — Trái Sau (`IDX_RL`)** | `idx 3` | Encoder `(A=19, B=18)` · BTS7960 `(RPWM=4, LPWM=5)` |
| **Cảm biến IMU MPU6050 (I2C)** | `Wire` | `SDA = GPIO 21` · `SCL = GPIO 27` (`400 kHz`) |

---

## 📂 Cấu trúc Thư mục

```text
mecanum_sim_ws/
├── arm_ctl.sh                                    # Lệnh nhanh Bật / Tắt / Ngắt khẩn cấp 0ms cánh tay 4-DOF
├── deploy_pi5_arm.sh                             # Đồng bộ tự động ROS 2 + Model ONNX & nạp Firmware ESP32 qua Wi-Fi
├── enable_astra_udev.sh                          # Cấp quyền udev mở kênh OpenNI2 16-bit IR Depth cho Astra Pro
├── fix_usb_triet_de.sh                           # Tự động sửa quyền dialout & giải phóng xung đột cổng USB
├── BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt   # Thuyết minh chi tiết quy trình & thuật toán Mecanum/EKF/SLAM
├── PHUONG_AN_TAY_MAY_GAP_VAT_MECANUM.md          # Thiết kế cơ khí, bảng DH, IK 4-DOF, HOME 1->HOME 2 & tiếp cận 20Hz
├── TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md        # Quy trình thu thập ảnh không dây, chia 70/15/15 & train YOLO11n
├── esp32_mecanum_firmware/                       # Firmware PlatformIO chính (PID 4 bánh + IMU + Tay máy PCA9685 200Hz)
│   ├── platformio.ini
│   └── src/main.cpp
├── esp32_arm_standalone_firmware/                # Firmware kiểm thử độc lập cánh tay 4-DOF trên PCA9685
└── src/
    ├── ros2_astra_camera/                        # Driver C++ OpenNI2 16-bit Depth cho camera Orbbec Astra Pro
    └── mecanum_description/
        ├── config/                               # ekf.yaml, slam_params.yaml, nav2_params(_dwb/_rpp).yaml
        ├── launch/
        │   ├── real_robot.launch.py              # Khởi chạy Phần cứng thật trên Pi 5 (Auto-USB + enable_arm)
        │   ├── box_arm_picker.launch.py          # Khởi chạy Phương án 3: AI + A* + Tay máy 4-DOF (Pi 5 & pi_viewer)
        │   ├── auto_explore.launch.py            # Tự động khám phá biên Frontier + tránh vật cản + tự lưu bản đồ
        │   ├── custom_object_follower.launch.py  # Phương án 2: Bám hộp màu (DWB 3-DOF / Nav2 DWB / A*)
        │   ├── person_follower.launch.py         # Phương án 1: Bám người YOLO11n-pose + OSNet Re-ID + SFace
        │   ├── collect_dataset.launch.py         # Thu thập dataset không dây Pi 5 -> Laptop (Gamma=155, flip 180°)
        │   ├── gazebo.launch.py                  # Mô phỏng Gazebo Harmonic 3D
        │   ├── slam.launch.py / navigation.launch.py / display.launch.py
        │   └── _fastdds_unicast.py               # Tự động cấu hình FastDDS Unicast 26 cổng xuyên router Wi-Fi
        ├── models/                               # custom_objects.onnx (YOLO11n 4 màu hộp), yolo11n-pose, OSNet, SFace
        ├── scripts/
        │   ├── astra_box_arm_picker.py           # Node AI luồng nền + Tiếp cận Odom 20Hz + IK 4-DOF + HUD từ xa
        │   ├── arm_control.py                    # CLI ROS 2 / Direct-USB bật tắt & ngắt khẩn cấp cánh tay
        │   ├── esp32_bridge.py                   # Cầu nối USB-Serial không reset ESP32 + 4 hướng chuẩn chống trượt
        │   ├── frontier_explorer.py              # Khám phá biên tự động & phối hợp nhường quyền gắp hộp
        │   ├── astra_dataset_collector.py / local_yolo_labeler.py / train_custom_yolo.py
        │   └── astra_person_tracker.py / astra_yolo_object_tracker.py / astra_object_follower.py
        └── urdf/                                 # robot_core.xacro (thanh đỡ cam 23.5cm), arm_4dof.xacro, lidar, imu
```

---

## 🚗 Hướng dẫn Vận hành Robot Thực tế (Raspberry Pi 5 + ESP32 + LD14)

### Bước 1: Khởi chạy Phần cứng trên Raspberry Pi 5
Đăng nhập SSH vào Raspberry Pi 5 (cắm sẵn LiDAR LD14 & ESP32, bật công tắc động cơ 12V sau khi ESP32 khởi động 3 giây):
```bash
ssh raspberrypi5@192.168.1.8
source ~/.bashrc
sudo chmod 666 /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
ros2 launch mecanum_description real_robot.launch.py
```

### Bước 2: Quét & Lưu Bản đồ Phòng thật (Trên Laptop)
* **Terminal 1 (SLAM + RViz2):**
  ```bash
  source ~/mecanum_sim_ws/install/setup.bash
  export ROS_DOMAIN_ID=10
  export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
  export ROS_STATIC_PEERS=192.168.1.8
  ros2 launch mecanum_description slam.launch.py use_sim_time:=false
  ```
* **Terminal 2 (Lái xe bằng bàn phím ở tốc độ êm `0.25 m/s`):**
  ```bash
  source /opt/ros/jazzy/setup.bash
  export ROS_DOMAIN_ID=10
  export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
  export ROS_STATIC_PEERS=192.168.1.8
  ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.25 -p turn:=0.6
  ```
* **Lưu bản đồ (chạy khi `slam.launch.py` vẫn đang mở):**
  ```bash
  ros2 run nav2_map_server map_saver_cli \
    -f ~/mecanum_sim_ws/src/mecanum_description/maps/my_real_room \
    --ros-args -p save_map_timeout:=10.0
  ```

### Bước 3: Chạy Tự hành Đa hướng Ngoài thực tế (Nav2 MPPI Omni)
Tắt `slam.launch.py` và `teleop_twist_keyboard`, giữ nguyên `real_robot.launch.py` trên Pi 5, sau đó chạy trên Laptop:
```bash
source ~/mecanum_sim_ws/install/setup.bash
export ROS_DOMAIN_ID=10
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export ROS_STATIC_PEERS=192.168.1.8
ros2 launch mecanum_description navigation.launch.py \
  use_sim_time:=false \
  map:=$HOME/mecanum_sim_ws/src/mecanum_description/maps/my_real_room.yaml
```
*Trên RViz2: dùng **2D Pose Estimate** căn chỉnh vị trí ban đầu của xe trùng khớp tường, sau đó dùng **2D Goal Pose** chọn điểm đích để xe tự hành.*

### Bước 4: Tắt Raspberry Pi 5 An toàn
Nhấn `Ctrl + C` dừng các node, sau đó gõ `sudo poweroff` trên SSH của Pi 5 và đợi đèn LED chuyển sang **màu Đỏ đứng im** trước khi ngắt nguồn.

---

## 🖥️ Hướng dẫn Chạy Mô phỏng (Gazebo Harmonic)

* **Terminal 1 — Bật môi trường Gazebo, Controller & Bộ lọc EKF:**
  ```bash
  source ~/mecanum_sim_ws/install/setup.bash
  ros2 launch mecanum_description gazebo.launch.py
  ```
* **Terminal 2 — Bật Tự hành Nav2 (hoặc `slam.launch.py`):**
  ```bash
  source ~/mecanum_sim_ws/install/setup.bash
  ros2 launch mecanum_description navigation.launch.py
  ```

---

## 🦾 Thị Giác Máy Tính AI & Tay Máy Gắp Vật 4-DOF (`Orbbec Astra Pro` + `YOLO11n` + `PCA9685`)

Dự án tích hợp 3 phương án độc lập sử dụng camera RGB-D **Orbbec Astra Pro** (chế độ **Hybrid OpenNI2 16-bit IR Depth + V4L2 RGB Shadow-Lift `Gamma=155`**), mô hình tự huấn luyện **`custom_objects.onnx` (`YOLO11n`, chia chuẩn `70% Train / 15% Val / 15% Test`, `mAP@0.5 = 96.73%`)** và tay máy **4-DOF `RRRR` + Kẹp gắp** điều khiển qua mạch **PCA9685 (`SDA=21, SCL=27`, `200 Hz` S-Curve)**:

* **Phương án 1 — Bám theo Người (`person_follower.launch.py`):** Nhận diện dáng người + định danh khuôn mặt SFace + Re-ID OSNet + điều khiển trượt đa hướng 3 bậc tự do có khiên LiDAR 360°.
* **Phương án 2 — Bám theo Khối Hộp Màu Tự Huấn Luyện (`custom_object_follower.launch.py`):** Nhận diện 4 lớp hộp màu (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`), hỗ trợ bộ điều khiển cục bộ **DWB 3-DOF / Nav2 DWB / A\***.
* **Phương án 3 — Tay Máy 4-DOF Tự Tiếp Cận & Gắp Hộp Trên Raspberry Pi 5 (`box_arm_picker.launch.py`):**
  * **Giá đỡ thanh ngang `23.5 cm` + Camera lật ngược `180°` (`rear_boom`):** Camera chúc `cam_pitch_deg = 45.0°` (`cam_yaw_deg = -1.5°`, `dx = -0.0977 m`, `dy = -0.0125 m`, `dz = +0.3070 m` so với $O_0$), tích hợp bù lệch ngang ngàm kẹp đơn **`grasp_y_offset_m = +0.020 m`** và mở quyền Depth 16-bit bằng `sudo bash ~/mecanum_sim_ws/enable_astra_udev.sh`.
  * **Quy trình `HOME 1 → HOME 2` tuần tự chống chạm sàn (`{30°, 8°, 180°, 180°, 90°}`):** Lúc khởi động khóa `CH11 = 180°` và nhấc vai `CH3 → 90°` lên trước để thoát sàn lên `HOME 1` (`{90°, 90°, 90°, 90°}`); khi thu về `HOME 2` đi tuần tự từng khớp có dừng nghỉ `200–300 ms`: **`CH0(30°) → CH3(8°) → CH11(180°) → CH7(180°)`** rồi mới mở kẹp **`CH15(90°)`** (`min_z_floor >= 7.0 cm`).
  * **Tách luồng suy luận nền `yolo_bg_worker` (`onnx_threads=2`) & Tiếp cận Odom `20 Hz` 4 hướng chuẩn:** Tách riêng luồng YOLO11n khỏi vòng điều khiển bánh xe `20 Hz` (`50 ms` thật), kết hợp `slew_limit_breakaway` (`vx >= 0.072 m/s`, `vy >= 0.082 m/s`) và chiếu Odom `40 Hz` liên tục giúp xe lướt một mạch vào vùng ngọt IK (`~22 cm`), phanh chính xác không vọt lố và chốt gắp nhanh sau `0.35 s`.
  * **Đồng bộ & nạp nhanh sang Pi 5:** `bash ~/mecanum_sim_ws/deploy_pi5_arm.sh`
  * **Bật / Tắt / Ngắt khẩn cấp cánh tay từ bất kỳ Terminal nào (hoặc nút `TAY:ON`/`TAY:OFF` phím `[E]`, ngắt khẩn `[X]` trên HUD):**
    ```bash
    ~/mecanum_sim_ws/arm_ctl.sh off        # Gập êm về HOME 2 -> ngắt 16 kênh PWM & khóa OFF
    ~/mecanum_sim_ws/arm_ctl.sh kill       # Ngắt khẩn cấp 0ms tại chỗ & khóa OFF (hoặc off --now)
    ~/mecanum_sim_ws/arm_ctl.sh on         # Mở khóa & khởi động mượt HOME 1 -> HOME 2
    ~/mecanum_sim_ws/arm_ctl.sh toggle     # Đảo trạng thái Bật <-> Tắt
    ~/mecanum_sim_ws/arm_ctl.sh status     # Xem trạng thái tay máy hiện tại
    # Hoặc tắt sẵn ngay lúc khởi chạy:
    ros2 launch mecanum_description box_arm_picker.launch.py enable_arm:=false
    ros2 launch mecanum_description real_robot.launch.py enable_arm:=false
    ```

---

## 📖 Tài liệu Thuật toán Chi tiết
* **[`BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt`](./BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt)** — Thuyết minh toán học điều khiển Mecanum, EKF, ZUPT IMU, SLAM & Nav2.
* **[`TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md`](./TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md)** — Quy trình thu thập dữ liệu, gán nhãn và huấn luyện mô hình `YOLO11n` nhận diện hộp màu.
* **[`PHUONG_AN_TAY_MAY_GAP_VAT_MECANUM.md`](./PHUONG_AN_TAY_MAY_GAP_VAT_MECANUM.md)** — Thiết kế cơ khí, bảng tham số DH, phương trình Động học ngược 4-DOF và quy trình an toàn `HOME 1 → HOME 2`.
