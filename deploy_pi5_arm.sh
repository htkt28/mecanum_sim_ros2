#!/usr/bin/env bash
# =============================================================================
# ĐỒNG BỘ CODE PHƯƠNG ÁN 3 + NẠP FIRMWARE HÌNH VUÔNG MỚI CHO ESP32 TRÊN PI 5
# Cách dùng trên Laptop:
#   bash ~/mecanum_sim_ws/deploy_pi5_arm.sh
# =============================================================================
set -e

echo "🔍 [1/4] Đang tự động dò tìm địa chỉ IP của Raspberry Pi 5..."
PI_IP=$(python3 "$HOME/mecanum_sim_ws/src/mecanum_description/scripts/find_pi5.py" || true)
if [ -z "$PI_IP" ]; then
  echo "❌ Chưa tìm thấy Raspberry Pi 5 trên mạng Wi-Fi! Hãy kiểm tra nguồn Pi 5."
  exit 1
fi
echo "✅ Tìm thấy Pi 5 tại IP: $PI_IP"

echo "📦 [2/4] Đồng bộ gói ROS 2 mecanum_description & ảnh nhị phân Firmware ESP32 sang Pi 5..."
rsync -avz --exclude='__pycache__' \
  "$HOME/mecanum_sim_ws/src/mecanum_description/" \
  "raspberrypi5@$PI_IP:~/mecanum_sim_ws/src/mecanum_description/"

ssh "raspberrypi5@$PI_IP" "mkdir -p ~/esp32_arm_fw"
rsync -avz \
  "$HOME/mecanum_sim_ws/esp32_mecanum_firmware/.pio/build/esp32dev/bootloader.bin" \
  "$HOME/mecanum_sim_ws/esp32_mecanum_firmware/.pio/build/esp32dev/partitions.bin" \
  "$HOME/mecanum_sim_ws/esp32_mecanum_firmware/.pio/build/esp32dev/firmware.bin" \
  "$HOME/.platformio/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin" \
  "raspberrypi5@$PI_IP:~/esp32_arm_fw/"

echo "🔨 [3/4] Kiểm tra onnxruntime aarch64 & biên dịch gói mecanum_description trên Raspberry Pi 5..."
ssh "raspberrypi5@$PI_IP" 'bash -e -c '\''
export LC_ALL=C.UTF-8 LANG=C.UTF-8
if ! python3 -c "import onnxruntime" >/dev/null 2>&1; then
  echo "  -> Đang cài onnxruntime aarch64 cho Python trên Pi 5..."
  pip3 install --user --break-system-packages onnxruntime || true
fi
source /opt/ros/jazzy/setup.bash
cd ~/mecanum_sim_ws
colcon build --packages-select mecanum_description
'\'''

echo "⚡ [4/4] Cài esptool chuẩn arm64 (nếu chưa có), tự dò cổng ESP32 (né LiDAR LD14) & nạp Firmware Hình Vuông..."
ssh "raspberrypi5@$PI_IP" 'bash -e -c '\''
rm -rf "$HOME/esp32_arm_fw/venv"
export LC_ALL=C
if [ ! -x "$HOME/esp32_arm_fw/esptool" ]; then
  echo "  -> Tai esptool v5.7.0 standalone chuan Linux aarch64 cho Pi 5..."
  curl -fsSL https://github.com/espressif/esptool/releases/download/v5.7.0/esptool-v5.7.0-linux-aarch64.tar.gz \
    | tar -xz --strip-components=1 -C "$HOME/esp32_arm_fw/"
  chmod +x "$HOME/esp32_arm_fw/esptool"
fi

python3 - << "PYEOF"
import glob, os, subprocess, sys, time, serial

cands = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
esp_port = None
for p in cands:
    try:
        s = serial.Serial()
        s.port = p
        s.baudrate = 115200
        s.timeout = 0.20
        s.dtr = False
        s.rts = False
        s.open()
        time.sleep(0.18)
        data = s.read(128)
        s.close()
        if b"\x54\x2c" in data:
            print(f"  -> Bo qua cong LiDAR LD14: {p}")
            continue
        esp_port = p
        break
    except Exception as e:
        print(f"  -> Thu {p}: {e}")

if not esp_port:
    print("[!] Chua thay ESP32 cam tren USB cua Pi 5 (bo qua buoc nap firmware).")
    sys.exit(0)

print(f"  -> Phat hien ESP32 tai {esp_port}! Dang nap Firmware Hinh Vuong an toan...")
fw_dir = os.path.expanduser("~/esp32_arm_fw")
cmd = [
    os.path.join(fw_dir, "esptool"),
    "--chip", "esp32", "--port", esp_port, "--baud", "460800",
    "--before", "default_reset", "--after", "hard_reset", "write_flash", "-z",
    "--flash_mode", "dio", "--flash_freq", "40m", "--flash_size", "4MB",
    "0x1000", os.path.join(fw_dir, "bootloader.bin"),
    "0x8000", os.path.join(fw_dir, "partitions.bin"),
    "0xe000", os.path.join(fw_dir, "boot_app0.bin"),
    "0x10000", os.path.join(fw_dir, "firmware.bin"),
]
subprocess.run(cmd, check=True)
print("  -> [OK] Da nap xong Firmware ESP32 Mecanum + Tay May Hinh Vuong tren Pi 5!")
PYEOF
'\'''

echo ""
echo "🎉 HOÀN TẤT 100%! Bây giờ bạn chỉ cần:"
echo "  1) Trên Pi 5 (sshpi): ros2 launch mecanum_description box_arm_picker.launch.py"
echo "  2) Trên Laptop (để xem hình & bấm phím điều khiển từ xa): rospi && ros2 launch mecanum_description box_arm_picker.launch.py camera_mode:=pi_viewer"
