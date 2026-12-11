#!/usr/bin/env bash
# =============================================================================
# ĐIỀU KHIỂN NHANH BẬT / TẮT CÁNH TAY ROBOT 4-DOF (DÙNG TRÊN LAPTOP HOẶC PI 5)
# Cách dùng:
#   ~/mecanum_sim_ws/arm_ctl.sh off        # Gập êm về HOME 2 -> ngắt điện servo & khóa OFF
#   ~/mecanum_sim_ws/arm_ctl.sh off --now  # Ngắt điện khẩn cấp 0ms tại chỗ & khóa OFF
#   ~/mecanum_sim_ws/arm_ctl.sh kill       # Ngắt điện khẩn cấp 0ms tại chỗ & khóa OFF
#   ~/mecanum_sim_ws/arm_ctl.sh on         # Mở khóa & khởi động mượt HOME 1 -> HOME 2
#   ~/mecanum_sim_ws/arm_ctl.sh toggle     # Đảo trạng thái Bật <-> Tắt
#   ~/mecanum_sim_ws/arm_ctl.sh status     # Kiểm tra trạng thái tay máy hiện tại
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
if [ -f "$SCRIPT_DIR/install/setup.bash" ]; then
  source "$SCRIPT_DIR/install/setup.bash"
fi

if [ $# -eq 0 ]; then
  echo "Cách dùng: $0 {on|off|kill|toggle|status} [--now]"
  exit 1
fi

exec ros2 run mecanum_description arm_control.py "$@"
