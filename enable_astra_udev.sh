#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-$USER}"
cp "$SCRIPT_DIR/src/ros2_astra_camera/astra_camera/scripts/56-orbbec-usb.rules" /etc/udev/rules.d/56-orbbec-usb.rules
chmod 644 /etc/udev/rules.d/56-orbbec-usb.rules
usermod -aG video,plugdev "$TARGET_USER" || true
udevadm control --reload-rules
udevadm trigger
for d in /sys/bus/usb/devices/*; do
  if [ -f "$d/idVendor" ] && [ "$(cat "$d/idVendor")" = "2bc5" ]; then
    bus=$(printf "%03d" "$(cat "$d/busnum")")
    dev=$(printf "%03d" "$(cat "$d/devnum")")
    chmod 666 "/dev/bus/usb/$bus/$dev" 2>/dev/null || true
    ls -l "/dev/bus/usb/$bus/$dev"
  fi
done
echo "[OK] Da mo quyen USB 0666 cho Orbbec Astra Pro 16-bit IR Depth (2bc5:0403) ngay lap tuc (khong can rut cam lai USB)!"
