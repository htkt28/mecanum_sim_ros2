#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <MPU6050_light.h>
#include <math.h>
#include <stdlib.h>
#include <ctype.h>
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

extern "C" void initVariant() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
}

// ============================================================================
// ĐIỀU KHIỂN AN TOÀN CƠ KHÍ TUYỆT ĐỐI CHO TAY MÁY 4-DOF RRRR + KẸP GẮP
// 1. Mốc cơ khí chuẩn đã xác nhận trực quan 100%:
//    - (CH3=90°, CH7=90°, CH11=90°): 1 đường thẳng đứng hướng thẳng lên trần
//    - Home {CH0=170°, CH3=0°, CH7=180°, CH11=0°, CH15=90°}: tạo thành 1 HÌNH VUÔNG
//      (Đế +9cm lên -> Vai CH3=0° ngang ra +12cm -> Khuỷu CH7=180° chúc vuông góc xuống -12cm
//       -> Cổ tay CH11=0° gập vuông góc hướng vào trong thân xe -10cm dưới gầm giá đỡ 7x10cm!).
//    - Công thức Động học chuẩn xác:
//        theta1 = CH0 - 90°
//        theta2 = CH3
//        theta3 = 90° - CH7     => theta23 = 90° + CH3 - CH7
//        theta4 = CH11 - 90°    => phi     = CH3 - CH7 + CH11
// 2. Thứ tự khởi động băm xung siêu mịn 4 giai đoạn: 0 -> 3 -> 7 -> 11 -> 15
// 3. Khiên 3D FK + Trình tự Mở/Gập Hình Vuông tự động tránh móc dưới gầm giá đỡ 7x10cm,
//    bảo vệ khung Camera 17x3x4cm, 2 bánh Mecanum trước, Tầng 2 & LiDAR LD14!
// ============================================================================

const int I2C_SDA_PIN = 21;
const int I2C_SCL_PIN = 27;

Adafruit_PWMServoDriver pca = Adafruit_PWMServoDriver(0x40, Wire);
MPU6050 mpu(Wire);
bool pca_ok = false;
bool mpu_ok = false;

const int NUM_SERVOS = 5;
const uint8_t SERVO_CH[NUM_SERVOS] = {0, 3, 7, 11, 15};
const char* SERVO_NAME[NUM_SERVOS] = {
  "De xoay (CH0)",
  "Khop Vai (CH3)",
  "Khop Khuyu (CH7)",
  "Co tay (CH11)",
  "Kep gap (CH15)"
};

const int INIT_HOME1_ORDER[NUM_SERVOS] = {2, 3, 1, 0, 4}; // CH7 -> CH11 -> CH3 -> CH0 -> CH15
const float HOME2_CH3_DEG              = 8.0f;
const float HOME1_DEG[NUM_SERVOS]      = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
const float HOME2_DEG[NUM_SERVOS]      = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, 90.0f};

const float ARM_L1 = 0.090f;
const float ARM_A1 = 0.020f;
const float ARM_L2 = 0.120f;
const float ARM_L3 = 0.120f;
const float ARM_L4 = 0.100f;

const float GRIP_BOX_DEG  = 35.0f;
const float GRIP_OPEN_DEG = 90.0f;
const float GRIP_MAX_DEG  = 92.0f;

const float SERVO_MIN_US = 540.0f;
const float SERVO_MAX_US = 2360.0f;

const uint16_t PHASE_ON_TICK[NUM_SERVOS] = {0, 750, 1500, 2250, 3000};
float us_per_tick = 4.8828f;
int16_t last_ticks[NUM_SERVOS] = {-1, -1, -1, -1, -1};

const unsigned long UPDATE_INTERVAL_MS = 5;
const float MAX_SPEED_DEG_S  = 16.0f;
const float MAX_ACCEL_DEG_S2 = 28.0f;
const float MAX_DECEL_DEG_S2 = 22.0f;

float current_deg[NUM_SERVOS] = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
float current_vel[NUM_SERVOS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
float target_deg[NUM_SERVOS]  = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, 90.0f};

bool servos_relaxed = false;
bool arm_power_enabled = true;
bool startup_to_home2_active = false;
bool home2_open_on_done = false;
bool home2_relax_on_done = false;
uint8_t home2_seq_stage = 0;
float home2_keep_ch15 = 90.0f;
unsigned long last_update_ms = 0;

String serial_line = "";

float angleToMicrosFloat(float deg) {
  deg = constrain(deg, 0.0f, 180.0f);
  return SERVO_MIN_US + (deg / 180.0f) * (SERVO_MAX_US - SERVO_MIN_US);
}

void writeServoPhaseFine(int idx, float deg, bool force_write = false) {
  float us = angleToMicrosFloat(deg);
  uint16_t width_ticks = (uint16_t)lroundf(us / us_per_tick);
  width_ticks = constrain(width_ticks, (uint16_t)80, (uint16_t)600);
  if (!force_write && last_ticks[idx] == (int16_t)width_ticks) {
    return;
  }
  last_ticks[idx] = (int16_t)width_ticks;
  uint16_t on_tick = PHASE_ON_TICK[idx];
  uint16_t off_tick = (on_tick + width_ticks) & 0x0FFF;
  pca.setPWM(SERVO_CH[idx], on_tick, off_tick);
}

void cutChannelPWM(int idx) {
  pca.setPWM(SERVO_CH[idx], 0, 4096);
  last_ticks[idx] = -1;
}

void relaxAllServos() {
  for (int ch = 0; ch < 16; ch++) {
    pca.setPWM(ch, 0, 4096);
  }
  for (int i = 0; i < NUM_SERVOS; i++) {
    last_ticks[i] = -1;
    current_vel[i] = 0.0f;
  }
  servos_relaxed = true;
  startup_to_home2_active = false;
  home2_open_on_done = false;
  home2_relax_on_done = false;
  home2_seq_stage = 0;
}

void sleepWithImuUpdate(unsigned long ms) {
  unsigned long t0 = millis();
  while (millis() - t0 < ms) {
    if (mpu_ok) mpu.update();
    delay(2);
  }
}

void computeTcpXYZr(float ch0, float ch3, float ch7, float ch11,
                    float& x_tcp, float& y_tcp, float& z_tcp, float& r_tcp) {
  float th1  = (ch0 - 90.0f) * DEG_TO_RAD;
  float th2  = ch3 * DEG_TO_RAD;
  float th23 = (90.0f + ch3 - ch7) * DEG_TO_RAD;
  float phi  = (ch3 - ch7 + ch11) * DEG_TO_RAD;
  float r_el = ARM_A1 + ARM_L2 * cosf(th2);
  float z_el = ARM_L1 + ARM_L2 * sinf(th2);
  float r_wr = r_el + ARM_L3 * cosf(th23);
  float z_wr = z_el + ARM_L3 * sinf(th23);
  r_tcp = r_wr + ARM_L4 * cosf(phi);
  z_tcp = z_wr + ARM_L4 * sinf(phi);
  x_tcp = r_tcp * cosf(th1);
  y_tcp = r_tcp * sinf(th1);
}

// ============================================================================
// ĐỘNG HỌC THUẬN 3D CHÍNH XÁC THEO KẾT CẤU THỰC TẾ (HÌNH VUÔNG TẠI HOME)
//   - Tấm giá đỡ tay máy 7x10cm dày 2cm: z thuộc [-2.3cm .. +1.2cm], |y| <= 5.6cm
//     (Tại Home {170,0,180,0}: đầu kẹp ở z = -3.0cm < -2.3cm nằm gọn dưới gầm giá đỡ!)
//   - Khung Camera 17x3x4cm trước đế: x thuộc [3.2..11.2cm], |y| <= 11.5cm, z <= 5.2cm
//   - 2 bánh Mecanum trước: x thuộc [-11.5..+1.5cm], |y| thuộc [12.0..18.5cm], z <= 0.8cm
//     (Tại Home CH0=170°: x_wr = +2.43cm > +1.5cm nên lọt hẳn ra trước bánh xe trái!)
// ============================================================================
bool isArmPose3DSafe(float ch0, float ch3, float ch7, float ch11, const char** hit_reason = nullptr) {
  float th1  = (ch0 - 90.0f) * DEG_TO_RAD;
  float th2  = ch3 * DEG_TO_RAD;
  float th23 = (90.0f + ch3 - ch7) * DEG_TO_RAD;
  float phi  = (ch3 - ch7 + ch11) * DEG_TO_RAD;

  float c1 = cosf(th1), s1 = sinf(th1);
  float r_el  = ARM_A1 + ARM_L2 * cosf(th2);
  float z_el  = ARM_L1 + ARM_L2 * sinf(th2);
  float r_wr  = r_el + ARM_L3 * cosf(th23);
  float z_wr  = z_el + ARM_L3 * sinf(th23);
  float r_tcp = r_wr + ARM_L4 * cosf(phi);
  float z_tcp = z_wr + ARM_L4 * sinf(phi);

  float r_pts[5] = {r_el, 0.5f * (r_el + r_wr), r_wr, 0.5f * (r_wr + r_tcp), r_tcp};
  float z_pts[5] = {z_el, 0.5f * (z_el + z_wr), z_wr, 0.5f * (z_wr + z_tcp), z_tcp};

  for (int p = 0; p < 5; p++) {
    float x  = r_pts[p] * c1;
    float y  = r_pts[p] * s1;
    float z  = z_pts[p];
    float ay = fabsf(y);

    // 1. Vùng cấm phía sau đế tay máy (bảo vệ Tầng 2 & LiDAR LD14 cách > 10cm)
    if (x < -0.020f && ay < 0.140f) {
      if (hit_reason) *hit_reason = "Vung Tang 2 / LiDAR phia sau";
      return false;
    }
    // 2. Tấm giá đỡ tay máy 7x10cm dày 2cm (z: -2.3cm .. +1.2cm)
    if (x >= -0.025f && x <= 0.055f && ay <= 0.056f && z >= -0.023f && z <= 0.012f) {
      if (hit_reason) *hit_reason = "Tam gia do tay may 7x10cm";
      return false;
    }
    // 3. Mặt sàn & thân Tầng 1 (30x24cm) phía sau giá đỡ
    if (x >= -0.180f && x <= -0.020f && ay <= 0.125f && z <= 0.012f) {
      if (hit_reason) *hit_reason = "Than xe Tang 1 (30x24cm)";
      return false;
    }
    // 4. Bảo vệ thân Camera Astra Pro treo ngược & thanh đỡ ngang 23.5cm phía trên-sau O_0
    if (x <= -0.070f && ay <= 0.095f && z >= 0.275f) {
      if (hit_reason) *hit_reason = "Khung Camera & thanh ngang 23.5cm phia tren";
      return false;
    }
    // 5. Hai bánh xe Mecanum phía trước hai bên hông
    if (x >= -0.115f && x <= 0.015f && ay >= 0.120f && ay <= 0.185f && z <= 0.008f) {
      if (hit_reason) *hit_reason = "Banh xe Mecanum phia truoc";
      return false;
    }
    // 6. Mặt sàn nhà dưới gầm xe (z_san = -9.85cm)
    if (z < -0.095f) {
      if (hit_reason) *hit_reason = "Mat san duoi gam xe";
      return false;
    }
    // 7. Trụ đế xoay & servo vai (r < 5.0cm, z thuộc [0.0 .. +13.5cm])
    if (p >= 2 && fabsf(r_pts[p]) < 0.050f && z >= -0.005f && z < 0.135f) {
      if (hit_reason) *hit_reason = "Tu va cham tru De tay may / Servo Vai";
      return false;
    }
  }
  return true;
}

bool applyAntiCollisionEnvelope(float a[NUM_SERVOS], const char** reason_out = nullptr) {
  bool clamped = false;
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (!isfinite(a[i])) {
      a[i] = current_deg[i];
      clamped = true;
    }
  }

  if (a[0] < 0.0f || a[0] > 180.0f) {
    a[0] = constrain(a[0], 0.0f, 180.0f);
    clamped = true;
  }

  bool in_center = (a[0] > 20.0f && a[0] < 160.0f);

  // 1. Liên động CH0 <-> CH3: vùng giữa giữ [4°..90°] (cấm ngửa vai ra sau >90°);
  //    ngoài hông (<=20° hoặc >=160°, gồm Home 170°) cho phép [0°..135°]
  float ch3_min = 0.0f;
  float ch3_max = in_center ? 90.0f : 135.0f;
  if (a[1] < ch3_min || a[1] > ch3_max) {
    a[1] = constrain(a[1], ch3_min, ch3_max);
    clamped = true;
    if (reason_out && !*reason_out) *reason_out = "Gioi han goc Vai CH3";
  }

  // 2. Liên động CH3 <-> CH7 (th23 = 90° + CH3 - CH7):
  //    - Vùng giữa: th23 <= 90° <=> CH7 >= CH3 (cấm cẳng tay ngửa ra sau LiDAR!)
  //    - Ngoài hông: th23 <= 95° <=> CH7 >= max(0°, CH3 - 5°) (giữ r >= 0 không vắt qua tâm xe!)
  float ch7_min = in_center ? max(55.0f, a[1]) : max(0.0f, a[1] - 5.0f);
  float ch7_max = 180.0f;
  if (a[2] < ch7_min || a[2] > ch7_max) {
    a[2] = constrain(a[2], ch7_min, ch7_max);
    clamped = true;
    if (reason_out && !*reason_out) *reason_out = "Lien dong Vai-Khuyu CH7 chong ngua sau";
  }

  if (a[3] < 0.0f || a[3] > 180.0f) {
    a[3] = constrain(a[3], 0.0f, 180.0f);
    clamped = true;
  }
  if (a[4] < GRIP_BOX_DEG || a[4] > GRIP_MAX_DEG) {
    a[4] = constrain(a[4], GRIP_BOX_DEG, GRIP_MAX_DEG);
    clamped = true;
    if (reason_out && !*reason_out) *reason_out = "Khoa bao ve rang kep CH15 [35..92 do]";
  }

  // 3. Liên động CH11 (phi = CH3 - CH7 + CH11): vùng giữa giữ phi <= 90° <=> CH11 <= 90° + CH7 - CH3
  if (in_center) {
    float ch11_max_safe = constrain(90.0f + a[2] - a[1], 0.0f, 175.0f);
    if (a[3] > ch11_max_safe) {
      a[3] = ch11_max_safe;
      clamped = true;
      if (reason_out && !*reason_out) *reason_out = "Lien dong Co tay CH11 chong ngua sau";
    }
  }

  // 4. Kiểm tra Động học thuận 3D (nội suy lồi về tư thế nâng an toàn tại cùng góc CH0)
  const char* fk_reason = nullptr;
  if (!isArmPose3DSafe(a[0], a[1], a[2], a[3], &fk_reason)) {
    clamped = true;
    if (reason_out) *reason_out = fk_reason;
    float ref[4] = {a[0], 50.0f, 110.0f, 90.0f};
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 14; it++) {
      float mid = 0.5f * (lo + hi);
      float c0  = ref[0] + mid * (a[0] - ref[0]);
      float c3  = ref[1] + mid * (a[1] - ref[1]);
      float c7  = ref[2] + mid * (a[2] - ref[2]);
      float c11 = ref[3] + mid * (a[3] - ref[3]);
      if (isArmPose3DSafe(c0, c3, c7, c11)) lo = mid;
      else hi = mid;
    }
    a[0] = ref[0] + lo * (a[0] - ref[0]);
    a[1] = ref[1] + lo * (a[1] - ref[1]);
    a[2] = ref[2] + lo * (a[2] - ref[2]);
    a[3] = ref[3] + lo * (a[3] - ref[3]);
  }

  return clamped;
}

void ultraFineMicroChopToAngle(int idx, float deg) {
  deg = (idx == 4) ? constrain(deg, GRIP_BOX_DEG, GRIP_MAX_DEG) : constrain(deg, 0.0f, 180.0f);
  Serial.printf("  -> [Bam xung sieu min] CH%-2d (%s) -> %.1f do...\n",
                SERVO_CH[idx], SERVO_NAME[idx], deg);

  for (int step = 0; step < 22; step++) {
    writeServoPhaseFine(idx, deg, true); sleepWithImuUpdate(16);
    cutChannelPWM(idx);                  sleepWithImuUpdate(105);
  }
  for (int step = 0; step < 22; step++) {
    writeServoPhaseFine(idx, deg, true); sleepWithImuUpdate(18);
    cutChannelPWM(idx);                  sleepWithImuUpdate(65);
  }
  for (int step = 0; step < 14; step++) {
    writeServoPhaseFine(idx, deg, true); sleepWithImuUpdate(20);
    cutChannelPWM(idx);                  sleepWithImuUpdate(35);
  }
  for (int step = 0; step < 8; step++) {
    writeServoPhaseFine(idx, deg, true); sleepWithImuUpdate(24);
    cutChannelPWM(idx);                  sleepWithImuUpdate(14);
  }

  writeServoPhaseFine(idx, deg, true);
  current_deg[idx] = deg;
  current_vel[idx] = 0.0f;
  target_deg[idx]  = deg;
}

void setCoordinatedTargets(const float new_tgt[NUM_SERVOS]) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    target_deg[i] = new_tgt[i];
  }
}

void advanceHome2StageTarget() {
  if (home2_seq_stage == 1) {
    float t1[NUM_SERVOS] = {current_deg[0], 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setCoordinatedTargets(t1);
  } else if (home2_seq_stage == 2) {
    float t1b[NUM_SERVOS] = {90.0f, 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setCoordinatedTargets(t1b);
  } else if (home2_seq_stage == 3) {
    float t2[NUM_SERVOS] = {30.0f, 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setCoordinatedTargets(t2);
  } else if (home2_seq_stage == 4) {
    float t3[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 90.0f, 90.0f, home2_keep_ch15};
    setCoordinatedTargets(t3);
  } else if (home2_seq_stage == 5) {
    float t4[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 90.0f, 180.0f, home2_keep_ch15};
    setCoordinatedTargets(t4);
  } else if (home2_seq_stage == 6) {
    float t5[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, home2_keep_ch15};
    setCoordinatedTargets(t5);
  } else if (home2_seq_stage == 7) {
    float t6[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, GRIP_OPEN_DEG};
    setCoordinatedTargets(t6);
  }
}

void startHome2Sequence(bool open_when_done = false) {
  home2_keep_ch15 = constrain(target_deg[4], GRIP_BOX_DEG, GRIP_MAX_DEG);
  if (open_when_done) home2_open_on_done = true;
  bool already_h2 = (
    fabsf(current_deg[0] - 30.0f)         < 1.5f &&
    fabsf(current_deg[1] - HOME2_CH3_DEG) < 1.5f &&
    fabsf(current_deg[2] - 180.0f)        < 1.5f &&
    fabsf(current_deg[3] - 180.0f)        < 1.5f
  );
  bool already_home1_90 = (
    fabsf(current_deg[0] - 90.0f) < 1.5f &&
    fabsf(current_deg[1] - 90.0f) < 1.5f &&
    fabsf(current_deg[2] - 90.0f) < 1.5f &&
    fabsf(current_deg[3] - 90.0f) < 1.5f
  );
  if (already_h2) {
    home2_seq_stage = home2_open_on_done ? 7 : 6;
  } else if (!already_home1_90) {
    home2_seq_stage = 1;
  } else {
    home2_seq_stage = 3;
  }
  advanceHome2StageTarget();
}

void pulseChopOne(int idx, float deg, unsigned long on_ms, unsigned long off_ms) {
  writeServoPhaseFine(idx, deg, true);
  sleepWithImuUpdate(on_ms);
  cutChannelPWM(idx);
  sleepWithImuUpdate(off_ms);
}

void moveToHomePoseSequentialChopped() {
  Serial.println("\n[BUOC 1/2: VE HOME 1 (90 DO)] Nang doc luan phien CH7+CH11+CH3 -> CH0 -> CH15");
  relaxAllServos();
  servos_relaxed = false;

  writeServoPhaseFine(3, 180.0f, true);
  current_deg[3] = 180.0f;
  target_deg[3]  = 180.0f;
  for (int s = 0; s < 56; s++) {
    unsigned long on_ms  = (s < 20) ? 16 : ((s < 40) ? 18 : 22);
    unsigned long off_ms = (s < 20) ? 45 : ((s < 40) ? 28 : 14);
    pulseChopOne(1, HOME1_DEG[1], on_ms, off_ms);              // CH3 -> 90° nhấc lên trước
    if (s >= 6)  pulseChopOne(2, HOME1_DEG[2], on_ms, off_ms); // CH7 -> 90°
    if (s >= 12) pulseChopOne(3, HOME1_DEG[3], on_ms, off_ms); // CH11 -> 90°
  }
  for (int j = 1; j <= 3; j++) {
    writeServoPhaseFine(j, HOME1_DEG[j], true);
    current_deg[j] = HOME1_DEG[j];
    current_vel[j] = 0.0f;
    target_deg[j]  = HOME1_DEG[j];
  }
  sleepWithImuUpdate(100);

  ultraFineMicroChopToAngle(0, HOME1_DEG[0]); // CH0 -> 90°
  sleepWithImuUpdate(100);
  current_deg[4] = 54.0f;
  target_deg[4]  = 54.0f;
  current_vel[4] = 0.0f;

  Serial.println("[DA DEN HOME 1] {90, 90, 90, 90} -> Tam dung 0.5s truoc khi ve HOME 2...");
  sleepWithImuUpdate(500);

  Serial.println("[BUOC 2/2: VE HOME 2] CH0(30) -> CH3(0) -> CH11(180) -> CH7(180) -> Mo kep CH15(90)...");
  startup_to_home2_active = true;
  home2_open_on_done = false;
  startHome2Sequence(true);
  last_update_ms = millis();
}

void scanI2CBus() {
  Serial.println("\n=== QUET THIET BI TREN DUONG I2C (SDA=21, SCL=27) ===");
  pca_ok = false;
  mpu_ok = false;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  [+] Tim thay dia chi I2C: 0x%02X", addr);
      if (addr == 0x40) { Serial.print(" -> PCA9685 (16-CH Servo)"); pca_ok = true; }
      if (addr == 0x68) { Serial.print(" -> MPU6050 (IMU)"); mpu_ok = true; }
      if (addr == 0x70) { Serial.print(" -> PCA9685 All-Call"); }
      Serial.println();
    }
  }
  if (!pca_ok) Serial.println("  [!] CANH BAO: Chua thay PCA9685 (0x40)! Kiem tra day 3.3V, GND, 21, 27.");
}

void printHelp() {
  Serial.println("\n================ BANG DIEU KHIEN TAY MAY AN TOAN ================");
  Serial.println("  1 (hoac h1/90): Ve HOME 1 thang dung 90 do {90, 90, 90, 90, 90}");
  Serial.println("  h (hoac 2/h2) : Ve HOME 2 Hinh Vuong an toan {0:170, 3:0, 7:180, 11:0, 15:90}");
  Serial.println("  init          : Khoi dong lai chu trinh chuan HOME 1 (90 do) -> HOME 2");
  Serial.println("  g (hoac gap)  : DONG em tay gap CH15 toi 35.0 do (kep hop, chong chay)");
  Serial.println("  o (hoac mo)   : MO em tay gap CH15 ra 90.0 do (mo het co, chong trat rang)");
  Serial.println("  <ch> <goc>    : Di chuyen muot 1 kenh (co khien FK 3D chong va LiDAR/Cam)");
  Serial.println("  on (hoac w)   : BAT tay may & dua muot HOME 1 -> HOME 2 san sang");
  Serial.println("  off (hoac d)  : TAT tay may an toan (gap ve HOME 2 -> ngat PWM & khoa OFF)");
  Serial.println("  kill (hoac x) : TAT KHAN CAP 0ms (ngat PWM tai cho & khoa OFF)");
  Serial.println("  s             : THA LONG TAM THOI tat ca servo (ngat xung PWM)");
  Serial.println("  p (hoac ?)    : Xem goc hien tai 5 khop, trang thai ON/OFF & goc Yaw MPU6050");
  Serial.println("=================================================================\n");
}

int findChannelIndex(int ch) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (SERVO_CH[i] == ch) return i;
  }
  return -1;
}

bool parseStrictCommandPair(const String& cmd, int& ch_out, float& deg_out) {
  int space_idx = cmd.indexOf(' ');
  if (space_idx <= 0) return false;
  String s_ch  = cmd.substring(0, space_idx);
  String s_deg = cmd.substring(space_idx + 1);
  s_ch.trim();
  s_deg.trim();
  if (s_ch.length() == 0 || s_deg.length() == 0) return false;
  for (unsigned int i = 0; i < s_ch.length(); i++) {
    if (!isdigit((unsigned char)s_ch[i])) return false;
  }
  char* end_deg = nullptr;
  float val = strtof(s_deg.c_str(), &end_deg);
  if (end_deg == s_deg.c_str() || *end_deg != '\0' || !isfinite(val)) return false;
  ch_out  = s_ch.toInt();
  deg_out = val;
  return true;
}

void commandSingleJoint(int idx, float deg) {
  if (servos_relaxed) {
    moveToHomePoseSequentialChopped();
  }
  float prop[NUM_SERVOS];
  for (int i = 0; i < NUM_SERVOS; i++) prop[i] = target_deg[i];
  prop[idx] = constrain(deg, 0.0f, 180.0f);

  const char* reason = nullptr;
  if (applyAntiCollisionEnvelope(prop, &reason)) {
    Serial.printf("[BAO VE CO KHI - %s] Gioi han an toan -> {0:%.1f, 3:%.1f, 7:%.1f, 11:%.1f, 15:%.1f}\n",
                  reason ? reason : "3D", prop[0], prop[1], prop[2], prop[3], prop[4]);
  }
  setCoordinatedTargets(prop);
}

void handleSerialCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd.equalsIgnoreCase("on") || cmd.equalsIgnoreCase("w")) {
    arm_power_enabled = true;
    home2_relax_on_done = false;
    Serial.println("#INFO,ARM_POWER_ON");
    if (servos_relaxed) {
      moveToHomePoseSequentialChopped();
    } else if (home2_seq_stage == 0) {
      startHome2Sequence(true);
    } else {
      home2_open_on_done = true;
    }
    return;
  }

  if (cmd.equalsIgnoreCase("off") || cmd.equalsIgnoreCase("d")) {
    arm_power_enabled = false;
    startup_to_home2_active = false;
    if (servos_relaxed) {
      relaxAllServos();
      Serial.println("#INFO,ARM_POWER_OFF");
    } else {
      Serial.println("#INFO,ARM_POWERING_OFF");
      home2_relax_on_done = true;
      home2_open_on_done = true;
      if (home2_seq_stage == 0) {
        startHome2Sequence(true);
      }
    }
    return;
  }

  if (cmd.equalsIgnoreCase("kill") || cmd.equalsIgnoreCase("x")) {
    arm_power_enabled = false;
    relaxAllServos();
    Serial.println("#INFO,ARM_POWER_OFF_NOW");
    return;
  }

  if (cmd == "?") {
    Serial.printf("#INFO,ARM_STATE,ENABLED=%d,RELAXED=%d,STAGE=%d\n",
                  arm_power_enabled ? 1 : 0,
                  servos_relaxed ? 1 : 0,
                  (int)home2_seq_stage);
    return;
  }

  if (cmd.equalsIgnoreCase("s")) {
    relaxAllServos();
    Serial.println(">> [STOP] Da ngat xung PWM - tat ca 5 servo da tha long!");
    return;
  }

  if (!arm_power_enabled && !cmd.equalsIgnoreCase("p")) {
    Serial.println("#WARN,ARM_LOCKED_OFF");
    return;
  }

  if (cmd.startsWith("A,") || cmd.startsWith("a,")) {
    float a[NUM_SERVOS];
    if (sscanf(cmd.c_str() + 2, "%f,%f,%f,%f,%f", &a[0], &a[1], &a[2], &a[3], &a[4]) == 5) {
      if (!isfinite(a[0]) || !isfinite(a[1]) || !isfinite(a[2]) || !isfinite(a[3]) || !isfinite(a[4])) {
        Serial.println("#ERR_NAN");
        return;
      }
      if (servos_relaxed) {
        moveToHomePoseSequentialChopped();
      }
      applyAntiCollisionEnvelope(a);
      setCoordinatedTargets(a);
      Serial.println("#ARM_OK");
    }
    return;
  }

  if (cmd.equalsIgnoreCase("p")) {
    Serial.println("--- TRANG THAI HIEN TAI ---");
    for (int i = 0; i < NUM_SERVOS; i++) {
      Serial.printf("  CH%-2d (%s): hien_tai = %6.2f do | muc_tieu = %6.2f do | toc_do = %+5.1f do/s\n",
                    SERVO_CH[i], SERVO_NAME[i], current_deg[i], target_deg[i], current_vel[i]);
    }
    if (mpu_ok) {
      Serial.printf("  MPU6050 Yaw = %.2f do (Khong bi nhieu!)\n", mpu.getAngleZ());
    }
    return;
  }

  if (cmd.equalsIgnoreCase("init")) {
    moveToHomePoseSequentialChopped();
    return;
  }

  if (cmd.equalsIgnoreCase("h") || cmd.equalsIgnoreCase("home") ||
      cmd == "2" || cmd.equalsIgnoreCase("h2") || cmd.equalsIgnoreCase("home2")) {
    if (servos_relaxed) {
      moveToHomePoseSequentialChopped();
    } else {
      startup_to_home2_active = false;
      home2_open_on_done = false;
      startHome2Sequence(true);
      Serial.printf(">> [HOME 2] HOME1 -> CH0(30) -> CH3(0) -> CH11(180) -> CH7(180) (giu CH15=%.0fd) -> Mo CH15(90)...\n",
                    home2_keep_ch15);
    }
    return;
  }

  if (cmd.equalsIgnoreCase("g") || cmd.equalsIgnoreCase("gap")) {
    if (home2_seq_stage > 0) home2_keep_ch15 = GRIP_BOX_DEG;
    commandSingleJoint(4, GRIP_BOX_DEG);
    Serial.printf(">> [GAP HOP] Dong muot CH15 -> %.1f do.\n", GRIP_BOX_DEG);
    return;
  }

  if (cmd.equalsIgnoreCase("o") || cmd.equalsIgnoreCase("mo")) {
    if (home2_seq_stage > 0) home2_keep_ch15 = GRIP_OPEN_DEG;
    commandSingleJoint(4, GRIP_OPEN_DEG);
    Serial.printf(">> [MO KEP] Mo muot CH15 -> %.1f do.\n", GRIP_OPEN_DEG);
    return;
  }

  if (cmd.equalsIgnoreCase("c") || cmd == "90" || cmd == "1" ||
      cmd.equalsIgnoreCase("h1") || cmd.equalsIgnoreCase("home1")) {
    float c90[NUM_SERVOS] = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
    if (servos_relaxed) {
      moveToHomePoseSequentialChopped();
    }
    startup_to_home2_active = false;
    home2_seq_stage = 0;
    applyAntiCollisionEnvelope(c90);
    setCoordinatedTargets(c90);
    Serial.println(">> [HOME 1] Dang dua muot ve 90 do thang dung {90, 90, 90, 90, 90}...");
    return;
  }

  int ch = -1;
  float deg = 0.0f;
  if (parseStrictCommandPair(cmd, ch, deg)) {
    int idx = findChannelIndex(ch);
    if (idx < 0) {
      Serial.println("[!] Kenh khong hop le! Chi dung cac kenh: 0, 3, 7, 11, 15.");
      return;
    }
    if (deg < 0.0f || deg > 180.0f) {
      Serial.println("[!] Goc nhap vao phai nam trong khoang 0 .. 180 do!");
      return;
    }
    startup_to_home2_active = false;
    home2_seq_stage = 0;
    commandSingleJoint(idx, deg);
    Serial.printf(">> Muc tieu an toan CH%d (%s) -> %.1f do\n",
                  ch, SERVO_NAME[idx], target_deg[idx]);
    return;
  }

  Serial.printf("[!] Lenh '%s' khong hop le!\n", cmd.c_str());
  printHelp();
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
  btStop();

  const int wheelPins[8] = {2, 15, 13, 14, 22, 23, 4, 5};
  for (int i = 0; i < 8; i++) {
    pinMode(wheelPins[i], OUTPUT);
    digitalWrite(wheelPins[i], LOW);
  }

  Serial.begin(115200);
  delay(250);

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(200000);
  Wire.setTimeOut(20);

  scanI2CBus();

  if (pca_ok) {
    pca.begin();
    pca.setOscillatorFrequency(27000000);
    pca.setPWMFreq(50);
    uint16_t prescale = pca.readPrescale() + 1;
    us_per_tick = (1000000.0f * (float)prescale) / 27000000.0f;
    relaxAllServos();
  }

  if (mpu_ok && mpu.begin() == 0) {
    Serial.println("[MPU6050] Dang hieu chuan nhanh 1 giay...");
    mpu.calcOffsets(true, true);
    Serial.println("[MPU6050] San sang!");
  }

  sleepWithImuUpdate(1200);

  if (pca_ok) {
    moveToHomePoseSequentialChopped();
  }

  printHelp();
  last_update_ms = millis();
}

void loop() {
  if (mpu_ok) {
    mpu.update();
  }

  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (serial_line.length() > 0) {
        handleSerialCommand(serial_line);
        serial_line = "";
      }
    } else if (serial_line.length() < 120) {
      serial_line += c;
    } else {
      serial_line = "";
    }
  }

  unsigned long now = millis();
  if (!servos_relaxed && pca_ok && (now - last_update_ms >= UPDATE_INTERVAL_MS)) {
    float dt = (float)(now - last_update_ms) / 1000.0f;
    if (dt > 0.05f) dt = 0.05f;
    last_update_ms = now;

    // ========================================================================
    // KHÓA LIÊN ĐỘNG ĐA KHỚP & TRÌNH TỰ MỞ / GẬP HÌNH VUÔNG DƯỚI GẦM GIÁ ĐỠ
    // ========================================================================
    float eff_tgt[NUM_SERVOS];
    for (int i = 0; i < NUM_SERVOS; i++) eff_tgt[i] = target_deg[i];

    if (home2_seq_stage == 0) {
    float cx, cy, cz, cr;
    float tx, ty, tz, tr;
    computeTcpXYZr(current_deg[0], current_deg[1], current_deg[2], current_deg[3], cx, cy, cz, cr);
    computeTcpXYZr(target_deg[0],  target_deg[1],  target_deg[2],  target_deg[3],  tx, ty, tz, tr);

    bool cur_in_center = (current_deg[0] > 20.0f && current_deg[0] < 160.0f);
    bool tgt_in_center = (target_deg[0]  > 20.0f && target_deg[0]  < 160.0f);
    bool cross_sides   = (current_deg[0] >= 160.0f && target_deg[0] <= 20.0f) ||
                         (current_deg[0] <= 20.0f  && target_deg[0] >= 160.0f);

    bool cur_tucked_under = (!cur_in_center && cx < 0.032f && cz < -0.020f && fabsf(cy) < 0.068f);
    bool tgt_tucked_under = (!tgt_in_center && tx < 0.032f && tz < -0.020f && fabsf(ty) < 0.068f);
    bool want_move_arm = (
      fabsf(target_deg[0] - current_deg[0]) > 1.0f ||
      fabsf(target_deg[1] - current_deg[1]) > 1.0f ||
      fabsf(target_deg[2] - current_deg[2]) > 1.0f ||
      fabsf(target_deg[3] - current_deg[3]) > 1.0f
    );

    // A. Đang ở tư thế Hình Vuông dưới gầm giá đỡ 7x10cm -> đi theo cung chéo {CH0, 32, 148, 32} thoát êm ra ngoài!
    if (cur_tucked_under && (!tgt_tucked_under || cross_sides) && want_move_arm) {
      eff_tgt[0] = current_deg[0];
      eff_tgt[1] = 32.0f;
      eff_tgt[2] = 148.0f;
      eff_tgt[3] = 32.0f;
    } else {
      // B. Từ ngoài Hông tiến vào Giữa HOẶC băng xuyên từ Hông Trái <-> Hông Phải:
      if (!cur_in_center && (tgt_in_center || cross_sides)) {
        if (cross_sides) {
          eff_tgt[1] = constrain(max(target_deg[1], 36.0f), 32.0f, 90.0f);
          eff_tgt[2] = constrain(target_deg[2], 95.0f, 148.0f);
          eff_tgt[3] = constrain(target_deg[3], 32.0f, 110.0f);
        } else if (current_deg[1] < 24.0f && target_deg[1] < 24.0f) {
          eff_tgt[1] = 28.0f;
        }
        bool not_ready_for_center = (
          current_deg[1] < 18.0f ||
          current_deg[1] > 90.5f ||
          current_deg[2] < current_deg[1] - 0.5f ||
          current_deg[3] > 90.5f + current_deg[2] - current_deg[1] ||
          cz < -0.010f
        );
        if (not_ready_for_center) {
          eff_tgt[0] = (current_deg[0] >= 160.0f) ? max(target_deg[0], 164.0f)
                                                   : min(target_deg[0], 16.0f);
          if (cz < -0.005f || current_deg[1] < 18.0f) {
            eff_tgt[1] = max(eff_tgt[1], 32.0f);
            eff_tgt[2] = min(eff_tgt[2], 148.0f);
            eff_tgt[3] = max(eff_tgt[3], 32.0f);
          }
        }
      }

      // C. Khi đang ở trong vùng Giữa (20°..160°):
      if (cur_in_center) {
        float dyn_ch3_min = (!tgt_in_center) ? 34.0f : 0.0f;
        float p0  = current_deg[0] + current_vel[0] * 0.35f;
        float p3  = current_deg[1] + current_vel[1] * 0.35f;
        float p7  = current_deg[2] + current_vel[2] * 0.35f;
        float p11 = current_deg[3] + current_vel[3] * 0.35f;
        bool cam_ahead = !isArmPose3DSafe(p0, p3, p7, p11);
        if (!cam_ahead && fabsf(eff_tgt[0] - current_deg[0]) > 2.5f) {
          float dir0 = (eff_tgt[0] > current_deg[0]) ? 1.0f : -1.0f;
          float look_ch0 = current_deg[0] + dir0 * min(14.0f, fabsf(eff_tgt[0] - current_deg[0]));
          cam_ahead = !isArmPose3DSafe(look_ch0, current_deg[1], current_deg[2], current_deg[3]);
        }
        bool high_shoulder = (current_deg[1] >= 85.0f && target_deg[1] >= 85.0f);
        float dyn_ch7_max = (!tgt_in_center && !high_shoulder) ? 148.0f : 180.0f;
        if (cam_ahead) {
          eff_tgt[0] = current_deg[0];
          dyn_ch3_min = max(dyn_ch3_min, 52.0f);
          dyn_ch7_max = min(dyn_ch7_max, 132.0f);
        }
        eff_tgt[1] = constrain(eff_tgt[1], dyn_ch3_min, 90.0f);
        float dyn_ch7_min = max(55.0f, current_deg[1] + ((target_deg[2] < 88.0f) ? 4.0f : 0.0f));
        eff_tgt[2] = constrain(eff_tgt[2], dyn_ch7_min, dyn_ch7_max);
        float wrist_cap = (target_deg[3] > 92.0f) ? 85.0f : 90.0f;
        float dyn_ch11_max = constrain(wrist_cap + current_deg[2] - current_deg[1], 0.0f, 175.0f);
        float dyn_ch11_min = (!tgt_in_center && !high_shoulder) ? 32.0f : 0.0f;
        eff_tgt[3] = constrain(eff_tgt[3], dyn_ch11_min, dyn_ch11_max);
      } else {
        // D. Ngoài hông: khi thu về Hình Vuông {CH0, 0, 180, 0}, đi qua cổng chéo {CH0, 32, 148, 32}
        //    (hoặc hạ thẳng CH3 90->0 khi CH7=180, CH11=0 theo trình tự ngược Home 2!)
        eff_tgt[2] = max(eff_tgt[2], max(0.0f, current_deg[1] - 5.0f));
        if (tgt_tucked_under) {
          bool passed_gateway = (
            fabsf(current_deg[0] - target_deg[0]) < 4.0f &&
            ((current_deg[1] <= 34.0f && current_deg[2] >= 146.0f && current_deg[3] <= 36.0f) ||
             (current_deg[2] >= 176.0f && current_deg[3] <= 4.0f))
          );
          if (!passed_gateway) {
            eff_tgt[1] = 32.0f;
            eff_tgt[2] = 148.0f;
            eff_tgt[3] = 32.0f;
          }
        }
      }
    }
    }

    // Nội suy vận tốc đồng bộ trực tiếp theo quãng đường còn lại + Giới hạn gia tốc 28 deg/s^2
    float max_rem = 1.0f;
    for (int i = 0; i < NUM_SERVOS; i++) {
      float r_i = fabsf(eff_tgt[i] - current_deg[i]);
      if (r_i > max_rem) max_rem = r_i;
    }

    float next_deg[NUM_SERVOS];
    float max_dv = MAX_ACCEL_DEG_S2 * dt;
    for (int i = 0; i < NUM_SERVOS; i++) {
      float rem = eff_tgt[i] - current_deg[i];
      float abs_rem = fabsf(rem);
      if (abs_rem <= 0.015f && fabsf(current_vel[i]) <= max_dv * 1.05f) {
        next_deg[i]    = eff_tgt[i];
        current_vel[i] = 0.0f;
      } else {
        float spd_cap = constrain(MAX_SPEED_DEG_S * (abs_rem / max_rem), 4.0f, MAX_SPEED_DEG_S);
        float v_brake = sqrtf(2.0f * MAX_DECEL_DEG_S2 * abs_rem);
        float v_mag   = min(spd_cap, v_brake);
        float v_des   = (rem >= 0.0f) ? v_mag : -v_mag;
        float dv      = constrain(v_des - current_vel[i], -max_dv, max_dv);
        current_vel[i] += dv;
        next_deg[i] = current_deg[i] + current_vel[i] * dt;
        if ((rem >= 0.0f && next_deg[i] >= eff_tgt[i]) ||
            (rem <= 0.0f && next_deg[i] <= eff_tgt[i])) {
          next_deg[i]    = eff_tgt[i];
          current_vel[i] = 0.0f;
        }
      }
      float lo_b = (i == 4) ? GRIP_BOX_DEG : 0.0f;
      float hi_b = (i == 4) ? GRIP_MAX_DEG : 180.0f;
      if (next_deg[i] < lo_b || next_deg[i] > hi_b) {
        next_deg[i]    = constrain(next_deg[i], lo_b, hi_b);
        current_vel[i] = 0.0f;
      }
    }

    if (home2_seq_stage == 0 &&
        !isArmPose3DSafe(next_deg[0], next_deg[1], next_deg[2], next_deg[3]) &&
        isArmPose3DSafe(current_deg[0], current_deg[1], current_deg[2], current_deg[3])) {
      next_deg[0] = current_deg[0];
      current_vel[0] = 0.0f;
      float lift_try = constrain(current_deg[1] + 8.0f * dt, 0.0f, 90.0f);
      if (isArmPose3DSafe(current_deg[0], lift_try, current_deg[2], current_deg[3])) {
        next_deg[1] = lift_try;
        next_deg[2] = current_deg[2];
        next_deg[3] = current_deg[3];
      } else {
        next_deg[1] = current_deg[1];
        next_deg[2] = current_deg[2];
        next_deg[3] = current_deg[3];
      }
    }

    for (int i = 0; i < NUM_SERVOS; i++) {
      if (fabsf(next_deg[i] - current_deg[i]) > 0.0001f) {
        current_deg[i] = next_deg[i];
        writeServoPhaseFine(i, current_deg[i]);
      }
    }

    if (home2_seq_stage > 0) {
      uint8_t last_stage = home2_open_on_done ? 7 : 6;
      bool stage_done = true;
      int check_n = (home2_open_on_done && home2_seq_stage < 7) ? 4 : NUM_SERVOS;
      for (int i = 0; i < check_n; i++) {
        if (fabsf(current_deg[i] - target_deg[i]) > 0.30f) {
          stage_done = false;
          break;
        }
      }
      if (stage_done) {
        if (home2_seq_stage < last_stage) {
          home2_seq_stage++;
          advanceHome2StageTarget();
        } else {
          bool cut_power_after_h2 = home2_relax_on_done;
          home2_seq_stage = 0;
          home2_open_on_done = false;
          home2_relax_on_done = false;
          startup_to_home2_active = false;
          if (cut_power_after_h2) {
            relaxAllServos();
            arm_power_enabled = false;
            Serial.println("#INFO,ARM_POWER_OFF");
          } else {
            Serial.printf("[HOAN TAT HOME 2] {0:30, 3:8, 7:180, 11:180, 15:%.0f} an toan 100%%!\n",
                          current_deg[4]);
          }
        }
      }
    }
  }
}
