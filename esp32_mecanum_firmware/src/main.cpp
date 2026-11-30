#include <Arduino.h>
#include <ESP32Encoder.h>
#include <Wire.h>
#include <MPU6050_light.h>
#include <Adafruit_PWMServoDriver.h>
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

extern "C" void initVariant() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
}

// ============================================================================
// FIRMWARE ESP32 ROBOT MECANUM TỰ HÀNH + TAY MÁY 4-DOF RRRR SIÊU MỊN (PCA9685)
// - Tương thích ngược 100% với Phương án 1 (Bám người) & Phương án 2 (Bám hộp màu):
//   nếu chưa cắm PCA9685 (0x40), xe 4 bánh Mecanum + IMU vẫn chạy độc lập bình thường.
// - Khi có PCA9685 (0x40) trên bus I2C (SDA=21, SCL=27):
//   + Khởi động băm xung vi bước 4 giai đoạn siêu mịn theo thứ tự: 0 -> 3 -> 7 -> 11 -> 15
//     về góc cố định {CH0:170, CH3:0, CH7:180, CH11:0, CH15:90}.
//   + Nội suy quỹ đạo S-Curve Ease-In/Ease-Out 200Hz (5ms) + Dịch pha 5 kênh (5-Phase
//     Staggering) chống sụt áp & khóa bảo vệ tay gắp CH15 >= 35.0 độ chống cháy servo.
// ============================================================================

MPU6050 mpu(Wire);
Adafruit_PWMServoDriver pca = Adafruit_PWMServoDriver(0x40, Wire);

#define NUM_WHEELS 4

enum WheelIndex {
  IDX_FL = 0, // Bánh 1: Trái Trước
  IDX_FR = 1, // Bánh 2: Phải Trước
  IDX_RR = 2, // Bánh 3: Phải Sau
  IDX_RL = 3  // Bánh 4: Trái Sau
};

// 1. CẤU HÌNH CHÂN PHẦN CỨNG 4 BÁNH MECANUM
const int encPinA[NUM_WHEELS] = {32, 26, 16, 19};
const int encPinB[NUM_WHEELS] = {33, 25, 17, 18};

const int rpwmPin[NUM_WHEELS] = {2, 13, 22, 4};
const int lpwmPin[NUM_WHEELS] = {15, 14, 23, 5};

const int MOTOR_DIR[NUM_WHEELS] = {1, -1, 1, -1};

const int I2C_SDA_PIN = 21;
const int I2C_SCL_PIN = 27;

const int PWM_FREQ = 20000;
const int PWM_RESOLUTION = 8;

ESP32Encoder encoders[NUM_WHEELS];

const float GEAR_RATIO = 30.0f;
const float PULSES_PER_REV = 11.0f * 4.0f * GEAR_RATIO; // 1320 xung/vòng bánh
const float WHEEL_RADIUS = 0.0485f;
const float WHEEL_DIAMETER = 2.0f * WHEEL_RADIUS;
const float WHEEL_CIRCUMFERENCE = WHEEL_DIAMETER * PI;
const float LX_PLUS_LY = 0.125f + 0.150f;
const float GRAVITY_MSS = 9.80665f;

float Kp = 220.0f, Ki = 850.0f, Kd = 8.0f;

int64_t prev_count[NUM_WHEELS] = {0, 0, 0, 0};
float velocity[NUM_WHEELS]     = {0.0f, 0.0f, 0.0f, 0.0f};
float target_vel[NUM_WHEELS]   = {0.0f, 0.0f, 0.0f, 0.0f};

float integral[NUM_WHEELS]     = {0.0f, 0.0f, 0.0f, 0.0f};
float prev_error[NUM_WHEELS]   = {0.0f, 0.0f, 0.0f, 0.0f};

bool mpu_ok = false;
bool pca_ok = false;
unsigned long prev_pid_time = 0;
unsigned long last_cmd_time = 0;
bool ros_cmd_active = false;

const unsigned long PID_INTERVAL_MS = 25;
const unsigned long CMD_WATCHDOG_MS = 500;

// 2. CẤU HÌNH TAY MÁY 4-DOF RRRR + KẸP GẮP TRÊN PCA9685 (2 ĐIỂM HOME: HOME 1 -> HOME 2)
const int NUM_SERVOS = 5;
const uint8_t SERVO_CH[NUM_SERVOS]     = {0, 3, 7, 11, 15};
// Thứ tự băm xung an toàn tuyệt đối lên HOME 1 (90° thẳng đứng): CH7 -> CH11 -> CH3 -> CH0 -> CH15
const int INIT_HOME1_ORDER[NUM_SERVOS] = {2, 3, 1, 0, 4};
const float HOME1_DEG[NUM_SERVOS]      = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
const float HOME2_DEG[NUM_SERVOS]      = {170.0f, 0.0f, 180.0f, 0.0f, 90.0f};

const float ARM_L1 = 0.090f;
const float ARM_A1 = 0.020f;
const float ARM_L2 = 0.120f;
const float ARM_L3 = 0.120f;
const float ARM_L4 = 0.100f;

const float GRIP_OPEN_DEG = 90.0f;
const float GRIP_BOX_DEG  = 35.0f;
const float GRIP_MAX_DEG  = 92.0f;

const float SERVO_MIN_US = 540.0f;
const float SERVO_MAX_US = 2360.0f;
const uint16_t PHASE_ON_TICK[NUM_SERVOS] = {0, 750, 1500, 2250, 3000};

float us_per_tick = 4.8828f;
int16_t last_ticks[NUM_SERVOS] = {-1, -1, -1, -1, -1};

const unsigned long ARM_UPDATE_MS = 5; // 200 Hz Accel-Limited Profile
const float MAX_SPEED_DEG_S  = 16.0f;
const float MAX_ACCEL_DEG_S2 = 28.0f;
const float MAX_DECEL_DEG_S2 = 22.0f;

float arm_cur_deg[NUM_SERVOS]   = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
float arm_cur_vel[NUM_SERVOS]   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
float arm_tgt_deg[NUM_SERVOS]   = {170.0f, 0.0f, 180.0f, 0.0f, 90.0f};
bool arm_relaxed = true;
bool startup_to_home2_active = false;
uint8_t home2_seq_stage = 0;
float home2_keep_ch15 = 90.0f;
unsigned long prev_arm_time = 0;

char serial_buf[128];
uint8_t serial_idx = 0;

// ============================================================================
// HÀM ĐIỀU KHIỂN TAY MÁY PCA9685 SIÊU MỊN
// ============================================================================
float angleToMicrosFloat(float deg) {
  deg = constrain(deg, 0.0f, 180.0f);
  return SERVO_MIN_US + (deg / 180.0f) * (SERVO_MAX_US - SERVO_MIN_US);
}

void writeServoPhaseFine(int idx, float deg, bool force_write = false) {
  if (!pca_ok) return;
  float us = angleToMicrosFloat(deg);
  uint16_t width_ticks = (uint16_t)lroundf(us / us_per_tick);
  width_ticks = constrain(width_ticks, (uint16_t)80, (uint16_t)600);
  if (!force_write && last_ticks[idx] == (int16_t)width_ticks) return;
  last_ticks[idx] = (int16_t)width_ticks;
  uint16_t on_tick = PHASE_ON_TICK[idx];
  uint16_t off_tick = (on_tick + width_ticks) & 0x0FFF;
  pca.setPWM(SERVO_CH[idx], on_tick, off_tick);
}

void relaxAllServos() {
  if (!pca_ok) return;
  for (int ch = 0; ch < 16; ch++) pca.setPWM(ch, 0, 4096);
  for (int i = 0; i < NUM_SERVOS; i++) {
    last_ticks[i] = -1;
    arm_cur_vel[i] = 0.0f;
  }
  arm_relaxed = true;
  startup_to_home2_active = false;
  home2_seq_stage = 0;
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

bool isArmPose3DSafe(float ch0, float ch3, float ch7, float ch11) {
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
    float x = r_pts[p] * c1;
    float y = r_pts[p] * s1;
    float z = z_pts[p];
    float ay = fabsf(y);
    if (x < -0.020f && ay < 0.140f) return false;
    if (x >= -0.025f && x <= 0.055f && ay <= 0.056f && z >= -0.023f && z <= 0.012f) return false;
    if (x >= -0.180f && x <= -0.020f && ay <= 0.125f && z <= 0.012f) return false;
    if (x >= 0.032f && x <= 0.112f && ay <= 0.115f && z >= -0.035f && z <= 0.052f) return false;
    if (x >= -0.115f && x <= 0.015f && ay >= 0.120f && ay <= 0.185f && z <= 0.008f) return false;
    if (z < -0.095f) return false;
    if (p >= 2 && fabsf(r_pts[p]) < 0.050f && z >= -0.005f && z < 0.135f) return false;
  }
  return true;
}

void applyArmAntiCollision(float a[NUM_SERVOS]) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (!isfinite(a[i])) a[i] = arm_cur_deg[i];
  }
  a[0] = constrain(a[0], 0.0f, 180.0f);
  bool in_center = (a[0] > 20.0f && a[0] < 160.0f);

  float ch3_min = 0.0f;
  float ch3_max = in_center ? 90.0f : 135.0f;
  a[1] = constrain(a[1], ch3_min, ch3_max);

  float ch7_min = in_center ? max(55.0f, a[1]) : max(0.0f, a[1] - 5.0f);
  float ch7_max = 180.0f;
  a[2] = constrain(a[2], ch7_min, ch7_max);

  a[3] = constrain(a[3], 0.0f, 175.0f);
  a[4] = constrain(a[4], GRIP_BOX_DEG, GRIP_MAX_DEG);

  if (in_center) {
    float ch11_max_safe = constrain(90.0f + a[2] - a[1], 0.0f, 175.0f);
    if (a[3] > ch11_max_safe) a[3] = ch11_max_safe;
  }

  if (!isArmPose3DSafe(a[0], a[1], a[2], a[3])) {
    float ref[4] = {a[0], 50.0f, 110.0f, 90.0f};
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 14; it++) {
      float mid = 0.5f * (lo + hi);
      if (isArmPose3DSafe(ref[0] + mid * (a[0] - ref[0]),
                          ref[1] + mid * (a[1] - ref[1]),
                          ref[2] + mid * (a[2] - ref[2]),
                          ref[3] + mid * (a[3] - ref[3]))) lo = mid;
      else hi = mid;
    }
    for (int j = 0; j < 4; j++) a[j] = ref[j] + lo * (a[j] - ref[j]);
  }
}

void setArmCoordinatedTargets(const float new_tgt[NUM_SERVOS]) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    arm_tgt_deg[i] = new_tgt[i];
  }
}

void advanceHome2StageTarget() {
  if (home2_seq_stage == 1) {
    // Nếu đang vươn thấp (ví dụ vừa gắp vật dưới sàn): dựng thẳng đứng lên 90° trước khi xoay CH0
    float t1[NUM_SERVOS] = {arm_cur_deg[0], 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t1);
  } else if (home2_seq_stage == 2) {
    // Bước 1 của Home 2: Xoay CH0 -> 170° ra mép ngoài bên hông xe trước tiên
    float t2[NUM_SERVOS] = {170.0f, 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t2);
  } else if (home2_seq_stage == 3) {
    // Bước 2 của Home 2: Gập từ từ từ ngọn xuống: CH11 -> 0° (CH15 giữ nguyên)
    float t3[NUM_SERVOS] = {170.0f, 90.0f, 90.0f, 0.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t3);
  } else if (home2_seq_stage == 4) {
    // Bước 3 của Home 2: Gập khuỷu CH7 -> 180°
    float t4[NUM_SERVOS] = {170.0f, 90.0f, 180.0f, 0.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t4);
  } else if (home2_seq_stage == 5) {
    // Bước 4 của Home 2: Hạ vai CH3 -> 0° khép thành Hình Vuông
    float t5[NUM_SERVOS] = {170.0f, 0.0f, 180.0f, 0.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t5);
  }
}

void startHome2Sequence() {
  // Giữ nguyên trạng thái kẹp CH15 hiện tại (đang kẹp hộp 35° sẽ giữ chặt 35°, đang mở 90° giữ 90°)
  home2_keep_ch15 = constrain(arm_tgt_deg[4], GRIP_BOX_DEG, GRIP_MAX_DEG);
  bool already_h2 = (
    fabsf(arm_cur_deg[0] - 170.0f) < 1.0f &&
    fabsf(arm_cur_deg[1] - 0.0f)   < 1.0f &&
    fabsf(arm_cur_deg[2] - 180.0f) < 1.0f &&
    fabsf(arm_cur_deg[3] - 0.0f)   < 1.0f
  );
  bool already_upright_90 = (
    fabsf(arm_cur_deg[1] - 90.0f) < 1.5f &&
    fabsf(arm_cur_deg[2] - 90.0f) < 1.5f &&
    fabsf(arm_cur_deg[3] - 90.0f) < 1.5f
  );
  if (already_h2) {
    home2_seq_stage = 5;
  } else if (!already_upright_90) {
    home2_seq_stage = 1; // Dựng thẳng 90° trước rồi mới xoay CH0 -> 170° -> 11 -> 7 -> 3
  } else {
    home2_seq_stage = 2; // Đã ở HOME 1 (90°): Xoay CH0 -> 170° đầu tiên, rồi gập CH11 -> CH7 -> CH3!
  }
  advanceHome2StageTarget();
}

void pulseChopSingle(int idx, float deg, uint16_t on_ms, uint16_t off_ms) {
  writeServoPhaseFine(idx, deg, true);
  delay(on_ms);
  pca.setPWM(SERVO_CH[idx], 0, 4096);
  last_ticks[idx] = -1;
  delay(off_ms);
  if (mpu_ok) mpu.update();
}

void microChopSingleJointTo90(int idx) {
  float deg = HOME1_DEG[idx];
  for (int s = 0; s < 18; s++) pulseChopSingle(idx, deg, 16, 90);
  for (int s = 0; s < 16; s++) pulseChopSingle(idx, deg, 18, 55);
  for (int s = 0; s < 10; s++) pulseChopSingle(idx, deg, 20, 30);
  for (int s = 0; s < 6;  s++) pulseChopSingle(idx, deg, 24, 14);
  writeServoPhaseFine(idx, deg, true);
  arm_cur_deg[idx] = deg;
  arm_cur_vel[idx] = 0.0f;
  arm_tgt_deg[idx] = deg;
  delay(80);
}

void ultraFineMicroChopStartup() {
  if (!pca_ok) return;
  relaxAllServos();
  arm_relaxed = false;

  // BƯỚC 1: Đưa tay về HOME 1 {90°, 90°, 90°, 90°, 90°} an toàn 100% (500/500 tư thế):
  //   1a) CH7 dẫn trước 6 nhịp (thoát gầm giá đỡ/cam) -> CH11 nhập cuộc -> CH3 nhập cuộc,
  //       băm xung luân phiên từng servo một (không bao giờ cấp dòng 2 servo cùng lúc!) dựng thẳng 90°
  for (int s = 0; s < 56; s++) {
    uint16_t on_ms  = (s < 20) ? 16 : ((s < 40) ? 18 : 22);
    uint16_t off_ms = (s < 20) ? 45 : ((s < 40) ? 28 : 14);
    pulseChopSingle(2, HOME1_DEG[2], on_ms, off_ms);              // CH7 -> 90°
    if (s >= 5)  pulseChopSingle(3, HOME1_DEG[3], on_ms, off_ms); // CH11 -> 90°
    if (s >= 10) pulseChopSingle(1, HOME1_DEG[1], on_ms, off_ms); // CH3 -> 90°
  }
  for (int j = 1; j <= 3; j++) {
    writeServoPhaseFine(j, HOME1_DEG[j], true);
    arm_cur_deg[j] = HOME1_DEG[j];
    arm_cur_vel[j] = 0.0f;
    arm_tgt_deg[j] = HOME1_DEG[j];
  }
  delay(80);

  //   1b) Khi (CH3=90°, CH7=90°, CH11=90°) đã dựng thẳng đứng trên cao -> xoay CH0 -> 90° rồi mở CH15 -> 90°
  microChopSingleJointTo90(0);
  microChopSingleJointTo90(4);

  Serial.println("#INFO,ARM_HOME1_READY");
  for (int w = 0; w < 12; w++) {
    delay(50);
    if (mpu_ok) mpu.update();
  }

  // BƯỚC 2: Từ HOME 1 về HOME 2: Xoay CH0 -> 170° đầu tiên, sau đó gập CH11(0°) -> CH7(180°) -> CH3(0°)
  startup_to_home2_active = true;
  startHome2Sequence();
  prev_arm_time = millis();
}

void updateArmSCurve(unsigned long now) {
  if (!pca_ok || arm_relaxed || (now - prev_arm_time < ARM_UPDATE_MS)) return;
  float dt = (float)(now - prev_arm_time) / 1000.0f;
  if (dt > 0.05f) dt = 0.05f;
  prev_arm_time = now;

  float eff_tgt[NUM_SERVOS];
  for (int i = 0; i < NUM_SERVOS; i++) eff_tgt[i] = arm_tgt_deg[i];

  float cx, cy, cz, cr, tx, ty, tz, tr;
  computeTcpXYZr(arm_cur_deg[0], arm_cur_deg[1], arm_cur_deg[2], arm_cur_deg[3], cx, cy, cz, cr);
  computeTcpXYZr(arm_tgt_deg[0], arm_tgt_deg[1], arm_tgt_deg[2], arm_tgt_deg[3], tx, ty, tz, tr);

  bool cur_in_center = (arm_cur_deg[0] > 20.0f && arm_cur_deg[0] < 160.0f);
  bool tgt_in_center = (arm_tgt_deg[0] > 20.0f && arm_tgt_deg[0] < 160.0f);
  bool cross_sides   = (arm_cur_deg[0] >= 160.0f && arm_tgt_deg[0] <= 20.0f) ||
                       (arm_cur_deg[0] <= 20.0f  && arm_tgt_deg[0] >= 160.0f);

  bool cur_tucked_under = (!cur_in_center && cx < 0.032f && cz < -0.020f && fabsf(cy) < 0.068f);
  bool tgt_tucked_under = (!tgt_in_center && tx < 0.032f && tz < -0.020f && fabsf(ty) < 0.068f);
  bool want_move_arm = (
    fabsf(arm_tgt_deg[0] - arm_cur_deg[0]) > 1.0f ||
    fabsf(arm_tgt_deg[1] - arm_cur_deg[1]) > 1.0f ||
    fabsf(arm_tgt_deg[2] - arm_cur_deg[2]) > 1.0f ||
    fabsf(arm_tgt_deg[3] - arm_cur_deg[3]) > 1.0f
  );

  if (cur_tucked_under && (!tgt_tucked_under || cross_sides) && want_move_arm) {
    eff_tgt[0] = arm_cur_deg[0];
    eff_tgt[1] = 32.0f;
    eff_tgt[2] = 148.0f;
    eff_tgt[3] = 32.0f;
  } else {
    if (!cur_in_center && (tgt_in_center || cross_sides)) {
      if (cross_sides) {
        eff_tgt[1] = constrain(max(arm_tgt_deg[1], 36.0f), 32.0f, 90.0f);
        eff_tgt[2] = constrain(arm_tgt_deg[2], 95.0f, 148.0f);
        eff_tgt[3] = constrain(arm_tgt_deg[3], 32.0f, 110.0f);
      } else if (arm_cur_deg[1] < 24.0f && arm_tgt_deg[1] < 24.0f) {
        eff_tgt[1] = 28.0f;
      }
      bool not_ready_for_center = (
        arm_cur_deg[1] < 18.0f ||
        arm_cur_deg[1] > 90.5f ||
        arm_cur_deg[2] < arm_cur_deg[1] - 0.5f ||
        arm_cur_deg[3] > 90.5f + arm_cur_deg[2] - arm_cur_deg[1] ||
        cz < -0.010f
      );
      if (not_ready_for_center) {
        eff_tgt[0] = (arm_cur_deg[0] >= 160.0f) ? max(arm_tgt_deg[0], 164.0f)
                                                 : min(arm_tgt_deg[0], 16.0f);
        if (cz < -0.005f || arm_cur_deg[1] < 18.0f) {
          eff_tgt[1] = max(eff_tgt[1], 32.0f);
          eff_tgt[2] = min(eff_tgt[2], 148.0f);
          eff_tgt[3] = max(eff_tgt[3], 32.0f);
        }
      }
    }

    if (cur_in_center) {
      float dyn_ch3_min = (!tgt_in_center) ? 34.0f : 0.0f;
      float p0  = arm_cur_deg[0] + arm_cur_vel[0] * 0.35f;
      float p3  = arm_cur_deg[1] + arm_cur_vel[1] * 0.35f;
      float p7  = arm_cur_deg[2] + arm_cur_vel[2] * 0.35f;
      float p11 = arm_cur_deg[3] + arm_cur_vel[3] * 0.35f;
      bool cam_ahead = !isArmPose3DSafe(p0, p3, p7, p11);
      if (!cam_ahead && fabsf(eff_tgt[0] - arm_cur_deg[0]) > 2.5f) {
        float dir0 = (eff_tgt[0] > arm_cur_deg[0]) ? 1.0f : -1.0f;
        float look_ch0 = arm_cur_deg[0] + dir0 * min(14.0f, fabsf(eff_tgt[0] - arm_cur_deg[0]));
        cam_ahead = !isArmPose3DSafe(look_ch0, arm_cur_deg[1], arm_cur_deg[2], arm_cur_deg[3]);
      }
      bool high_shoulder = (arm_cur_deg[1] >= 85.0f && arm_tgt_deg[1] >= 85.0f);
      float dyn_ch7_max = (!tgt_in_center && !high_shoulder) ? 148.0f : 180.0f;
      if (cam_ahead) {
        eff_tgt[0] = arm_cur_deg[0];
        dyn_ch3_min = max(dyn_ch3_min, 52.0f);
        dyn_ch7_max = min(dyn_ch7_max, 132.0f);
      }
      eff_tgt[1] = constrain(eff_tgt[1], dyn_ch3_min, 90.0f);
      float dyn_ch7_min = max(55.0f, arm_cur_deg[1] + ((arm_tgt_deg[2] < 88.0f) ? 4.0f : 0.0f));
      eff_tgt[2] = constrain(eff_tgt[2], dyn_ch7_min, dyn_ch7_max);
      float wrist_cap = (arm_tgt_deg[3] > 92.0f) ? 85.0f : 90.0f;
      float dyn_ch11_max = constrain(wrist_cap + arm_cur_deg[2] - arm_cur_deg[1], 0.0f, 175.0f);
      float dyn_ch11_min = (!tgt_in_center && !high_shoulder) ? 32.0f : 0.0f;
      eff_tgt[3] = constrain(eff_tgt[3], dyn_ch11_min, dyn_ch11_max);
    } else {
      eff_tgt[2] = max(eff_tgt[2], max(0.0f, arm_cur_deg[1] - 5.0f));
      if (tgt_tucked_under) {
        bool passed_gateway = (
          fabsf(arm_cur_deg[0] - arm_tgt_deg[0]) < 4.0f &&
          ((arm_cur_deg[1] <= 34.0f && arm_cur_deg[2] >= 146.0f && arm_cur_deg[3] <= 36.0f) ||
           (arm_cur_deg[2] >= 176.0f && arm_cur_deg[3] <= 4.0f))
        );
        if (!passed_gateway) {
          eff_tgt[1] = 32.0f;
          eff_tgt[2] = 148.0f;
          eff_tgt[3] = 32.0f;
        }
      }
    }
  }

  float max_rem = 1.0f;
  for (int i = 0; i < NUM_SERVOS; i++) {
    float r_i = fabsf(eff_tgt[i] - arm_cur_deg[i]);
    if (r_i > max_rem) max_rem = r_i;
  }

  float next_deg[NUM_SERVOS];
  float max_dv = MAX_ACCEL_DEG_S2 * dt;
  for (int i = 0; i < NUM_SERVOS; i++) {
    float rem = eff_tgt[i] - arm_cur_deg[i];
    float abs_rem = fabsf(rem);
    if (abs_rem <= 0.015f && fabsf(arm_cur_vel[i]) <= max_dv * 1.05f) {
      next_deg[i]    = eff_tgt[i];
      arm_cur_vel[i] = 0.0f;
    } else {
      float spd_cap = constrain(MAX_SPEED_DEG_S * (abs_rem / max_rem), 4.0f, MAX_SPEED_DEG_S);
      float v_brake = sqrtf(2.0f * MAX_DECEL_DEG_S2 * abs_rem);
      float v_mag   = min(spd_cap, v_brake);
      float v_des   = (rem >= 0.0f) ? v_mag : -v_mag;
      float dv      = constrain(v_des - arm_cur_vel[i], -max_dv, max_dv);
      arm_cur_vel[i] += dv;
      next_deg[i] = arm_cur_deg[i] + arm_cur_vel[i] * dt;
      if ((rem >= 0.0f && next_deg[i] >= eff_tgt[i]) ||
          (rem <= 0.0f && next_deg[i] <= eff_tgt[i])) {
        next_deg[i]    = eff_tgt[i];
        arm_cur_vel[i] = 0.0f;
      }
    }
    float lo_b = (i == 4) ? GRIP_BOX_DEG : 0.0f;
    float hi_b = (i == 4) ? GRIP_MAX_DEG : 180.0f;
    if (next_deg[i] < lo_b || next_deg[i] > hi_b) {
      next_deg[i]    = constrain(next_deg[i], lo_b, hi_b);
      arm_cur_vel[i] = 0.0f;
    }
  }

  if (!isArmPose3DSafe(next_deg[0], next_deg[1], next_deg[2], next_deg[3]) &&
      isArmPose3DSafe(arm_cur_deg[0], arm_cur_deg[1], arm_cur_deg[2], arm_cur_deg[3])) {
    next_deg[0] = arm_cur_deg[0];
    arm_cur_vel[0] = 0.0f;
    float lift_try = constrain(arm_cur_deg[1] + 8.0f * dt, 0.0f, 90.0f);
    next_deg[1] = isArmPose3DSafe(arm_cur_deg[0], lift_try, arm_cur_deg[2], arm_cur_deg[3])
                    ? lift_try : arm_cur_deg[1];
    next_deg[2] = arm_cur_deg[2];
    next_deg[3] = arm_cur_deg[3];
  }

  for (int i = 0; i < NUM_SERVOS; i++) {
    if (fabsf(next_deg[i] - arm_cur_deg[i]) > 0.0001f) {
      arm_cur_deg[i] = next_deg[i];
      writeServoPhaseFine(i, arm_cur_deg[i]);
    }
  }

  if (home2_seq_stage > 0) {
    bool stage_done = true;
    for (int i = 0; i < NUM_SERVOS; i++) {
      if (fabsf(arm_cur_deg[i] - arm_tgt_deg[i]) > 0.30f) {
        stage_done = false;
        break;
      }
    }
    if (stage_done) {
      if (home2_seq_stage < 5) {
        home2_seq_stage++;
        advanceHome2StageTarget();
      } else {
        home2_seq_stage = 0;
        if (startup_to_home2_active) {
          startup_to_home2_active = false;
          Serial.println("#INFO,ARM_HOME_READY");
        }
      }
    }
  }
}

// ============================================================================
// HÀM ĐIỀU KHIỂN ĐỘNG CƠ BTS7960 & PID 4 BÁNH MECANUM
// ============================================================================
void writePWM(int wheel_idx, int r_val, int l_val) {
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(rpwmPin[wheel_idx], r_val);
    ledcWrite(lpwmPin[wheel_idx], l_val);
  #else
    ledcWrite(wheel_idx * 2, r_val);
    ledcWrite(wheel_idx * 2 + 1, l_val);
  #endif
}

void setMotorPWM(int wheel_idx, int speed_pwm) {
  speed_pwm = constrain(speed_pwm * MOTOR_DIR[wheel_idx], -255, 255);
  if (speed_pwm > 0) writePWM(wheel_idx, speed_pwm, 0);
  else if (speed_pwm < 0) writePWM(wheel_idx, 0, -speed_pwm);
  else writePWM(wheel_idx, 0, 0);
}

int computePID(int i, float setpoint, float measured, float dt_sec) {
  if (fabsf(setpoint) < 0.001f) {
    integral[i] = 0.0f;
    prev_error[i] = 0.0f;
    return 0;
  }
  if ((setpoint > 0.0f && integral[i] < 0.0f) || (setpoint < 0.0f && integral[i] > 0.0f)) {
    integral[i] = 0.0f;
  }
  float error = setpoint - measured;
  integral[i] = constrain(integral[i] + error * dt_sec, -255.0f / Ki, 255.0f / Ki);
  float derivative = (error - prev_error[i]) / dt_sec;
  prev_error[i] = error;
  return constrain((int)roundf((Kp * error) + (Ki * integral[i]) + (Kd * derivative)), -255, 255);
}

void stopRobot() {
  for (int i = 0; i < NUM_WHEELS; i++) {
    target_vel[i] = 0.0f;
    integral[i] = 0.0f;
    prev_error[i] = 0.0f;
    setMotorPWM(i, 0);
  }
}

void applyBodyTwist(float vx, float vy, float wz) {
  if (fabsf(vx) < 0.001f && fabsf(vy) < 0.001f && fabsf(wz) < 0.001f) {
    stopRobot();
    return;
  }
  float rot = LX_PLUS_LY * wz;
  target_vel[IDX_FL] = vx - vy - rot;
  target_vel[IDX_FR] = vx + vy + rot;
  target_vel[IDX_RR] = vx - vy + rot;
  target_vel[IDX_RL] = vx + vy - rot;
}

// ============================================================================
// XỬ LÝ GÓI LỆNH TỪ RASPBERRY PI 5 QUA USB SERIAL
//   - "V,vx,vy,wz"          : Đặt vận tốc thân xe Mecanum (m/s, m/s, rad/s)
//   - "A,a0,a3,a7,a11,a15"  : Đặt góc mục tiêu S-Curve 200Hz cho 5 khớp tay máy
//   - "H"                   : Về Home an toàn {170, 0, 180, 0, 90}
//   - "G" / "O" / "S"       : Đóng gắp 35° / Mở kẹp 90° / Thả lỏng toàn bộ servo
//   - "R"                   : Reset bộ đếm Encoder về 0
// ============================================================================
void processSerialLine(char *line) {
  if (line[0] == 'V' && line[1] == ',') {
    float vx = 0.0f, vy = 0.0f, wz = 0.0f;
    if (sscanf(line + 2, "%f,%f,%f", &vx, &vy, &wz) == 3) {
      applyBodyTwist(vx, vy, wz);
      last_cmd_time = millis();
      ros_cmd_active = true;
    }
  } else if (line[0] == 'A' && line[1] == ',' && pca_ok) {
    if (startup_to_home2_active) return; // Hoàn tất HOME 1 -> HOME 2 khi mới bật trước khi nhận lệnh vươn
    float a[NUM_SERVOS];
    if (sscanf(line + 2, "%f,%f,%f,%f,%f", &a[0], &a[1], &a[2], &a[3], &a[4]) == 5) {
      if (isfinite(a[0]) && isfinite(a[1]) && isfinite(a[2]) && isfinite(a[3]) && isfinite(a[4])) {
        if (arm_relaxed) {
          stopRobot();
          ultraFineMicroChopStartup();
          return;
        }
        home2_seq_stage = 0;
        applyArmAntiCollision(a);
        setArmCoordinatedTargets(a);
      }
    }
  } else if (line[0] == '1' && pca_ok) {
    startup_to_home2_active = false;
    home2_seq_stage = 0;
    if (arm_relaxed) {
      stopRobot();
      ultraFineMicroChopStartup();
      startup_to_home2_active = false;
      home2_seq_stage = 0;
      setArmCoordinatedTargets(HOME1_DEG);
    } else {
      setArmCoordinatedTargets(HOME1_DEG);
    }
  } else if ((line[0] == 'H' || line[0] == '2') && pca_ok) {
    if (line[0] == 'H' && line[1] == '1') {
      startup_to_home2_active = false;
      home2_seq_stage = 0;
      setArmCoordinatedTargets(HOME1_DEG);
    } else if (arm_relaxed) {
      stopRobot();
      ultraFineMicroChopStartup();
    } else {
      startHome2Sequence();
    }
  } else if (line[0] == 'G' && pca_ok) {
    if (arm_relaxed) {
      stopRobot();
      ultraFineMicroChopStartup();
      return;
    }
    if (home2_seq_stage > 0) home2_keep_ch15 = GRIP_BOX_DEG;
    float g[NUM_SERVOS];
    for (int i = 0; i < 4; i++) g[i] = arm_tgt_deg[i];
    g[4] = GRIP_BOX_DEG;
    setArmCoordinatedTargets(g);
  } else if (line[0] == 'O' && pca_ok) {
    if (arm_relaxed) {
      stopRobot();
      ultraFineMicroChopStartup();
      return;
    }
    if (home2_seq_stage > 0) home2_keep_ch15 = GRIP_OPEN_DEG;
    float o[NUM_SERVOS];
    for (int i = 0; i < 4; i++) o[i] = arm_tgt_deg[i];
    o[4] = GRIP_OPEN_DEG;
    setArmCoordinatedTargets(o);
  } else if (line[0] == 'S' && pca_ok) {
    relaxAllServos();
  } else if (line[0] == 'R') {
    stopRobot();
    for (int i = 0; i < NUM_WHEELS; i++) {
      encoders[i].clearCount();
      prev_count[i] = 0;
      velocity[i] = 0.0f;
    }
    ros_cmd_active = false;
  }
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (serial_idx > 0) {
        serial_buf[serial_idx] = '\0';
        processSerialLine(serial_buf);
        serial_idx = 0;
      }
    } else if (serial_idx < sizeof(serial_buf) - 1) {
      serial_buf[serial_idx++] = c;
    } else {
      serial_idx = 0;
    }
  }
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
  btStop();

  Serial.begin(115200);

  ESP32Encoder::useInternalWeakPullResistors = puType::up;
  for (int i = 0; i < NUM_WHEELS; i++) {
    encoders[i].attachFullQuad(encPinA[i], encPinB[i]);
    encoders[i].clearCount();
    #if ESP_ARDUINO_VERSION_MAJOR >= 3
      ledcAttach(rpwmPin[i], PWM_FREQ, PWM_RESOLUTION);
      ledcAttach(lpwmPin[i], PWM_FREQ, PWM_RESOLUTION);
    #else
      ledcSetup(i * 2, PWM_FREQ, PWM_RESOLUTION);
      ledcAttachPin(rpwmPin[i], i * 2);
      ledcSetup(i * 2 + 1, PWM_FREQ, PWM_RESOLUTION);
      ledcAttachPin(lpwmPin[i], i * 2 + 1);
    #endif
  }
  stopRobot();
  delay(1200);

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(200000);
  Wire.setTimeOut(20);

  // Kiểm tra tự động PCA9685 (0x40) trên cùng bus I2C (21, 27)
  Wire.beginTransmission(0x40);
  if (Wire.endTransmission() == 0) {
    pca_ok = true;
    pca.begin();
    pca.setOscillatorFrequency(27000000);
    pca.setPWMFreq(50);
    uint16_t prescale = pca.readPrescale() + 1;
    us_per_tick = (1000000.0f * (float)prescale) / 27000000.0f;
    relaxAllServos();
    Serial.println("#INFO,PCA9685_DETECTED");
  }

  if (mpu.begin() == 0) {
    mpu.calcOffsets(true, true);
    mpu_ok = true;
    Serial.println("#INFO,MPU6050_READY");
  } else {
    mpu_ok = false;
    Serial.println("#WARN,MPU6050_FAIL");
  }

  if (pca_ok) {
    ultraFineMicroChopStartup();
  }

  for (int i = 0; i < NUM_WHEELS; i++) {
    encoders[i].clearCount();
    prev_count[i] = 0;
  }
  prev_pid_time = millis();
  prev_arm_time = millis();
  last_cmd_time = millis();
}

void loop() {
  if (mpu_ok) {
    mpu.update();
  }

  readSerialCommands();

  unsigned long now = millis();
  updateArmSCurve(now);

  if (ros_cmd_active && (now - last_cmd_time > CMD_WATCHDOG_MS)) {
    stopRobot();
    ros_cmd_active = false;
  }

  unsigned long dt = now - prev_pid_time;
  if (dt >= PID_INTERVAL_MS) {
    float dt_sec = (float)dt / 1000.0f;
    prev_pid_time = now;

    float wheel_pos_rad[NUM_WHEELS];

    for (int i = 0; i < NUM_WHEELS; i++) {
      int64_t current_count = encoders[i].getCount();
      int64_t delta_count = current_count - prev_count[i];
      prev_count[i] = current_count;

      float raw_vel = (((float)delta_count / PULSES_PER_REV) * WHEEL_CIRCUMFERENCE) / dt_sec;
      velocity[i] = 0.7f * raw_vel + 0.3f * velocity[i];

      int pwm = computePID(i, target_vel[i], velocity[i], dt_sec);
      setMotorPWM(i, pwm);

      wheel_pos_rad[i] = ((float)current_count / PULSES_PER_REV) * TWO_PI;
    }

    float v_fl = velocity[IDX_FL];
    float v_fr = velocity[IDX_FR];
    float v_rr = velocity[IDX_RR];
    float v_rl = velocity[IDX_RL];

    float vx_meas = 0.25f * (v_fl + v_fr + v_rl + v_rr);
    float vy_meas = 0.25f * (-v_fl + v_fr + v_rl - v_rr);
    float wz_meas = (-v_fl + v_fr - v_rl + v_rr) / (4.0f * LX_PLUS_LY);

    float yaw_rad = 0.0f, gz_rad_s = 0.0f;
    float ax_ms2 = 0.0f, ay_ms2 = 0.0f, az_ms2 = GRAVITY_MSS;
    if (mpu_ok) {
      yaw_rad  = mpu.getAngleZ() * DEG_TO_RAD;
      gz_rad_s = mpu.getGyroZ() * DEG_TO_RAD;
      ax_ms2   = mpu.getAccX() * GRAVITY_MSS;
      ay_ms2   = mpu.getAccY() * GRAVITY_MSS;
      az_ms2   = mpu.getAccZ() * GRAVITY_MSS;
    }

    char out_buf[192];
    snprintf(
      out_buf, sizeof(out_buf),
      "D,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
      vx_meas, vy_meas, wz_meas,
      yaw_rad, gz_rad_s,
      ax_ms2, ay_ms2, az_ms2,
      wheel_pos_rad[IDX_FL], wheel_pos_rad[IDX_FR], wheel_pos_rad[IDX_RL], wheel_pos_rad[IDX_RR]
    );
    Serial.print(out_buf);
  }
}
