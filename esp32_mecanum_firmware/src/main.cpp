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
//   + Khởi động mượt lên HOME 1 {90,90,90,90} rồi gập về HOME 2 theo đúng thứ tự né cam:
//     CH0(30°) -> CH3(0°) -> CH11(180°) -> CH7(180°) thành Hình Vuông rồi mới mở CH15(90°).
//   + Nội suy quỹ đạo S-Curve Ease-In/Ease-Out 200Hz (5ms) + Dịch pha 5 kênh (5-Phase
//     Staggering) chống sụt áp & khóa bảo vệ tay gắp CH15 >= 35.0 độ chống cháy servo.
// ============================================================================

MPU6050 mpu(Wire);
Adafruit_PWMServoDriver pca = Adafruit_PWMServoDriver(0x40, Wire);

#define NUM_WHEELS 4

enum WheelIndex {
  IDX_FL = 0, // Bánh 1: Trái Trước (MOTOR_DIR = +1, enc 32/33, pwm 2/15)
  IDX_FR = 1, // Bánh 2: Phải Trước (MOTOR_DIR = -1, enc 26/25, pwm 13/14)
  IDX_RL = 2, // Bánh 3: Trái Sau   (MOTOR_DIR = +1, enc 16/17, pwm 22/23)
  IDX_RR = 3  // Bánh 4: Phải Sau   (MOTOR_DIR = -1, enc 19/18, pwm 4/5)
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

// PID + Feedforward Stribeck chống stick-slip: đủ lực phá ma sát tĩnh khi nhích gần hộp & tắt boost ngay khi lăn
float Kp = 220.0f, Ki = 680.0f, Kd = 4.5f;
float Kf = 280.0f;                    // Feedforward tuyến tính PWM / (m/s)
float PWM_STICTION = 28.0f;           // Bù ma sát động ở PWM 20kHz giúp bánh lăn đều ở tốc độ thấp
float PWM_BREAKAWAY_BOOST = 18.0f;    // Xung phá ma sát tĩnh tự tắt ngay khi |v|>=0.005 (không vọt lố!)
const float PID_INT_PWM_MAX = 125.0f; // Khóa trần tích phân chống giật vọt lố khi đổi tải sàn

// Giới hạn tốc độ bánh & độ dốc gia tốc đề-pa êm chống trượt con lăn Mecanum 45°
const float MAX_WHEEL_VEL   = 0.28f; // m/s (trần vận tốc dài từng bánh)
const float MAX_WHEEL_ACCEL = 1.15f; // m/s^2 (đề-pa dứt khoát qua vùng chết, không trượt con lăn)
const float MAX_WHEEL_DECEL = 1.60f; // m/s^2 (phanh dứt điểm khi dừng vi chỉnh)

int64_t prev_count[NUM_WHEELS]  = {0, 0, 0, 0};
float velocity[NUM_WHEELS]      = {0.0f, 0.0f, 0.0f, 0.0f};
float target_vel[NUM_WHEELS]    = {0.0f, 0.0f, 0.0f, 0.0f};
float ramped_vel[NUM_WHEELS]    = {0.0f, 0.0f, 0.0f, 0.0f};

float integral[NUM_WHEELS]      = {0.0f, 0.0f, 0.0f, 0.0f};
float prev_measured[NUM_WHEELS] = {0.0f, 0.0f, 0.0f, 0.0f};
float filt_deriv[NUM_WHEELS]    = {0.0f, 0.0f, 0.0f, 0.0f};
uint8_t active_cardinal_axis    = 0; // 0: Dừng, 1: Tiến/Lùi (vx), 2: Trượt ngang (vy), 3: Xoay (wz)

bool mpu_ok = false;
bool pca_ok = false;
unsigned long prev_pid_time = 0;
unsigned long last_cmd_time = 0;
unsigned long last_pca_retry_ms = 0;
bool ros_cmd_active = false;

const unsigned long PID_INTERVAL_MS = 25;
const unsigned long CMD_WATCHDOG_MS = 500;

// 2. CẤU HÌNH TAY MÁY 4-DOF RRRR + KẸP GẮP TRÊN PCA9685 (2 ĐIỂM HOME: HOME 1 -> HOME 2)
const int NUM_SERVOS = 5;
const uint8_t SERVO_CH[NUM_SERVOS]     = {0, 3, 7, 11, 15};
// Thứ tự băm xung an toàn tuyệt đối lên HOME 1 (90° thẳng đứng): CH7 -> CH11 -> CH3 -> CH0 -> CH15
const int INIT_HOME1_ORDER[NUM_SERVOS] = {2, 3, 1, 0, 4};
const float HOME2_CH3_DEG              = 8.0f; // Bù 540us để CH3 dừng đúng phương ngang 0° thật, kẹp cách sàn >= 3.5cm
const float HOME1_DEG[NUM_SERVOS]      = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
const float HOME2_DEG[NUM_SERVOS]      = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, 90.0f};

const float ARM_L1 = 0.090f;
const float ARM_A1 = 0.020f;
const float ARM_L2 = 0.120f;
const float ARM_L3 = 0.120f;
const float ARM_L4 = 0.100f;

const float GRIP_OPEN_DEG = 90.0f;
const float GRIP_BOX_DEG  = 32.0f;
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
const float GRIP_SPEED_DEG_S  = 42.0f;
const float GRIP_ACCEL_DEG_S2 = 95.0f;
const float GRIP_DECEL_DEG_S2 = 80.0f;

float arm_cur_deg[NUM_SERVOS]   = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
float arm_cur_vel[NUM_SERVOS]   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
float arm_tgt_deg[NUM_SERVOS]   = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, 90.0f};
bool arm_relaxed = true;
bool arm_power_enabled = true;
bool startup_to_home2_active = false;
unsigned long startup_t0_ms = 0;
bool home2_open_on_done = false;
bool home2_relax_on_done = false;
uint8_t home2_seq_stage = 0;
unsigned long home2_settle_t0 = 0;
unsigned long last_arm_lock_warn_ms = 0;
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
  home2_open_on_done = false;
  home2_relax_on_done = false;
  home2_seq_stage = 0;
  home2_settle_t0 = 0;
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
    if (x < -0.020f && ay < 0.140f && z < 0.165f) return false;
    if (x >= -0.025f && x <= 0.055f && ay <= 0.056f && z >= -0.023f && z <= 0.012f) return false;
    if (x >= -0.180f && x <= -0.020f && ay <= 0.125f && z <= 0.012f) return false;
    // Bảo vệ thân cam treo ngược & thanh đỡ ngang 23.5cm phía trên-sau gốc tay máy O_0
    if (x <= -0.070f && ay <= 0.095f && z >= 0.275f) return false;
    if (x >= -0.115f && x <= 0.015f && ay >= 0.120f && ay <= 0.185f && z <= 0.008f) return false;
    if (z < -0.115f) return false;
    if (p >= 2 && fabsf(r_pts[p]) < 0.036f && z >= -0.005f && z < 0.135f) return false;
  }
  return true;
}

void applyArmAntiCollision(float a[NUM_SERVOS]) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (!isfinite(a[i])) a[i] = arm_cur_deg[i];
  }
  a[0] = constrain(a[0], 0.0f, 180.0f);
  bool in_center = (a[0] > 35.0f && a[0] < 145.0f);

  float ch3_min = 0.0f;
  float ch3_max = in_center ? 90.0f : 135.0f;
  a[1] = constrain(a[1], ch3_min, ch3_max);

  float ch7_min = in_center ? max(55.0f, a[1]) : max(0.0f, a[1] - 5.0f);
  float ch7_max = 180.0f;
  a[2] = constrain(a[2], ch7_min, ch7_max);

  a[3] = constrain(a[3], 0.0f, 180.0f);
  a[4] = constrain(a[4], GRIP_BOX_DEG, GRIP_MAX_DEG);

  if (in_center) {
    float ch11_max_safe = constrain(90.0f + a[2] - a[1], 0.0f, 180.0f);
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
    // Về HOME 1 (Pha 1a): Đưa vai CH3, khuỷu CH7, cổ tay CH11 lên thẳng đứng 90° êm mượt
    float t1a[NUM_SERVOS] = {arm_cur_deg[0], 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t1a);
  } else if (home2_seq_stage == 2) {
    // Về HOME 1 (Pha 1b): Đưa đế CH0 về đúng 90° hoàn tất tư thế HOME 1 {90, 90, 90, 90, CH15}
    float t1b[NUM_SERVOS] = {90.0f, 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t1b);
  } else if (home2_seq_stage == 3) {
    // Từ HOME 1 về HOME 2 — Bước 1 (CH0): Quay riêng đế CH0 về 30° (3 khớp trên giữ thẳng đứng 90°)
    Serial.println("#INFO,H2_STEP1_CH0_30");
    float t2[NUM_SERVOS] = {30.0f, 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t2);
  } else if (home2_seq_stage == 4) {
    // Từ HOME 1 về HOME 2 — Bước 2 (CH3): Hạ riêng vai CH3 về ngang chuẩn (HOME2_CH3_DEG=8°, không chúc sàn!)
    Serial.println("#INFO,H2_STEP2_CH3_8");
    float t3[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t3);
  } else if (home2_seq_stage == 5) {
    // Từ HOME 1 về HOME 2 — Bước 3 (CH11): Ngửa riêng cổ tay CH11 lên 180° TRƯỚC (CH7 khóa cứng ở 90°!)
    Serial.println("#INFO,H2_STEP3_CH11_180");
    float t4[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 90.0f, 180.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t4);
  } else if (home2_seq_stage == 6) {
    // Từ HOME 1 về HOME 2 — Bước 4 (CH7): Gập riêng khuỷu CH7 về 180° khép Hình Vuông (không chạm đất!)
    Serial.println("#INFO,H2_STEP4_CH7_180");
    float t5[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, home2_keep_ch15};
    setArmCoordinatedTargets(t5);
  } else if (home2_seq_stage == 7) {
    // Bước 5 (CH15): Chỉ sau khi CH0 -> CH3 -> CH11 -> CH7 xong xuôi hoàn toàn mới mở tay gắp 90°!
    Serial.println("#INFO,H2_STEP5_OPEN_CH15");
    float t6[NUM_SERVOS] = {30.0f, HOME2_CH3_DEG, 180.0f, 180.0f, GRIP_OPEN_DEG};
    setArmCoordinatedTargets(t6);
  } else if (home2_seq_stage == 10) {
    // Đánh thức không chặn (Bước W1): Khóa CH11=180° ngửa lên, nhấc riêng vai CH3 -> 90° khỏi sàn trước
    Serial.println("#INFO,WAKE_STEP1_CH3_90");
    writeServoPhaseFine(3, 180.0f, true);
    writeServoPhaseFine(1, arm_cur_deg[1], true);
    float tw1[NUM_SERVOS] = {arm_cur_deg[0], 90.0f, arm_cur_deg[2], 180.0f, home2_keep_ch15};
    setArmCoordinatedTargets(tw1);
  } else if (home2_seq_stage == 11) {
    // Đánh thức không chặn (Bước W2): Duỗi riêng khuỷu CH7 -> 90° ở trên không (z > 31cm)
    Serial.println("#INFO,WAKE_STEP2_CH7_90");
    writeServoPhaseFine(2, arm_cur_deg[2], true);
    float tw2[NUM_SERVOS] = {arm_cur_deg[0], 90.0f, 90.0f, 180.0f, home2_keep_ch15};
    setArmCoordinatedTargets(tw2);
  } else if (home2_seq_stage == 12) {
    // Đánh thức không chặn (Bước W3): Đưa riêng cổ tay CH11 -> 90° ở trên không (z > 43cm)
    Serial.println("#INFO,WAKE_STEP3_CH11_90");
    float tw3[NUM_SERVOS] = {arm_cur_deg[0], 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(tw3);
  } else if (home2_seq_stage == 13) {
    // Đánh thức không chặn (Bước W4): Quay riêng đế CH0 -> 90° hoàn tất HOME 1 {90, 90, 90, 90}
    Serial.println("#INFO,WAKE_STEP4_CH0_90");
    writeServoPhaseFine(0, arm_cur_deg[0], true);
    float tw4[NUM_SERVOS] = {90.0f, 90.0f, 90.0f, 90.0f, home2_keep_ch15};
    setArmCoordinatedTargets(tw4);
  }
}

void startHome2Sequence(bool open_gripper_when_done = false) {
  // Giữ nguyên trạng thái kẹp CH15 suốt quá trình gập (đang kẹp hộp 34° giữ chặt 34°)
  home2_keep_ch15 = constrain(arm_tgt_deg[4], GRIP_BOX_DEG, GRIP_MAX_DEG);
  if (open_gripper_when_done) {
    home2_open_on_done = true;
  }
  // Chống lệnh '2' lặp lại khi đang gập giữa chừng
  if (home2_seq_stage > 0) {
    arm_tgt_deg[4] = home2_keep_ch15;
    return;
  }
  home2_settle_t0 = 0;
  bool already_h2 = (
    fabsf(arm_cur_deg[0] - 30.0f)         < 1.5f &&
    fabsf(arm_cur_deg[1] - HOME2_CH3_DEG) < 1.5f &&
    fabsf(arm_cur_deg[2] - 180.0f)        < 1.5f &&
    fabsf(arm_cur_deg[3] - 180.0f)        < 1.5f
  );
  bool already_home1_90 = (
    fabsf(arm_cur_deg[0] - 90.0f) < 1.5f &&
    fabsf(arm_cur_deg[1] - 90.0f) < 1.5f &&
    fabsf(arm_cur_deg[2] - 90.0f) < 1.5f &&
    fabsf(arm_cur_deg[3] - 90.0f) < 1.5f
  );
  if (already_h2) {
    home2_seq_stage = home2_open_on_done ? 7 : 6;
  } else if (!already_home1_90) {
    // Dựng về HOME 1 trước, sau đó đi chuẩn: CH0 -> CH3 -> CH11 -> CH7 -> xong mới mở CH15
    home2_seq_stage = 1;
  } else {
    // Đã ở HOME 1: CH0 -> CH3 -> CH11 -> CH7 -> xong mới mở CH15
    home2_seq_stage = 3;
  }
  advanceHome2StageTarget();
}

void smoothRampSingleJoint(int idx, float start_deg, float end_deg, float speed_deg_s) {
  // Nội suy mượt liên tục giữ nguyên xung PWM 50Hz (TUYỆT ĐỐI KHÔNG ngắt PWM 4096 giữa chừng
  // nên cánh tay không bao giờ bị rơi tự do vì trọng lực rồi giật ngược lên!)
  float cur = start_deg;
  writeServoPhaseFine(idx, cur, true);
  delay(20);
  const float dt = 0.010f; // 100 Hz
  while (fabsf(end_deg - cur) > 0.25f) {
    float step = speed_deg_s * dt;
    if (fabsf(end_deg - cur) <= step) cur = end_deg;
    else cur += (end_deg > cur) ? step : -step;
    writeServoPhaseFine(idx, cur);
    delay(10);
    if (mpu_ok) mpu.update();
  }
  writeServoPhaseFine(idx, end_deg, true);
  arm_cur_deg[idx] = end_deg;
  arm_cur_vel[idx] = 0.0f;
  arm_tgt_deg[idx] = end_deg;
  delay(60);
}

void ultraFineMicroChopStartup() {
  if (!pca_ok) return;
  relaxAllServos();
  arm_relaxed = false;

  // BƯỚC 1: Nhấc vai CH3 lên 90° TRƯỚC (giữ CH11=180° ngửa lên để tuyệt đối không duỗi CH7 quẹt sàn!),
  //         rồi mới duỗi khuỷu CH7 -> 90°, cổ tay CH11 -> 90°, đế CH0 -> 90° lên HOME 1
  arm_cur_deg[4] = 54.0f;
  arm_tgt_deg[4] = 54.0f;
  arm_cur_vel[4] = 0.0f;
  writeServoPhaseFine(3, 180.0f, true);                  // Khóa cổ tay CH11 ngửa lên chống rũ xuống sàn
  arm_cur_deg[3] = 180.0f;
  arm_tgt_deg[3] = 180.0f;
  delay(25);
  smoothRampSingleJoint(1, 14.0f,  HOME1_DEG[1], 14.0f); // 1) Nhấc vai CH3 lên 90° cao khỏi mặt đất trước!
  smoothRampSingleJoint(2, 170.0f, HOME1_DEG[2], 18.0f); // 2) Duỗi khuỷu CH7 -> 90° ở trên không (z>31cm)
  smoothRampSingleJoint(3, 180.0f, HOME1_DEG[3], 20.0f); // 3) Đưa cổ tay CH11 -> 90° ở trên không (z>43cm)
  smoothRampSingleJoint(0, 35.0f,  HOME1_DEG[0], 18.0f); // 4) Quay đế CH0 -> 90° hoàn tất HOME 1

  Serial.println("#INFO,ARM_HOME1_READY");
  for (int w = 0; w < 10; w++) {
    delay(50);
    if (mpu_ok) mpu.update();
  }

  // BƯỚC 2: Từ HOME 1 về HOME 2 đúng thứ tự: CH0(30°) -> CH3(8°) -> CH11(180°) -> CH7(180°) -> mở CH15(90°)
  startup_to_home2_active = true;
  startup_t0_ms = millis();
  home2_open_on_done = false;
  home2_relax_on_done = false;
  startHome2Sequence(true);
  prev_arm_time = millis();
}

void startNonBlockingArmWakeup() {
  if (!pca_ok) return;
  arm_power_enabled = true;
  home2_relax_on_done = false;
  if (arm_relaxed) {
    relaxAllServos();
    arm_relaxed = false;
    startup_to_home2_active = true;
    startup_t0_ms = millis();
    home2_open_on_done = true;
    home2_settle_t0 = 0;
    home2_keep_ch15 = 54.0f;
    const float seed_deg[NUM_SERVOS] = {35.0f, 14.0f, 170.0f, 180.0f, 54.0f};
    for (int i = 0; i < NUM_SERVOS; i++) {
      arm_cur_deg[i] = seed_deg[i];
      arm_tgt_deg[i] = seed_deg[i];
      arm_cur_vel[i] = 0.0f;
    }
    home2_seq_stage = 10;
    advanceHome2StageTarget();
    prev_arm_time = millis();
  } else if (home2_seq_stage == 0) {
    startHome2Sequence(true);
  } else {
    home2_open_on_done = true;
  }
}

void updateArmSCurve(unsigned long now) {
  if (!pca_ok || arm_relaxed || (now - prev_arm_time < ARM_UPDATE_MS)) return;
  float dt = (float)(now - prev_arm_time) / 1000.0f;
  if (dt > 0.05f) dt = 0.05f;
  prev_arm_time = now;

  float eff_tgt[NUM_SERVOS];
  for (int i = 0; i < NUM_SERVOS; i++) eff_tgt[i] = arm_tgt_deg[i];

  if (home2_seq_stage == 0) {
    float cx, cy, cz, cr, tx, ty, tz, tr;
    computeTcpXYZr(arm_cur_deg[0], arm_cur_deg[1], arm_cur_deg[2], arm_cur_deg[3], cx, cy, cz, cr);
    computeTcpXYZr(arm_tgt_deg[0], arm_tgt_deg[1], arm_tgt_deg[2], arm_tgt_deg[3], tx, ty, tz, tr);

    bool cur_in_center = (arm_cur_deg[0] > 35.0f && arm_cur_deg[0] < 145.0f);
    bool tgt_in_center = (arm_tgt_deg[0] > 35.0f && arm_tgt_deg[0] < 145.0f);
    bool cross_sides   = (arm_cur_deg[0] >= 145.0f && arm_tgt_deg[0] <= 35.0f) ||
                         (arm_cur_deg[0] <= 35.0f  && arm_tgt_deg[0] >= 145.0f);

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
      eff_tgt[1] = 36.0f;
      eff_tgt[2] = 145.0f;
      eff_tgt[3] = 36.0f;
    } else if (!cur_in_center && (tgt_in_center || cross_sides)) {
      // Giữ cố định CH3 >= 36° suốt thời gian ra khỏi HOME 2 (KHÔNG nhảy qua lại 18° <-> 32° gây giật!)
      eff_tgt[1] = constrain(max(arm_tgt_deg[1], 36.0f), 36.0f, 90.0f);
      eff_tgt[2] = constrain(arm_tgt_deg[2], 90.0f, 150.0f);
      eff_tgt[3] = constrain(max(arm_tgt_deg[3], 32.0f), 32.0f, 115.0f);
      bool ready_to_swing_ch0 = (
        arm_cur_deg[1] >= 32.0f &&
        arm_cur_deg[2] <= 156.0f &&
        arm_cur_deg[3] >= 28.0f &&
        cz >= -0.005f
      );
      if (!ready_to_swing_ch0) {
        eff_tgt[0] = arm_cur_deg[0];
      }
    } else if (cur_in_center) {
      float dyn_ch3_min = (!tgt_in_center) ? 36.0f : 0.0f;
      bool high_shoulder = (arm_cur_deg[1] >= 85.0f && arm_tgt_deg[1] >= 85.0f);
      float dyn_ch7_max = (!tgt_in_center && !high_shoulder) ? 148.0f : 180.0f;

      // Chỉ nâng vòm né Camera khi CH0 thực sự phải quay ngang > 8° và đường đi vướng Camera
      if (fabsf(eff_tgt[0] - arm_cur_deg[0]) > 8.0f) {
        float dir0 = (eff_tgt[0] > arm_cur_deg[0]) ? 1.0f : -1.0f;
        float look_ch0 = arm_cur_deg[0] + dir0 * min(15.0f, fabsf(eff_tgt[0] - arm_cur_deg[0]));
        if (!isArmPose3DSafe(look_ch0, arm_cur_deg[1], arm_cur_deg[2], arm_cur_deg[3])) {
          eff_tgt[0] = arm_cur_deg[0];
          dyn_ch3_min = max(dyn_ch3_min, 44.0f);
          dyn_ch7_max = min(dyn_ch7_max, 138.0f);
        }
      }
      eff_tgt[1] = constrain(eff_tgt[1], dyn_ch3_min, 90.0f);
      float dyn_ch7_min = max(55.0f, arm_cur_deg[1] + ((arm_tgt_deg[2] < 88.0f) ? 4.0f : 0.0f));
      eff_tgt[2] = constrain(eff_tgt[2], dyn_ch7_min, dyn_ch7_max);
      float wrist_cap = (arm_tgt_deg[3] > 92.0f) ? 85.0f : 90.0f;
      float dyn_ch11_max = constrain(wrist_cap + arm_cur_deg[2] - arm_cur_deg[1], 0.0f, 180.0f);
      float dyn_ch11_min = (!tgt_in_center && !high_shoulder) ? 32.0f : 0.0f;
      eff_tgt[3] = constrain(eff_tgt[3], dyn_ch11_min, dyn_ch11_max);
    } else {
      eff_tgt[2] = max(eff_tgt[2], max(0.0f, arm_cur_deg[1] - 5.0f));
      if (tgt_tucked_under) {
        bool passed_gateway = (
          fabsf(arm_cur_deg[0] - arm_tgt_deg[0]) < 4.0f &&
          ((arm_cur_deg[1] <= 38.0f && arm_cur_deg[2] >= 144.0f && arm_cur_deg[3] <= 38.0f) ||
           (arm_cur_deg[2] >= 176.0f && arm_cur_deg[3] <= 4.0f))
        );
        if (!passed_gateway) {
          eff_tgt[1] = 36.0f;
          eff_tgt[2] = 148.0f;
          eff_tgt[3] = 34.0f;
        }
      }
    }
  }

  float max_rem = 1.0f;
  for (int i = 0; i < 4; i++) {
    float r_i = fabsf(eff_tgt[i] - arm_cur_deg[i]);
    if (r_i > max_rem) max_rem = r_i;
  }

  float next_deg[NUM_SERVOS];
  float arm_stage_spd = (home2_seq_stage == 4 || home2_seq_stage == 10) ? 13.5f : MAX_SPEED_DEG_S;
  for (int i = 0; i < NUM_SERVOS; i++) {
    float j_spd = (i == 4) ? GRIP_SPEED_DEG_S : arm_stage_spd;
    float j_acc = (i == 4) ? GRIP_ACCEL_DEG_S2 : MAX_ACCEL_DEG_S2;
    float j_dec = (i == 4) ? GRIP_DECEL_DEG_S2 : MAX_DECEL_DEG_S2;
    float max_dv = j_acc * dt;
    float rem = eff_tgt[i] - arm_cur_deg[i];
    float abs_rem = fabsf(rem);
    if (abs_rem <= 0.015f && fabsf(arm_cur_vel[i]) <= max_dv * 1.05f) {
      next_deg[i]    = eff_tgt[i];
      arm_cur_vel[i] = 0.0f;
    } else {
      float spd_cap = (i == 4)
        ? j_spd
        : constrain(j_spd * (abs_rem / max_rem), 4.0f, j_spd);
      float v_brake = sqrtf(2.0f * j_dec * abs_rem);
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

  if (home2_seq_stage == 0 &&
      !isArmPose3DSafe(next_deg[0], next_deg[1], next_deg[2], next_deg[3]) &&
      isArmPose3DSafe(arm_cur_deg[0], arm_cur_deg[1], arm_cur_deg[2], arm_cur_deg[3])) {
    for (int j = 0; j < 4; j++) {
      next_deg[j] = arm_cur_deg[j];
      arm_cur_vel[j] = 0.0f;
    }
  }

  for (int i = 0; i < NUM_SERVOS; i++) {
    if (fabsf(next_deg[i] - arm_cur_deg[i]) > 0.0001f) {
      arm_cur_deg[i] = next_deg[i];
      writeServoPhaseFine(i, arm_cur_deg[i]);
    }
  }

  if (startup_to_home2_active && (now - startup_t0_ms > 54000UL)) {
    startup_to_home2_active = false;
  }

  if (home2_seq_stage > 0) {
    bool is_wakeup_stage = (home2_seq_stage >= 10 && home2_seq_stage <= 13);
    uint8_t last_stage = home2_open_on_done ? 7 : 6;
    bool is_final_stage = (!is_wakeup_stage && home2_seq_stage >= last_stage);
    float pos_tol = 0.20f;
    float vel_tol = 0.15f;
    bool stage_done = true;
    int check_n = (is_wakeup_stage || (home2_open_on_done && home2_seq_stage < 7)) ? 4 : NUM_SERVOS;
    for (int i = 0; i < check_n; i++) {
      if (fabsf(arm_cur_deg[i] - arm_tgt_deg[i]) > pos_tol ||
          fabsf(arm_cur_vel[i]) > vel_tol) {
        stage_done = false;
        break;
      }
    }
    if (stage_done) {
      // Bắt buộc dừng hẳn & nghỉ ổn định giữa từng khớp (200ms giữa các bước, 300ms ở bước cuối)
      // để từng khớp CH0 -> CH3 -> CH11 -> CH7 hoàn tất dứt điểm 100% trước khi khớp kế tiếp chạy!
      unsigned long need_settle_ms = 200UL;
      if (is_final_stage || home2_seq_stage == 13) {
        need_settle_ms = 300UL;
      } else if (is_wakeup_stage) {
        need_settle_ms = 100UL;
      } else if (home2_seq_stage < 3) {
        need_settle_ms = 60UL;
      }
      if (home2_settle_t0 == 0) {
        home2_settle_t0 = now;
      } else if ((now - home2_settle_t0) >= need_settle_ms) {
        home2_settle_t0 = 0;
        if (is_wakeup_stage) {
          if (home2_seq_stage < 13) {
            home2_seq_stage++;
          } else {
            Serial.println("#INFO,ARM_HOME1_READY");
            home2_seq_stage = 3;
          }
          advanceHome2StageTarget();
        } else if (!is_final_stage) {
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
            Serial.println("#INFO,ARM_HOME_READY");
          }
        }
      }
    } else {
      home2_settle_t0 = 0;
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
  if (fabsf(setpoint) < 0.003f) {
    integral[i] = 0.0f;
    filt_deriv[i] = 0.0f;
    prev_measured[i] = measured;
    return 0;
  }
  if ((setpoint > 0.0f && integral[i] < 0.0f) || (setpoint < 0.0f && integral[i] > 0.0f)) {
    integral[i] = 0.0f;
  }
  float error = setpoint - measured;

  // 1. Feedforward tuyến tính + bù ma sát Stribeck (tự tắt boost ngay khi bánh bắt đầu lăn!)
  float sp_abs = fabsf(setpoint);
  float stic_frac = constrain((sp_abs - 0.003f) / 0.010f, 0.0f, 1.0f);
  float static_boost = (fabsf(measured) < 0.005f) ? PWM_BREAKAWAY_BOOST : 0.0f;
  float ff_pwm = Kf * setpoint + ((setpoint > 0.0f) ? 1.0f : -1.0f) * ((PWM_STICTION + static_boost) * stic_frac);

  // 2. Derivative-on-Measurement có lọc thông thấp (triệt Derivative Kick & nhiễu 1 xung encoder)
  float safe_dt = (dt_sec > 0.005f) ? dt_sec : 0.005f;
  float raw_deriv = -(measured - prev_measured[i]) / safe_dt;
  prev_measured[i] = measured;
  filt_deriv[i] = 0.45f * raw_deriv + 0.55f * filt_deriv[i];

  // 3. Tích phân chống bão hòa có điều kiện (Conditional Anti-Windup)
  float p_term = Kp * error;
  float d_term = Kd * filt_deriv[i];
  float i_lim = (Ki > 1e-3f) ? (PID_INT_PWM_MAX / Ki) : 0.0f;
  float pre_out = ff_pwm + p_term + (Ki * integral[i]) + d_term;
  bool sat_hi = (pre_out >= 255.0f && error > 0.0f);
  bool sat_lo = (pre_out <= -255.0f && error < 0.0f);
  if (!sat_hi && !sat_lo) {
    integral[i] = constrain(integral[i] + error * dt_sec, -i_lim, i_lim);
  }

  float out = ff_pwm + p_term + (Ki * integral[i]) + d_term;
  return constrain((int)roundf(out), -255, 255);
}

void stopRobot() {
  active_cardinal_axis = 0;
  for (int i = 0; i < NUM_WHEELS; i++) {
    target_vel[i] = 0.0f;
    ramped_vel[i] = 0.0f;
    integral[i] = 0.0f;
    prev_measured[i] = 0.0f;
    filt_deriv[i] = 0.0f;
    setMotorPWM(i, 0);
  }
}

void applyBodyTwist(float vx, float vy, float wz) {
  if (fabsf(vx) < 0.001f && fabsf(vy) < 0.001f && fabsf(wz) < 0.001f) {
    active_cardinal_axis = 0;
    for (int i = 0; i < NUM_WHEELS; i++) {
      target_vel[i] = 0.0f;
    }
    return;
  }

  // Khóa cứng 4 HƯỚNG THUẦN ở tầng phần cứng: Tiến/Lùi (vx), Trượt ngang (vy), Xoay (wz)
  // Cấm tổ hợp đi chéo để cả 4 động cơ Mecanum luôn quay cùng tốc độ & 100% mô-men như nhau!
  float ex = fabsf(vx);
  float ey = fabsf(vy);
  float ez = LX_PLUS_LY * fabsf(wz);
  float sx = ex * ((active_cardinal_axis == 1) ? 1.16f : 1.0f);
  float sy = ey * ((active_cardinal_axis == 2) ? 1.16f : 1.0f);
  float sz = ez * ((active_cardinal_axis == 3) ? 1.22f : ((fabsf(wz) >= 0.058f) ? 1.35f : 1.0f));

  uint8_t new_axis = 1;
  if (sz >= sx && sz >= sy && fabsf(wz) >= 0.001f) {
    new_axis = 3;
    vx = 0.0f;
    vy = 0.0f;
  } else if (sy >= sx && fabsf(vy) >= 0.001f) {
    new_axis = 2;
    vx = 0.0f;
    wz = 0.0f;
  } else {
    new_axis = 1;
    vy = 0.0f;
    wz = 0.0f;
  }

  if (active_cardinal_axis != 0 && active_cardinal_axis != new_axis) {
    for (int i = 0; i < NUM_WHEELS; i++) {
      ramped_vel[i] = 0.0f;
      integral[i] = 0.0f;
    }
  }
  active_cardinal_axis = new_axis;

  float rot = LX_PLUS_LY * wz;
  float raw_w[NUM_WHEELS];
  raw_w[IDX_FL] = vx - vy - rot;
  raw_w[IDX_FR] = vx + vy + rot;
  raw_w[IDX_RR] = vx - vy + rot;
  raw_w[IDX_RL] = vx + vy - rot;

  float peak = 0.0f;
  for (int i = 0; i < NUM_WHEELS; i++) {
    float av = fabsf(raw_w[i]);
    if (av > peak) peak = av;
  }
  float scale = (peak > MAX_WHEEL_VEL && peak > 1e-5f) ? (MAX_WHEEL_VEL / peak) : 1.0f;
  for (int i = 0; i < NUM_WHEELS; i++) {
    target_vel[i] = raw_w[i] * scale;
  }
}

// ============================================================================
// XỬ LÝ GÓI LỆNH TỪ RASPBERRY PI 5 QUA USB SERIAL
//   - "V,vx,vy,wz"          : Đặt vận tốc thân xe Mecanum (m/s, m/s, rad/s)
//   - "A,a0,a3,a7,a11,a15"  : Đặt góc mục tiêu S-Curve 200Hz cho 5 khớp tay máy
//   - "W" / "D" / "X" / "?" : BẬT tay máy (HOME1->HOME2) / TẮT êm (HOME2->ngắt PWM) / TẮT KHẨN / Trạng thái
//   - "H" / "2"             : Về HOME 2 an toàn {30, 8, 180, 180, CH15}
//   - "G" / "O" / "S"       : Đóng gắp / Mở kẹp 90° / Thả lỏng tạm thời servo
//   - "R"                   : Reset bộ đếm Encoder về 0
// ============================================================================
bool isSingleCharSerialCmd(const char *line, char c) {
  return (line[0] == c) && (line[1] == '\0' || line[1] == '\r' || line[1] == '\n');
}

void warnArmLockedOff(bool force_emit) {
  unsigned long now_ms = millis();
  if (force_emit || (now_ms - last_arm_lock_warn_ms >= 1000UL)) {
    last_arm_lock_warn_ms = now_ms;
    Serial.println("#WARN,ARM_LOCKED_OFF");
  }
}

void engageServosAtPose(const float pose[NUM_SERVOS]) {
  // Khi người dùng đã tắt servo (S) để tự đặt tay máy tới gần vị trí mong muốn rồi bật lại:
  // Khóa êm trực tiếp tại góc mục tiêu (từng kênh cách nhau 45ms chống sụt áp), KHÔNG giật ngược về Home!
  arm_relaxed = false;
  startup_to_home2_active = false;
  home2_open_on_done = false;
  home2_seq_stage = 0;
  home2_settle_t0 = 0;
  const int order[NUM_SERVOS] = {2, 3, 1, 0, 4};
  for (int k = 0; k < NUM_SERVOS; k++) {
    int i = order[k];
    arm_cur_deg[i] = pose[i];
    arm_tgt_deg[i] = pose[i];
    arm_cur_vel[i] = 0.0f;
    writeServoPhaseFine(i, pose[i], true);
    delay(45);
    if (mpu_ok) mpu.update();
  }
  prev_arm_time = millis();
  Serial.println("#INFO,ARM_ENGAGED_IN_PLACE");
}

void processSerialLine(char *line) {
  if (line[0] == 'V' && line[1] == ',') {
    float vx = 0.0f, vy = 0.0f, wz = 0.0f;
    if (sscanf(line + 2, "%f,%f,%f", &vx, &vy, &wz) == 3) {
      applyBodyTwist(vx, vy, wz);
      last_cmd_time = millis();
      ros_cmd_active = true;
    }
  } else if (isSingleCharSerialCmd(line, 'W')) {
    arm_power_enabled = true;
    home2_relax_on_done = false;
    if (!pca_ok) {
      Serial.println("#WARN,ARM_PCA9685_OFFLINE");
      return;
    }
    Serial.println("#INFO,ARM_POWER_ON");
    startNonBlockingArmWakeup();
  } else if (isSingleCharSerialCmd(line, 'D')) {
    arm_power_enabled = false;
    startup_to_home2_active = false;
    if (!pca_ok || arm_relaxed) {
      relaxAllServos();
      Serial.println("#INFO,ARM_POWER_OFF");
      return;
    }
    Serial.println("#INFO,ARM_POWERING_OFF");
    home2_relax_on_done = true;
    home2_open_on_done = true;
    if (home2_seq_stage == 0) {
      startHome2Sequence(true);
    }
  } else if (isSingleCharSerialCmd(line, 'X')) {
    arm_power_enabled = false;
    relaxAllServos();
    Serial.println("#INFO,ARM_POWER_OFF_NOW");
  } else if (isSingleCharSerialCmd(line, '?')) {
    Serial.printf("#INFO,ARM_STATE,ENABLED=%d,RELAXED=%d,STAGE=%d\n",
                  arm_power_enabled ? 1 : 0,
                  arm_relaxed ? 1 : 0,
                  (int)home2_seq_stage);
  } else if ((line[0] == 'A' || line[0] == 'E') && line[1] == ',' && pca_ok) {
    bool explicit_manual = (line[0] == 'E');
    if (!arm_power_enabled) {
      warnArmLockedOff(explicit_manual);
      return;
    }
    if (explicit_manual) {
      startup_to_home2_active = false;
    } else if (startup_to_home2_active) {
      return; // Chỉ chặn lệnh hover tự động trong ~25s lúc mới cấp nguồn
    }
    float a[NUM_SERVOS];
    if (sscanf(line + 2, "%f,%f,%f,%f,%f", &a[0], &a[1], &a[2], &a[3], &a[4]) == 5) {
      if (isfinite(a[0]) && isfinite(a[1]) && isfinite(a[2]) && isfinite(a[3]) && isfinite(a[4])) {
        home2_open_on_done = false;
        home2_seq_stage = 0;
        home2_settle_t0 = 0;
        applyArmAntiCollision(a);
        if (arm_relaxed) {
          // Bật lại sau khi thả lỏng (S): khóa trực tiếp tại góc mục tiêu, KHÔNG giật về Home ban đầu!
          engageServosAtPose(a);
          return;
        }
        setArmCoordinatedTargets(a);
      }
    }
  } else if (line[0] == '1' && pca_ok) {
    if (!arm_power_enabled) {
      warnArmLockedOff(true);
      return;
    }
    startup_to_home2_active = false;
    home2_open_on_done = false;
    home2_seq_stage = 0;
    home2_settle_t0 = 0;
    float keep_g = constrain(arm_tgt_deg[4], GRIP_BOX_DEG, GRIP_MAX_DEG);
    float h1[NUM_SERVOS] = {90.0f, 90.0f, 90.0f, 90.0f, keep_g};
    if (arm_relaxed) {
      engageServosAtPose(h1);
    } else {
      setArmCoordinatedTargets(h1);
    }
    Serial.println("#INFO,ARM_HOME1_CMD");
  } else if ((line[0] == 'H' || line[0] == '2') && pca_ok) {
    if (!arm_power_enabled) {
      warnArmLockedOff(true);
      return;
    }
    startup_to_home2_active = false;
    float keep_g = constrain(arm_tgt_deg[4], GRIP_BOX_DEG, GRIP_MAX_DEG);
    float h1[NUM_SERVOS] = {90.0f, 90.0f, 90.0f, 90.0f, keep_g};
    if (line[0] == 'H' && line[1] == '1') {
      home2_open_on_done = false;
      home2_seq_stage = 0;
      home2_settle_t0 = 0;
      if (arm_relaxed) engageServosAtPose(h1);
      else setArmCoordinatedTargets(h1);
      Serial.println("#INFO,ARM_HOME1_CMD");
    } else if (arm_relaxed) {
      // Đang thả lỏng mà bấm HOME 2: dựng lên HOME 1 (giữ nguyên CH15) rồi gập CH0(30)->CH3(0)->CH11(180)->CH7(180)
      engageServosAtPose(h1);
      home2_open_on_done = false;
      startHome2Sequence(false);
    } else {
      home2_open_on_done = false;
      startHome2Sequence(false);
    }
  } else if ((line[0] == 'G' || line[0] == 'C') && pca_ok) {
    if (!arm_power_enabled) {
      warnArmLockedOff(true);
      return;
    }
    startup_to_home2_active = false;
    if (arm_relaxed) {
      // Đang cầm tay máy bằng tay (S) mà bấm C/G -> CHỈ đóng riêng mỏ kẹp CH15 để thử vừa hộp không!
      writeServoPhaseFine(4, GRIP_BOX_DEG, true);
      arm_cur_deg[4] = GRIP_BOX_DEG;
      arm_tgt_deg[4] = GRIP_BOX_DEG;
      return;
    }
    if (home2_seq_stage > 0) home2_keep_ch15 = GRIP_BOX_DEG;
    float g[NUM_SERVOS];
    for (int i = 0; i < 4; i++) g[i] = arm_tgt_deg[i];
    g[4] = GRIP_BOX_DEG;
    setArmCoordinatedTargets(g);
  } else if (line[0] == 'O' && pca_ok) {
    if (!arm_power_enabled) {
      warnArmLockedOff(true);
      return;
    }
    startup_to_home2_active = false;
    if (arm_relaxed) {
      // Đang cầm tay máy bằng tay (S) mà bấm O -> CHỈ mở riêng mỏ kẹp CH15 (90°), 4 khớp kia vẫn thả lỏng!
      writeServoPhaseFine(4, GRIP_OPEN_DEG, true);
      arm_cur_deg[4] = GRIP_OPEN_DEG;
      arm_tgt_deg[4] = GRIP_OPEN_DEG;
      return;
    }
    if (home2_seq_stage > 0) home2_keep_ch15 = GRIP_OPEN_DEG;
    float o[NUM_SERVOS];
    for (int i = 0; i < 4; i++) o[i] = arm_tgt_deg[i];
    o[4] = GRIP_OPEN_DEG;
    setArmCoordinatedTargets(o);
  } else if (line[0] == 'S' && pca_ok) {
    relaxAllServos();
    Serial.println("#INFO,ARM_RELAXED");
  } else if (line[0] == 'P') {
    if (line[1] == ',') {
      float nkp, nki, nkd, nkf, nst;
      if (sscanf(line + 2, "%f,%f,%f,%f,%f", &nkp, &nki, &nkd, &nkf, &nst) == 5) {
        Kp = constrain(nkp, 0.0f, 600.0f);
        Ki = constrain(nki, 0.0f, 1500.0f);
        Kd = constrain(nkd, 0.0f, 40.0f);
        Kf = constrain(nkf, 0.0f, 600.0f);
        PWM_STICTION = constrain(nst, 0.0f, 60.0f);
        for (int i = 0; i < NUM_WHEELS; i++) {
          integral[i] = 0.0f;
          filt_deriv[i] = 0.0f;
        }
      }
    }
    Serial.printf("#PID,%.1f,%.1f,%.1f,%.1f,%.1f\n", Kp, Ki, Kd, Kf, PWM_STICTION);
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

void recoverI2CBus() {
  // Phát 9 xung clock SCL giải phóng hoàn toàn bus I2C nếu PCA9685 bị ngắt giữa byte khi nạp code
  pinMode(I2C_SDA_PIN, INPUT_PULLUP);
  pinMode(I2C_SCL_PIN, OUTPUT);
  for (int i = 0; i < 12; i++) {
    digitalWrite(I2C_SCL_PIN, LOW);
    delayMicroseconds(10);
    digitalWrite(I2C_SCL_PIN, HIGH);
    delayMicroseconds(10);
  }
  // Tạo điều kiện STOP chuẩn (SDA LOW -> HIGH khi SCL HIGH)
  pinMode(I2C_SDA_PIN, OUTPUT);
  digitalWrite(I2C_SDA_PIN, LOW);
  delayMicroseconds(10);
  digitalWrite(I2C_SCL_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(I2C_SDA_PIN, HIGH);
  delayMicroseconds(10);
}

bool tryInitPCA9685(bool run_startup_home) {
  for (int attempt = 0; attempt < 6; attempt++) {
    // Gửi lệnh General Call Software Reset (0x06) đánh thức PCA9685 nếu kẹt trạng thái
    if (attempt > 0) {
      Wire.beginTransmission(0x00);
      Wire.write(0x06);
      Wire.endTransmission();
      delay(15);
    }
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
      if (run_startup_home && arm_power_enabled) {
        startNonBlockingArmWakeup();
      }
      return true;
    }
    delay(40);
  }
  return false;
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

  recoverI2CBus();
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(100000);
  Wire.setTimeOut(25);

  // Thử kết nối PCA9685 (0x40) nhiều lần có khôi phục bus
  tryInitPCA9685(false);
  if (!pca_ok) {
    Serial.print("#WARN,PCA9685_NOT_DETECTED,I2C_SCAN=");
    for (uint8_t addr = 0x08; addr < 0x78; addr++) {
      Wire.beginTransmission(addr);
      if (Wire.endTransmission() == 0) {
        Serial.printf("0x%02X ", addr);
      }
    }
    Serial.println();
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
  last_pca_retry_ms = millis();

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
  if (!pca_ok && (now - last_pca_retry_ms >= 2000)) {
    last_pca_retry_ms = now;
    tryInitPCA9685(true);
  }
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
      // Lọc thông thấp 0.55/0.45 giảm 30% nhiễu lượng tử hóa 1 xung encoder khi xoay chậm 0.10 rad/s
      velocity[i] = 0.55f * raw_vel + 0.45f * velocity[i];

      if (fabsf(target_vel[i]) < 0.001f && fabsf(ramped_vel[i]) <= 0.105f) {
        // Phanh dừng ngay lập tức ở dải tốc độ nhích gần hộp (chống trôi quán tính)
        ramped_vel[i] = 0.0f;
      } else if (fabsf(target_vel[i]) >= 0.015f &&
                 fabsf(ramped_vel[i]) < 0.060f &&
                 (target_vel[i] * ramped_vel[i] >= -1e-5f)) {
        // Vượt qua dải chết ma sát ngay chu kỳ 25ms đầu tiên khi nhích bánh từ trạng thái nghỉ
        float kick_v = min(fabsf(target_vel[i]), 0.065f);
        ramped_vel[i] = (target_vel[i] > 0.0f) ? max(ramped_vel[i], kick_v)
                                               : min(ramped_vel[i], -kick_v);
      } else {
        bool is_acc = (fabsf(target_vel[i]) > fabsf(ramped_vel[i])) &&
                      (target_vel[i] * ramped_vel[i] >= -1e-5f);
        float max_dv = (is_acc ? MAX_WHEEL_ACCEL : MAX_WHEEL_DECEL) * dt_sec;
        ramped_vel[i] += constrain(target_vel[i] - ramped_vel[i], -max_dv, max_dv);
        if (fabsf(target_vel[i]) < 0.001f && fabsf(ramped_vel[i]) < 0.006f) {
          ramped_vel[i] = 0.0f;
        }
      }

      int pwm = computePID(i, ramped_vel[i], velocity[i], dt_sec);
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
