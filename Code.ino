#include <Wire.h>
#include <MPU6050.h>
#include <MadgwickAHRS.h>
#include <math.h>

// ===== Hardware =====
const int motorPin = 5;  // PWM to motor driver (change if needed)

MPU6050 mpu;
Madgwick filter;

// ===== IMU constants =====
const float ACC_LSB_TO_G    = 1.0f / 16384.0f;  // ±2g
const float GYRO_LSB_TO_DPS = 1.0f / 131.0f;    // ±250 dps
const float G_TO_MS2        = 9.80665f;

// low-pass helper
inline float lpf(float prev, float x, float a){ return a*x + (1.0f-a)*prev; }

// ===== Calibration storage =====
float ax_off=0, ay_off=0, az_off=0;     // accel offsets (raw LSB)
float a_scale_g = 1.0f;                 // global accel scale to make |a| ≈ 1 g when still
float gx_bias=0, gy_bias=0, gz_bias=0;  // gyro biases (deg/s)

// ===== Orientation zeroing =====
bool   ori_zeroed = false;
unsigned long t_start = 0;
float roll_offset=0, pitch_offset=0, yaw_offset=0;

// ===== Smoothed outputs for plotting =====
float ax_ms2_f=0, ay_ms2_f=0, az_ms2_f=0, amag_f=0;
float roll_f=0, pitch_f=0, yaw_f=0;

// ===== Motor & PID =====
const int PWM_MIN_OUT = 0;
const int PWM_MAX_OUT = 255;
const int MIN_RUN_PWM = 100;    // lift through dead-zone (>0 only)

// Triangle setpoint profile: UP 30 s, DOWN 20 s
const unsigned long UP_MS    = 30000UL;
const unsigned long DOWN_MS  = 20000UL;
const unsigned long CYCLE_MS = UP_MS + DOWN_MS;

// Map setpoint (deg/s) to a rough PWM range for feed-forward
const float RATE_MIN_DPS = 40.0f;    // ≈ at MIN_RUN_PWM
const float RATE_MAX_DPS = 220.0f;   // ≈ at ~PWM=200

// PID gains (tune on your rig)
float KP = 0.9f;
float KI = 0.25f;
float KD = 0.02f;

float pid_i = 0.0f;
float last_err = 0.0f;
unsigned long last_ms = 0;

int pwm_cmd = 0;  // current motor command

// ===== Speed estimate (from PWM) =====
// Set this to the maximum real speed (m/s) you observe near PWM ≈ 200
const float MAX_SPEED_MPS = 2.0f;  // <<< CALIBRATE THIS

static inline float fmap_int_to_float(int x, int in_min, int in_max, float out_min, float out_max){
  return out_min + (out_max - out_min) * (float)(x - in_min) / (float)(in_max - in_min);
}

// ===== Config helpers (UNCHANGED rotation/accel math will use these) =====
void setMPU6050Config(){
  mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_2);   // ±2 g
  mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_250);   // ±250 dps
  mpu.setDLPFMode(MPU6050_DLPF_BW_20);              // ~20 Hz bandwidth (smooth)
}

// Keep the board FLAT & STILL for this
void calibrateAccelAndGyro(unsigned long ms_acc=2000, unsigned long ms_gyro=1000){
  {
    unsigned long t0 = millis();
    long n=0;
    long axS=0, ayS=0, azS=0;
    while (millis() - t0 < ms_acc){
      int16_t ax,ay,az,gx,gy,gz;
      mpu.getMotion6(&ax,&ay,&az,&gx,&gy,&gz);
      axS += ax; ayS += ay; azS += az; n++;
      delay(5);
    }
    if(n>0){
      ax_off = (axS/(float)n);
      ay_off = (ayS/(float)n);
      az_off = (azS/(float)n) - 16384.0f;
      float ax_g = ( (axS/(float)n) - ax_off) * ACC_LSB_TO_G;
      float ay_g = ( (ayS/(float)n) - ay_off) * ACC_LSB_TO_G;
      float az_g = ( (azS/(float)n) - az_off) * ACC_LSB_TO_G;
      float a_mag_g = sqrtf(ax_g*ax_g + ay_g*ay_g + az_g*az_g);
      a_scale_g = (a_mag_g > 0.5f && a_mag_g < 1.5f) ? (1.0f / a_mag_g) : 1.0f;
    }
  }

  {
    unsigned long t0 = millis();
    long n=0; long gxS=0, gyS=0, gzS=0;
    while (millis() - t0 < ms_gyro){
      int16_t ax,ay,az,gx,gy,gz;
      mpu.getMotion6(&ax,&ay,&az,&gx,&gy,&gz);
      gxS += gx; gyS += gy; gzS += gz; n++;
      delay(5);
    }
    if(n>0){
      gx_bias = (gxS/(float)n) * GYRO_LSB_TO_DPS;
      gy_bias = (gyS/(float)n) * GYRO_LSB_TO_DPS;
      gz_bias = (gzS/(float)n) * GYRO_LSB_TO_DPS;
    }
  }
}

// ===== Setpoint profile & feed-forward =====
float setpointFromTime(unsigned long tms){
  unsigned long in = tms % CYCLE_MS;
  if (in < UP_MS){
    float a = float(in)/float(UP_MS);      // 0..1
    return RATE_MIN_DPS + a*(RATE_MAX_DPS - RATE_MIN_DPS);
  }else{
    float d = float(in - UP_MS)/float(DOWN_MS); // 0..1
    return RATE_MAX_DPS + d*(RATE_MIN_DPS - RATE_MAX_DPS);
  }
}

int pwmFromRateFF(float dps){
  if (dps <= RATE_MIN_DPS) return MIN_RUN_PWM;
  if (dps >= RATE_MAX_DPS) return 200; // keep headroom for PID
  float alpha = (dps - RATE_MIN_DPS) / (RATE_MAX_DPS - RATE_MIN_DPS);
  int pwm = (int)round(MIN_RUN_PWM + alpha*(200 - MIN_RUN_PWM));
  return constrain(pwm, 0, 255);
}

void setup(){
  Serial.begin(115200);
  Wire.begin();
  pinMode(motorPin, OUTPUT);
  analogWrite(motorPin, 0);

  mpu.initialize();
  delay(200);
  setMPU6050Config();
  delay(100);
  calibrateAccelAndGyro(2000, 1000);

  filter.begin(100);  // Madgwick @ ~100 Hz
  t_start = millis();
  last_ms = t_start;
}

void loop(){
  unsigned long now = millis();
  unsigned long tms = now - t_start;
  float dt = (now - last_ms) / 1000.0f;
  if (dt <= 0.0f) dt = 0.001f;
  last_ms = now;

  // ======== (DO NOT CHANGE) IMU rotation & acceleration block ========
  int16_t axr, ayr, azr, gxr, gyr, gzr;
  mpu.getMotion6(&axr,&ayr,&azr,&gxr,&gyr,&gzr);

  float ax_g = ((axr - ax_off) * ACC_LSB_TO_G) * a_scale_g;
  float ay_g = ((ayr - ay_off) * ACC_LSB_TO_G) * a_scale_g;
  float az_g = ((azr - az_off) * ACC_LSB_TO_G) * a_scale_g;

  float ax_ms2 = ax_g * G_TO_MS2;
  float ay_ms2 = ay_g * G_TO_MS2;
  float az_ms2 = az_g * G_TO_MS2;

  // Flat detection: ax≈0, ay≈0, az≈+9.8  (tolerances in m/s^2)
  const float FLAT_T = 0.6f;
  bool is_flat = (fabs(ax_ms2) < FLAT_T) && (fabs(ay_ms2) < FLAT_T) && (fabs(az_ms2 - G_TO_MS2) < FLAT_T);

  // Gyro rates (deg/s) minus bias
  float gx_dps = gxr * GYRO_LSB_TO_DPS - gx_bias;
  float gy_dps = gyr * GYRO_LSB_TO_DPS - gy_bias;
  float gz_dps = gzr * GYRO_LSB_TO_DPS - gz_bias;

  // When flat, force gyro rates to zero to make rotation zero at reference
  if (is_flat) { gx_dps = 0.0f; gy_dps = 0.0f; gz_dps = 0.0f; }

  // Update filter
  filter.updateIMU(gx_dps, gy_dps, gz_dps, ax_g, ay_g, az_g);

  // Euler angles
  float roll_deg  = filter.getRoll();
  float pitch_deg = filter.getPitch();
  float yaw_deg   = filter.getYaw();

  // Use the first detected-flat posture as the zero reference
  if (!ori_zeroed && is_flat) {
    roll_offset  = roll_deg;
    pitch_offset = pitch_deg;
    yaw_offset   = yaw_deg;
    ori_zeroed   = true;
  }

  roll_deg  -= roll_offset;
  pitch_deg -= pitch_offset;
  yaw_deg   -= yaw_offset;
  // ======== END (unchanged) ========

  // ---- Smooth for plotting (unchanged) ----
  ax_ms2_f = lpf(ax_ms2_f, ax_ms2, 0.25f);
  ay_ms2_f = lpf(ay_ms2_f, ay_ms2, 0.25f);
  az_ms2_f = lpf(az_ms2_f, az_ms2, 0.25f);

  roll_f   = lpf(roll_f,   roll_deg,  0.2f);
  pitch_f  = lpf(pitch_f,  pitch_deg, 0.2f);
  yaw_f    = lpf(yaw_f,    yaw_deg,   0.2f);

  float a_mag = sqrtf(ax_ms2_f*ax_ms2_f + ay_ms2_f*ay_ms2_f + az_ms2_f*az_ms2_f);
  amag_f = lpf(amag_f, a_mag, 0.25f);

  float dom_val = ax_ms2_f; int axis_code = (ax_ms2_f>=0)? +1 : -1;
  if (fabs(ay_ms2_f) > fabs(dom_val)) { dom_val = ay_ms2_f; axis_code = (ay_ms2_f>=0)? +2 : -2; }
  if (fabs(az_ms2_f) > fabs(dom_val)) { dom_val = az_ms2_f; axis_code = (az_ms2_f>=0)? +3 : -3; }

  // ====== CONTROL: setpoint & PID on yaw-rate (gz_dps) ======
  float set_dps = setpointFromTime(tms);   // desired yaw-rate (deg/s)
  float meas_dps = gz_dps;                 // measured yaw-rate

  int pwm_ff = pwmFromRateFF(set_dps);     // feed-forward PWM guess

  float err = set_dps - meas_dps;          // PID error (deg/s)

  // Integral with clamp
  pid_i += err * dt;
  const float I_MAX = 300.0f / max(0.001f, KI);
  if (pid_i > I_MAX) pid_i = I_MAX;
  if (pid_i < -I_MAX) pid_i = -I_MAX;

  float d_err = (err - last_err) / dt;
  last_err = err;

  float u_pid = KP*err + KI*pid_i + KD*d_err;  // PWM-equivalent correction

  int u = (int)round((float)pwm_ff + u_pid);
  if (u > 0) u = (u < MIN_RUN_PWM ? MIN_RUN_PWM : u); // dead-zone lift
  u = constrain(u, PWM_MIN_OUT, PWM_MAX_OUT);
  pwm_cmd = u;

  analogWrite(motorPin, pwm_cmd);

  // ===== Speed estimate from PWM (m/s) =====
  //  - below MIN_RUN_PWM => 0 m/s
  //  - MIN_RUN_PWM .. 200  mapped to 0 .. MAX_SPEED_MPS
  float speed_mps = (float)pwm_cmd; 
  if (pwm_cmd >= MIN_RUN_PWM){
    int p = pwm_cmd;
    if (p > 200) p = 200;
    speed_mps = fmap_int_to_float(p, MIN_RUN_PWM, 200, 0.0f, MAX_SPEED_MPS);
  }

  // ===== Serial Plotter output: TAB-separated numbers ONLY =====
  // 1 time_s   2 speed_mps   3 ax   4 ay   5 az   6 |a|   7 axis_code   8 roll   9 pitch   10 yaw
  Serial.print(tms/1000.0f, 3);  Serial.print('\t');
  Serial.print(speed_mps, 3);    Serial.print('\t');
  Serial.print(ax_ms2_f, 3);     Serial.print('\t');
  Serial.print(ay_ms2_f, 3);     Serial.print('\t');
  Serial.print(az_ms2_f, 3);     Serial.print('\t');
  Serial.print(amag_f, 3);       Serial.print('\t');
  Serial.print(axis_code);       Serial.print('\t');
  Serial.print(roll_f, 2);       Serial.print('\t');
  Serial.print(pitch_f, 2);      Serial.print('\t');
  Serial.println(yaw_f, 2);

  // ~100 Hz loop
  delay(10);
}