#include <Wire.h>
#include "BluetoothSerial.h"
#include "esp_system.h"

#include "policy_weights.h"
#include "policy_net.h"
#include "imu.h"
#include "motors.h"

#if !defined(CONFIG_BT_ENABLED) || !defined(CONFIG_BLUEDROID_ENABLED)
#error Bluetooth is not enabled! Please run make menuconfig to enable it
#endif

static const char* BT_DEVICE_NAME = "ESP32_Balance_Bot";
static const float FALL_LIMIT_ANGLE = 45.0f;
static const unsigned long CONTROL_PERIOD_US = 10000;  // 100 Hz (10 ms)
static const float DEG_TO_RAD_F = 0.0174532925f;

BluetoothSerial SerialBT;
ImuState imu_state;
PolicyObsHistory obs_history;

// Tunable hardware/orientation parameters (synced over Bluetooth).
float target_pitch = 0.0f;
float action_sign = 1.0f;
int pwm_max = PWM_MAX_DEFAULT;
int left_start_db = 80;
int left_run_db = 80;
int right_start_db = 80;
int right_run_db = 80;

// Runtime control state.
bool motors_armed = false;
bool safety_tripped = false;
bool stream_log = false;

float avg_wheel_speed_rad_s = 0.0f;
float est_pos_m = 0.0f;
float prev_rl_action = 0.0f;
float last_rl_action = 0.0f;

unsigned long last_balance_us = 0;
String bt_rx_buffer = "";

void resetRLState() {
  unsigned long now_ms = millis();
  obs_history.reset();
  resetWheels(now_ms);
  avg_wheel_speed_rad_s = 0.0f;
  est_pos_m = 0.0f;
  prev_rl_action = 0.0f;
  last_rl_action = 0.0f;
  imu_state.i2c_fail_count = 0;
  imu_state.i2c_consec_fails = 0;
}

void emitLogRow(unsigned long now_ms, unsigned long dt_us) {
  if (!stream_log) return;
  SerialBT.printf(
      "LOG:%lu,%lu,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.4f,%.2f,%.2f,%d,%d,%ld,%ld,%.3f,%.3f,%d,%d\n",
      now_ms,
      dt_us,
      imu_state.raw_ax,
      imu_state.raw_ay,
      imu_state.raw_az,
      imu_state.raw_gx,
      imu_state.raw_gy,
      imu_state.raw_gz,
      imu_state.pitch_deg,
      imu_state.gyro_pitch_dps,
      imu_state.gyro_yaw_dps,
      last_rl_action,
      wheel_l.effort,
      wheel_r.effort,
      wheel_l.signed_pwm,
      wheel_r.signed_pwm,
      wheel_l.enc_signed_delta,
      wheel_r.enc_signed_delta,
      wheel_l.speed_rad_s,
      wheel_r.speed_rad_s,
      motors_armed ? 1 : 0,
      safety_tripped ? 1 : 0);
}

void processCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "ARM") {
    safety_tripped = false;
    resetRLState();
    motors_armed = true;
    stream_log = true;
    last_balance_us = micros();
    SerialBT.println("ACK:ARMED");
  } else if (cmd == "DISARM") {
    motors_armed = false;
    stream_log = false;
    stopMotors();
    SerialBT.println("ACK:DISARMED");
  } else if (cmd == "LOG_START") {
    safety_tripped = false;
    resetRLState();
    motors_armed = false;
    stream_log = true;
    last_balance_us = micros();
    SerialBT.println("ACK:LOG_START");
  } else if (cmd == "LOG_STOP") {
    stream_log = false;
    SerialBT.println("ACK:LOG_STOP");
  } else if (cmd == "GET_STATE") {
    SerialBT.printf("STATE:%.2f,%.2f,%.2f,%.3f,%d,%d\n",
                    imu_state.pitch_deg,
                    avg_wheel_speed_rad_s,
                    imu_state.gyro_yaw_dps,
                    est_pos_m,
                    safety_tripped ? 1 : 0,
                    motors_armed ? 1 : 0);
  } else if (cmd == "GET_INFO") {
    SerialBT.printf("INFO:B,%d,%.1f,%.1f,%d\n",
                    pwm_max,
                    imu_state.gyro_offset_x,
                    imu_state.gyro_offset_z,
                    imu_state.gyro_still ? 1 : 0);
  } else if (cmd == "CAL_GYRO") {
    motors_armed = false;
    stopMotors();
    float mx = 0.0f, mz = 0.0f, sd = 0.0f;
    if (sampleGyro(500, GYRO_STILL_STD_DPS, &mx, &mz, &sd)) {
      applyGyroOffsets(imu_state, mx, mz);
      SerialBT.printf("CAL_GYRO:OK,%.1f,%.1f,%.2f\n", mx, mz, sd);
    } else {
      SerialBT.printf("CAL_GYRO:MOVING,%.2f\n", sd);
    }
    last_balance_us = micros();
  } else if (cmd.startsWith("CAL_DB:")) {
    motors_armed = false;
    stopMotors();
    int side = (cmd.charAt(7) == 'R') ? 1 : 0;
    Wheel& w = side ? wheel_r : wheel_l;
    int sf = -1, rf = -1, sr = -1, rr = -1;
    bool ok = rampWheelDeadbandEnc(w, 1, &sf, &rf) &&
              rampWheelDeadbandEnc(w, -1, &sr, &rr);
    last_balance_us = micros();
    if (!ok) {
      SerialBT.printf("CAL_DB:%c,ERR,%d,%d,%d,%d\n", side ? 'R' : 'L', sf, sr, rf, rr);
    } else {
      SerialBT.printf("CAL_DB:%c,ENC,%d,%d,%d,%d\n", side ? 'R' : 'L', sf, sr, rf, rr);
    }
  } else if (cmd.startsWith("TEST_DB:")) {
    motors_armed = false;
    stopMotors();
    int firstComma = cmd.indexOf(',', 8);
    int secondComma = cmd.indexOf(',', firstComma + 1);
    if (firstComma > 0 && secondComma > 0) {
      int l_pwm = cmd.substring(8, firstComma).toInt();
      int r_pwm = cmd.substring(firstComma + 1, secondComma).toInt();
      int dur = cmd.substring(secondComma + 1).toInt();
      long diff_l = 0, diff_r = 0;
      testDeadbandPulse(l_pwm, r_pwm, dur, &diff_l, &diff_r);
      SerialBT.printf("DB_RES:%ld,%ld\n", diff_l, diff_r);
    }
    last_balance_us = micros();
  } else if (cmd.startsWith("SET:")) {
    int secondColon = cmd.indexOf(':', 4);
    if (secondColon > 0) {
      String param = cmd.substring(4, secondColon);
      float val = cmd.substring(secondColon + 1).toFloat();
      if (param == "TP")         target_pitch = val;
      else if (param == "DBL")   left_start_db = (int)val;
      else if (param == "DBR")   right_start_db = (int)val;
      else if (param == "DBLR")  left_run_db = (int)val;
      else if (param == "DBRR")  right_run_db = (int)val;
      else if (param == "PMAX")  pwm_max = constrain((int)val, 60, PWM_MAX_LIMIT);
      else if (param == "SIGN")  action_sign = (val < 0.0f) ? -1.0f : 1.0f;
      resetRLState();
      SerialBT.printf("ACK:SET:%s:%.3f\n", param.c_str(), val);
    }
  }
}

void pollBluetooth() {
  while (SerialBT.available()) {
    char c = (char)SerialBT.read();
    if (c == '\n') {
      processCommand(bt_rx_buffer);
      bt_rx_buffer = "";
    } else if (c != '\r') {
      bt_rx_buffer += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  esp_reset_reason_t reset_reason = esp_reset_reason();
  Serial.printf("\n[BOOT] Reset reason: %d%s\n", (int)reset_reason,
                reset_reason == ESP_RST_BROWNOUT ? " (BROWNOUT)" : "");

  initMotors();
  obs_history.reset();

  bool bt_ok = SerialBT.begin(BT_DEVICE_NAME);
  Serial.printf("[INIT] Bluetooth start %s, MAC %s\n",
                bt_ok ? "OK" : "FAILED",
                SerialBT.getBtAddressString().c_str());

  initMPU(imu_state);

  last_balance_us = micros();
  Serial.println("[INIT] RL firmware ready. Motors DISARMED. Waiting for Bluetooth commands...");
}

void loop() {
  pollBluetooth();

  const unsigned long now_us = micros();
  if ((now_us - last_balance_us) >= CONTROL_PERIOD_US) {
    const unsigned long dt_us = now_us - last_balance_us;
    last_balance_us += CONTROL_PERIOD_US;
    if ((now_us - last_balance_us) > (2 * CONTROL_PERIOD_US)) {
      last_balance_us = now_us;
    }

    const float dt_s = 0.010f;
    const unsigned long now_ms = millis();

    // 1. IMU read + 10-read I2C loss fail-safe
    readSensors(imu_state, dt_s);
    if (motors_armed && i2cLost(imu_state)) {
      motors_armed = false;
      safety_tripped = true;
      last_rl_action = 0.0f;
      stopMotors();
      SerialBT.println("EVENT:TRIP:I2C_LOSS");
      emitLogRow(now_ms, dt_us);
      return;
    }

    // 2. Encoder velocity + cumulative integrated wheel displacement (in policy-frame sign)
    wheel_l.updateSpeed(dt_s);
    wheel_r.updateSpeed(dt_s);
    avg_wheel_speed_rad_s = 0.5f * (wheel_l.speed_rad_s + wheel_r.speed_rad_s);
    const float policy_wheel_speed_rad_s = action_sign * avg_wheel_speed_rad_s;
    est_pos_m += policy_wheel_speed_rad_s * WHEEL_RADIUS_M * dt_s;
    est_pos_m = constrain(est_pos_m, -3.0f, 3.0f);

    // 3. Push 5D observation into history buffer
    const float pitch_rad = (imu_state.pitch_deg - target_pitch) * DEG_TO_RAD_F;
    const float pitch_vel_rad_s = imu_state.gyro_pitch_dps * DEG_TO_RAD_F;
    const float step_obs[POLICY_STEP_OBS_DIM] = {
        pitch_rad,
        pitch_vel_rad_s,
        policy_wheel_speed_rad_s,
        prev_rl_action,
        est_pos_m};
    obs_history.push(step_obs);

    if (motors_armed && !safety_tripped) {
      // 4. 45-degree tip-over cutoff
      if (fabsf(imu_state.pitch_deg - target_pitch) > FALL_LIMIT_ANGLE) {
        safety_tripped = true;
        motors_armed = false;
        last_rl_action = 0.0f;
        stopMotors();
        SerialBT.println("EVENT:TRIP:TIPOVER");
        emitLogRow(now_ms, dt_us);
        return;
      }

      // 5. 2-second encoder stall cutoff
      if (wheel_l.checkStall(now_ms) || wheel_r.checkStall(now_ms)) {
        safety_tripped = true;
        motors_armed = false;
        last_rl_action = 0.0f;
        stopMotors();
        SerialBT.println("EVENT:TRIP:STALL");
        emitLogRow(now_ms, dt_us);
        return;
      }

      // 6. RL policy forward pass + motor drive (slew + PWM cap + deadbands + kick)
      const float raw_action = policy_forward(obs_history.data());
      last_rl_action = raw_action;
      driveFromRLAction(action_sign * raw_action, pwm_max, now_ms, motors_armed, safety_tripped);
      prev_rl_action = raw_action;
    } else {
      last_rl_action = 0.0f;
      prev_rl_action = 0.0f;
      stopMotors();
      trackGyroBias(imu_state);
    }

    // 7. 100 Hz telemetry streaming
    emitLogRow(now_ms, dt_us);
  }
}
