#ifndef MOTORS_H
#define MOTORS_H

#include <Arduino.h>
#include <math.h>
#include <stdint.h>

// NodeMCU ESP-32S pinout (matched to saveParamsLogging.ino).
#define PIN_MOTOR_ENA 25  // Left Motor PWM
#define PIN_MOTOR_IN1 26  // Left Motor Dir 1
#define PIN_MOTOR_IN2 27  // Left Motor Dir 2

#define PIN_MOTOR_IN3 32  // Right Motor Dir 1
#define PIN_MOTOR_IN4 33  // Right Motor Dir 2
#define PIN_MOTOR_ENB 14  // Right Motor PWM

#define PIN_ENCODER_L 34  // Left LM393 D0
#define PIN_ENCODER_R 35  // Right LM393 D0

// PWM, actuator safety, and encoder constants.
static const int PWM_FREQ = 1000;
static const int PWM_RES = 8;
static const int PWM_CH_A = 0;
static const int PWM_CH_B = 1;
static const int PWM_MAX_DEFAULT = 140;
static const int PWM_MAX_LIMIT = 230;

static const float MAX_SLEW_STEP = 20.0f;
static const float EFFORT_ZERO_ZONE = 1.0f;
static const float STICTION_SPEED_THRESH_RAD_S = 1.5f;
static const unsigned long KICK_MS = 40;
static const unsigned long STALL_TIMEOUT_MS = 2000;

static const int ENCODER_SLOTS = 20;
static const unsigned long ENC_DEBOUNCE_US = 2500;
static const float WHEEL_RADIUS_M = 0.0325f;
static const float RAD_PER_PULSE = (2.0f * 3.14159265f) / (float)ENCODER_SLOTS;

// Deadband calibration constants.
static const int CAL_PWM_LIMIT = 200;
static const int CAL_STEP_MS = 60;

struct Wheel {
  uint8_t pin_en;
  uint8_t pin_a;
  uint8_t pin_b;
  bool has_encoder;
  int* start_db;
  int* run_db;
  float effort;
  int8_t dir;
  unsigned long dir_since;
  int signed_pwm;

  volatile long enc_abs_pulses;
  volatile long enc_signed_pulses;
  volatile int8_t enc_dir;
  volatile unsigned long last_enc_us;
  long prev_enc_abs;
  long prev_enc_signed;
  long enc_abs_delta;
  long enc_signed_delta;
  float speed_rad_s;
  unsigned long stall_timer;

  void apply(int8_t d, int pwm) {
    digitalWrite(pin_a, d > 0 ? HIGH : LOW);
    digitalWrite(pin_b, d < 0 ? HIGH : LOW);
    ledcWrite(pin_en, d == 0 ? 0 : pwm);
    signed_pwm = (d == 0) ? 0 : d * pwm;
    if (has_encoder && d != 0) {
      enc_dir = d;
    }
  }

  void stop() {
    effort = 0.0f;
    dir = 0;
    apply(0, 0);
  }

  void drive(float target, unsigned long now_ms, int pwm_cap) {
    float headroom = (float)max(pwm_cap - *run_db, 0);
    target = constrain(target, -headroom, headroom);

    if (target > effort + MAX_SLEW_STEP)       effort += MAX_SLEW_STEP;
    else if (target < effort - MAX_SLEW_STEP)  effort -= MAX_SLEW_STEP;
    else                                       effort = target;

    int8_t d = (effort > EFFORT_ZERO_ZONE) ? 1 : (effort < -EFFORT_ZERO_ZONE ? -1 : 0);
    if (d != dir) {
      dir = d;
      dir_since = now_ms;
    }

    int pwm = 0;
    if (d != 0) {
      const bool stiction_hold =
          (now_ms - dir_since < KICK_MS) ||
          (has_encoder && fabsf(speed_rad_s) < STICTION_SPEED_THRESH_RAD_S);
      const int db = stiction_hold ? max(*start_db, *run_db) : *run_db;
      const float frac = (headroom > 0.0f) ? constrain(fabsf(effort) / headroom, 0.0f, 1.0f) : 0.0f;
      const int span = max(pwm_cap - db, 0);
      pwm = constrain(db + (int)(frac * (float)span), 0, pwm_cap);
    }
    apply(d, pwm);
  }

  void updateSpeed(float dt_s) {
    long cur_abs = enc_abs_pulses;
    long cur_signed = enc_signed_pulses;
    enc_abs_delta = cur_abs - prev_enc_abs;
    enc_signed_delta = cur_signed - prev_enc_signed;
    prev_enc_abs = cur_abs;
    prev_enc_signed = cur_signed;

    float raw_rad_s = (dt_s > 0.0f) ? ((float)enc_signed_delta * RAD_PER_PULSE) / dt_s : 0.0f;
    speed_rad_s = 0.7f * speed_rad_s + 0.3f * raw_rad_s;
  }

  bool checkStall(unsigned long now_ms) {
    if (!has_encoder) return false;
    if (abs(signed_pwm) >= *start_db + 5 && enc_abs_delta == 0) {
      if (now_ms - stall_timer > STALL_TIMEOUT_MS) {
        return true;
      }
    } else {
      stall_timer = now_ms;
    }
    return false;
  }

  void resetState(unsigned long now_ms) {
    effort = 0.0f;
    dir = 0;
    dir_since = now_ms;
    signed_pwm = 0;
    speed_rad_s = 0.0f;
    enc_abs_delta = 0;
    enc_signed_delta = 0;
    last_enc_us = 0;
    prev_enc_abs = enc_abs_pulses;
    prev_enc_signed = enc_signed_pulses;
    stall_timer = now_ms;
  }
};

extern int left_start_db;
extern int left_run_db;
extern int right_start_db;
extern int right_run_db;

static Wheel wheel_l = {
    PIN_MOTOR_ENA, PIN_MOTOR_IN1, PIN_MOTOR_IN2, true,
    &left_start_db, &left_run_db, 0.0f, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 0.0f, 0};

static Wheel wheel_r = {
    PIN_MOTOR_ENB, PIN_MOTOR_IN3, PIN_MOTOR_IN4, true,
    &right_start_db, &right_run_db, 0.0f, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 0.0f, 0};

static void IRAM_ATTR isrEncoderL() {
  unsigned long now_us = micros();
  if ((now_us - wheel_l.last_enc_us) < ENC_DEBOUNCE_US) return;
  wheel_l.last_enc_us = now_us;
  wheel_l.enc_abs_pulses++;
  wheel_l.enc_signed_pulses += wheel_l.enc_dir;
}

static void IRAM_ATTR isrEncoderR() {
  unsigned long now_us = micros();
  if ((now_us - wheel_r.last_enc_us) < ENC_DEBOUNCE_US) return;
  wheel_r.last_enc_us = now_us;
  wheel_r.enc_abs_pulses++;
  wheel_r.enc_signed_pulses += wheel_r.enc_dir;
}

inline void stopMotors() {
  wheel_l.stop();
  wheel_r.stop();
}

inline void resetWheels(unsigned long now_ms) {
  wheel_l.resetState(now_ms);
  wheel_r.resetState(now_ms);
}

inline void initMotors() {
  pinMode(PIN_MOTOR_IN1, OUTPUT);
  pinMode(PIN_MOTOR_IN2, OUTPUT);
  pinMode(PIN_MOTOR_IN3, OUTPUT);
  pinMode(PIN_MOTOR_IN4, OUTPUT);

  ledcAttachChannel(PIN_MOTOR_ENA, PWM_FREQ, PWM_RES, PWM_CH_A);
  ledcAttachChannel(PIN_MOTOR_ENB, PWM_FREQ, PWM_RES, PWM_CH_B);
  stopMotors();

  pinMode(PIN_ENCODER_L, INPUT);
  pinMode(PIN_ENCODER_R, INPUT);
  attachInterrupt(digitalPinToInterrupt(PIN_ENCODER_L), isrEncoderL, FALLING);
  attachInterrupt(digitalPinToInterrupt(PIN_ENCODER_R), isrEncoderR, FALLING);
  resetWheels(millis());
}

inline void driveFromRLAction(
    float rl_action, int pwm_cap, unsigned long now_ms, bool armed, bool tripped) {
  if (!armed || tripped) {
    stopMotors();
    return;
  }
  const float u = constrain(rl_action, -1.0f, 1.0f);
  const float headroom_l = (float)max(pwm_cap - *wheel_l.run_db, 0);
  const float headroom_r = (float)max(pwm_cap - *wheel_r.run_db, 0);
  wheel_l.drive(u * headroom_l, now_ms, pwm_cap);
  wheel_r.drive(u * headroom_r, now_ms, pwm_cap);
}

inline bool encoderMoved(Wheel& w, int window_ms) {
  long start = w.enc_abs_pulses;
  delay(window_ms);
  return (w.enc_abs_pulses - start) >= 2;
}

inline bool rampWheelDeadbandEnc(Wheel& w, int8_t dir, int* start_db, int* run_db) {
  *start_db = -1;
  *run_db = -1;

  int hits = 0;
  for (int pwm = 20; pwm <= CAL_PWM_LIMIT; pwm += 2) {
    w.apply(dir, pwm);
    if (encoderMoved(w, CAL_STEP_MS)) {
      if (++hits >= 2) {
        *start_db = pwm - 2;
        break;
      }
    } else {
      hits = 0;
    }
  }
  if (*start_db < 0) {
    stopMotors();
    return false;
  }

  int pwm = min(*start_db + 10, CAL_PWM_LIMIT);
  w.apply(dir, pwm);
  encoderMoved(w, 300);
  int misses = 0;
  for (; pwm >= 10; pwm -= 2) {
    w.apply(dir, pwm);
    if (!encoderMoved(w, CAL_STEP_MS * 2)) {
      if (++misses >= 2) {
        *run_db = pwm + 4;
        break;
      }
    } else {
      misses = 0;
    }
  }
  if (*run_db < 0) *run_db = 10;
  stopMotors();
  delay(400);
  return true;
}

inline void testDeadbandPulse(int l_pwm, int r_pwm, int dur_ms, long* diff_l, long* diff_r) {
  long start_l = wheel_l.enc_abs_pulses;
  long start_r = wheel_r.enc_abs_pulses;
  wheel_l.apply(1, constrain(l_pwm, 0, CAL_PWM_LIMIT));
  wheel_r.apply(1, constrain(r_pwm, 0, CAL_PWM_LIMIT));
  delay(constrain(dur_ms, 50, 1000));
  stopMotors();
  if (diff_l) *diff_l = wheel_l.enc_abs_pulses - start_l;
  if (diff_r) *diff_r = wheel_r.enc_abs_pulses - start_r;
}

#endif  // MOTORS_H
