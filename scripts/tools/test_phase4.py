"""Tests for Phase 4 SysID calibration pipeline and calibrated Isaac Lab parameters."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaac_lab.self_balancing_bot.mdp.domain_randomization import DomainRandomizationCfg  # noqa: E402
from isaac_lab.self_balancing_bot.mdp.rewards import RewardWeightsCfg  # noqa: E402
from isaac_lab.self_balancing_bot.robot_cfg import NOMINAL_FULL_SCALE_TORQUE_NM  # noqa: E402
from scripts.tools.sysid_calibrate import (  # noqa: E402
    DEFAULT_OUTPUT_JSON,
    _simulate_pendulum_rk4,
    fit_active_motor_and_latency,
    fit_passive_chassis_physics,
    measure_sensor_noise,
)


def test_fit_passive_chassis_recovers_wn2() -> None:
    true_wn2 = 64.0
    true_damp = 0.35
    ths, ws = _simulate_pendulum_rk4(
        th0=-math.radians(15.0),
        w0=-math.radians(35.0),
        n_steps=28,
        wn2=true_wn2,
        damp=true_damp,
        dt=0.01,
    )
    synth = {
        "name": "synth_passive.csv",
        "pitch_deg": np.degrees(ths),
        "gyro_pitch_dps": np.degrees(ws),
    }
    res = fit_passive_chassis_physics([synth], target_pitch_deg=0.0)
    assert abs(res["passive_wn2_rad_s2"] - true_wn2) < 1.5
    assert abs(res["passive_damp_s_inv"] - true_damp) < 0.25
    assert res["segments"][0]["pitch_rmse_deg"] < 0.1


def test_fit_active_motor_and_latency_detects_one_step_delay() -> None:
    rng = np.random.default_rng(123)
    n = 400
    dt = 0.01
    pwm = np.clip(rng.normal(0.0, 70.0, size=n), -140.0, 140.0)
    duty = pwm / 255.0
    pitch = np.zeros(n)
    gp = np.zeros(n)
    spd = np.zeros(n)
    for t in range(1, n):
        delayed_duty = duty[t - 2] if t >= 2 else 0.0
        pitch_acc = 90.0 * math.sin(pitch[t - 1]) - 150.0 * delayed_duty - 2.0 * gp[t - 1]
        gp[t] = gp[t - 1] + pitch_acc * dt
        pitch[t] = np.clip(pitch[t - 1] + gp[t] * dt, -0.5, 0.5)
        spd_acc = 600.0 * delayed_duty - 15.0 * spd[t - 1]
        spd[t] = spd[t - 1] + spd_acc * dt

    synth = {
        "name": "synth_active.csv",
        "signed_pwm_L": pwm,
        "signed_pwm_R": pwm,
        "speed_L": spd,
        "speed_R": spd,
        "pitch_deg": np.degrees(pitch),
        "gyro_pitch_dps": np.degrees(gp),
    }
    res = fit_active_motor_and_latency(synth, target_pitch_deg=0.0, run_db_l=0.0, run_db_r=0.0)
    assert res["best_delay_steps"] == 1
    assert res["pitch_fit_r2"] > 0.9


def test_measure_sensor_noise_matches_synthetic_std() -> None:
    rng = np.random.default_rng(7)
    n = 5000
    gyro_noise = rng.normal(0.0, 0.5, size=n)
    ay = np.sin(np.radians(rng.normal(0.0, 0.3, size=n))) * 16384.0
    az = np.full(n, 16384.0)
    synth = {
        "name": "synth_still.csv",
        "raw_ay": ay,
        "raw_az": az,
        "pitch_deg": rng.normal(0.0, 0.05, size=n),
        "gyro_pitch_dps": gyro_noise,
        "gyro_yaw_dps": rng.normal(0.0, 0.25, size=n),
    }
    res = measure_sensor_noise([("still", synth, slice(0, n))])
    assert abs(res["max_gyro_pitch_std_dps"] - 0.5) < 0.05
    assert abs(res["max_accel_pitch_std_deg"] - 0.3) < 0.05


def test_sysid_calibration_json_and_calibrated_isaac_lab_defaults() -> None:
    assert DEFAULT_OUTPUT_JSON.is_file(), f"Missing SysID report: {DEFAULT_OUTPUT_JSON}"
    data = json.loads(DEFAULT_OUTPUT_JSON.read_text(encoding="utf-8"))
    for key in (
        "phase_4a_timing",
        "phase_4b_passive_chassis",
        "phase_4c_active_motor_latency",
        "phase_4d_sensor_noise",
        "recommended_isaac_lab",
    ):
        assert key in data

    p4b = data["phase_4b_passive_chassis"]
    assert 15.0 < p4b["passive_wn2_rad_s2"] < 150.0
    assert all(seg["pitch_rmse_deg"] < 5.0 for seg in p4b["segments"])

    assert NOMINAL_FULL_SCALE_TORQUE_NM == 0.19

    dr_cfg = DomainRandomizationCfg()
    assert dr_cfg.motor_torque_scale_range == (0.72, 1.22)
    assert dr_cfg.joint_friction_range == (0.005, 0.025)
    assert dr_cfg.joint_damping_range == (0.002, 0.010)
    assert dr_cfg.deadband_residual_pwm_range == (0.0, 10.0)
    assert np.isclose(dr_cfg.pitch_bias_range_rad[0], -math.radians(5.0))
    assert np.isclose(dr_cfg.pitch_bias_range_rad[1], math.radians(5.0))
    assert dr_cfg.action_delay_steps_range == (1, 2)

    rw_cfg = RewardWeightsCfg()
    assert rw_cfg.position_bonus_weight == 1.5
    assert rw_cfg.position_sigma_m == 0.15
    assert rw_cfg.position_penalty_weight == -1.0
    assert rw_cfg.action_rate_penalty_weight == -0.45
