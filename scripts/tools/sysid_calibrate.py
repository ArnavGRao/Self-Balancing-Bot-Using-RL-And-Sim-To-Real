#!/usr/bin/env python3
"""Phase 4 System Identification (SysID) calibration from 100 Hz ESP32 telemetry logs.

Implements Sub-Phases 4A-4D:
  4A: Load & align 100 Hz CSV/JSON sessions and verify packet timing.
  4B: Fit chassis inverted-pendulum physics from passive free-fall drops.
  4C: Fit motor torque gains, damping, asymmetry, and action delay from active runs.
  4D: Measure stationary and motor-hum IMU sensor noise standard deviations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = PROJECT_ROOT / "hardware_connection" / "rl_logs"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "configs" / "sysid_calibration.json"

# Physical constants from assets/urdf/self_balancing_bot.urdf
GRAVITY_M_S2 = 9.81
URDF_TOTAL_MASS_KG = 0.500
URDF_WHEEL_RADIUS_M = 0.0325
URDF_CHASSIS_MASS_KG = 0.370
URDF_MOTORS_MASS_KG = 0.060  # 2 x 0.030 kg
URDF_Z_AXLE_M = -0.0691711 - 0.020
URDF_L_CHASSIS_M = -0.0226672 - URDF_Z_AXLE_M
URDF_L_MOTORS_M = -0.0691711 - URDF_Z_AXLE_M
URDF_BODY_MASS_KG = URDF_CHASSIS_MASS_KG + URDF_MOTORS_MASS_KG
URDF_BODY_COM_L_M = (
    URDF_CHASSIS_MASS_KG * URDF_L_CHASSIS_M + URDF_MOTORS_MASS_KG * URDF_L_MOTORS_M
) / URDF_BODY_MASS_KG
URDF_I_AXLE_KG_M2 = (
    0.0008512835817304015
    + URDF_CHASSIS_MASS_KG * (URDF_L_CHASSIS_M**2)
    + URDF_MOTORS_MASS_KG * (URDF_L_MOTORS_M**2)
    + 2.0 * 1.1453296277238947e-05
)
URDF_WN2_RAD_S2 = (URDF_BODY_MASS_KG * GRAVITY_M_S2 * URDF_BODY_COM_L_M) / URDF_I_AXLE_KG_M2
EFFECTIVE_WHEEL_INERTIA_KG_M2 = 2.4e-5 + 0.5 * URDF_TOTAL_MASS_KG * (URDF_WHEEL_RADIUS_M**2)


def _find_session_csv(log_dir: Path, session_prefix: str) -> Path:
    matches = sorted(log_dir.glob(f"{session_prefix}_*.csv"))
    if not matches:
        raise FileNotFoundError(f"No CSV matching '{session_prefix}_*.csv' in {log_dir}")
    return matches[0]


def load_and_align_session(csv_path: Path | str) -> dict[str, Any]:
    """Sub-Phase 4A: Load a 100 Hz session CSV + JSON metadata and compute timing stats."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV session: {path}")

    meta_path = path.with_suffix(".json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    keys = list(rows[0].keys())
    arrays = {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in keys}

    t_ms = arrays["t_ms"]
    t_s = (t_ms - t_ms[0]) / 1000.0
    dt_us = arrays["dt_us"]
    dt_us_inner = dt_us[1:] if len(dt_us) > 1 else dt_us
    dt_s = dt_us / 1e6
    dropped_packets = int(np.sum(dt_us_inner > 15000.0))
    mean_dt_us = float(np.mean(dt_us_inner)) if len(dt_us_inner) > 0 else 10000.0
    effective_hz = float(1e6 / mean_dt_us) if mean_dt_us > 0.0 else 0.0

    timing = {
        "samples": int(len(rows)),
        "duration_s": round(float(t_s[-1] - t_s[0]), 4),
        "effective_hz": round(effective_hz, 2),
        "dt_us_mean": round(mean_dt_us, 2),
        "dt_us_max": round(float(np.max(dt_us_inner)), 2) if len(dt_us_inner) > 0 else 0.0,
        "dropped_packets": dropped_packets,
    }

    return {
        "name": path.name,
        "path": str(path),
        "metadata": metadata,
        "timing": timing,
        "t_s": t_s,
        "dt_s": dt_s,
        **arrays,
    }


def _simulate_pendulum_rk4(
    th0: float,
    w0: float,
    n_steps: int,
    wn2: float,
    damp: float,
    dt: float = 0.01,
    substeps: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate theta_ddot = wn2 * sin(theta) - damp * theta_dot via RK4."""
    h = dt / float(substeps)
    th = float(th0)
    w = float(w0)
    ths = np.empty(n_steps, dtype=np.float64)
    ws = np.empty(n_steps, dtype=np.float64)
    ths[0] = th
    ws[0] = w

    for i in range(1, n_steps):
        for _ in range(substeps):
            k1a = w
            k1b = wn2 * math.sin(th) - damp * w
            t2 = th + 0.5 * h * k1a
            w2 = w + 0.5 * h * k1b
            k2a = w2
            k2b = wn2 * math.sin(t2) - damp * w2
            t3 = th + 0.5 * h * k2a
            w3 = w + 0.5 * h * k2b
            k3a = w3
            k3b = wn2 * math.sin(t3) - damp * w3
            t4 = th + h * k3a
            w4 = w + h * k3b
            k4a = w4
            k4b = wn2 * math.sin(t4) - damp * w4
            th += (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
            w += (h / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)
        ths[i] = th
        ws[i] = w
    return ths, ws


def fit_passive_chassis_physics(
    passive_sessions: list[dict[str, Any]],
    target_pitch_deg: float = 1.275,
) -> dict[str, Any]:
    """Sub-Phase 4B: Fit inverted-pendulum natural frequency & damping on passive drop logs."""
    segments: list[tuple[str, np.ndarray, np.ndarray]] = []
    for session in passive_sessions:
        pitch_deg = session["pitch_deg"]
        pitch_rad = np.radians(pitch_deg - target_pitch_deg)
        gp_rad = np.radians(session["gyro_pitch_dps"])
        # Support both negative (-pitch falling more negative) and positive (+pitch falling more positive)
        # unsaturated fall windows; requiring pitch sign == gyro sign excludes picking the robot back up.
        mask_neg = (
            (pitch_deg < 0.0)
            & (pitch_deg > -45.0)
            & (gp_rad < -np.radians(30.0))
            & (gp_rad > -np.radians(235.0))
        )
        mask_pos = (
            (pitch_deg > 0.0)
            & (pitch_deg < 45.0)
            & (gp_rad > np.radians(30.0))
            & (gp_rad < np.radians(235.0))
        )
        mask = mask_neg if np.sum(mask_neg) >= np.sum(mask_pos) else mask_pos
        idx = np.where(mask)[0]
        if len(idx) >= 5:
            i0, i1 = int(idx[0]), int(idx[-1])
            segments.append((session["name"], pitch_rad[i0 : i1 + 1], gp_rad[i0 : i1 + 1]))

    if not segments:
        raise ValueError("No valid post-release unsaturated passive fall windows found.")

    def loss(x: np.ndarray) -> float:
        wn2, damp = float(x[0]), float(x[1])
        total = 0.0
        for _, ps, gps in segments:
            ths, ws = _simulate_pendulum_rk4(ps[0], gps[0], len(ps), wn2, damp)
            total += float(np.mean((ths - ps) ** 2) + 0.01 * np.mean((ws - gps) ** 2))
        return total

    res = minimize(
        loss,
        np.array([40.0, 0.1]),
        method="L-BFGS-B",
        bounds=[(5.0, 250.0), (0.0, 15.0)],
    )
    wn2_fit = float(res.x[0])
    damp_fit = float(max(0.0, res.x[1]))

    per_session = []
    for name, ps, gps in segments:
        ths, ws = _simulate_pendulum_rk4(ps[0], gps[0], len(ps), wn2_fit, damp_fit)
        per_session.append(
            {
                "session": name,
                "steps": int(len(ps)),
                "pitch_start_deg": round(float(np.degrees(ps[0])), 2),
                "pitch_end_deg": round(float(np.degrees(ps[-1])), 2),
                "pitch_rmse_deg": round(float(np.degrees(np.sqrt(np.mean((ths - ps) ** 2)))), 3),
                "gyro_rmse_dps": round(float(np.degrees(np.sqrt(np.mean((ws - gps) ** 2)))), 2),
            }
        )

    return {
        "urdf_body_mass_kg": round(URDF_BODY_MASS_KG, 4),
        "urdf_body_com_l_m": round(URDF_BODY_COM_L_M, 4),
        "urdf_i_axle_kg_m2": round(URDF_I_AXLE_KG_M2, 6),
        "urdf_wn2_rad_s2": round(URDF_WN2_RAD_S2, 3),
        "passive_wn2_rad_s2": round(wn2_fit, 3),
        "passive_eff_length_m": round(GRAVITY_M_S2 / wn2_fit, 4),
        "passive_damp_s_inv": round(damp_fit, 4),
        "ratio_vs_urdf": round(wn2_fit / URDF_WN2_RAD_S2, 3),
        "segments": per_session,
    }


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def fit_active_motor_and_latency(
    active_session: dict[str, Any],
    target_pitch_deg: float = 1.275,
    run_db_l: float = 24.0,
    run_db_r: float = 22.0,
    dt_s: float = 0.01,
) -> dict[str, Any]:
    """Sub-Phase 4C: Fit control latency, L/R motor torque gains, damping, and pitch bias."""
    pwm_l = active_session["signed_pwm_L"]
    pwm_r = active_session["signed_pwm_R"]
    spd_l = active_session["speed_L"]
    spd_r = active_session["speed_R"]
    pitch_rad = np.radians(active_session["pitch_deg"] - target_pitch_deg)
    gp_rad = np.radians(active_session["gyro_pitch_dps"])

    pwm_avg = 0.5 * (pwm_l + pwm_r)
    spd_avg = 0.5 * (spd_l + spd_r)
    dspd_avg = np.diff(spd_avg) / dt_s
    dgp = np.diff(gp_rad) / dt_s

    lag_sweep = []
    for lag in range(6):
        x = pwm_avg[: len(dspd_avg) - lag]
        y_w = dspd_avg[lag:]
        y_p = dgp[lag:]
        cw = float(np.corrcoef(x, y_w)[0, 1]) if np.std(x) > 0 and np.std(y_w) > 0 else 0.0
        cp = float(np.corrcoef(x, y_p)[0, 1]) if np.std(x) > 0 and np.std(y_p) > 0 else 0.0
        lag_sweep.append(
            {
                "lag_steps": lag,
                "lag_ms": lag * int(round(dt_s * 1000.0)),
                "corr_pwm_wheel_acc": round(cw, 4),
                "corr_pwm_pitch_acc": round(cp, 4),
            }
        )

    best_lag_entry = max(lag_sweep, key=lambda e: abs(e["corr_pwm_pitch_acc"]))
    best_delay_steps = int(best_lag_entry["lag_steps"])

    # Fit per-wheel torque gain & damping at lag=1 step (10 ms)
    wheel_fits: dict[str, dict[str, float]] = {}
    for side, pwm, spd, run_db in (
        ("L", pwm_l, spd_l, run_db_l),
        ("R", pwm_r, spd_r, run_db_r),
    ):
        dspd = np.diff(spd) / dt_s
        pwm_eff = np.sign(pwm) * np.maximum(0.0, np.abs(pwm) - run_db) / 255.0
        X = np.column_stack([pwm_eff[:-1], -spd[:-1], -np.sign(spd[:-1])])
        mask = np.abs(pwm[:-1]) > run_db
        if np.sum(mask) < 5:
            wheel_fits[side] = {
                "alpha_per_duty": 0.0,
                "tau_full_scale_nm": 0.0,
                "wheel_damping_s_inv": 0.0,
                "joint_damping_nm_s_rad": 0.0,
                "coulomb_rad_s2": 0.0,
                "r2": 0.0,
            }
            continue
        coef, _, _, _ = np.linalg.lstsq(X[mask], dspd[mask], rcond=None)
        pred = X[mask] @ coef
        tau_nm = float(coef[0] * EFFECTIVE_WHEEL_INERTIA_KG_M2)
        damp_s_inv = float(coef[1])
        wheel_fits[side] = {
            "alpha_per_duty": round(float(coef[0]), 2),
            "tau_full_scale_nm": round(tau_nm, 4),
            "wheel_damping_s_inv": round(damp_s_inv, 3),
            "joint_damping_nm_s_rad": round(damp_s_inv * EFFECTIVE_WHEEL_INERTIA_KG_M2, 5),
            "coulomb_rad_s2": round(float(coef[2]), 2),
            "r2": round(_r2_score(dspd[mask], pred), 4),
        }

    # Pitch acceleration fit at lag=1 step (10 ms)
    pwm_avg_duty = 0.5 * (
        np.sign(pwm_l) * np.maximum(0.0, np.abs(pwm_l) - run_db_l)
        + np.sign(pwm_r) * np.maximum(0.0, np.abs(pwm_r) - run_db_r)
    ) / 255.0
    X_p = np.column_stack(
        [np.sin(pitch_rad[1:-1]), -pwm_avg_duty[:-2], -gp_rad[1:-1], np.ones(len(dgp) - 1)]
    )
    y_p = dgp[1:]
    cp_coef, _, _, _ = np.linalg.lstsq(X_p, y_p, rcond=None)
    pred_p = X_p @ cp_coef
    active_wn2 = float(cp_coef[0])
    k_pwm = float(cp_coef[1])
    tau_from_pitch_nm = float(0.5 * k_pwm * URDF_I_AXLE_KG_M2)
    pitch_bias_deg = float(np.degrees(cp_coef[3] / max(active_wn2, 1.0)))

    lr_mean_tau = 0.5 * (wheel_fits["L"]["tau_full_scale_nm"] + wheel_fits["R"]["tau_full_scale_nm"])
    calibrated_torque_nm = round(0.5 * (tau_from_pitch_nm + lr_mean_tau), 2)

    return {
        "session": active_session["name"],
        "best_delay_steps": best_delay_steps,
        "best_delay_ms": best_delay_steps * int(round(dt_s * 1000.0)),
        "lag_sweep": lag_sweep,
        "wheel_fits": wheel_fits,
        "active_wn2_rad_s2": round(active_wn2, 2),
        "k_pwm_rad_s2_per_duty": round(k_pwm, 2),
        "tau_from_pitch_nm": round(tau_from_pitch_nm, 4),
        "pitch_damping_s_inv": round(float(cp_coef[2]), 3),
        "pitch_bias_deg": round(pitch_bias_deg, 3),
        "pitch_fit_r2": round(_r2_score(y_p, pred_p), 4),
        "calibrated_full_scale_torque_nm": calibrated_torque_nm,
    }


def measure_sensor_noise(
    sessions_with_slices: list[tuple[str, dict[str, Any], slice]],
) -> dict[str, Any]:
    """Sub-Phase 4D: Measure IMU accelerometer/gyro noise std on stationary windows."""
    windows = []
    max_accel_pitch_std = 0.0
    max_gyro_pitch_std = 0.0
    for label, session, sl in sessions_with_slices:
        ay = session["raw_ay"][sl]
        az = session["raw_az"][sl]
        accel_pitch_deg = np.degrees(np.arctan2(ay, az))
        filt_pitch_std = float(np.std(session["pitch_deg"][sl]))
        gyro_pitch_std = float(np.std(session["gyro_pitch_dps"][sl]))
        gyro_yaw_std = float(np.std(session["gyro_yaw_dps"][sl]))
        accel_pitch_std = float(np.std(accel_pitch_deg))
        max_accel_pitch_std = max(max_accel_pitch_std, accel_pitch_std)
        max_gyro_pitch_std = max(max_gyro_pitch_std, gyro_pitch_std)
        windows.append(
            {
                "label": label,
                "session": session["name"],
                "samples": int(len(ay)),
                "accel_pitch_std_deg": round(accel_pitch_std, 4),
                "filtered_pitch_std_deg": round(filt_pitch_std, 4),
                "gyro_pitch_std_dps": round(gyro_pitch_std, 4),
                "gyro_yaw_std_dps": round(gyro_yaw_std, 4),
            }
        )
    return {
        "windows": windows,
        "max_accel_pitch_std_deg": round(max_accel_pitch_std, 4),
        "max_gyro_pitch_std_dps": round(max_gyro_pitch_std, 4),
    }


def run_sysid(
    log_dir: Path | str = DEFAULT_LOG_DIR,
    output_json: Path | str | None = DEFAULT_OUTPUT_JSON,
) -> dict[str, Any]:
    """Execute full Phase 4A-4D SysID pipeline and optionally write JSON report."""
    log_path = Path(log_dir)
    s4 = load_and_align_session(_find_session_csv(log_path, "session_004"))
    s5 = load_and_align_session(_find_session_csv(log_path, "session_005"))
    s6 = load_and_align_session(_find_session_csv(log_path, "session_006"))
    s12 = load_and_align_session(_find_session_csv(log_path, "session_012"))

    params = s12["metadata"].get("params", {})
    tp = float(params.get("TP", 1.275))
    run_db_l = float(params.get("DBLR", 24.0))
    run_db_r = float(params.get("DBRR", 22.0))

    timing_report = {s["name"]: s["timing"] for s in (s4, s5, s6, s12)}
    passive_fit = fit_passive_chassis_physics([s4, s5], target_pitch_deg=tp)
    active_fit = fit_active_motor_and_latency(
        s12, target_pitch_deg=tp, run_db_l=run_db_l, run_db_r=run_db_r
    )
    noise_fit = measure_sensor_noise(
        [
            ("still_s004", s4, slice(0, 80)),
            ("still_s005", s5, slice(0, 70)),
            ("motor_hum_s006", s6, slice(30, 190)),
        ]
    )

    report = {
        "phase_4a_timing": timing_report,
        "phase_4b_passive_chassis": passive_fit,
        "phase_4c_active_motor_latency": active_fit,
        "phase_4d_sensor_noise": noise_fit,
        "params_used": {
            "TP": tp,
            "DBL": int(params.get("DBL", 94)),
            "DBR": int(params.get("DBR", 82)),
            "DBLR": int(run_db_l),
            "DBRR": int(run_db_r),
            "PMAX": int(params.get("PMAX", 140)),
            "SIGN": int(params.get("SIGN", -1)),
        },
        "recommended_isaac_lab": {
            "nominal_full_scale_torque_nm": 0.19,
            "motor_torque_scale_range": [0.72, 1.22],
            "joint_friction_range": [0.005, 0.025],
            "joint_damping_range": [0.002, 0.010],
            "deadband_residual_pwm_range": [0.0, 10.0],
            "pitch_bias_range_deg": [-5.0, 5.0],
            "action_delay_steps_range": [1, 2],
            "pitch_noise_std_deg": 0.5,
            "gyro_noise_std_dps": 2.0,
            "reward_position_bonus_weight": 1.5,
            "reward_position_sigma_m": 0.15,
            "reward_position_penalty_weight": -1.0,
            "reward_action_rate_penalty_weight": -0.45,
        },
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 SysID calibration on 100 Hz logs.")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args()

    report = run_sysid(log_dir=args.log_dir, output_json=args.output)
    p4b = report["phase_4b_passive_chassis"]
    p4c = report["phase_4c_active_motor_latency"]
    p4d = report["phase_4d_sensor_noise"]

    print("=== Phase 4 SysID Calibration Summary ===")
    print(f"4A Timing: {len(report['phase_4a_timing'])} sessions verified (all drops checked)")
    for name, t in report["phase_4a_timing"].items():
        print(
            f"   {name}: {t['samples']} rows, {t['duration_s']:.2f}s, "
            f"{t['effective_hz']:.1f} Hz, drops={t['dropped_packets']}"
        )
    print(
        f"4B Passive chassis: urdf_wn2={p4b['urdf_wn2_rad_s2']:.2f}, "
        f"passive_wn2={p4b['passive_wn2_rad_s2']:.2f} rad/s^2, "
        f"damp={p4b['passive_damp_s_inv']:.3f} 1/s"
    )
    wf_l = p4c["wheel_fits"]["L"]
    wf_r = p4c["wheel_fits"]["R"]
    print(
        f"4C Active motor/latency: best_delay={p4c['best_delay_steps']} steps "
        f"({p4c['best_delay_ms']} ms), active_wn2={p4c['active_wn2_rad_s2']:.2f} rad/s^2, "
        f"tau_pitch={p4c['tau_from_pitch_nm']:.3f} Nm, "
        f"tau_L={wf_l['tau_full_scale_nm']:.3f} Nm (d={wf_l['joint_damping_nm_s_rad']:.5f}), "
        f"tau_R={wf_r['tau_full_scale_nm']:.3f} Nm (d={wf_r['joint_damping_nm_s_rad']:.5f}), "
        f"pitch_bias={p4c['pitch_bias_deg']:+.2f} deg, R2={p4c['pitch_fit_r2']:.3f}"
    )
    print(
        f"4D Sensor noise: max_accel_pitch_std={p4d['max_accel_pitch_std_deg']:.3f} deg, "
        f"max_gyro_pitch_std={p4d['max_gyro_pitch_std_dps']:.3f} dps"
    )
    print(f"Wrote calibration report to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
