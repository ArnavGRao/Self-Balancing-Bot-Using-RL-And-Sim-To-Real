"""Sub-Phase 1D verification tests: domain randomization, curriculum, action delay, and scripts."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaac_lab.self_balancing_bot.mdp.domain_randomization import (  # noqa: E402
    ActionDelayBuffer,
    CurriculumSchedule,
    DomainRandomizationCfg,
    DomainRandomizer,
)
from scripts.eval import eval_policy  # noqa: E402
from scripts.train import train_ppo  # noqa: E402


def test_curriculum_schedule_ramp() -> None:
    sched = CurriculumSchedule(start_scale=0.25, end_scale=1.0, ramp_start_frac=0.15, ramp_end_frac=0.70)
    assert np.isclose(sched.scale(0.0), 0.25)
    assert np.isclose(sched.scale(0.15), 0.25)
    mid = sched.scale(0.425)
    assert np.isclose(mid, 0.625)
    assert np.isclose(sched.scale(0.70), 1.0)
    assert np.isclose(sched.scale(1.0), 1.0)


def test_action_delay_buffer_and_reset() -> None:
    buf = ActionDelayBuffer(num_envs=3, max_delay_steps=3)
    delays = np.array([0, 1, 2], dtype=np.int64)

    out1 = buf.step(np.array([1.0, 2.0, 3.0], dtype=np.float32), delays)
    assert np.allclose(out1, [1.0, 0.0, 0.0])

    out2 = buf.step(np.array([10.0, 20.0, 30.0], dtype=np.float32), delays)
    assert np.allclose(out2, [10.0, 2.0, 0.0])

    out3 = buf.step(np.array([100.0, 200.0, 300.0], dtype=np.float32), delays)
    assert np.allclose(out3, [100.0, 20.0, 3.0])

    buf.reset(env_ids=np.array([1]))
    out4 = buf.step(np.array([1.0, 2.0, 3.0], dtype=np.float32), delays)
    assert np.allclose(out4, [1.0, 0.0, 30.0])


def test_domain_randomizer_bounds_and_runtime_ops() -> None:
    cfg = DomainRandomizationCfg()
    dr = DomainRandomizer(num_envs=64, cfg=cfg, seed=7)
    dr.sample_reset(curriculum_scale=1.0)

    assert np.all((dr.mass_scale >= cfg.mass_scale_range[0]) & (dr.mass_scale <= cfg.mass_scale_range[1]))
    assert np.all((dr.com_shift_m >= cfg.com_shift_m_range[0]) & (dr.com_shift_m <= cfg.com_shift_m_range[1]))
    assert np.all(
        (dr.motor_scales >= cfg.motor_torque_scale_range[0])
        & (dr.motor_scales <= cfg.motor_torque_scale_range[1])
    )
    assert np.all((dr.battery_sag >= cfg.battery_sag_range[0]) & (dr.battery_sag <= cfg.battery_sag_range[1]))
    assert np.all(
        (dr.deadband_residual_pwm >= cfg.deadband_residual_pwm_range[0])
        & (dr.deadband_residual_pwm <= cfg.deadband_residual_pwm_range[1])
    )
    assert np.all(
        (dr.floor_static_friction >= cfg.static_friction_range[0])
        & (dr.floor_static_friction <= cfg.static_friction_range[1])
    )
    assert np.all(dr.floor_dynamic_friction <= dr.floor_static_friction)
    assert np.all(
        (dr.pitch_bias_rad >= cfg.pitch_bias_range_rad[0] - 1e-6)
        & (dr.pitch_bias_rad <= cfg.pitch_bias_range_rad[1] + 1e-6)
    )
    assert np.all(
        (dr.action_delay_steps >= cfg.action_delay_steps_range[0])
        & (dr.action_delay_steps <= cfg.action_delay_steps_range[1])
    )

    # Zero curriculum scale keeps everything nominal
    dr.sample_reset(curriculum_scale=0.0)
    assert np.allclose(dr.mass_scale, 1.0)
    assert np.allclose(dr.com_shift_m, 0.0)
    assert np.allclose(dr.motor_scales, 1.0)
    assert np.allclose(dr.battery_sag, 1.0)
    assert np.allclose(dr.pitch_bias_rad, 0.0)
    assert np.all(dr.action_delay_steps == 0)

    # Deadband residual zeroes PWM below per-env threshold
    dr.sample_reset(curriculum_scale=1.0)
    dr.deadband_residual_pwm[:] = 3.0
    pwm_in = np.full(64, 2.5, dtype=np.float32)
    pwm_in[0] = 5.0
    pwm_out = dr.apply_deadband_residual(pwm_in)
    assert pwm_out[0] == 5.0
    assert np.all(pwm_out[1:] == 0.0)

    # Sensor noise + bias shifts readings
    noisy_p, noisy_g = dr.apply_sensor_noise(
        np.zeros(64, dtype=np.float32),
        np.zeros(64, dtype=np.float32),
        curriculum_scale=1.0,
    )
    assert np.std(noisy_p) > 0.0
    assert np.std(noisy_g) > 0.0

    # Push schedule triggers at next_push_step
    dr.next_push_step[:] = 100
    mask, dv = dr.sample_push_velocity(np.full(64, 100, dtype=np.int64), curriculum_scale=1.0)
    assert np.all(mask)
    assert dv.shape == (64, 2)
    assert np.all(dr.next_push_step > 100)


def test_train_and_eval_modules_importable() -> None:
    assert callable(train_ppo.main)
    assert callable(train_ppo.build_rsl_rl_vec_env)
    assert train_ppo.resolve_default_num_envs() > 0
    assert callable(eval_policy.main)
