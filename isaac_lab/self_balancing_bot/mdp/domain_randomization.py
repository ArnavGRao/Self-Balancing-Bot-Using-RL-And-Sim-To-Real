"""Domain randomization, curriculum schedule, and action delay buffer for sim-to-real transfer."""

from __future__ import annotations

import math
from dataclasses import dataclass
import sys
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DomainRandomizationCfg:
    """Unloaded robot domain randomization bounds (no top payload)."""

    mass_scale_range: tuple[float, float] = (0.90, 1.10)
    com_shift_m_range: tuple[float, float] = (-0.008, 0.008)
    motor_torque_scale_range: tuple[float, float] = (0.72, 1.22)
    joint_friction_range: tuple[float, float] = (0.005, 0.025)
    joint_damping_range: tuple[float, float] = (0.002, 0.010)
    deadband_residual_pwm_range: tuple[float, float] = (0.0, 10.0)
    static_friction_range: tuple[float, float] = (0.4, 1.2)
    dynamic_friction_range: tuple[float, float] = (0.3, 1.0)
    pitch_noise_std_rad: float = math.radians(0.5)
    gyro_noise_std_rad_s: float = math.radians(2.0)
    pitch_bias_range_rad: tuple[float, float] = (-math.radians(5.0), math.radians(5.0))
    action_delay_steps_range: tuple[int, int] = (1, 2)
    battery_sag_range: tuple[float, float] = (0.85, 1.00)
    push_interval_steps: tuple[int, int] = (150, 350)
    push_vel_xy_range: tuple[float, float] = (-0.35, 0.35)
    init_pitch_range_rad: tuple[float, float] = (-math.radians(8.0), math.radians(8.0))


@dataclass(frozen=True)
class CurriculumSchedule:
    """Linear ramp from light randomization to full randomization across training."""

    start_scale: float = 0.25
    end_scale: float = 1.0
    ramp_start_frac: float = 0.15
    ramp_end_frac: float = 0.70

    def scale(self, progress: float) -> float:
        p = float(min(max(progress, 0.0), 1.0))
        if p <= self.ramp_start_frac:
            return float(self.start_scale)
        if p >= self.ramp_end_frac:
            return float(self.end_scale)
        alpha = (p - self.ramp_start_frac) / (self.ramp_end_frac - self.ramp_start_frac)
        return float(self.start_scale + alpha * (self.end_scale - self.start_scale))


def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(value, torch_mod.Tensor)


class ActionDelayBuffer:
    """FIFO action delay buffer supporting per-env 0..max_delay_steps delay (10-20 ms at 100 Hz)."""

    def __init__(
        self,
        num_envs: int,
        max_delay_steps: int = 3,
        device: str | None = None,
    ) -> None:
        if num_envs <= 0 or max_delay_steps < 0:
            raise ValueError("num_envs must be > 0 and max_delay_steps >= 0")
        self.num_envs = int(num_envs)
        self.max_delay_steps = int(max_delay_steps)
        self.device = device
        self._history: Any = None

    def _init_state(self, use_torch: bool, like: Any = None) -> None:
        shape = (self.num_envs, self.max_delay_steps + 1)
        if use_torch:
            import torch

            dev = like.device if like is not None else (self.device or "cpu")
            dtype = like.dtype if like is not None else torch.float32
            self._history = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            self._history = np.zeros(shape, dtype=np.float32)

    def reset(self, env_ids: Any = None) -> None:
        if self._history is None:
            self._init_state(use_torch=self.device is not None)
            return
        if env_ids is None:
            if _is_torch_tensor(self._history):
                self._history.zero_()
            else:
                self._history.fill(0.0)
        else:
            self._history[env_ids] = 0.0

    def step(self, action: Any, delay_steps: Any) -> Any:
        """Push newest action and gather per-env delayed action (0 = newest, k = k steps old)."""
        use_torch = _is_torch_tensor(action)
        if self._history is None:
            self._init_state(use_torch=use_torch, like=action if use_torch else None)

        if use_torch:
            import torch

            a = action.reshape(self.num_envs)
            if self.max_delay_steps > 0:
                self._history[:, :-1] = self._history[:, 1:].clone()
            self._history[:, -1] = a
            idx = torch.clamp(delay_steps.reshape(self.num_envs).long(), 0, self.max_delay_steps)
            col = self.max_delay_steps - idx
            env_ar = torch.arange(self.num_envs, device=self._history.device)
            return self._history[env_ar, col]

        a_np = np.asarray(action, dtype=np.float32).reshape(self.num_envs)
        if self.max_delay_steps > 0:
            self._history[:, :-1] = self._history[:, 1:]
        self._history[:, -1] = a_np
        idx = np.clip(np.asarray(delay_steps, dtype=np.int64).reshape(self.num_envs), 0, self.max_delay_steps)
        col = self.max_delay_steps - idx
        return self._history[np.arange(self.num_envs), col].astype(np.float32)


class DomainRandomizer:
    """Samples per-episode physics/motor/sensor randomizations and runtime noise/pushes."""

    def __init__(
        self,
        num_envs: int,
        cfg: DomainRandomizationCfg = DomainRandomizationCfg(),
        device: str | None = None,
        seed: int = 42,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = device
        self._use_torch = device is not None
        self._rng = np.random.default_rng(seed)

        if self._use_torch:
            import torch

            self.mass_scale = torch.ones(num_envs, dtype=torch.float32, device=device)
            self.com_shift_m = torch.zeros(num_envs, 3, dtype=torch.float32, device=device)
            self.motor_scales = torch.ones(num_envs, 2, dtype=torch.float32, device=device)
            self.battery_sag = torch.ones(num_envs, dtype=torch.float32, device=device)
            self.effective_motor_scales = torch.ones(num_envs, 2, dtype=torch.float32, device=device)
            self.joint_friction = torch.zeros(num_envs, 2, dtype=torch.float32, device=device)
            self.joint_damping = torch.zeros(num_envs, 2, dtype=torch.float32, device=device)
            self.deadband_residual_pwm = torch.zeros(num_envs, dtype=torch.float32, device=device)
            self.floor_static_friction = torch.full((num_envs,), 0.8, dtype=torch.float32, device=device)
            self.floor_dynamic_friction = torch.full((num_envs,), 0.6, dtype=torch.float32, device=device)
            self.pitch_bias_rad = torch.zeros(num_envs, dtype=torch.float32, device=device)
            self.init_pitch_rad = torch.zeros(num_envs, dtype=torch.float32, device=device)
            self.action_delay_steps = torch.ones(num_envs, dtype=torch.int64, device=device)
            self.next_push_step = torch.full((num_envs,), 200, dtype=torch.int64, device=device)
        else:
            self.mass_scale = np.ones(num_envs, dtype=np.float32)
            self.com_shift_m = np.zeros((num_envs, 3), dtype=np.float32)
            self.motor_scales = np.ones((num_envs, 2), dtype=np.float32)
            self.battery_sag = np.ones(num_envs, dtype=np.float32)
            self.effective_motor_scales = np.ones((num_envs, 2), dtype=np.float32)
            self.joint_friction = np.zeros((num_envs, 2), dtype=np.float32)
            self.joint_damping = np.zeros((num_envs, 2), dtype=np.float32)
            self.deadband_residual_pwm = np.zeros(num_envs, dtype=np.float32)
            self.floor_static_friction = np.full(num_envs, 0.8, dtype=np.float32)
            self.floor_dynamic_friction = np.full(num_envs, 0.6, dtype=np.float32)
            self.pitch_bias_rad = np.zeros(num_envs, dtype=np.float32)
            self.init_pitch_rad = np.zeros(num_envs, dtype=np.float32)
            self.action_delay_steps = np.ones(num_envs, dtype=np.int64)
            self.next_push_step = np.full(num_envs, 200, dtype=np.int64)

    def _uniform(self, shape: tuple[int, ...], low: float, high: float) -> Any:
        if self._use_torch:
            import torch

            return low + (high - low) * torch.rand(shape, dtype=torch.float32, device=self.device)
        return self._rng.uniform(low, high, size=shape).astype(np.float32)

    def _randint(self, shape: tuple[int, ...], low: int, high_inclusive: int) -> Any:
        if self._use_torch:
            import torch

            return torch.randint(low, high_inclusive + 1, shape, dtype=torch.int64, device=self.device)
        return self._rng.integers(low, high_inclusive + 1, size=shape, dtype=np.int64)

    @staticmethod
    def _scale_around(val: Any, nominal: float, curriculum_scale: float) -> Any:
        return nominal + curriculum_scale * (val - nominal)

    def sample_reset(self, env_ids: Any = None, curriculum_scale: float = 1.0) -> None:
        """Resample episode-level domain randomizations for ``env_ids``."""
        if env_ids is None:
            if self._use_torch:
                import torch

                env_ids = torch.arange(self.num_envs, device=self.device)
            else:
                env_ids = np.arange(self.num_envs)

        n = len(env_ids)
        if n == 0:
            return
        s = float(max(0.0, curriculum_scale))

        mass = self._scale_around(self._uniform((n,), *self.cfg.mass_scale_range), 1.0, s)
        com = self._scale_around(self._uniform((n, 3), *self.cfg.com_shift_m_range), 0.0, s)
        motors = self._scale_around(self._uniform((n, 2), *self.cfg.motor_torque_scale_range), 1.0, s)
        sag = self._scale_around(self._uniform((n,), *self.cfg.battery_sag_range), 1.0, s)
        j_fric = self._scale_around(self._uniform((n, 2), *self.cfg.joint_friction_range), 0.0, s)
        j_damp = self._scale_around(self._uniform((n, 2), *self.cfg.joint_damping_range), 0.0, s)
        deadband = self._scale_around(self._uniform((n,), *self.cfg.deadband_residual_pwm_range), 0.0, s)
        sf = self._scale_around(self._uniform((n,), *self.cfg.static_friction_range), 0.8, s)
        df = self._scale_around(self._uniform((n,), *self.cfg.dynamic_friction_range), 0.6, s)
        bias = self._scale_around(self._uniform((n,), *self.cfg.pitch_bias_range_rad), 0.0, s)
        init_p = self._scale_around(self._uniform((n,), *self.cfg.init_pitch_range_rad), 0.0, s)
        raw_delay = self._randint((n,), *self.cfg.action_delay_steps_range)
        push_step = self._randint((n,), *self.cfg.push_interval_steps)

        if self._use_torch:
            import torch

            mass = torch.clamp(mass, min=0.5)
            motors = torch.clamp(motors, min=0.4)
            sag = torch.clamp(sag, min=0.5, max=1.05)
            j_fric = torch.clamp(j_fric, min=0.0)
            j_damp = torch.clamp(j_damp, min=0.0)
            deadband = torch.clamp(deadband, min=0.0)
            sf = torch.clamp(sf, min=0.1)
            df = torch.clamp(df, min=0.1)
            if s < 0.25:
                delay = torch.zeros_like(raw_delay)
            else:
                delay = torch.clamp(torch.round(raw_delay.float() * s).long(), 0, 3)

            self.mass_scale[env_ids] = mass
            self.com_shift_m[env_ids] = com
            self.motor_scales[env_ids] = motors
            self.battery_sag[env_ids] = sag
            self.effective_motor_scales[env_ids] = motors * sag.unsqueeze(-1)
            self.joint_friction[env_ids] = j_fric
            self.joint_damping[env_ids] = j_damp
            self.deadband_residual_pwm[env_ids] = deadband
            self.floor_static_friction[env_ids] = sf
            self.floor_dynamic_friction[env_ids] = torch.minimum(df, sf)
            self.pitch_bias_rad[env_ids] = bias
            self.init_pitch_rad[env_ids] = init_p
            self.action_delay_steps[env_ids] = delay
            self.next_push_step[env_ids] = push_step
            return

        mass = np.clip(mass, 0.5, None)
        motors = np.clip(motors, 0.4, None)
        sag = np.clip(sag, 0.5, 1.05)
        j_fric = np.clip(j_fric, 0.0, None)
        j_damp = np.clip(j_damp, 0.0, None)
        deadband = np.clip(deadband, 0.0, None)
        sf = np.clip(sf, 0.1, None)
        df = np.clip(df, 0.1, None)
        if s < 0.25:
            delay = np.zeros_like(raw_delay)
        else:
            delay = np.clip(np.rint(raw_delay * s).astype(np.int64), 0, 3)

        self.mass_scale[env_ids] = mass
        self.com_shift_m[env_ids] = com
        self.motor_scales[env_ids] = motors
        self.battery_sag[env_ids] = sag
        self.effective_motor_scales[env_ids] = motors * sag[:, None]
        self.joint_friction[env_ids] = j_fric
        self.joint_damping[env_ids] = j_damp
        self.deadband_residual_pwm[env_ids] = deadband
        self.floor_static_friction[env_ids] = sf
        self.floor_dynamic_friction[env_ids] = np.minimum(df, sf)
        self.pitch_bias_rad[env_ids] = bias
        self.init_pitch_rad[env_ids] = init_p
        self.action_delay_steps[env_ids] = delay
        self.next_push_step[env_ids] = push_step

    def apply_sensor_noise(
        self,
        true_pitch_rad: Any,
        true_pitch_vel_rad_s: Any,
        curriculum_scale: float = 1.0,
    ) -> tuple[Any, Any]:
        """Add mounting pitch bias and vibration Gaussian noise to IMU signals."""
        s = float(max(0.0, curriculum_scale))
        if _is_torch_tensor(true_pitch_rad):
            import torch

            p_noise = torch.randn_like(true_pitch_rad) * (self.cfg.pitch_noise_std_rad * s)
            g_noise = torch.randn_like(true_pitch_vel_rad_s) * (self.cfg.gyro_noise_std_rad_s * s)
            return true_pitch_rad + self.pitch_bias_rad + p_noise, true_pitch_vel_rad_s + g_noise

        p = np.asarray(true_pitch_rad, dtype=np.float32)
        g = np.asarray(true_pitch_vel_rad_s, dtype=np.float32)
        p_noise = self._rng.normal(0.0, self.cfg.pitch_noise_std_rad * s, size=p.shape).astype(np.float32)
        g_noise = self._rng.normal(0.0, self.cfg.gyro_noise_std_rad_s * s, size=g.shape).astype(np.float32)
        return p + self.pitch_bias_rad + p_noise, g + g_noise

    def apply_deadband_residual(self, pwm: Any) -> Any:
        """Zero out tiny PWM commands below the randomized per-episode stiction threshold."""
        if _is_torch_tensor(pwm):
            import torch

            return torch.where(
                torch.abs(pwm) < self.deadband_residual_pwm,
                torch.zeros_like(pwm),
                pwm,
            )
        p = np.asarray(pwm, dtype=np.float32)
        return np.where(np.abs(p) < self.deadband_residual_pwm, 0.0, p).astype(np.float32)

    def sample_push_velocity(
        self, episode_length_buf: Any, curriculum_scale: float = 1.0
    ) -> tuple[Any, Any]:
        """Return ``(push_mask, delta_vel_xy)`` for environments hitting their scheduled push step."""
        s = float(max(0.0, curriculum_scale))
        if _is_torch_tensor(episode_length_buf):
            import torch

            ep = episode_length_buf.reshape(self.num_envs)
            mask = (ep > 0) & (ep >= self.next_push_step) & (s > 0.0)
            dv = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=ep.device)
            if torch.any(mask):
                n_push = int(mask.sum().item())
                low, high = self.cfg.push_vel_xy_range
                dv[mask] = self._uniform((n_push, 2), low * s, high * s)
                self.next_push_step[mask] = ep[mask] + self._randint(
                    (n_push,), *self.cfg.push_interval_steps
                )
            return mask, dv

        ep_np = np.asarray(episode_length_buf, dtype=np.int64).reshape(self.num_envs)
        mask = (ep_np > 0) & (ep_np >= self.next_push_step) & (s > 0.0)
        dv = np.zeros((self.num_envs, 2), dtype=np.float32)
        if np.any(mask):
            n_push = int(np.sum(mask))
            low, high = self.cfg.push_vel_xy_range
            dv[mask] = self._uniform((n_push, 2), low * s, high * s)
            self.next_push_step[mask] = ep_np[mask] + self._randint(
                (n_push,), *self.cfg.push_interval_steps
            )
        return mask, dv
