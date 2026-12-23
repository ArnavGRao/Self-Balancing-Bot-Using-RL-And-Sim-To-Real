"""Reward shaping for the unloaded self-balancing robot."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RewardWeightsCfg:
    """Reward term weights tuned to balance upright at the start position without jitter."""

    upright_weight: float = 2.0
    upright_sigma_rad: float = 0.25
    alive_weight: float = 0.5
    wheel_speed_penalty_weight: float = -0.02
    position_bonus_weight: float = 1.5
    position_sigma_m: float = 0.15
    position_penalty_weight: float = -1.0
    position_penalty_max_m: float = 1.0
    action_rate_penalty_weight: float = -0.45
    action_l2_penalty_weight: float = -0.01
    tip_over_penalty: float = -50.0


def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(value, torch_mod.Tensor)


def compute_rewards(
    true_pitch_rad: Any,
    wheel_speed_rad_s: Any,
    action: Any,
    prev_action: Any,
    tipped_over: Any,
    cfg: RewardWeightsCfg = RewardWeightsCfg(),
    pos_error_m: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Compute scalar rewards and per-term breakdown for one 100 Hz step."""
    if _is_torch_tensor(true_pitch_rad):
        import torch

        pitch = true_pitch_rad.reshape(-1)
        speed = wheel_speed_rad_s.reshape(-1)
        act = action.reshape(-1)
        prev_act = prev_action.reshape(-1)
        tipped = tipped_over.reshape(-1).to(dtype=pitch.dtype)

        upright = cfg.upright_weight * torch.exp(-0.5 * (pitch / cfg.upright_sigma_rad) ** 2)
        alive = cfg.alive_weight * (1.0 - tipped)
        wheel_speed = cfg.wheel_speed_penalty_weight * (speed**2)
        if pos_error_m is None:
            position = torch.zeros_like(pitch)
        else:
            pos_abs = torch.abs(pos_error_m.reshape(-1))
            pos_bonus = (
                cfg.position_bonus_weight
                * torch.exp(-0.5 * (pos_abs / cfg.position_sigma_m) ** 2)
                * (1.0 - tipped)
            )
            pos_pen = (
                cfg.position_penalty_weight
                * torch.clamp(pos_abs, max=cfg.position_penalty_max_m)
                * (1.0 - tipped)
            )
            position = pos_bonus + pos_pen
        action_rate = cfg.action_rate_penalty_weight * ((act - prev_act) ** 2)
        action_l2 = cfg.action_l2_penalty_weight * (act**2)
        tip_over = cfg.tip_over_penalty * tipped
    else:
        pitch = np.asarray(true_pitch_rad, dtype=np.float32).reshape(-1)
        speed = np.asarray(wheel_speed_rad_s, dtype=np.float32).reshape(-1)
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        prev_act = np.asarray(prev_action, dtype=np.float32).reshape(-1)
        tipped = np.asarray(tipped_over, dtype=np.float32).reshape(-1)

        upright = cfg.upright_weight * np.exp(-0.5 * (pitch / cfg.upright_sigma_rad) ** 2).astype(
            np.float32
        )
        alive = (cfg.alive_weight * (1.0 - tipped)).astype(np.float32)
        wheel_speed = (cfg.wheel_speed_penalty_weight * (speed**2)).astype(np.float32)
        if pos_error_m is None:
            position = np.zeros_like(pitch, dtype=np.float32)
        else:
            pos_abs = np.abs(np.asarray(pos_error_m, dtype=np.float32).reshape(-1))
            pos_bonus = (
                cfg.position_bonus_weight
                * np.exp(-0.5 * (pos_abs / cfg.position_sigma_m) ** 2)
                * (1.0 - tipped)
            )
            pos_pen = (
                cfg.position_penalty_weight
                * np.minimum(pos_abs, cfg.position_penalty_max_m)
                * (1.0 - tipped)
            )
            position = (pos_bonus + pos_pen).astype(np.float32)
        action_rate = (cfg.action_rate_penalty_weight * ((act - prev_act) ** 2)).astype(np.float32)
        action_l2 = (cfg.action_l2_penalty_weight * (act**2)).astype(np.float32)
        tip_over = (cfg.tip_over_penalty * tipped).astype(np.float32)

    total = upright + alive + wheel_speed + position + action_rate + action_l2 + tip_over
    terms = {
        "upright": upright,
        "alive": alive,
        "wheel_speed": wheel_speed,
        "position": position,
        "action_rate": action_rate,
        "action_l2": action_l2,
        "tip_over": tip_over,
    }
    return total, terms
