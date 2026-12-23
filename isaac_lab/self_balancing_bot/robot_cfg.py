"""Simulation timing, physical constants, and Isaac Lab ArticulationCfg for the unloaded robot."""

from __future__ import annotations

import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF_PATH = PROJECT_ROOT / "assets" / "urdf" / "self_balancing_bot.urdf"
DEFAULT_USD_PATH = PROJECT_ROOT / "assets" / "usd" / "self_balancing_bot" / "self_balancing_bot.usda"

# Timing matched to the ESP32 100 Hz (10 ms) inner balance loop
CONTROL_FREQ_HZ: float = 100.0
CONTROL_DT: float = 1.0 / CONTROL_FREQ_HZ  # 0.01 s (10 ms)
SIM_DT: float = 0.002  # 500 Hz physics integration step
DECIMATION: int = 5  # SIM_DT * DECIMATION == CONTROL_DT

# ESP32 L298N PWM limits, slew-rate limiter, and hardware safety thresholds
PWM_MAX: float = 255.0
PWM_CAP: float = 140.0
PWM_SLEW_PER_STEP: float = 20.0  # max PWM change per 10 ms control step
EFFORT_ZERO_ZONE: float = 1.0  # deadzone near 0 PWM to prevent stiction chatter
TIP_OVER_ANGLE_DEG: float = 45.0
TIP_OVER_ANGLE_RAD: float = math.radians(TIP_OVER_ANGLE_DEG)

# Sensors and Colab L4 default batch size
ENCODER_SLOTS: int = 20
COMP_FILTER_ALPHA: float = 0.98
DEFAULT_NUM_ENVS: int = 1536

# Verified unloaded URDF parameters (no top payload)
UNLOADED_MASS_KG: float = 0.500
WHEEL_RADIUS_M: float = 0.0325
WHEEL_WIDTH_M: float = 0.026
IMU_OFFSET_IN_CHASSIS: tuple[float, float, float] = (0.014, 0.093, 0.012)

LEFT_WHEEL_JOINT: str = "l_Left_Motor001__to__l_Left_Wheel001"
RIGHT_WHEEL_JOINT: str = "l_Right_Motor001__to__l_Right_Wheel001"
WHEEL_JOINTS: tuple[str, str] = (LEFT_WHEEL_JOINT, RIGHT_WHEEL_JOINT)

# In l_Chassis001 frame (+X left, +Y forward, +Z up), left wheel axis is -X and
# right wheel axis is +X due to the pi roll on the left wheel joint.
# Applying (+1.0, -1.0) drives both wheels toward +Y for positive shared command.
WHEEL_DRIVE_SIGNS: tuple[float, float] = (1.0, -1.0)

# Calibrated BO geared motor torque ceiling at full 255 PWM (Phase 4 SysID on session_012: pitch-fit 0.194 Nm, L/R avg 0.183 Nm)
NOMINAL_FULL_SCALE_TORQUE_NM: float = 0.19
NOMINAL_MAX_WHEEL_VEL_RAD_S: float = 30.0


def build_robot_articulation_cfg(usd_path: str | Path | None = None):
    """Build the Isaac Lab ArticulationCfg lazily so non-Isaac tools can import constants."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    resolved_usd = str(Path(usd_path) if usd_path is not None else DEFAULT_USD_PATH)

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=resolved_usd,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=20.0,
                max_angular_velocity=100.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.122),
            joint_pos={
                LEFT_WHEEL_JOINT: 0.0,
                RIGHT_WHEEL_JOINT: 0.0,
            },
            joint_vel={
                LEFT_WHEEL_JOINT: 0.0,
                RIGHT_WHEEL_JOINT: 0.0,
            },
        ),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[LEFT_WHEEL_JOINT, RIGHT_WHEEL_JOINT],
                effort_limit_sim=NOMINAL_FULL_SCALE_TORQUE_NM,
                velocity_limit_sim=NOMINAL_MAX_WHEEL_VEL_RAD_S,
                stiffness=0.0,
                damping=0.0,
            ),
        },
    )
