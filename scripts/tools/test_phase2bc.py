"""Tests for Phase 2B (C++ export + 4-decimal parity) and Phase 2C (IMU, motors, 100 Hz loop)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.gazebo_rl_controller import NumpyActorPolicy  # noqa: E402
from scripts.tools.export_policy_header import (  # noqa: E402
    export_policy_header,
    load_policy_arrays,
)

HW_DIR = PROJECT_ROOT / "hardware_connection"
DEFAULT_NPZ = PROJECT_ROOT / "checkpoints" / "v3_ppo_calibrated" / "actor_weights.npz"


def test_export_policy_header_and_weights_structure(tmp_path: Path) -> None:
    assert DEFAULT_NPZ.is_file(), f"Missing trained policy bundle: {DEFAULT_NPZ}"
    out_h = tmp_path / "policy_weights.h"
    export_policy_header(DEFAULT_NPZ, out_h)
    rendered = out_h.read_text(encoding="utf-8")

    for snippet in (
        "POLICY_STEP_OBS_DIM = 5",
        "POLICY_HISTORY_LEN = 5",
        "POLICY_OBS_DIM = 25",
        "POLICY_H0_DIM = 64",
        "POLICY_H1_DIM = 32",
        "POLICY_ACT_DIM = 1",
        "POLICY_ACTIVATION_ELU = 1",
        "POLICY_OBS_MEAN[POLICY_OBS_DIM]",
        "POLICY_W0[POLICY_H0_DIM][POLICY_OBS_DIM]",
        "POLICY_W2[POLICY_ACT_DIM][POLICY_H1_DIM]",
    ):
        assert snippet in rendered

    committed_h = (HW_DIR / "policy_weights.h").read_text(encoding="utf-8")
    assert "POLICY_OBS_DIM = 25" in committed_h
    arrays = load_policy_arrays(DEFAULT_NPZ)
    assert arrays["weights_0"].shape == (64, 25)


def test_cpp_forward_pass_matches_numpy_4_decimals(tmp_path: Path) -> None:
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ is required to verify C++ policy forward-pass parity"

    policy = NumpyActorPolicy(DEFAULT_NPZ)
    assert policy.obs_dim == 25

    rng = np.random.default_rng(2026)
    test_obs = np.vstack(
        [
            np.zeros((1, 25), dtype=np.float32),
            np.tile(np.array([0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), 5)[None, :],
            np.tile(np.array([-0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), 5)[None, :],
            np.tile(np.array([0.0, 0.5, -2.0, 0.2, -0.3], dtype=np.float32), 5)[None, :],
            rng.normal(0.0, 1.5, size=(28, 25)).astype(np.float32),
        ]
    )

    cpp_src = tmp_path / "parity_check.cpp"
    cpp_exe = tmp_path / "parity_check"
    rows_c = ",\n".join(
        "  {" + ", ".join(f"{float(v):.8e}f" for v in row) + "}" for row in test_obs
    )
    cpp_src.write_text(
        f"""
#include <cstdio>
#include <cmath>
#include "policy_net.h"

int main() {{
  PolicyObsHistory hist;
  hist.reset();
  const float s1[POLICY_STEP_OBS_DIM] = {{1.f, 2.f, 3.f, 4.f, 5.f}};
  const float s2[POLICY_STEP_OBS_DIM] = {{6.f, 7.f, 8.f, 9.f, 10.f}};
  hist.push(s1);
  hist.push(s2);
  // Oldest 3 slots zero, second-to-last is s1, last is s2
  if (fabsf(hist.data()[0]) > 1e-6f ||
      fabsf(hist.data()[15] - 1.f) > 1e-6f ||
      fabsf(hist.data()[24] - 10.f) > 1e-6f) {{
    std::fprintf(stderr, "PolicyObsHistory FIFO check failed\\n");
    return 2;
  }}

  const float inputs[{len(test_obs)}][POLICY_OBS_DIM] = {{
{rows_c}
  }};
  for (int i = 0; i < {len(test_obs)}; ++i) {{
    std::printf("%.9g\\n", policy_forward(inputs[i]));
  }}
  return 0;
}}
""",
        encoding="utf-8",
    )

    comp = subprocess.run(
        [gxx, "-std=c++17", "-O2", "-I", str(HW_DIR), str(cpp_src), "-o", str(cpp_exe), "-lm"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"

    run = subprocess.run([str(cpp_exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C++ parity binary failed:\n{run.stderr}"

    cpp_outputs = np.array([float(line) for line in run.stdout.strip().splitlines()], dtype=np.float64)
    np_outputs = np.array([policy(row) for row in test_obs], dtype=np.float64)
    max_diff = float(np.max(np.abs(cpp_outputs - np_outputs)))
    assert len(cpp_outputs) == len(test_obs)
    assert max_diff < 1e-5, f"C++ vs NumPy max diff {max_diff:.2e} exceeds 4-decimal parity!"


def test_phase2c_drivers_and_safety_layers_complete() -> None:
    imu_text = (HW_DIR / "imu.h").read_text(encoding="utf-8")
    for fn in ("initMPU", "readSensors", "sampleGyro", "trackGyroBias", "i2cLost"):
        assert fn in imu_text
    assert "0x3B" in imu_text and "0x1A" in imu_text

    motors_text = (HW_DIR / "motors.h").read_text(encoding="utf-8")
    for fn in (
        "ledcAttachChannel",
        "isrEncoderL",
        "isrEncoderR",
        "checkStall",
        "driveFromRLAction",
        "rampWheelDeadbandEnc",
    ):
        assert fn in motors_text
    assert "inline void IRAM_ATTR" not in motors_text
    assert "static void IRAM_ATTR isrEncoderL" in motors_text
    assert "static void IRAM_ATTR isrEncoderR" in motors_text
    assert "ENC_DEBOUNCE_US" in motors_text
    assert "last_enc_us" in motors_text
    assert "STICTION_SPEED_THRESH_RAD_S" in motors_text
    assert "stiction_hold" in motors_text

    ino_text = (HW_DIR / "hardware_connection.ino").read_text(encoding="utf-8")
    for item in (
        "EVENT:TRIP:I2C_LOSS",
        "EVENT:TRIP:TIPOVER",
        "EVENT:TRIP:STALL",
        "policy_forward(obs_history.data())",
        "driveFromRLAction(",
        "action_sign * avg_wheel_speed_rad_s",
        "driveFromRLAction(action_sign * raw_action",
        "prev_rl_action = raw_action;",
        "obs_history.push(",
        "emitLogRow(",
        "CAL_GYRO",
        "CAL_DB:",
        "TEST_DB:",
    ):
        assert item in ino_text
    assert "last_rl_action = action_sign * policy_forward" not in ino_text
