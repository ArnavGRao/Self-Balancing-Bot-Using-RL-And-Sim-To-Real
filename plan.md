# Solo Sim-to-Real RL Self-Balancing Robot Plan

Workflow: Train v1 in Isaac Lab -> Deploy via hardware_connection/ -> Log at 100 Hz -> World Calibration (SysID) -> Retrain v2 & Iterate

## Phase 1: Simulation Setup & Train v1 Policy (Isaac Lab + Colab via MCP)
Import the unloaded robot into Isaac Lab, connect Colab via MCP, build the Asymmetric Actor-Critic network, and train v1 with domain randomization.

### Sub-Phase 1A: 3D Robot Model & Physics Setup
- [x] Export the unloaded 3D CAD robot assembly to URDF (Unified Robot Description Format, an XML file describing parts, weights, and joints) and import it into Isaac Lab as USD (Universal Scene Description, Isaac Lab's 3D physics format).
- [x] Verify unloaded chassis mass, wheel radius, and Center of Mass (CoM) (the robot's exact balance point) against the physical build.
- [x] Set the simulation control step to 100 Hz (one step every 10 ms) to match the ESP32 balance loop.

### Sub-Phase 1B: Colab & MCP Server Training Pipeline
- [x] Connect the MCP server (Model Context Protocol, a bridge that lets AI tools send commands to external software) to Google Colab to launch training scripts, monitor GPU memory, and pull logs remotely. *(Note: manually select/start the Colab **L4 GPU** runtime—or fallback **T4 GPU**—before running `colab-mcp` cells, as Colab defaults to CPU.)*
- [x] Install Isaac Lab and RSL-RL (a fast PPO training library built for Isaac Lab) in the Colab workspace and save checkpoints to Google Drive so disconnects do not erase progress. *(Persisted under `MyDrive/Projects/self_balancing_bot_rl/`.)*

### Sub-Phase 1C: Asymmetric Actor-Critic Network & Reward Design
- [x] Configure PPO (Proximal Policy Optimization, a stable trial-and-error RL algorithm) with an Asymmetric Actor-Critic (two networks where the coach sees extra simulator data): a tiny [64, 32] Actor MLP (Multi-Layer Perceptron, a simple layered neural network using ELU or Tanh activations) for the ESP32, and a larger [128, 128] Critic MLP (simulation only) that sees noiseless state, exact friction, and motor scaling.
- [x] Define Actor observations to match real sensors: pitch angle (98/2 complementary filter), pitch gyro rate, signed average wheel speed (from dual 20-slot LM393 optical encoders), and previous action (optionally stacked over 3–5 steps).
- [x] Set 1 continuous action (-1.0 to 1.0) for shared wheel drive, mirrored through the firmware's PWM cap (140/255), slew-rate limiter (a cap on how fast motor power can change: 20 PWM units per 10 ms), and 45° tip-over cutoff.
- [x] Shape rewards: positive score for staying near 0° pitch, small penalties for wheel speed and jerky action changes (to prevent stiction—static friction—jitter), and a large penalty on 45° tip-over.

### Sub-Phase 1D: Domain Randomization (Unloaded) & v1 Training
- [x] Add domain randomization (no payload): chassis mass (±10%) and CoM shift (±5–10 mm), left/right motor torque asymmetry (±15–20%) and gear friction, residual stiction/deadband (minimum voltage needed to start a sticky motor) jitter around zero effort, floor friction, IMU noise + ±1–2° mounting pitch bias, 10–20 ms action delay, battery voltage sag (up to 15% torque drop), and random horizontal pushes.
- [x] Train the v1 policy across 1,024–2,048 parallel virtual robots on Colab using a light-to-heavy randomization curriculum, then stress-test in simulation before export. *(Trained 400 iters across 1,536 envs on Colab L4 in 06:38 and verified zero-shot balancing in 3D Gazebo Harmonic; Isaac Lab `eval_policy.py --dr_scale 1.25` can also be run on Colab L4 against Drive `model_final.pt`.)*

## Phase 2: Create hardware_connection Folder & Deploy v1 to ESP32
Create the modular hardware_connection/ subfolder, export v1 weights to C++, wire drivers and safety layers, and run a lifted dry run.

### Sub-Phase 2A: Create the Modular hardware_connection/ Folder
- [x] Inside the full project folder, create a new subfolder named hardware_connection/.
- [x] Organize the firmware as one main .ino file (hardware_connection.ino, matching the folder name so the Arduino IDE compiles cleanly) plus four .h header files (policy_weights.h, policy_net.h, imu.h, motors.h) and the PC logging script (rl_logger.py).

### Sub-Phase 2B: Export v1 Weights & Verify C++ Math
- [x] Export trained PyTorch Actor weight matrices, bias vectors, and observation normalization stats (mean/std) directly into hardware_connection/policy_weights.h as plain float arrays.
- [x] Implement the lightweight C++ forward-pass function in hardware_connection/policy_net.h and verify its outputs match PyTorch to at least 4 decimal places on sample inputs.

### Sub-Phase 2C: Modular Hardware Drivers & Safety Layers
- [x] Place MPU6050 I2C reading (400 kHz, 44 Hz DLPF), gyro bias calibration, and the 98/2 complementary filter in hardware_connection/imu.h.
- [x] Place L298N motor actuation, per-wheel start/run deadband mapping, 40 ms startup kick, slew-rate limiter (20 units / 10 ms), PWM cap (140/255), dual LM393 encoder ISRs, and 2-second stall check in hardware_connection/motors.h.
- [x] Add stiction/jitter protection in motors.h: keep a small zero-effort deadzone (EFFORT_ZERO_ZONE) and mirror the start/run deadband behavior so small RL outputs do not chatter back and forth across zero.
- [x] Wire the 100 Hz control loop, 45° tip-over cutoff, 10-read I2C loss cutoff, Bluetooth ARM/DISARM commands, and 100 Hz telemetry streaming in hardware_connection/hardware_connection.ino.

### Sub-Phase 2D: Flash & Dry-Run Verification
- [x] Flash hardware_connection/hardware_connection.ino to the ESP32 and run a lifted dry-run test: tilt the robot by hand to confirm wheels spin in the correct direction to catch a fall and safety cutoffs trigger properly.

## Phase 3: Real-World 100 Hz Logging & Motor Characterization
Build rl_logger.py, collect passive drop and motor deadband logs, and record tethered v1 balancing runs.

### Sub-Phase 3A: Build rl_logger.py for 100 Hz Capture
- [x] Write hardware_connection/rl_logger.py to connect to the ESP32 over Bluetooth SPP, send ARM/DISARM/LOG/CAL commands, and save timestamped 100 Hz CSV files plus JSON run metadata.
- [x] Verify no Bluetooth packet drops occur at 100 Hz (or switch to high-baud USB Serial logging if Bluetooth drops rows).

### Sub-Phase 3B: Passive & Actuator Bench Logs (for World Calibration)
- [x] Record passive free-fall / gentle drop logs (motors disarmed, starting from 10°–20° tilt) to measure real chassis inertia and CoM height. *(Logged `session_002` & `session_003`, 100.0 Hz, 0 drops.)*
- [x] Record step-response and deadband-ramp logs (both lifted and on the floor) to measure exact left/right starting PWM (stiction breakaway), running PWM, and wheel acceleration curves. *(Deadbands persisted in `rl_params.json`: L `94/24`, R `82/22`.)*

### Sub-Phase 3C: Tethered v1 Balancing Runs
- [x] Attach a loose safety string to the chassis and run the v1 RL policy on the floor while logging full 100 Hz telemetry (raw IMU, filtered pitch, RL observations, raw RL action, post-slew/post-deadband signed PWM, and per-step encoder deltas). *(Logged `session_007` post-`SIGN=-1` feedback fix: balanced full 6.00 s at 100.0 Hz, 0 drops, 0 trips.)*
- [x] Note specific real-world failure modes (e.g., high-frequency stiction jitter around upright, slow drift, delayed recovery, or sudden yaw spin). *(Observed ~3.3 Hz oscillation, -4.44° mean pitch offset, and L/R asymmetry causing -14.0 dps mean yaw.)*

## Phase 4: World Calibration (System Identification / SysID)
Use SysID (System Identification—measuring real robot behavior to tune a simulator) on your 100 Hz logs to calibrate Isaac Lab.

### Sub-Phase 4A: Clean & Align Real Logs
- [x] Load the 100 Hz CSV files from rl_logger.py, check actual sample step times (dt), and align sensor timestamps with applied motor commands.

### Sub-Phase 4B: Fit Chassis Physics (Passive Replay)
- [x] Replay passive free-fall logs in Isaac Lab and tune simulated CoM height, rotational inertia, and wheel rolling damping until simulated pitch curves closely match real pitch curves.

### Sub-Phase 4C: Fit Motor Stiction, Torque & Latency (Active Replay)
- [x] Feed recorded real PWM commands into the Isaac Lab model and tune left/right motor torque gain, static vs. kinetic friction (stiction breakaway jump), gear backlash, and action delay (10–20 ms) until simulated wheel speed and pitch response match the real robot.

### Sub-Phase 4D: Calibrate Sensor Noise & Jitter Model
- [x] Measure real accelerometer/gyro noise standard deviation and pitch bias from the logged runs, and update Isaac Lab's sensor noise and randomization bounds around these measured real-world values.

## Phase 5: Retrain v2 Policy & Iterate Sim-to-Real Loop
Retrain in the calibrated simulator, hot-swap policy_weights.h, and validate on the physical robot.

### Sub-Phase 5A: Retrain v2 in Calibrated Isaac Lab
- [x] Retrain the PPO Asymmetric Actor-Critic (or compare against SAC / FastTD3) on Colab via MCP using the calibrated World Model and tightened, realistic randomization ranges. *(Trained `v2_ppo_sysid`, 500 iters, 1,536 envs on Colab L4 in 07:15; full `1.0` curriculum, `ep_len=1415.6`, `action_rate=-0.0456`, `tip_over=0.0`.)*
- [x] If v1 showed stiction jitter near 0°, increase the action-smoothness penalty and ensure the simulated deadband/kick transition matches the calibrated motor model. *(Raised `action_rate_penalty_weight` to `-0.45` and `deadband_residual_pwm_range` to `(0.0, 10.0)`.)*

### Sub-Phase 5B: Hot-Swap policy_weights.h & Reflash
- [x] Overwrite only hardware_connection/policy_weights.h with the new v2 weights and reflash hardware_connection.ino—no changes needed to imu.h, motors.h, or policy_net.h. *(Hot-swapped & verified `< 1e-5` C++ vs. NumPy parity; ready to reflash for Phase 5C.)*

### Sub-Phase 5C: Evaluate v2 & Repeat Until Stable
- [x] Run tethered and untethered floor tests with rl_logger.py, compare pitch error, action smoothness, and uptime against v1, and repeat Phases 3–5 if any sim-to-real gap remains. *(Retrained `v3_ppo_calibrated` + added encoder-aware stiction hold in `motors.h`. Best runs: `session_017` `13.95 s` (`mean +0.43°`, `std 5.83°`, `sat 0.6%`) and `session_024` `12.25 s` with `TP=-3.648`, `L: 104/26`, `R: 88/20` (`mean -3.26°` = `+0.39°` from `TP`, `std 5.40°`, `|Δu|=0.177`, `pos=+0.06 m`, `yaw=+2.3 dps`, `sat 1.7%`). Both `session_017`/`024` ended only due to a hardware motor-power cutoff.)*

## Folder & File Layout (<project_root>/hardware_connection/)
```text
<project_root>/
└── hardware_connection/
    ├── hardware_connection.ino   # Main sketch: 100 Hz loop, safety cutoffs, BT, logging
    ├── policy_weights.h          # Exported PyTorch Actor weights, biases, mean/std
    ├── policy_net.h              # Lightweight C++ MLP forward-pass math
    ├── imu.h                     # MPU6050 400 kHz I2C, gyro bias, 98/2 filter
    ├── motors.h                  # L298N, deadbands, 40 ms kick, slew-rate, encoders, stall
    └── rl_logger.py              # PC Bluetooth/Serial 100 Hz CSV + JSON logger
```

| File | Exact Role | When It Gets Edited |
| --- | --- | --- |
| hardware_connection.ino | Loads headers via #include, runs the 100 Hz control loop, enforces tip-over and I2C cutoffs, handles Bluetooth commands, and streams 100 Hz telemetry. | Rarely (loop or command changes only) |
| policy_weights.h | Auto-generated C++ float arrays holding trained Actor weights, biases, and observation mean/std. | Overwritten on every retrain (v1 → v2) |
| policy_net.h | Runs the small MLP forward pass (normalization, matrix multiplications, and ELU/Tanh activations). | Only if network layer sizes change |
| imu.h | MPU6050 400 kHz I2C reads, 44 Hz DLPF setup, gyro bias calibration, and 98/2 complementary filter. | Rarely (sensor driver only) |
| motors.h | L298N driver, per-wheel start/run deadband mapping, 40 ms startup kick, zero-effort deadzone, slew-rate limiter, PWM cap, dual LM393 encoder ISRs, and stall check. | Rarely (actuator & safety layer) |
| rl_logger.py | PC script connecting over Bluetooth SPP (or USB Serial) to send commands and save 100 Hz CSV logs + JSON run metadata. | Only when adding new log columns or commands |

## 100 Hz Log Columns for World Calibration
| Column(s) | Why Isaac Lab Needs It |
| --- | --- |
| t_ms, dt_us | Verifies steady 100 Hz (10 ms) timing, catches dropped Bluetooth packets, and aligns timestamps for replay. |
| raw_ax, raw_ay, raw_az | Measures real accelerometer noise and chassis vibration while motors are spinning vs. still. |
| raw_gx, raw_gy, raw_gz | Measures raw gyroscope noise standard deviation and thermal bias drift. |
| pitch_deg, gyro_pitch_dps | Primary tilt and fall-rate curves used to fit CoM height, rotational inertia, and pitch bias. |
| gyro_yaw_dps | Detects left/right motor torque asymmetry and unintended spinning during straight balancing. |
| rl_action | Checks C++ vs. PyTorch output parity and measures action smoothness (jitter) near 0°. |
| eff_L, eff_R | Shows left/right motor effort after slew-rate limiting and zero-effort deadzone shaping. |
| signed_pwm_L, signed_pwm_R | Exact post-deadband PWM commands replayed into Isaac Lab to fit torque gain and action delay. |
| enc_delta_L, enc_delta_R | Per-step encoder pulse counts that pinpoint exact stiction breakaway delay and gear backlash ticks. |
| speed_L, speed_R | Filtered wheel velocities used to fit floor friction, wheel damping, and left/right motor mismatch. |
| armed, tripped (or batt_v_est) | Cleanly separates passive drop logs, active RL runs, safety cutoffs, and battery sag conditions. |

## Hardware Limits & Safety Thresholds
| Parameter | Threshold / Value | Purpose |
| --- | --- | --- |
| Control & Logging Loop | 100 Hz (10 ms) | Matches Isaac Lab control step timing to the ESP32 balance loop. |
| PWM Cap | 140 / 255 | Limits peak current draw to protect wiring and prevent battery voltage drops. |
| Slew-Rate Limit | 20 units / 10 ms | Caps how fast motor effort can change to prevent inrush spikes and ESP32 brownouts. |
| Startup Kick | 40 ms | Applies start deadband briefly on direction flips to break motor stiction. |
| Zero-Effort Deadzone | 1.0 | Prevents tiny RL outputs near zero from rapidly chattering motors back and forth. |
| Tip-Over Cutoff | 45° | Immediately kills motor outputs if tilt exceeds safe recovery range. |
| Encoder Stall Timeout | 2000 ms | Cuts motor power if driven above start deadband with zero encoder pulses. |
| I2C Sensor-Loss Cutoff | 10 consecutive fails | Safely disarms motors if the MPU6050 stops responding on the I2C bus. |