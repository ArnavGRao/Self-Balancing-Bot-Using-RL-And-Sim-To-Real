# Self-Balancing Bot — Sim-to-Real RL Simulation & ESP32 Deployment

This project trains a two-wheeled robot to balance itself in a computer simulator (**NVIDIA Isaac Lab**) and then moves that trained brain onto the real robot (**ESP32 + MPU6050 motion sensor + two LM393 wheel speed sensors + L298N motor driver**).

The workflow is a loop: train in simulation, test in a second simulator (**Gazebo Harmonic**), run on the real robot, record data at **100 times per second (100 Hz)**, tune the simulator to match the real robot, and train again.

---

## Demo Videos

### Simulation Demo (Gazebo Harmonic)

[![Simulation Demo (Gazebo Harmonic)](https://img.youtube.com/vi/5m1UxoNFHlM/hqdefault.jpg)](https://youtu.be/5m1UxoNFHlM)

*[Watch on YouTube](https://youtu.be/5m1UxoNFHlM)*

### Real Robot Demo (ESP32 + `v3_ppo_calibrated`)

[![Real Robot Demo (ESP32 + v3_ppo_calibrated)](https://img.youtube.com/vi/wW46FV93aY8/hqdefault.jpg)](https://youtu.be/wW46FV93aY8)

*[Watch on YouTube](https://youtu.be/wW46FV93aY8)*

---

## Robot Parts & Limits

| Setting | Value | Where It Is Set |
| :--- | :--- | :--- |
| **Weight (no extra load)** | `0.500 kg` | `isaac_lab/self_balancing_bot/robot_cfg.py` |
| **Wheel Radius / Width** | `0.0325 m` / `0.026 m` | `robot_cfg.py` |
| **Loop Speed** | `100 Hz` (runs every `10 ms`; physics updates `500` times/sec) | `robot_cfg.py`, `hardware_connection.ino` |
| **Motor Limits** | Power cap `140 / 255` (`140` = our allowed max power, `255` = full possible power; adjustable `60–230`), max change `20` power units per `10 ms`, ignore values under `1.0` | `robot_cfg.py`, `motors.h` |
| **Tip-Over Cutoff** | Cuts motors past `±45°` tilt | `robot_cfg.py`, `hardware_connection.ino` |
| **Extra Safety Cutoffs** | Stops if a wheel stalls for `2 s` or if the motion sensor fails `10` reads in a row | `motors.h`, `imu.h`, `hardware_connection.ino` |
| **Motion Sensor (IMU)** | MPU6050 at `400 kHz` I2C, `44 Hz` filter, `98/2` blend (98% gyro + 2% gravity) | `imu.h`, `observations.py` |
| **Wheel Speed Sensors** | Two LM393 optical encoders (`20` slots per turn, `2.5 ms` noise filter) | `motors.h` |
| **Measured Deadbands** (minimum power to start / keep spinning) | Left: `104` start / `26` keep spinning · Right: `88` start / `20` keep spinning *(varies with battery voltage / charge level)* | `rl_params.json` |

### ESP32 Pin Wiring (NodeMCU ESP-32S)

| Part | Signal | GPIO Pin |
| :--- | :--- | :--- |
| **Left Motor (L298N)** | `ENA` (speed), `IN1`, `IN2` | `25`, `26`, `27` |
| **Right Motor (L298N)** | `ENB` (speed), `IN3`, `IN4` | `14`, `32`, `33` |
| **Wheel Sensors (LM393)** | Left `D0`, Right `D0` | `34`, `35` |
| **Motion Sensor (MPU6050)** | `SDA`, `SCL` (`0x68`) | `21`, `22` |

---

## Sim-to-Real Workflow

```mermaid
flowchart TD
    subgraph S1["Step 1: Train in Simulation (v1)"]
        URDF["3D Robot Model<br/>(URDF file in assets/urdf/)"] --> USD["Isaac Lab Format<br/>(convert_urdf_to_usd.py)"]
        USD --> Env["100 Hz Virtual World<br/>(Isaac Lab + random conditions)"]
        Env --> Train["Train on Colab L4 GPU<br/>(1,536 virtual robots at once)"]
        Train --> NPZ["Save Trained Brain<br/>(actor_weights.npz)"]
        NPZ --> Gazebo["Second Simulator Check<br/>(Gazebo Harmonic + ROS 2)"]
    end

    subgraph S2["Step 2: Put It on the ESP32"]
        NPZ --> Header["Convert to C++ Array<br/>(policy_weights.h)"]
        Header --> Parity["Check C++ Matches Python<br/>(diff &lt; 0.00001)"]
        Parity --> ESP32["Flash ESP32 Firmware<br/>(hardware_connection.ino)"]
    end

    subgraph S3["Step 3: Test & Record Real Data"]
        ESP32 --> Bench["Drop &amp; Motor Start Tests<br/>(measure fall and wheel start power)"]
        ESP32 --> Tether["Tethered Floor Tests<br/>(safety string attached)"]
        Tether --> Stable{"Balances<br/>stably?"}
        Bench --> Logger["100 Hz Bluetooth Recorder<br/>(rl_logger.py → CSV + JSON)"]
        Stable -->|"No (still improving)"| Logger
    end

    subgraph S4["Step 4: Tune the Simulator (SysID)"]
        Logger --> SysID["sysid_calibrate.py<br/>(match fall, motor strength, delay, noise)"]
        SysID --> Calib["configs/sysid_calibration.json"]
    end

    Calib -.->|"Step 5: Update simulator<br/>&amp; retrain (v2 → v3)"| Env
    Stable -->|"Yes"| Final(["Final Model<br/>(v3_ppo_calibrated)"])
```

### Workflow (Explanation of the Above)

1. **Train in simulation (v1):** We load the 3D robot model into **Isaac Lab** and let `1,536` virtual copies practice balancing on a Google Colab GPU (headless mode). Random things like weight, floor grip, and small bumps change each round so the robot learns to stay upright under imperfect conditions. When it finishes, we test the saved brain in a second simulator (**Gazebo Harmonic**) locally to make sure it really balances.
2. **Put it on the ESP32:** We turn the trained brain into plain C++ numbers (`policy_weights.h`) and double-check that the C++ math gives the exact same answer as Python. Then we upload it to the ESP32 chip on the real robot.
3. **Test and record real data:** We run free-fall drop tests (motors off), wheel start tests, and floor balancing runs with a loose safety string attached. If the robot still needs improvement, the live sensor and motor readings recorded over Bluetooth (**100 times per second**) by `rl_logger.py` are used to improve the simulator.
4. **Tune the simulator (SysID):** `sysid_calibrate.py` reads those real recordings and measures how the physical robot actually falls, how strong each motor is, how much delay there is, and how noisy the sensors are.
5. **Retrain and repeat (`v2` → `v3`), then keep the final model:** We plug those real-world numbers back into Isaac Lab (shown by the dashed arrow) and train a better brain that matches the real robot more closely. Once the robot balances stably on the floor, we exit the loop and keep that brain as the **Final Model (`v3_ppo_calibrated`)**.

---

## How the AI Controller Works

The simulator (`isaac_lab/self_balancing_bot/`) copies the real ESP32 sensors and motor rules so the trained brain works on the real robot too:

- **Training Method**: Asymmetric Actor-Critic PPO (two neural networks trained by trial and error: a small **Actor** that goes on the robot, and a bigger **Critic** coach that only helps during training). Uses `rsl-rl-lib >= 5.0` and starts easy before making conditions harder (**curriculum**).
- **Actor Network (`[64, 32]`, ELU)**: Small brain that runs on the ESP32. It looks at the last **5 readings** (`5 × 5 = 25` numbers) using only real robot sensors:
  1. Tilt angle (`rad`, from the 98/2 blend of gyro and gravity)
  2. Tilt speed (`rad/s`, from the gyroscope)
  3. Average wheel speed (`rad/s`, positive or negative based on motor direction)
  4. Previous motor command (`-1` to `+1`)
  5. Estimated distance from the start point (`m`, kept inside `±3.0 m` on the ESP32)
- **Output (`1` number)**: One shared drive command from `-1.0` to `+1.0`, sent through the same power cap, rate limit, and tip-over cutoff as the ESP32.
- **Critic Network (`[128, 128]`, ELU)**: Simulation-only coach that sees `9` exact values (exact tilt, exact tilt speed, left/right wheel speed, turning speed, floor grip, and left/right motor strength).
- **Random Conditions in Simulation (`v3`)**: Changes slightly on every reset so the robot handles the real world:
  - Weight: `0.90–1.10×`
  - Balance point shift (CoM): `±8 mm`
  - Full-power motor torque (twisting strength): `0.22 N·m`
  - Motor strength variation: `0.78–1.20×`
  - Battery drain: `0.85–1.00×`
  - Joint friction (wheel rubbing resistance): `0.002–0.015`
  - Joint damping (speed-based wheel drag): `0.001–0.006`
  - Extra deadband (extra minimum power needed to start moving): `0–6` PWM
  - Static floor grip (before slipping): `0.4–1.2`
  - Sliding floor grip (while slipping): `0.3–1.0`
  - Tilt sensor noise: `0.5°`
  - Gyro sensor noise: `2.0 dps`
  - Mounting tilt offset: `±2.5°`
  - Command delay: `1–2` steps (`10–20 ms`)
  - Starting tilt: `±8°`
  - Random sideways bumps

### Final Reward Function (`v3`)

Every `10 ms` step, the robot gets a score made by adding these 8 simple parts together (higher is better):

| Part | Simple Formula | What It Encourages |
| :--- | :--- | :--- |
| **Stay Upright** | `+2.0 × exp(-0.5 × (tilt / 0.25)²)` | Gives up to `+2.0` when tilt is near `0°` (drops off smoothly as it leans). |
| **Stay Alive** | `+0.5` *(when not fallen)* | Rewards staying on its wheels every step. |
| **Stay Near Start (Bonus)** | `+1.5 × exp(-0.5 × (distance / 0.15)²)` *(when not fallen)* | Gives up to `+1.5` for staying within ~`15 cm` of the starting spot. |
| **Drift Penalty** | `-1.0 × min(distance, 1.0)` *(when not fallen)* | Gently pulls the robot back if it drifts away (capped at `-1.0`). |
| **Wheel Speed Penalty** | `-0.02 × (wheel_speed)²` | Discourages spinning the wheels super fast. |
| **Smoothness Penalty** | `-0.35 × (action - prev_action)²` | Discourages sudden jerky changes in motor power. |
| **Low Power Penalty** | `-0.01 × (action)²` | Slightly favors using less raw motor power. |
| **Fall Penalty** | `-50.0` *(only if tilt > `±45°`)* | Big penalty for tipping over. |

```text
total_reward =
    stay_upright
  + stay_alive
  + stay_near_start_bonus
  + drift_penalty
  + wheel_speed_penalty
  + smoothness_penalty
  + low_power_penalty
  + fall_penalty
```

---

## Everything We Built & Changed (Start to Finish)

### 1. Reward Function Changes (How We Scored the Robot)

Every version kept the same core scores: staying upright (`upright_weight = 2.0`, width `0.25 rad`), staying alive (`+0.5` per step), using less raw power (`-0.01 * action²`), and falling over (`-50.0`).

| Version / Run | Stay-in-Place Score | Wheel Speed Penalty | Smoothness Penalty (`action_rate`) | What It Did |
| :--- | :--- | :---: | :---: | :--- |
| **First Baseline** (`v1_ppo_asymmetric`) | None | `-0.02` | `-0.15` | Balanced upright quickly, but rolled away from the start spot. |
| **Distance-Squared Penalty** (`v1_ppo_pos_hold`) | `-1.5 * pos²` | `-0.06` | `-0.15` | Penalized rolling away from the start spot and slowed the wheels down more. |
| **Smooth Stay-Near Bonus** (`v1_ppo_pos_bonus`) | `+0.5 * exp(-0.5 * (pos/0.25)²)` | `-0.02` | `-0.15` | Rewarded staying close to the start spot with a smooth cap instead of a huge penalty. |
| **Bonus + Capped Penalty** (`v1_ppo_pos_strong`) | `+1.5 * exp(-0.5 * (pos/0.15)²) - 1.0 * min(\|pos\|, 1.0)` | `-0.02` | `-0.30` | Tighter bonus for staying in place, a drift penalty with a max limit, and twice the smoothness penalty. First brain deployed to the real robot (`v1`). |
| **Stronger Hold** (`v1_ppo_pos_strong2`) | `+2.0 * exp(-0.5 * (pos/0.12)²) - 1.5 * min(\|pos\|, 1.0)` | `-0.02` | `-0.30` | Tested an even stronger stay-in-place score in Gazebo. |
| **Tuned Retrain `v2`** (`v2_ppo_sysid`) | `+1.5 * exp(-0.5 * (pos/0.15)²) - 1.0 * min(\|pos\|, 1.0)` | `-0.02` | `-0.45` | Kept the `v1_ppo_pos_strong` position score and raised the smoothness penalty after real-world measurements. |
| **Balanced Retrain `v3`** (`v3_ppo_calibrated`) | `+1.5 * exp(-0.5 * (pos/0.15)²) - 1.0 * min(\|pos\|, 1.0)` | `-0.02` | `-0.35` | Set smoothness between `v1` and `v2`. Reached `2000/2000` steps mid-training and `1731.4/2000` at the end with full random conditions (`action_rate = -0.0247`). |

### 2. Moving to the Real ESP32 & Recording Data

- **Organized ESP32 Code (`hardware_connection/`)**:
  - `hardware_connection.ino` — Main 100 Hz loop, safety cutoffs, Bluetooth commands, and live data stream (22 columns).
  - `imu.h` — Motion sensor setup, zero-offset check, and 98/2 tilt filter.
  - `motors.h` — Motor control, deadband handling, rate limit, wheel sensor counters, and stall check.
  - `policy_net.h` — Simple C++ math to run the neural network on the chip.
  - `policy_weights.h` — Auto-generated numbers for the trained brain (checked to match Python within `0.00001`).
- **100 Hz Bluetooth Recorder (`rl_logger.py`)**: Saves 22-column CSV logs and JSON settings files over Bluetooth (`100.0 Hz`, `0` lost rows) and remembers tuned motor values in `rl_params.json`.
- **Wheel Sensor Filter**: Added a `2.5 ms` ignore window (debounce) on the LM393 sensors to block electrical chatter, and capped estimated distance at `±3.0 m`.
- **Real-World Test Runs**:
  - **Free-fall drops** (`session_002`, `session_003`): Motors off, dropped from `-15°` and `-18°` to measure how the body naturally tips.
  - **Motor start tests**: Tuned to `L: 104/26`, `R: 88/20` PWM with target pitch `TP = -3.648°` *(motor start power varies with battery voltage depending on charge level)*.
  - **First tethered `v1` run** (`session_007`): Balanced for the full **6.00 seconds** at `100.0 Hz` with `0` lost rows and only `-0.11 m` net drift.
  - **Best tethered `v3` runs** (after stiction-hold fix):
    - `session_017`: Balanced for **13.95 seconds** (`mean pitch = +0.43°`, `std = 5.83°`, `0.6%` PWM saturation, `+2.6 dps` yaw).
    - `session_024` (`TP = -3.648°`, `L: 104/26`, `R: 88/20`): Balanced for **12.25 seconds** (`mean pitch = -3.26°` — within `0.39°` of target, `std = 5.40°`, `mean |Δu| = 0.177`, `1.7%` PWM saturation, `+0.06 m` net drift, `+2.3 dps` yaw, `L/R` tick ratio `0.80`).

### 3. Tuning the Simulator (SysID) & Retraining (`v2` → `v3`)

- **Auto-Tuning Script (`scripts/tools/sysid_calibrate.py` → `configs/sysid_calibration.json`)**:
  - **Timing**: Confirmed steady `100.0 Hz` loops with `0` lost packets in all 3 reference runs (`session_002`, `session_003`, `session_007`).
  - **Body Tipping Speed**: Measured `27.27 rad/s²` during the drop test right after letting go, and `101.59 rad/s²` during active balancing (very close to the 3D CAD value `99.88 rad/s²`).
  - **Motor Strength & Delay**: Measured a **`1-step` (`10 ms`)** delay between command and chassis reaction (strongest match at `corr = -0.6331`; `20 ms` was `-0.5761`). Estimated torque: `0.194 N·m` from tilt, `0.147 N·m` left wheel, `0.219 N·m` right wheel.
  - **Sensor Noise**: Measured at most `0.284°` tilt noise and `0.646 dps` gyro noise (well below the simulator's `0.5°` and `2.0 dps` margins).
- **Retraining on Colab L4**:
  - **`v2_ppo_sysid`** (500 rounds, `07:15`): Used `0.19 N·m` torque, `±5°` tilt offset, `0.005–0.025` friction, `0–10` extra deadband, and `-0.45` smoothness penalty (`ep_len = 1415.6 / 2000`).
  - **`v3_ppo_calibrated`** (600 rounds, `08:23`, `22.1M` steps): Moved halfway back toward the starting settings (`0.22 N·m` torque, `0.78–1.20×` strength range, `±2.5°` offset, `0.002–0.015` friction, `0.001–0.006` damping, `0–6` extra deadband, `-0.35` smoothness penalty). Reached **`1731.4 / 2000`** steps, **`upright = 1.9031`**, **`action_rate = -0.0247`**, and a gentle response near upright (`+0.16` at `0°`, crossing `0` near `+1°`).
- **Smart Wheel-Start Power (`motors.h`)**: Keeps the higher start power (`start_db`) until a wheel actually starts turning past `1.5 rad/s` (stiction hold — overcoming the sticky resistance of a stopped wheel), and scales power smoothly between the deadband and the `140` cap.

---

## Folder Layout

```text
.
├── assets/
│   ├── urdf/                  # 3D robot model, metadata, and mesh files
│   └── usd/                   # Robot model converted for Isaac Lab
├── checkpoints/               # Local saved brains (.npz; backups on Google Drive)
├── colab/                     # Google Colab L4/T4 setup scripts
├── configs/
│   └── sysid_calibration.json # Numbers measured from real 100 Hz robot logs
├── gazebo_sim/                # Gazebo Harmonic 3D model and world files
├── hardware_connection/       # ESP32 code, drivers, neural net, and Bluetooth logger
│   ├── hardware_connection.ino
│   ├── imu.h / motors.h
│   ├── policy_net.h           # Simple C++ math to run the brain on ESP32
│   ├── policy_weights.h       # Trained brain numbers (currently v3)
│   └── rl_logger.py           # 100 Hz Bluetooth / USB data recorder
├── isaac_lab/
│   └── self_balancing_bot/    # Isaac Lab virtual world, rewards, randomizer, and PPO settings
└── scripts/
    ├── train/train_ppo.py     # Starts training
    ├── eval/                  # Simulation testers & Gazebo ROS 2 controller
    └── tools/                 # Model checks, converter, SysID tool, exporters, and unit tests
```

---

## How to Run It

### 1. Check the Model & Run Quick Tests

These run on your normal computer without needing Isaac Sim:

```bash
python3 scripts/tools/verify_urdf.py
python3 scripts/tools/sysid_calibrate.py
pytest -v
```

### 2. Train on Google Colab (GPU)

Uses **NVIDIA L4 (24 GB)** by default (`1,536` virtual robots) and falls back to **T4 (16 GB)** (`512` robots). See [`colab/README.md`](colab/README.md) for details.

```bash
# In Colab (after mounting Google Drive and picking L4 or T4 GPU)
bash colab/setup_colab.sh

# Start training
OMNI_KIT_ACCEPT_EULA=YES /content/isaac_venv/bin/python -u scripts/train/train_ppo.py \
  --viz none \
  --num_envs 1536 \
  --max_iterations 600 \
  --obs_history_len 5 \
  --run_name v3_ppo_calibrated
```

### 3. Stress-Test & Save the Brain

```bash
# Test under harsher random conditions in Isaac Lab
/content/isaac_venv/bin/python -u scripts/eval/eval_policy.py \
  --viz none \
  --checkpoint checkpoints/v3_ppo_calibrated/model_final.pt \
  --dr_scale 1.25

# Save just the robot's brain (Actor) to a small .npz file
/content/isaac_venv/bin/python -u scripts/tools/export_actor_npz.py \
  --checkpoint checkpoints/v3_ppo_calibrated/model_final.pt \
  --output checkpoints/v3_ppo_calibrated/actor_weights.npz
```

### 4. Watch It Balance in Gazebo Harmonic

```bash
bash scripts/eval/run_gazebo_sim.sh \
  --weights checkpoints/v3_ppo_calibrated/actor_weights.npz
```

This builds the Gazebo model, opens the 3D window, spawns the robot slightly tilted (`0.05 rad`), and starts the 100 Hz controller. Close the window to stop everything.

### 5. Flash to the ESP32

```bash
python3 scripts/tools/export_policy_header.py \
  --input checkpoints/v3_ppo_calibrated/actor_weights.npz \
  --output hardware_connection/policy_weights.h
```

Open `hardware_connection/hardware_connection.ino` in the Arduino IDE, choose **NodeMCU-32S** with **Flash Frequency: `40MHz`**, and upload.

#### Bluetooth Commands (`ESP32_Balance_Bot`)

Connect over Bluetooth (or use `hardware_connection/rl_logger.py`) and send any command ending with a newline:

| Command | What It Does |
| :--- | :--- |
| `ARM` / `DISARM` | Turn motors on (starts recording) / stop motors right away |
| `CAL_GYRO` | Re-zero the motion sensor while the robot sits still |
| `CAL_DB:L` / `CAL_DB:R` | Slowly ramp left or right motor power to find when the wheel starts moving |
| `TEST_DB:<l>,<r>,<ms>` | Spin both wheels briefly and print how many sensor ticks were counted |
| `SET:TP:<deg>` | Adjust the upright tilt angle target |
| `SET:PMAX:<60..230>` | Change max motor power (default `140`) |
| `SET:SIGN:<1\|-1>` | Flip motor direction (`-1` on the current robot) |
| `SET:DBL\|DBR\|DBLR\|DBRR:<pwm>` | Set left/right start and keep-spinning minimum power |
| `GET_STATE` / `GET_INFO` | Print live tilt, wheel speed, distance, and saved settings |
| `LOG_START` / `LOG_STOP` | Record `100 Hz` data without turning the motors on |

---

## Saved Brains (Backed Up on Google Drive)

Download all saved checkpoints from [Google Drive](https://drive.google.com/drive/folders/18V63nIudoR-9KCbu5L7uN1DThzdhEqoA?usp=sharing).

- `v1_ppo_asymmetric` — First `4`-input baseline
- `v1_ppo_pos_hold` — Added distance-squared penalty (`-1.5 * pos²`)
- `v1_ppo_pos_bonus` — Smooth bonus for staying near the start spot
- `v1_ppo_hist4` — `4` inputs × `4` past steps (`16` numbers)
- `v1_ppo_pos_obs5` — Added estimated distance as a `5`th input
- `v1_ppo_pos_obs5_hist5` — `5` inputs × `5` past steps (`25` numbers)
- `v1_ppo_pos_strong` — Tight stay-in-place bonus + capped penalty (first version tested on the real robot)
- `v1_ppo_pos_strong2` — Stronger stay-in-place test
- `v2_ppo_sysid` — First retrain with real-world measurements (`0.19 N·m`, smoothness `-0.45`)
- `v3_ppo_calibrated` — Balanced retrain (`0.22 N·m`, smoothness `-0.35`, **currently on `hardware_connection/policy_weights.h`**)
