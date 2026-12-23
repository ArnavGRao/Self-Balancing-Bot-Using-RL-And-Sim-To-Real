#!/usr/bin/env python3
"""100 Hz Bluetooth SPP / USB Serial logger and dry-run wizard for ESP32 RL balancing."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any

ESP32_MAC = "6C:C8:40:06:41:52"
PORT = 1
CONNECT_TIMEOUT_S = 10.0
RL_LOG_DIR = Path(__file__).resolve().parent / "rl_logs"
PARAMS_FILE = Path(__file__).resolve().parent / "rl_params.json"

DEFAULT_PARAMS: dict[str, int | float] = {
    "TP": 0.0,    # target_pitch (deg)
    "DBL": 80,    # left start deadband (PWM)
    "DBR": 80,    # right start deadband (PWM)
    "DBLR": 80,   # left run deadband (PWM)
    "DBRR": 80,   # right run deadband (PWM)
    "PMAX": 140,  # PWM duty cap (3S current protection)
    "SIGN": 1,    # RL action polarity (+1 or -1)
}
INT_PARAMS = ("DBL", "DBR", "DBLR", "DBRR", "PMAX", "SIGN")
DEADBAND_KEYS = {"L": ("DBL", "DBLR"), "R": ("DBR", "DBRR")}

CSV_HEADER = (
    "t_ms,dt_us,raw_ax,raw_ay,raw_az,raw_gx,raw_gy,raw_gz,"
    "pitch_deg,gyro_pitch_dps,gyro_yaw_dps,rl_action,"
    "eff_L,eff_R,signed_pwm_L,signed_pwm_R,"
    "enc_delta_L,enc_delta_R,speed_L,speed_R,armed,tripped"
)
CSV_COLUMNS = CSV_HEADER.split(",")


def analyze_capture_timing(rows: list[str]) -> dict[str, float | int]:
    """Summarize 100 Hz sample rate, dt_us jitter, and dropped packets from ``LOG:`` rows."""
    t_ms_vals: list[int] = []
    dt_us_vals: list[int] = []

    for row in rows:
        parts = row.split(",")
        if len(parts) < 2:
            continue
        try:
            t_ms_vals.append(int(parts[0]))
            dt_us_vals.append(int(parts[1]))
        except ValueError:
            continue

    n = len(t_ms_vals)
    if n == 0:
        return {
            "samples": 0,
            "duration_s": 0.0,
            "effective_hz": 0.0,
            "dt_us_mean": 0.0,
            "dt_us_p95": 0.0,
            "dt_us_max": 0.0,
            "dropped_packets": 0,
        }

    duration_s = max(0.0, (t_ms_vals[-1] - t_ms_vals[0]) / 1000.0)
    effective_hz = ((n - 1) / duration_s) if duration_s > 0.0 and n > 1 else 0.0

    dropped_packets = 0
    for i in range(1, n):
        gap_ms = t_ms_vals[i] - t_ms_vals[i - 1]
        if gap_ms > 15:
            dropped_packets += max(1, int(round(gap_ms / 10.0)) - 1)

    dt_sorted = sorted(dt_us_vals)
    dt_mean = sum(dt_us_vals) / n
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    dt_p95 = float(dt_sorted[p95_idx])
    dt_max = float(dt_sorted[-1])

    return {
        "samples": n,
        "duration_s": round(duration_s, 3),
        "effective_hz": round(effective_hz, 2),
        "dt_us_mean": round(dt_mean, 1),
        "dt_us_p95": round(dt_p95, 1),
        "dt_us_max": round(dt_max, 1),
        "dropped_packets": dropped_packets,
    }


def _print_timing_summary(stats: dict[str, float | int]) -> None:
    if stats["samples"] == 0:
        print("[!] Timing: no valid LOG rows captured.")
        return
    print(
        f"[*] Timing: {stats['samples']} rows | {stats['duration_s']:.2f}s | "
        f"{stats['effective_hz']:.1f} Hz | dt_us mean/p95/max = "
        f"{stats['dt_us_mean']:.0f}/{stats['dt_us_p95']:.0f}/{stats['dt_us_max']:.0f} | "
        f"dropped={stats['dropped_packets']}"
    )
    if stats["dropped_packets"] > 0:
        print(
            "[!] Packet drops detected over Bluetooth; try moving closer or "
            "switch to --serial /dev/ttyUSB0 if drops persist."
        )


class RLLogger:
    """Bluetooth SPP / USB Serial client and 100 Hz CSV + JSON telemetry logger."""

    def __init__(
        self,
        mac: str = ESP32_MAC,
        port: int = PORT,
        serial_port: str | None = None,
        baud: int = 115200,
        log_dir: Path | str = RL_LOG_DIR,
        params_file: Path | str = PARAMS_FILE,
    ) -> None:
        self.mac = mac
        self.port = int(port)
        self.serial_port = serial_port
        self.baud = int(baud)
        self.log_dir = Path(log_dir)
        self.params_file = Path(params_file)

        self.sock: Any = None
        self.ser: Any = None
        self.rx_buffer = ""

        self.params: dict[str, int | float] = self.load_params()
        self.session_counter = self._get_next_session_id()
        self.logging_active = False
        self.current_session_rows: list[str] = []
        self.current_session_events: list[str] = []

    def _get_next_session_id(self) -> int:
        if not self.log_dir.is_dir():
            return 1
        max_id = 0
        for p in self.log_dir.glob("session_*.csv"):
            parts = p.name.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                max_id = max(max_id, int(parts[1]))
        return max_id + 1

    # ==========================================
    # PARAMETER PERSISTENCE
    # ==========================================
    def load_params(self) -> dict[str, int | float]:
        merged = DEFAULT_PARAMS.copy()
        if self.params_file.is_file():
            try:
                data = json.loads(self.params_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged.update({k: data[k] for k in DEFAULT_PARAMS if k in data})
                    print(f"[*] Loaded parameters from '{self.params_file}'.")
            except Exception as exc:
                print(f"[!] Could not load {self.params_file}: {exc}")
        return merged

    def save_params(self) -> None:
        try:
            self.params_file.parent.mkdir(parents=True, exist_ok=True)
            self.params_file.write_text(json.dumps(self.params, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[!] Error saving {self.params_file}: {exc}")

    def print_current_params(self) -> None:
        print("\n--- CURRENT PARAMETERS ---")
        print(f"  Target Pitch (TP)  : {float(self.params['TP']):.2f} deg")
        print(f"  Left DB start/run  : {self.params['DBL']} / {self.params['DBLR']} PWM")
        print(f"  Right DB start/run : {self.params['DBR']} / {self.params['DBRR']} PWM")
        print(f"  PWM cap (PMAX)     : {self.params['PMAX']}")
        print(f"  Action sign (SIGN) : {self.params['SIGN']}")
        print("-" * 28)

    # ==========================================
    # TRANSPORT (BLUETOOTH RFCOMM / USB SERIAL)
    # ==========================================
    def _is_connected(self) -> bool:
        return self.sock is not None or self.ser is not None

    def _set_timeout(self, timeout_s: float) -> None:
        if self.ser is not None:
            self.ser.timeout = timeout_s
        elif self.sock is not None:
            self.sock.settimeout(timeout_s)

    def _write_line(self, cmd: str) -> None:
        payload = (cmd + "\n").encode("utf-8")
        if self.ser is not None:
            self.ser.write(payload)
            self.ser.flush()
        elif self.sock is not None:
            self.sock.sendall(payload)
        else:
            raise ConnectionError("Not connected to ESP32.")

    def _read_chunk(self, size: int = 1024) -> bytes:
        if self.ser is not None:
            return bytes(self.ser.read(size))
        if self.sock is not None:
            return bytes(self.sock.recv(size))
        return b""

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None

    def connect(self) -> None:
        self.close()
        if self.serial_port:
            import serial  # type: ignore[import-untyped]

            print(f"[*] Connecting over USB Serial '{self.serial_port}' @ {self.baud} baud...")
            self.ser = serial.Serial(self.serial_port, self.baud, timeout=3.0)
            self.rx_buffer = ""
            time.sleep(0.3)
            print("[+] Serial connected.")
            self.send_cmd("DISARM")
            self.sync_all_params_to_esp32()
            return

        print(f"[*] Connecting to {self.mac} on RFCOMM channel {self.port}...")
        while True:
            try:
                self.sock = socket.socket(
                    socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM
                )
                self.sock.settimeout(CONNECT_TIMEOUT_S)
                self.sock.connect((self.mac, self.port))
                self.sock.settimeout(3.0)
                self.rx_buffer = ""
                print("[+] Connected successfully.")
                ack = self.send_cmd("DISARM")
                if not ack:
                    print(
                        "[!] Connected but no reply to DISARM. Check ESP32 boot status or "
                        "try --serial /dev/ttyUSB0."
                    )
                self.sync_all_params_to_esp32()
                return
            except Exception as exc:
                self.close()
                print(f"[!] Connection failed ({type(exc).__name__}): {exc}")
                print("    Check: ESP32 powered, paired, no other app holding port, MAC correct.")
                retry = input("Retry connection? [Y/n]: ").strip().lower()
                if retry == "n":
                    sys.exit(1)
                time.sleep(1.0)

    def clear_rx_buffer(self) -> None:
        if self.ser is not None:
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass
            self.rx_buffer = ""
            return

        if self.sock is not None:
            self.sock.setblocking(False)
            try:
                while self.sock.recv(1024):
                    pass
            except (BlockingIOError, OSError):
                pass
            finally:
                self.sock.settimeout(3.0)
        self.rx_buffer = ""

    def read_line(self) -> str:
        try:
            while "\n" not in self.rx_buffer:
                chunk = self._read_chunk(1024).decode("utf-8", errors="ignore")
                if not chunk:
                    break
                self.rx_buffer += chunk
            if "\n" in self.rx_buffer:
                line, self.rx_buffer = self.rx_buffer.split("\n", 1)
                return line.strip()
        except (socket.timeout, TimeoutError):
            return ""
        return ""

    def send_raw(self, cmd: str) -> None:
        self._write_line(cmd)

    def send_cmd(self, cmd: str) -> str:
        try:
            self._write_line(cmd)
            return self.read_line()
        except (socket.error, BrokenPipeError, OSError):
            if self.serial_port:
                raise
            print("\n[!] Connection lost! Attempting to reconnect...")
            self.connect()
            self._write_line(cmd)
            return self.read_line()

    def wait_for_line(self, prefix: str, timeout_s: float) -> str:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            line = self.read_line()
            if line.startswith(prefix):
                return line
        return ""

    def sync_all_params_to_esp32(self) -> None:
        if not self._is_connected():
            return
        print("[*] Synchronizing parameters with ESP32...")
        for key, val in self.params.items():
            self.send_cmd(f"SET:{key}:{val}")
        print("[+] ESP32 synchronized.")

    def set_param(self, key: str, value: int | float) -> str:
        if key == "SIGN":
            self.params[key] = -1 if float(value) < 0 else 1
        elif key in INT_PARAMS:
            self.params[key] = int(round(float(value)))
        else:
            self.params[key] = round(float(value), 3)
        self.save_params()
        return self.send_cmd(f"SET:{key}:{self.params[key]}")

    def get_state(self) -> dict[str, Any] | None:
        self.clear_rx_buffer()
        resp = self.send_cmd("GET_STATE")
        while resp and not resp.startswith("STATE:"):
            resp = self.read_line()
        if resp.startswith("STATE:"):
            parts = resp[6:].split(",")
            if len(parts) == 6:
                return {
                    "pitch_deg": float(parts[0]),
                    "wheel_speed_rad_s": float(parts[1]),
                    "yaw_rate_dps": float(parts[2]),
                    "est_pos_m": float(parts[3]),
                    "tripped": bool(int(parts[4])),
                    "armed": bool(int(parts[5])),
                }
        return None

    def get_info(self) -> dict[str, Any] | None:
        self.clear_rx_buffer()
        self.send_raw("GET_INFO")
        resp = self.wait_for_line("INFO:", 5.0)
        if resp:
            parts = resp[5:].split(",")
            if len(parts) == 5:
                return {
                    "enc_mode": parts[0],
                    "pwm_max": int(parts[1]),
                    "gyro_off_x": float(parts[2]),
                    "gyro_off_z": float(parts[3]),
                    "still": bool(int(parts[4])),
                }
        return None

    # ==========================================
    # 100 HZ TELEMETRY CAPTURE & FILE LOGGING
    # ==========================================
    def _telemetry_reader_worker(self) -> None:
        self._set_timeout(0.1)
        while self.logging_active:
            try:
                chunk = self._read_chunk(1024).decode("utf-8", errors="ignore")
                if chunk:
                    self.rx_buffer += chunk
                    while "\n" in self.rx_buffer:
                        line, self.rx_buffer = self.rx_buffer.split("\n", 1)
                        line = line.strip()
                        if line.startswith("LOG:"):
                            self.current_session_rows.append(line[4:])
                        elif line.startswith("EVENT:"):
                            self.current_session_events.append(line)
                            print(f"\n[ESP32 EVENT] {line}")
            except (socket.timeout, TimeoutError):
                continue
            except Exception as exc:
                self.current_session_events.append(f"SOCKET_ERR:{exc}")
                break
        self._set_timeout(3.0)

    def write_session_files(
        self, stage_name: str, observation: str
    ) -> tuple[Path, Path, dict[str, float | int]]:
        """Persist captured 100 Hz telemetry rows to CSV and metadata JSON."""
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        file_ts = now.strftime("%Y%m%d_%H%M%S")
        session_id = self.session_counter

        self.log_dir.mkdir(parents=True, exist_ok=True)
        base_name = f"session_{session_id:03d}_{stage_name}_{file_ts}"
        csv_path = self.log_dir / f"{base_name}.csv"
        meta_path = self.log_dir / f"{base_name}_meta.json"

        with csv_path.open("w", encoding="utf-8") as cf:
            cf.write(CSV_HEADER + "\n")
            for row in self.current_session_rows:
                cf.write(row + "\n")

        timing = analyze_capture_timing(self.current_session_rows)
        meta = {
            "session_id": session_id,
            "timestamp": timestamp,
            "stage": stage_name,
            "observation": observation,
            "events": self.current_session_events,
            "samples": len(self.current_session_rows),
            "timing": timing,
            "params": self.params,
            "csv_columns": CSV_COLUMNS,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        print(f"[+] Saved {len(self.current_session_rows)} rows to '{csv_path}'")
        print(f"[+] Saved metadata to '{meta_path}'")
        _print_timing_summary(timing)
        self.session_counter += 1
        return csv_path, meta_path, timing

    def run_capture_window(self, label: str, arm_motors: bool = True) -> dict[str, Any] | None:
        print(f"\n--- {'ACTIVE' if arm_motors else 'PASSIVE'} CAPTURE: {label} ---")
        prompt = (
            "Hold robot upright (lifted or tethered), then press [ENTER] to ARM motors..."
            if arm_motors
            else "Position robot for passive/free-fall test, then press [ENTER] to start logging..."
        )
        input(prompt)

        self.clear_rx_buffer()
        self.current_session_rows = []
        self.current_session_events = []

        self.send_cmd("ARM" if arm_motors else "LOG_START")
        self.logging_active = True
        reader = threading.Thread(target=self._telemetry_reader_worker, daemon=True)
        reader.start()

        mode_str = "MOTORS ARMED (RL POLICY)" if arm_motors else "MOTORS DISARMED (PASSIVE)"
        print(f">>> {mode_str} — Recording 100 Hz telemetry <<<")
        input("Press [ENTER] at any time to stop...")

        self.logging_active = False
        reader.join(timeout=0.5)

        self.send_cmd("DISARM" if arm_motors else "LOG_STOP")
        state = self.get_state()
        print(">>> RECORDING STOPPED (MOTORS SAFE) <<<")
        if arm_motors and state and state["tripped"]:
            print("[!] Hardware safety cutoff triggered during run.")
        return state

    # ==========================================
    # INTERACTIVE ACTIONS
    # ==========================================
    def calibrate_gyro(self) -> None:
        print("\n=== [0] GYRO BIAS CALIBRATION ===")
        print("Place the robot completely still (any posture).")
        input("Press [ENTER] to calibrate (~1 s)...")
        self.clear_rx_buffer()
        self.send_raw("CAL_GYRO")
        resp = self.wait_for_line("CAL_GYRO:", 8.0)
        if resp.startswith("CAL_GYRO:OK"):
            off_x, off_z, std = resp[12:].split(",")
            print(f"[+] Gyro offsets X={off_x} Z={off_z} raw (noise {std} dps).")
        elif resp.startswith("CAL_GYRO:MOVING"):
            print(f"[!] Robot moved (noise {resp[16:]} dps). Retry while still.")
        else:
            print("[!] No reply to CAL_GYRO.")

    def tune_target_pitch(self) -> None:
        print("\n=== [1] MECHANICAL BALANCE POINT (TP) ===")
        print("Hold the robot steadily at its exact upright balance angle.")
        input("Press [ENTER] to sample...")
        samples: list[float] = []
        for _ in range(10):
            st = self.get_state()
            if st:
                samples.append(st["pitch_deg"])
            time.sleep(0.08)
        if samples:
            avg_pitch = sum(samples) / len(samples)
            self.set_param("TP", avg_pitch)
            print(f"[+] Set TP = {float(self.params['TP']):.2f} deg.")
        else:
            print("[!] Telemetry timeout; TP unchanged.")

    def run_db_cal(self, side: str) -> dict[str, int] | None:
        self.clear_rx_buffer()
        self.send_raw(f"CAL_DB:{side}:ENC")
        resp = self.wait_for_line("CAL_DB:", 90.0)
        if not resp:
            print(f"[!] No reply from CAL_DB:{side}:ENC")
            return None
        if "ERR" in resp or "ABORTED" in resp:
            print(f"[!] {resp}")
            return None
        parts = resp[7:].split(",")
        if len(parts) != 6:
            print(f"[!] Unexpected reply: {resp}")
            return None
        sf, sr, rf, rr = (int(p) for p in parts[2:])
        print(f"    {side}: start fwd/rev = {sf}/{sr}, run fwd/rev = {rf}/{rr}")
        if min(sf, sr, rf, rr) < 0:
            print(f"[!] {side} wheel did not move in one direction.")
            return None
        return {"start": max(sf, sr), "run": max(rf, rr)}

    def tune_deadbands_auto(self) -> None:
        print("\n=== [2] AUTO PER-WHEEL DEADBANDS (DUAL ENCODERS) ===")
        print("Lift the robot so both wheels spin freely in the air.")
        input("Press [ENTER] to ramp both wheels...")
        res_l = self.run_db_cal("L")
        res_r = self.run_db_cal("R") if res_l else None
        if not (res_l and res_r):
            print("[!] Calibration incomplete; deadbands unchanged.")
            return
        print(f"Measured -> L=(start:{res_l['start']}, run:{res_l['run']}), R=(start:{res_r['start']}, run:{res_r['run']})")
        apply_it = input("Apply these deadbands? [Y/n]: ").strip().lower()
        if apply_it != "n":
            for side, res in (("L", res_l), ("R", res_r)):
                start_k, run_k = DEADBAND_KEYS[side]
                self.set_param(start_k, res["start"])
                self.set_param(run_k, min(res["run"], res["start"]))
            print("[+] Deadbands saved and synced.")

    def test_deadband_manual(self) -> None:
        print("\n=== [3] MANUAL DEADBAND PULSE TEST ===")
        l_in = input(f"  Left PWM [{self.params['DBL']}]: ").strip()
        r_in = input(f"  Right PWM [{self.params['DBR']}]: ").strip()
        d_in = input("  Duration ms [400]: ").strip()
        l_pwm = int(l_in) if l_in else int(self.params["DBL"])
        r_pwm = int(r_in) if r_in else int(self.params["DBR"])
        dur = int(d_in) if d_in else 400
        self.clear_rx_buffer()
        resp = self.send_cmd(f"TEST_DB:{l_pwm},{r_pwm},{dur}")
        if resp.startswith("DB_RES:"):
            dl, dr = resp[7:].split(",")
            print(f"[+] Encoder pulses -> Left: {dl} | Right: {dr}")
        else:
            print(f"[!] Unexpected reply: {resp}")

    def run_lifted_dry_run(self) -> None:
        print("\n=== [4] LIFTED DRY-RUN (SUB-PHASE 2D) ===")
        print("Hold the robot in the air with both wheels clear of the table.")
        print("Tilt forward/backward slowly to verify wheels spin toward the fall.")
        print("Tilt past 45 deg to confirm EVENT:TRIP:TIPOVER cuts motor power.")
        self.run_capture_window("DRY_RUN_LIFTED", arm_motors=True)
        obs = input("Notes (or press Enter): ").strip() or "DRY_RUN_LIFTED"
        self.write_session_files("DRY_RUN_LIFTED", obs)
        flip = input("Did wheels spin the WRONG direction? Flip SIGN? [y/N]: ").strip().lower()
        if flip == "y":
            new_sign = -int(self.params["SIGN"])
            self.set_param("SIGN", new_sign)
            print(f"[+] Flipped action sign to SIGN={self.params['SIGN']}.")

    def record_passive_drop(self) -> None:
        self.run_capture_window("PASSIVE_DROP", arm_motors=False)
        obs = input("Notes (e.g. 'drop from 15 deg'): ").strip() or "PASSIVE_DROP"
        self.write_session_files("PASSIVE_DROP", obs)

    def record_active_rl(self) -> None:
        self.run_capture_window("ACTIVE_RL", arm_motors=True)
        obs = input("Notes (e.g. 'tethered floor run'): ").strip() or "ACTIVE_RL"
        self.write_session_files("ACTIVE_RL", obs)

    def show_live_state_and_info(self) -> None:
        print("\n=== [7] LIVE STATE & INFO ===")
        info = self.get_info()
        st = self.get_state()
        print(f"  INFO : {info}")
        print(f"  STATE: {st}")

    def edit_params_manually(self) -> None:
        print("\n--- MANUAL PARAMETER EDIT ---")
        print("Press [ENTER] to keep current value.")
        for key in DEFAULT_PARAMS:
            cur = self.params[key]
            raw = input(f"  {key:<5} (Current: {cur}): ").strip()
            if raw:
                try:
                    if key == "SIGN":
                        self.params[key] = -1 if float(raw) < 0 else 1
                    elif key in INT_PARAMS:
                        self.params[key] = int(raw)
                    else:
                        self.params[key] = round(float(raw), 3)
                except ValueError:
                    print(f"  [!] Invalid value; kept {cur}.")
        self.save_params()
        self.sync_all_params_to_esp32()

    def finish(self) -> None:
        if self._is_connected():
            try:
                self.send_cmd("DISARM")
            except Exception:
                pass
        self.close()
        print("\n[+] Motors DISARMED. Disconnected cleanly.")

    def menu(self) -> None:
        while True:
            self.print_current_params()
            print("--- RL LOGGER & DRY-RUN MENU ---")
            print("  [0] Gyro Bias Calibration (CAL_GYRO)")
            print("  [1] Mechanical Balance Point (TP)")
            print("  [2] Auto Per-Wheel Deadbands (CAL_DB)")
            print("  [3] Manual Deadband Pulse Test (TEST_DB)")
            print("  [4] Lifted Dry-Run (ARM + Tip-Over + SIGN check)")
            print("  [5] Record Passive / Free-Fall Drop (100 Hz CSV)")
            print("  [6] Record Active Tethered RL Run (100 Hz CSV)")
            print("  [7] Read Live State & Info (GET_STATE / GET_INFO)")
            print("  [E] Edit Parameters Manually")
            print("  [S] Re-sync All Parameters to ESP32")
            print("  [Q] Disarm & Quit")

            choice = input("\nEnter selection: ").strip().upper()
            if choice == "0":
                self.calibrate_gyro()
            elif choice == "1":
                self.tune_target_pitch()
            elif choice == "2":
                self.tune_deadbands_auto()
            elif choice == "3":
                self.test_deadband_manual()
            elif choice == "4":
                self.run_lifted_dry_run()
            elif choice == "5":
                self.record_passive_drop()
            elif choice == "6":
                self.record_active_rl()
            elif choice == "7":
                self.show_live_state_and_info()
            elif choice == "E":
                self.edit_params_manually()
            elif choice == "S":
                self.sync_all_params_to_esp32()
            elif choice == "Q":
                self.finish()
                break


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac", default=ESP32_MAC, help="ESP32 Classic Bluetooth MAC address")
    parser.add_argument("--port", type=int, default=PORT, help="RFCOMM channel number")
    parser.add_argument("--serial", default=None, help="Optional USB serial device fallback")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate for --serial mode")
    parser.add_argument("--log-dir", type=Path, default=RL_LOG_DIR, help="Output directory for CSV/JSON logs")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    logger = RLLogger(
        mac=args.mac,
        port=args.port,
        serial_port=args.serial,
        baud=args.baud,
        log_dir=args.log_dir,
    )
    logger.connect()
    try:
        logger.menu()
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user.")
        logger.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
