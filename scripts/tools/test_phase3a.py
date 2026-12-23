"""Tests for Phase 3A rl_logger.py transport, parameter sync, timing analysis, and CSV/JSON output."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HW_DIR = PROJECT_ROOT / "hardware_connection"


def _load_rl_logger():
    spec = importlib.util.spec_from_file_location("rl_logger", HW_DIR / "rl_logger.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rl_logger"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeSocket:
    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self.sent: list[str] = []
        self._responses = responses or {}
        self._rx_queue: list[bytes] = []
        self.closed = False

    def settimeout(self, _t: float) -> None:
        pass

    def setblocking(self, _flag: bool) -> None:
        pass

    def sendall(self, data: bytes) -> None:
        cmd = data.decode("utf-8").strip()
        self.sent.append(cmd)
        if cmd in self._responses:
            self._rx_queue.append((self._responses[cmd] + "\n").encode("utf-8"))
        elif cmd.startswith("SET:"):
            parts = cmd.split(":")
            self._rx_queue.append(f"ACK:SET:{parts[1]}:{float(parts[2]):.3f}\n".encode("utf-8"))

    def recv(self, _size: int) -> bytes:
        if self._rx_queue:
            return self._rx_queue.pop(0)
        raise BlockingIOError()

    def close(self) -> None:
        self.closed = True


def _make_row(t_ms: int, dt_us: int = 10000) -> str:
    return (
        f"{t_ms},{dt_us},10,20,16384,1,2,3,1.250,0.500,-0.200,0.1234,"
        "12.00,12.00,92,92,1,1,0.314,0.314,1,0"
    )


def test_analyze_capture_timing_clean_and_gapped() -> None:
    mod = _load_rl_logger()
    clean_rows = [_make_row(1000 + i * 10, 10000) for i in range(101)]
    clean_stats = mod.analyze_capture_timing(clean_rows)
    assert clean_stats["samples"] == 101
    assert clean_stats["duration_s"] == 1.0
    assert clean_stats["effective_hz"] == 100.0
    assert clean_stats["dropped_packets"] == 0

    gapped_rows = [_make_row(1000), _make_row(1010), _make_row(1040, 30000), _make_row(1050)]
    gapped_stats = mod.analyze_capture_timing(gapped_rows)
    assert gapped_stats["dropped_packets"] == 2
    assert gapped_stats["dt_us_max"] == 30000.0


def test_rl_logger_socket_commands_and_session_files(tmp_path: Path) -> None:
    mod = _load_rl_logger()
    logger = mod.RLLogger(
        log_dir=tmp_path / "rl_logs",
        params_file=tmp_path / "rl_params.json",
    )
    fake = _FakeSocket(
        {
            "GET_INFO": "INFO:B,140,12.3,-4.5,1",
            "GET_STATE": "STATE:1.50,-0.40,0.20,0.032,0,1",
        }
    )
    logger.sock = fake

    logger.sync_all_params_to_esp32()
    assert len(fake.sent) == len(mod.DEFAULT_PARAMS)
    assert fake.sent[0] == "SET:TP:0.0"

    info = logger.get_info()
    assert info == {
        "enc_mode": "B",
        "pwm_max": 140,
        "gyro_off_x": 12.3,
        "gyro_off_z": -4.5,
        "still": True,
    }
    state = logger.get_state()
    assert state == {
        "pitch_deg": 1.5,
        "wheel_speed_rad_s": -0.4,
        "yaw_rate_dps": 0.2,
        "est_pos_m": 0.032,
        "tripped": False,
        "armed": True,
    }

    logger.current_session_rows = [_make_row(100 + i * 10) for i in range(5)]
    logger.current_session_events = ["EVENT:TRIP:TIPOVER"]
    csv_path, meta_path, timing = logger.write_session_files("DRY_RUN_LIFTED", "unit test")

    assert csv_path.is_file() and meta_path.is_file()
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == mod.CSV_HEADER
    assert len(lines) == 6
    assert timing["dropped_packets"] == 0

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["stage"] == "DRY_RUN_LIFTED"
    assert meta["samples"] == 5
    assert meta["events"] == ["EVENT:TRIP:TIPOVER"]
    logger.close()
    assert fake.closed
