# /etc/rknn/telemetry_monitor.py
"""
Real-time Motor Telemetry Publisher (`0xFD 0x04`) & Optional Terminal Debug Monitor.

Responsibilities:
  1. Emit 12-byte `0xFD 0x04` quadrotor motor PWM status at ~8 Hz in all flight/arm states.
  2. Provide an optional formatted CLI telemetry table (`ENABLE_TELEMETRY_MONITOR = True`).
"""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING, List, Optional

import apm
from protocol import pack_motor_status

if TYPE_CHECKING:
    from apm import TelemetryData

# Quadrotor ESC outputs map to ef_channel_raw[0..3]; pin 4 is reserved for gimbal servo.
MOTOR_TELEMETRY_ENABLED = True
MOTOR_TELEMETRY_COUNT = 4
MOTOR_TELEMETRY_INTERVAL_S = 0.125  # 8 Hz (contract: 5~10 Hz, GCS timeout 1000 ms)


class MotorTelemetryPublisher:
    """Rate-limited 8 Hz publisher for `0xFD 0x04` motor PWM telemetry."""

    def __init__(self) -> None:
        self._last_push_t: Optional[float] = None

    def maybe_publish(self, telemetry: Optional["TelemetryData"], now: float) -> bool:
        if not MOTOR_TELEMETRY_ENABLED:
            return False
        if self._last_push_t is not None and (now - self._last_push_t) < MOTOR_TELEMETRY_INTERVAL_S:
            return False

        armed = bool(telemetry and (telemetry.get("sys_disarm_flag") is False))
        ef_raw = telemetry.get("ef_channel_raw") if telemetry else None
        if isinstance(ef_raw, list) and len(ef_raw) >= MOTOR_TELEMETRY_COUNT:
            channel_slice = ef_raw[:MOTOR_TELEMETRY_COUNT]
            data_valid = any(v is not None for v in channel_slice)
            pwms = [v if v is not None else 0 for v in channel_slice]
        else:
            data_valid = False
            pwms = [0] * MOTOR_TELEMETRY_COUNT

        packet = pack_motor_status(armed, data_valid, pwms)
        try:
            apm.push_broadcast(packet)
            self._last_push_t = now
            return True
        except Exception:
            # Ignore transient null pushBroadcastData callback
            return False


def debug_print_telemetry(
    telemetry: Optional["TelemetryData"],
    *,
    landing_active: bool = False,
    horiz_active: bool = False,
    vert_active: bool = False,
    person_track_on: bool = False,
) -> None:
    """Print a formatted 4-column terminal telemetry snapshot (for manual bench debugging)."""
    if not telemetry:
        return

    items: List[str] = []
    scalars = [
        "sys_disarm_flag", "sys_pre_arm_flag", "sys_failsafe_flag", "sys_apm_status",
        "cpu_temp", "battery_voltage", "battery_voltage_single", "gyro_cycle_time",
        "baro_temp", "baro_pressure_hpa", "baro_agl_altitude_cm", "rangefinder_agl_alt_cm",
        "accel_clipped_times", "accel_gforce", "att_euler_angle_yaw_v",
        "nav_relative_head", "nav_global_head", "nav_global_sat_count", "nav_gps_hdop",
    ]
    for s in scalars:
        val = telemetry.get(s)
        val_str = f"{val:.2f}" if isinstance(val, float) else str(val)
        items.append(f"{s}:{val_str}")

    arrays = {
        "accel_acc": "accel_acceleration",
        "accel_vibe": "accel_vibe",
        "accel_raw_g": "accel_raw_g",
        "att_quat": "att_quaternion",
        "att_euler": "att_euler_angle",
        "gyro_rate": "gyro_angle_rate",
        "mag_raw": "mag_raw_l",
        "nav_speed": "nav_speed",
        "nav_g_speed": "nav_global_speed",
        "nav_g_pos": "nav_global_pos",
        "nav_g_home": "nav_global_home",
        "nav_rel_pos": "nav_relative_pos",
    }
    for prefix, key in arrays.items():
        arr = telemetry.get(key)
        if isinstance(arr, list):
            for idx, val in enumerate(arr):
                val_str = f"{val:.2f}" if isinstance(val, float) else str(val)
                items.append(f"{prefix}[{idx}]:{val_str}")

    for chan_type in ("rc_channel_raw", "ef_channel_raw"):
        arr = telemetry.get(chan_type)
        prefix = "rc" if chan_type == "rc_channel_raw" else "ef"
        if isinstance(arr, list):
            for idx, val in enumerate(arr):
                if val is not None:
                    items.append(f"{prefix}[{idx}]:{val}")

    lines = [
        "\033[H\033[2J",
        "=== TELEMETRY MONITOR (4 ITEMS/LINE) ===",
        (
            f"LANDING STATE: {'ACTIVE' if landing_active else 'IDLE':<10} | "
            f"HORIZ_CTRL: {'ACTIVE' if horiz_active else 'IDLE'} | "
            f"VERT_CTRL: {'ACTIVE' if vert_active else 'IDLE'} | "
            f"PERSON_TRACK: {'ON' if person_track_on else 'OFF'}"
        ),
    ]

    recv_packets = telemetry.get("BroadcastRecv", [])
    recv_hex = ", ".join(p.hex().upper() for p in recv_packets) if recv_packets else "None"
    lines.append(f"LAST RECV UDP: {recv_hex:<25}")
    lines.append("---------------------------------------------------------------------------------")

    for i in range(0, len(items), 4):
        chunk = items[i : i + 4]
        lines.append(" | ".join(f"{item:<22}" for item in chunk))

    lines.append("=================================================================================")
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


g_motor_telemetry = MotorTelemetryPublisher()
