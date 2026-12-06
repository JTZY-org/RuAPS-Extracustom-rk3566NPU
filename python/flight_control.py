# /etc/rknn/flight_control.py
"""
Free-flight Position Hold & Standalone Speed Landing Controller.

Responsibilities:
  1. Relative horizontal position move (`0xD1` 5B): holds latched altitude, resets home origin within 10 cm.
  2. Vertical altitude hold (`0xD2` 3B): latches current XY so noisy nav XY does not drift, stops within 5 cm.
  3. Standalone speed landing (`0xB0` / `0xB1`): descends at +50 cm/s body Z; disarms after 2.0 s at <= 3 cm alt.
"""
from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, List, Optional, Tuple

import apm

if TYPE_CHECKING:
    from apm import TelemetryData

LANDING_DESCENT_CM_S = 50
LANDING_TOUCHDOWN_ALT_CM = 3.0
LANDING_TOUCHDOWN_HOLD_S = 2.0
HORIZ_ARRIVAL_RADIUS_CM = 10.0
VERT_ARRIVAL_TOLERANCE_CM = 5.0


def get_current_nav(telemetry: Optional["TelemetryData"]) -> Tuple[int, int, int, float]:
    """
    Extract current relative position (X, Y, Altitude in cm) from `nav_relative_pos`
    and Yaw angle (deg) from `att_euler_angle_yaw_v`.
    """
    cur_x, cur_y, cur_alt = 0, 0, 0
    if telemetry:
        nav_pos = telemetry.get("nav_relative_pos")
        if nav_pos and len(nav_pos) >= 3:
            cur_x = int(nav_pos[0]) if nav_pos[0] is not None else 0
            cur_y = int(nav_pos[1]) if nav_pos[1] is not None else 0
            cur_alt = int(nav_pos[2]) if nav_pos[2] is not None else 0

    cur_yaw = float(telemetry.get("att_euler_angle_yaw_v") or 0.0) if telemetry else 0.0
    return cur_x, cur_y, cur_alt, cur_yaw


class FlightController:
    """Manages free-flight relative XY move, vertical altitude move, and 50 cm/s landing."""

    def __init__(self) -> None:
        self.horiz_active: bool = False
        self.target_x: int = 0
        self.target_y: int = 0
        self.target_horiz_alt: Optional[int] = None

        self.vert_active: bool = False
        self.target_alt: Optional[int] = None
        self.target_vert_x: int = 0
        self.target_vert_y: int = 0

        self.landing_active: bool = False
        self.landing_start_time: Optional[float] = None

    def clear_position_targets(self) -> None:
        """Disable active horizontal/vertical position loops so speed loops are not fought."""
        self.horiz_active = False
        self.vert_active = False

    def reset_all(self) -> None:
        """Clear both position targets and active landing state (e.g., when entering Box Mode)."""
        self.horiz_active = False
        self.vert_active = False
        self.landing_active = False
        self.landing_start_time = None

    def start_horiz(
        self,
        target_x: int,
        target_y: int,
        telemetry: Optional["TelemetryData"],
        raw_hex: str = "",
    ) -> None:
        """Start relative XY move (`0xD1` 5B), latching current altitude and preempting VERT."""
        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        self.target_x = int(target_x)
        self.target_y = int(target_y)
        self.target_horiz_alt = cur_alt
        self.horiz_active = True
        self.vert_active = False

        sys.stdout.write(
            f"\n[Python] Received D1 raw={raw_hex} unpack=({self.target_x},{self.target_y}) cm | "
            f"nav=({cur_x},{cur_y},{cur_alt}) hold_alt={self.target_horiz_alt} yaw={cur_yaw:.1f} | "
            f"set_position({self.target_x},{self.target_y},{self.target_horiz_alt},{cur_yaw:.1f},reset=False) VERT cleared\n"
        )
        sys.stdout.flush()
        apm.set_position(self.target_x, self.target_y, self.target_horiz_alt, cur_yaw, False)

    def start_vert(
        self,
        raw_cmd: int,
        target_alt: int,
        telemetry: Optional["TelemetryData"],
        raw_hex: str = "",
        raw_bytes: Optional[List[int]] = None,
    ) -> None:
        """Start vertical altitude move (`0xD2` 3B), latching current XY and preempting HORIZ."""
        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        self.horiz_active = False
        self.target_alt = int(target_alt)
        self.target_vert_x = cur_x
        self.target_vert_y = cur_y
        self.vert_active = True

        sys.stdout.write(
            f"\n[Python] Received D2 raw={raw_hex} bytes={raw_bytes if raw_bytes is not None else []} "
            f"unpack=(cmd=0x{raw_cmd:02X}, alt={self.target_alt}) | "
            f"nav=({cur_x},{cur_y},alt={cur_alt}) yaw={cur_yaw:.1f} | "
            f"HORIZ cleared -> set_position({self.target_vert_x},{self.target_vert_y},{self.target_alt},{cur_yaw:.1f},reset=False)\n"
        )
        sys.stdout.flush()
        apm.set_position(self.target_vert_x, self.target_vert_y, self.target_alt, cur_yaw, False)

    def start_landing(self, cmd_id: int) -> None:
        """Begin standalone 50 cm/s descent (`0xB0 01` / `0xB1 01`)."""
        if not self.landing_active:
            sys.stdout.write(f"\n[Python] Received {cmd_id:02X} 01: Starting speed landing (50cm/s descent)\n")
            sys.stdout.flush()
            self.landing_active = True
            self.landing_start_time = None
            self.horiz_active = False
            self.vert_active = False

    def cancel_landing(self, cmd_id: int) -> None:
        """Cancel standalone speed landing (`0xB0 00` / `0xB1 00`)."""
        sys.stdout.write(f"\n[Python] Received {cmd_id:02X} 00: Canceling speed landing\n")
        sys.stdout.flush()
        self.landing_active = False
        self.landing_start_time = None

    def tick_position(self, telemetry: Optional["TelemetryData"], tracking_active: bool) -> None:
        """Continuous position tracking state machine for horizontal and vertical control."""
        if tracking_active or not telemetry or self.landing_active:
            return

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)

        if self.horiz_active:
            dist = math.hypot(cur_x - self.target_x, cur_y - self.target_y)
            hold_alt = self.target_horiz_alt if self.target_horiz_alt is not None else cur_alt
            if dist <= HORIZ_ARRIVAL_RADIUS_CM:
                sys.stdout.write(
                    f"\n[Python] Destination reached (dist={dist:.1f}cm <= 10cm). Resetting home origin.\n"
                )
                sys.stdout.flush()
                apm.set_position(0, 0, hold_alt, cur_yaw, True)
                self.horiz_active = False
                apm.set_position(0, 0, hold_alt, cur_yaw, False)
            else:
                apm.set_position(self.target_x, self.target_y, hold_alt, cur_yaw, False)

        elif self.vert_active and self.target_alt is not None:
            apm.set_position(self.target_vert_x, self.target_vert_y, self.target_alt, cur_yaw, False)
            if abs(cur_alt - self.target_alt) <= VERT_ARRIVAL_TOLERANCE_CM:
                sys.stdout.write(
                    f"\n[Python] Vertical altitude reached: cur={cur_alt}cm target={self.target_alt}cm "
                    f"hold_xy=({self.target_vert_x},{self.target_vert_y})\n"
                )
                sys.stdout.flush()
                self.vert_active = False

    def tick_landing(self, telemetry: Optional["TelemetryData"], current_time: float) -> None:
        """Execute descent at 50 cm/s until ground touch-down holds for 2.0 s, then disarm."""
        if not self.landing_active:
            return

        apm.set_speed(0, 0, LANDING_DESCENT_CM_S, 0.0)

        nav_relative_pos = telemetry.get("nav_relative_pos") if telemetry else None
        if nav_relative_pos and len(nav_relative_pos) >= 3 and nav_relative_pos[2] is not None:
            current_alt = nav_relative_pos[2]
            if current_alt <= LANDING_TOUCHDOWN_ALT_CM:
                if self.landing_start_time is None:
                    self.landing_start_time = current_time
                elif (current_time - self.landing_start_time) >= LANDING_TOUCHDOWN_HOLD_S:
                    sys.stdout.write("\n[Python] Landing completed. Disarming flight controller.\n")
                    sys.stdout.flush()
                    apm.disarm()
                    apm.set_speed(0, 0, 0, 0.0)
                    self.landing_active = False
                    self.landing_start_time = None
            else:
                self.landing_start_time = None


g_flight_controller = FlightController()
