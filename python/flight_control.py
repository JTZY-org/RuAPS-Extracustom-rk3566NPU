# /etc/rknn/flight_control.py
"""
Embodied Free-Flight Navigation, Heading, Timed Velocity & Speed Landing Controller.

Responsibilities:
  1. Universal Hover / Stop-All Brake (`0xCF` 2B): cancels all motion & latches current XYZ+Yaw hover.
  2. Relative horizontal position move (`0xD1` 5B): holds latched altitude, resets home origin within 10 cm.
  3. Vertical altitude hold (`0xD2` 3B): latches current XY, stops within 5 cm.
  4. Closed-loop Yaw Turn (`0xD7` 4B/6B): relative unwrapped rotation up to +-360 deg (panoramic scan)
     or absolute compass heading, slew-limited at 200 Hz -> 1000 Hz RT smoother with exact 0.0f YawHold latch.
  5. Watchdog-protected 4D Timed Velocity (`0xD8` 11B): smooth `(vx, vy, vz, yaw_rate)` with mandatory
     `duration_ms` auto-hover expiry and `< 25 cm` sonar AGL ground-proximity guard.
  6. Coordinated 4D Relative Pose Move (`0xD9` 9B) & ER2 Spatial Pointing Align+Step (`0xDA` 8B):
     2-stage closed-loop execution (3D translation + heading turn, or bearing turn + forward step).
  7. Standalone speed landing (`0xB0` / `0xB1`): descends at +50 cm/s body Z; disarms after 2.0 s at <= 3 cm alt.
  8. Downlink `0xFD 0x07` (`pack_nav_status`, 12B LE): urgent transition bursts + 4 Hz active progress.
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import TYPE_CHECKING, List, Optional, Tuple

import apm
from protocol import (
    ACTIVE_MODE_LANDING,
    ACTIVE_MODE_NAV_POS,
    ACTIVE_MODE_NONE,
    ACTIVE_MODE_TIMED_VEL,
    ACTIVE_MODE_YAW_TURN,
    CmdID,
    NAV_FLAG_ARMED,
    NAV_FLAG_LOW_AGL,
    NAV_STATE_ARRIVED,
    NAV_STATE_IDLE,
    NAV_STATE_REJECTED,
    NAV_STATE_RUNNING,
    NAV_STATE_STOPPED,
    YAW_MODE_ABSOLUTE,
    YAW_MODE_RELATIVE,
    YAW_MODE_STOP,
    pack_nav_status,
)
from target_perception import slew_limit

if TYPE_CHECKING:
    from apm import TelemetryData

APS_CONFIG_CANDIDATE_PATHS = (
    "/etc/APSconfig.json",
    "/usr/etc/APSconfig.json",
    "/etc/rknn/APSconfig.json",
)

# Position & Altitude Envelope Limits
MAX_STEP_XY_CM = 500
MIN_TARGET_ALT_CM = 20
MAX_TARGET_ALT_CM = 400
HORIZ_ARRIVAL_RADIUS_CM = 10.0
VERT_ARRIVAL_TOLERANCE_CM = 5.0
HOME_RESET_SETTLE_S = 0.060  # Gate arrival check briefly after reset_home=True so _NAV_Relative_Pos updates

# Closed-Loop Yaw Turn Parameters (+CW right, matching APMControllerSpeed yawdegs > 0)
MAX_REL_YAW_TURN_DEG = 360.0
YAW_TURN_KP_DPS_PER_DEG = 1.8
YAW_TURN_DEFAULT_MAX_DPS = 45.0
YAW_TURN_MIN_MAX_DPS = 10.0
YAW_TURN_HARD_CAP_DPS = 60.0
YAW_TURN_SLEW_DPS2 = 160.0
YAW_TURN_TOLERANCE_DEG = 2.0
YAW_TURN_SETTLE_DPS = 8.0
YAW_TURN_TIMEOUT_S = 20.0

# Watchdog-Protected Timed Velocity Parameters (0xD8)
DEFAULT_MAX_XY_SPEED_CM_S = 50.0
HARD_MAX_XY_SPEED_CM_S = 80.0
MAX_VZ_SPEED_CM_S = 40.0
MAX_VEL_YAW_DPS = 60.0
VEL_SLEW_XY_CM_S2 = 180.0
VEL_SLEW_Z_CM_S2 = 100.0
VEL_SLEW_YAW_DPS2 = 160.0
VEL_MIN_DURATION_MS = 50
VEL_MAX_DURATION_MS = 3000
LOW_AGL_GUARD_CM = 25.0

# Standalone Landing Parameters
LANDING_DESCENT_CM_S = 50
LANDING_TOUCHDOWN_ALT_CM = 3.0
LANDING_TOUCHDOWN_HOLD_S = 2.0

# Downlink 0xFD 0x07 Periodic Progress Interval while RUNNING (4 Hz; 0 Hz when IDLE)
NAV_STATUS_INTERVAL_S = 0.250


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def wrap_deg_180(deg: float) -> float:
    """Wrap angle in degrees to [-180.0, +180.0)."""
    res = math.fmod(deg + 180.0, 360.0)
    if res < 0.0:
        res += 360.0
    return res - 180.0


def load_max_nav_xy_speed_cm_s(config_paths=APS_CONFIG_CANDIDATE_PATHS) -> float:
    """Read `NAVPID._flag_PID_Pos_Speed_Max` from `/etc/APSconfig.json` (fallback 50.0 cm/s)."""
    for path in config_paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            apm_cfg = cfg.get("APMConfig", cfg) if isinstance(cfg, dict) else {}
            nav_pid = apm_cfg.get("NAVPID", {}) if isinstance(apm_cfg, dict) else {}
            raw = nav_pid.get("_flag_PID_Pos_Speed_Max")
            if raw is not None and math.isfinite(float(raw)) and float(raw) > 5.0:
                return _clamp(float(raw), 10.0, HARD_MAX_XY_SPEED_CM_S)
        except Exception:
            continue
    return DEFAULT_MAX_XY_SPEED_CM_S


def get_current_nav(telemetry: Optional["TelemetryData"]) -> Tuple[int, int, int, float]:
    """
    Extract current relative position (X, Y, Altitude in cm) from `nav_relative_pos`
    and Virtual Yaw angle (`YawV`, +-180 deg CCW+) from `att_euler_angle_yaw_v`.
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


def extract_cw_heading_deg(telemetry: Optional["TelemetryData"]) -> Optional[float]:
    """
    Extract continuous CW+ heading in [-180, +180) deg matching `APMControllerSpeed` `yawdegs > 0` (CW right).
    Note: On host FC, `(YawV + attitude[2]) mod 360 == 0` (`YawV` is pure-gyro CCW+, `attitude[2]` is CW+).
    Prefer `-YawV` to avoid indoor magnetometer jumps, falling back to `+att_euler_angle[2]`.
    """
    if not telemetry:
        return None
    yaw_v = telemetry.get("att_euler_angle_yaw_v")
    if yaw_v is not None:
        try:
            fval = float(yaw_v)
            if math.isfinite(fval):
                return wrap_deg_180(-fval)
        except (TypeError, ValueError):
            pass
    euler = telemetry.get("att_euler_angle")
    if isinstance(euler, (list, tuple)) and len(euler) >= 3 and euler[2] is not None:
        try:
            eval2 = float(euler[2])
            if math.isfinite(eval2):
                return wrap_deg_180(eval2)
        except (TypeError, ValueError):
            pass
    return None


class FlightController:
    """Manages embodied 3D/4D position moves, closed-loop yaw turns, timed velocity, hover brake & landing."""

    def __init__(self) -> None:
        self.max_xy_speed_cm_s: float = load_max_nav_xy_speed_cm_s()

        # Position & altitude loop state (0xD1 5B / 0xD2 3B / 0xD9 Stage 1 / 0xDA Stage 2)
        self.horiz_active: bool = False
        self.target_x: int = 0
        self.target_y: int = 0
        self.target_horiz_alt: Optional[int] = None

        self.vert_active: bool = False
        self.target_alt: Optional[int] = None
        self.target_vert_x: int = 0
        self.target_vert_y: int = 0
        self._pos_home_reset_t: Optional[float] = None
        self._post_pos_dyaw_deg: float = 0.0

        # Closed-loop heading turn state (0xD7 / 0xD9 Stage 2 / 0xDA Stage 1)
        self.yaw_active: bool = False
        self.yaw_remaining_deg: float = 0.0
        self._yaw_prev_cw_deg: Optional[float] = None
        self.cmd_yaw_rate_dps: float = 0.0
        self._yaw_max_rate_dps: float = YAW_TURN_DEFAULT_MAX_DPS
        self._yaw_start_t: float = 0.0
        self._post_yaw_forward_cm: int = 0

        # Watchdog-protected 4D Timed Velocity state (0xD8)
        self.vel_active: bool = False
        self.vel_deadline_t: float = 0.0
        self._tgt_vx_cms: float = 0.0
        self._tgt_vy_cms: float = 0.0
        self._tgt_vz_cms: float = 0.0
        self._tgt_vyaw_dps: float = 0.0
        self.cmd_vx_cms: float = 0.0
        self.cmd_vy_cms: float = 0.0
        self.cmd_vz_cms: float = 0.0
        self.low_agl_guard_active: bool = False

        # Standalone landing state (0xB0 / 0xB1)
        self.landing_active: bool = False
        self.landing_start_time: Optional[float] = None

        # Shared timing & 0xFD 0x07 downlink skill status
        self._last_tick_t: Optional[float] = None
        self.last_skill_id: int = 0
        self.skill_state: int = NAV_STATE_IDLE
        self._rem_x: int = 0
        self._rem_y: int = 0
        self._rem_z: int = 0
        self._rem_yaw_ddeg: int = 0
        self._urgent_nav_burst: int = 0
        self._last_nav_pub_t: Optional[float] = None

    @property
    def is_motion_active(self) -> bool:
        return (
            self.horiz_active
            or self.vert_active
            or self.yaw_active
            or self.vel_active
            or self.landing_active
        )

    @property
    def active_mode_code(self) -> int:
        if self.landing_active:
            return ACTIVE_MODE_LANDING
        if self.vel_active:
            return ACTIVE_MODE_TIMED_VEL
        if self.yaw_active:
            return ACTIVE_MODE_YAW_TURN
        if self.horiz_active or self.vert_active:
            return ACTIVE_MODE_NAV_POS
        return ACTIVE_MODE_NONE

    @property
    def has_urgent_nav_status(self) -> bool:
        return self._urgent_nav_burst > 0

    def _set_nav_status(
        self,
        skill_id: int,
        state: int,
        rem_x: int = 0,
        rem_y: int = 0,
        rem_z: int = 0,
        rem_yaw_ddeg: int = 0,
        urgent: bool = True,
    ) -> None:
        self.last_skill_id = int(skill_id) & 0xFF
        self.skill_state = int(state) & 0x0F
        self._rem_x = int(rem_x)
        self._rem_y = int(rem_y)
        self._rem_z = int(rem_z)
        self._rem_yaw_ddeg = int(rem_yaw_ddeg)
        if urgent:
            self._urgent_nav_burst = 2

    def _clear_non_landing_states(self) -> None:
        self.horiz_active = False
        self.vert_active = False
        self._pos_home_reset_t = None
        self._post_pos_dyaw_deg = 0.0

        self.yaw_active = False
        self.yaw_remaining_deg = 0.0
        self._yaw_prev_cw_deg = None
        self.cmd_yaw_rate_dps = 0.0
        self._post_yaw_forward_cm = 0

        self.vel_active = False
        self.vel_deadline_t = 0.0
        self._tgt_vx_cms = 0.0
        self._tgt_vy_cms = 0.0
        self._tgt_vz_cms = 0.0
        self._tgt_vyaw_dps = 0.0
        self.cmd_vx_cms = 0.0
        self.cmd_vy_cms = 0.0
        self.cmd_vz_cms = 0.0
        self.low_agl_guard_active = False

    def clear_position_targets(self) -> None:
        """Disable active navigation/yaw/velocity skills so visual tracking speed loops are not fought."""
        was_running = self.horiz_active or self.vert_active or self.yaw_active or self.vel_active
        self._clear_non_landing_states()
        if was_running and not self.landing_active:
            self.skill_state = NAV_STATE_IDLE

    def reset_all(self) -> None:
        """Clear all navigation, yaw, velocity, and landing states (e.g., entering Box Mode or Disarm)."""
        self._clear_non_landing_states()
        self.landing_active = False
        self.landing_start_time = None
        self.skill_state = NAV_STATE_IDLE

    # ------------------------------------------------------------------
    # 1. Universal E-Stop / Hover Brake (0xCF)
    # ------------------------------------------------------------------
    def hover_stop(self, reason: str = "0xCF") -> None:
        """Immediately halt all flight motion/landing and latch zero-speed hover (`YawHold` ON)."""
        self.reset_all()
        apm.set_speed(0.0, 0.0, 0.0, 0.0)
        self._set_nav_status(int(CmdID.HOVER_STOP), NAV_STATE_STOPPED, urgent=True)
        sys.stdout.write(f"\n[Python] HOVER_STOP ({reason}): all motion canceled, speed zeroed\n")
        sys.stdout.flush()

    # ------------------------------------------------------------------
    # 2. 3D / 4D Closed-Loop Position & Altitude Moves (0xD1 5B, 0xD2, 0xD9)
    # ------------------------------------------------------------------
    def start_horiz(
        self,
        target_x: int,
        target_y: int,
        telemetry: Optional["TelemetryData"],
        raw_hex: str = "",
        now: Optional[float] = None,
        skill_id: int = int(CmdID.POS_REL_HORIZ),
    ) -> None:
        """Start relative XY move (`0xD1` 5B), latching current altitude and resetting drifted XY home if needed."""
        self._clear_non_landing_states()
        self.landing_active = False
        self.landing_start_time = None

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        self.target_x = int(_clamp(float(target_x), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        self.target_y = int(_clamp(float(target_y), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        self.target_horiz_alt = cur_alt
        self.horiz_active = True

        # If prior speed-mode flight left residual _NAV_Relative_Pos drift, reset local XY origin cleanly
        if abs(cur_x) > 15 or abs(cur_y) > 15:
            apm.set_position(0, 0, self.target_horiz_alt, cur_yaw, True)
            if now is not None:
                self._pos_home_reset_t = now

        sys.stdout.write(
            f"\n[Python] Received D1 raw={raw_hex} unpack=({self.target_x},{self.target_y}) cm | "
            f"nav=({cur_x},{cur_y},{cur_alt}) hold_alt={self.target_horiz_alt} yaw={cur_yaw:.1f} | "
            f"set_position({self.target_x},{self.target_y},{self.target_horiz_alt},{cur_yaw:.1f},reset=False)\n"
        )
        sys.stdout.flush()
        apm.set_position(self.target_x, self.target_y, self.target_horiz_alt, cur_yaw, False)
        self._set_nav_status(
            skill_id,
            NAV_STATE_RUNNING,
            rem_x=self.target_x,
            rem_y=self.target_y,
            rem_z=0,
            urgent=True,
        )

    def start_vert(
        self,
        raw_cmd: int,
        target_alt: int,
        telemetry: Optional["TelemetryData"],
        raw_hex: str = "",
        raw_bytes: Optional[List[int]] = None,
    ) -> None:
        """Start vertical altitude move (`0xD2` 3B), latching current XY within safe altitude bounds."""
        self._clear_non_landing_states()
        self.landing_active = False
        self.landing_start_time = None

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        self.target_alt = int(_clamp(float(target_alt), MIN_TARGET_ALT_CM, MAX_TARGET_ALT_CM))
        self.target_vert_x = cur_x
        self.target_vert_y = cur_y
        self.vert_active = True

        sys.stdout.write(
            f"\n[Python] Received D2 raw={raw_hex} bytes={raw_bytes if raw_bytes is not None else []} "
            f"unpack=(cmd=0x{raw_cmd:02X}, alt={self.target_alt}) | "
            f"nav=({cur_x},{cur_y},alt={cur_alt}) yaw={cur_yaw:.1f} | "
            f"set_position({self.target_vert_x},{self.target_vert_y},{self.target_alt},{cur_yaw:.1f},reset=False)\n"
        )
        sys.stdout.flush()
        apm.set_position(self.target_vert_x, self.target_vert_y, self.target_alt, cur_yaw, False)
        self._set_nav_status(
            int(CmdID.POS_VERT),
            NAV_STATE_RUNNING,
            rem_z=self.target_alt - cur_alt,
            urgent=True,
        )

    def start_pose_rel(
        self,
        dx_cm: int,
        dy_cm: int,
        dz_cm: int,
        dyaw_ddeg: int,
        telemetry: Optional["TelemetryData"],
        now: float,
    ) -> None:
        """
        Coordinated 4D Relative Pose Move (`0xD9` 9B: `dx_cm, dy_cm, dz_cm, dyaw_ddeg`).
        Stage 1: Translate `(dx_cm, dy_cm, cur_alt + dz_cm)` simultaneously in current body frame.
        Stage 2: Once 3D translation arrives & latches XY home, rotate `dyaw_ddeg` (`0.1 deg`, +CW).
        """
        self._clear_non_landing_states()
        self.landing_active = False
        self.landing_start_time = None

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        clamped_dx = int(_clamp(float(dx_cm), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        clamped_dy = int(_clamp(float(dy_cm), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        target_alt = (
            int(_clamp(float(cur_alt + int(dz_cm)), MIN_TARGET_ALT_CM, MAX_TARGET_ALT_CM))
            if int(dz_cm) != 0
            else cur_alt
        )
        dyaw_deg = _clamp(float(dyaw_ddeg) * 0.1, -MAX_REL_YAW_TURN_DEG, MAX_REL_YAW_TURN_DEG)

        has_xy = abs(clamped_dx) > 0 or abs(clamped_dy) > 0
        has_z = abs(target_alt - cur_alt) > int(VERT_ARRIVAL_TOLERANCE_CM)

        if not has_xy and not has_z:
            if abs(dyaw_deg) > YAW_TURN_TOLERANCE_DEG:
                self.start_yaw_turn(
                    mode=YAW_MODE_RELATIVE,
                    angle_ddeg=int(round(dyaw_deg * 10.0)),
                    telemetry=telemetry,
                    now=now,
                    skill_id=int(CmdID.POSE_REL_4D),
                )
            else:
                apm.set_speed(0.0, 0.0, 0.0, 0.0)
                self._set_nav_status(int(CmdID.POSE_REL_4D), NAV_STATE_ARRIVED, urgent=True)
            return

        self._post_pos_dyaw_deg = dyaw_deg
        if has_xy:
            self.target_x = clamped_dx
            self.target_y = clamped_dy
            self.target_horiz_alt = target_alt
            self.horiz_active = True
            self.vert_active = has_z
            self.target_alt = target_alt
            if abs(cur_x) > 5 or abs(cur_y) > 5:
                apm.set_position(0, 0, target_alt, cur_yaw, True)
                self._pos_home_reset_t = now
            apm.set_position(self.target_x, self.target_y, target_alt, cur_yaw, False)
        else:
            self.target_alt = target_alt
            self.target_vert_x = cur_x
            self.target_vert_y = cur_y
            self.vert_active = True
            apm.set_position(cur_x, cur_y, target_alt, cur_yaw, False)

        sys.stdout.write(
            f"\n[Python] POSE_REL_4D start: dx={clamped_dx}cm dy={clamped_dy}cm "
            f"alt={cur_alt}->{target_alt}cm post_dyaw={dyaw_deg:+.1f}deg\n"
        )
        sys.stdout.flush()
        self._set_nav_status(
            int(CmdID.POSE_REL_4D),
            NAV_STATE_RUNNING,
            rem_x=clamped_dx,
            rem_y=clamped_dy,
            rem_z=target_alt - cur_alt,
            rem_yaw_ddeg=int(round(dyaw_deg * 10.0)),
            urgent=True,
        )

    # ------------------------------------------------------------------
    # 3. Closed-Loop Yaw Turn (0xD7 / 0xD9 Stage 2 / 0xDA Stage 1)
    # ------------------------------------------------------------------
    def start_yaw_turn(
        self,
        mode: int,
        angle_ddeg: int,
        telemetry: Optional["TelemetryData"],
        now: float,
        max_rate_dps: Optional[int] = None,
        post_forward_cm: int = 0,
        skill_id: int = int(CmdID.YAW_TURN),
    ) -> None:
        """
        Start closed-loop heading turn (`0xD7`):
          - `YAW_MODE_STOP` (`0x00`): stop yaw rotation immediately and latch current heading.
          - `YAW_MODE_RELATIVE` (`0x01`): unwrapped relative turn `angle_ddeg * 0.1` deg (+CW, -CCW, +-360 deg).
          - `YAW_MODE_ABSOLUTE` (`0x02`): shortest-path turn to compass heading `angle_ddeg * 0.1` deg (CW+).
        """
        if mode == YAW_MODE_STOP:
            self._clear_non_landing_states()
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self._set_nav_status(skill_id, NAV_STATE_STOPPED, urgent=True)
            return

        cw_heading = extract_cw_heading_deg(telemetry)
        if cw_heading is None:
            self._set_nav_status(skill_id, NAV_STATE_REJECTED, urgent=True)
            return

        self._clear_non_landing_states()
        self.landing_active = False
        self.landing_start_time = None

        if mode == YAW_MODE_ABSOLUTE:
            target_cw = wrap_deg_180(float(angle_ddeg) * 0.1)
            rem_deg = wrap_deg_180(target_cw - cw_heading)
        else:
            rem_deg = _clamp(float(angle_ddeg) * 0.1, -MAX_REL_YAW_TURN_DEG, MAX_REL_YAW_TURN_DEG)

        fwd_cm = int(_clamp(float(post_forward_cm), 0.0, MAX_STEP_XY_CM))
        if abs(rem_deg) <= YAW_TURN_TOLERANCE_DEG:
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            if fwd_cm > 0:
                self.start_horiz(fwd_cm, 0, telemetry, raw_hex="chain_fwd", now=now, skill_id=skill_id)
            else:
                self._set_nav_status(skill_id, NAV_STATE_ARRIVED, urgent=True)
            return

        rate_cap = (
            _clamp(float(max_rate_dps), YAW_TURN_MIN_MAX_DPS, YAW_TURN_HARD_CAP_DPS)
            if (max_rate_dps is not None and max_rate_dps > 0)
            else YAW_TURN_DEFAULT_MAX_DPS
        )

        self.yaw_active = True
        self.yaw_remaining_deg = rem_deg
        self._yaw_prev_cw_deg = cw_heading
        self.cmd_yaw_rate_dps = 0.0
        self._yaw_max_rate_dps = rate_cap
        self._yaw_start_t = now
        self._post_yaw_forward_cm = fwd_cm

        sys.stdout.write(
            f"\n[Python] YAW_TURN start (mode={mode}, cur_cw={cw_heading:+.1f}deg, "
            f"rem={rem_deg:+.1f}deg, max_rate={rate_cap:.0f}dps, post_fwd={fwd_cm}cm)\n"
        )
        sys.stdout.flush()
        self._set_nav_status(
            skill_id,
            NAV_STATE_RUNNING,
            rem_x=fwd_cm,
            rem_yaw_ddeg=int(round(rem_deg * 10.0)),
            urgent=True,
        )

    # ------------------------------------------------------------------
    # 4. Watchdog-Protected 4D Timed Velocity (0xD8)
    # ------------------------------------------------------------------
    def start_timed_velocity(
        self,
        vx_cms: int,
        vy_cms: int,
        vz_cms: int,
        yaw_rate_ddps: int,
        duration_ms: int,
        now: float,
    ) -> None:
        """
        Stream body-frame `(vx, vy, vz, yaw_rate)` for at most `duration_ms` (`50..3000 ms`).
        Auto-brakes to `set_speed(0, 0, 0, 0)` on expiry so network lag/drop can never cause flyaway.
        """
        if duration_ms <= 0 or (vx_cms == 0 and vy_cms == 0 and vz_cms == 0 and yaw_rate_ddps == 0):
            self._clear_non_landing_states()
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self._set_nav_status(int(CmdID.TIMED_VELOCITY), NAV_STATE_STOPPED, urgent=True)
            return

        was_vel = self.vel_active
        prev_vx, prev_vy, prev_vz, prev_vyaw = (
            (self.cmd_vx_cms, self.cmd_vy_cms, self.cmd_vz_cms, self.cmd_yaw_rate_dps)
            if was_vel
            else (0.0, 0.0, 0.0, 0.0)
        )
        self._clear_non_landing_states()
        self.landing_active = False
        self.landing_start_time = None

        xy_cap = self.max_xy_speed_cm_s
        self.vel_active = True
        self._tgt_vx_cms = _clamp(float(vx_cms), -xy_cap, xy_cap)
        self._tgt_vy_cms = _clamp(float(vy_cms), -xy_cap, xy_cap)
        self._tgt_vz_cms = _clamp(float(vz_cms), -MAX_VZ_SPEED_CM_S, MAX_VZ_SPEED_CM_S)
        self._tgt_vyaw_dps = _clamp(float(yaw_rate_ddps) * 0.1, -MAX_VEL_YAW_DPS, MAX_VEL_YAW_DPS)
        self.cmd_vx_cms = prev_vx
        self.cmd_vy_cms = prev_vy
        self.cmd_vz_cms = prev_vz
        self.cmd_yaw_rate_dps = prev_vyaw

        dur_clamped_ms = int(_clamp(float(duration_ms), VEL_MIN_DURATION_MS, VEL_MAX_DURATION_MS))
        self.vel_deadline_t = now + (dur_clamped_ms / 1000.0)

        self._set_nav_status(
            int(CmdID.TIMED_VELOCITY),
            NAV_STATE_RUNNING,
            rem_x=int(round(self._tgt_vx_cms)),
            rem_y=int(round(self._tgt_vy_cms)),
            rem_z=int(round(self._tgt_vz_cms)),
            rem_yaw_ddeg=dur_clamped_ms // 10,
            urgent=not was_vel,
        )

    # ------------------------------------------------------------------
    # 5. Standalone Speed Landing (0xB0 / 0xB1)
    # ------------------------------------------------------------------
    def start_landing(self, cmd_id: int) -> None:
        """Begin standalone 50 cm/s descent (`0xB0 01` / `0xB1 01`)."""
        self._clear_non_landing_states()
        if not self.landing_active:
            sys.stdout.write(f"\n[Python] Received {cmd_id:02X} 01: Starting speed landing (50cm/s descent)\n")
            sys.stdout.flush()
            self.landing_active = True
            self.landing_start_time = None
            self._set_nav_status(int(cmd_id), NAV_STATE_RUNNING, rem_z=LANDING_DESCENT_CM_S, urgent=True)

    def cancel_landing(self, cmd_id: int) -> None:
        """Cancel standalone speed landing (`0xB0 00` / `0xB1 00`) and brake descent immediately."""
        sys.stdout.write(f"\n[Python] Received {cmd_id:02X} 00: Canceling speed landing\n")
        sys.stdout.flush()
        was_landing = self.landing_active
        self.landing_active = False
        self.landing_start_time = None
        if was_landing:
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self._set_nav_status(int(cmd_id), NAV_STATE_STOPPED, urgent=True)

    # ------------------------------------------------------------------
    # 6. 200 Hz Closed-Loop Execution Ticks
    # ------------------------------------------------------------------
    def tick_position(
        self,
        telemetry: Optional["TelemetryData"],
        tracking_active: bool,
        now: Optional[float] = None,
    ) -> None:
        """200 Hz state machine for 3D/4D position moves, closed-loop yaw turns, and timed velocity."""
        cur_t = now if now is not None else 0.0
        dt = 0.005 if (self._last_tick_t is None or now is None) else _clamp(cur_t - self._last_tick_t, 0.001, 0.25)
        if now is not None:
            self._last_tick_t = cur_t

        if tracking_active or not telemetry or self.landing_active:
            return

        if self.vel_active:
            self._tick_timed_velocity(telemetry, cur_t, dt)
            return

        if self.yaw_active:
            self._tick_yaw_turn(telemetry, cur_t, dt)
            return

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        in_settle = (
            self._pos_home_reset_t is not None
            and now is not None
            and (cur_t - self._pos_home_reset_t) < HOME_RESET_SETTLE_S
        )

        if self.horiz_active:
            rem_dx = self.target_x - cur_x
            rem_dy = self.target_y - cur_y
            dist = math.hypot(rem_dx, rem_dy)
            hold_alt = self.target_horiz_alt if self.target_horiz_alt is not None else cur_alt
            rem_dz = hold_alt - cur_alt
            alt_ok = (not self.vert_active) or (abs(rem_dz) <= VERT_ARRIVAL_TOLERANCE_CM)

            self._rem_x = int(round(rem_dx))
            self._rem_y = int(round(rem_dy))
            self._rem_z = int(round(rem_dz))

            if (not in_settle) and dist <= HORIZ_ARRIVAL_RADIUS_CM and alt_ok:
                sys.stdout.write(
                    f"\n[Python] Destination reached (dist={dist:.1f}cm <= 10cm, alt={cur_alt}cm). Resetting home origin.\n"
                )
                sys.stdout.flush()
                apm.set_position(0, 0, hold_alt, cur_yaw, True)
                self.horiz_active = False
                self.vert_active = False
                self._pos_home_reset_t = None
                apm.set_position(0, 0, hold_alt, cur_yaw, False)

                post_dyaw = self._post_pos_dyaw_deg
                self._post_pos_dyaw_deg = 0.0
                if abs(post_dyaw) > YAW_TURN_TOLERANCE_DEG:
                    self.start_yaw_turn(
                        mode=YAW_MODE_RELATIVE,
                        angle_ddeg=int(round(post_dyaw * 10.0)),
                        telemetry=telemetry,
                        now=cur_t,
                        skill_id=self.last_skill_id or int(CmdID.POSE_REL_4D),
                    )
                else:
                    self._set_nav_status(
                        self.last_skill_id or int(CmdID.POS_REL_HORIZ),
                        NAV_STATE_ARRIVED,
                        urgent=True,
                    )
            else:
                apm.set_position(self.target_x, self.target_y, hold_alt, cur_yaw, False)

        elif self.vert_active and self.target_alt is not None:
            apm.set_position(self.target_vert_x, self.target_vert_y, self.target_alt, cur_yaw, False)
            rem_dz = self.target_alt - cur_alt
            self._rem_z = int(round(rem_dz))
            if abs(rem_dz) <= VERT_ARRIVAL_TOLERANCE_CM:
                sys.stdout.write(
                    f"\n[Python] Vertical altitude reached: cur={cur_alt}cm target={self.target_alt}cm "
                    f"hold_xy=({self.target_vert_x},{self.target_vert_y})\n"
                )
                sys.stdout.flush()
                self.vert_active = False
                post_dyaw = self._post_pos_dyaw_deg
                self._post_pos_dyaw_deg = 0.0
                if abs(post_dyaw) > YAW_TURN_TOLERANCE_DEG:
                    self.start_yaw_turn(
                        mode=YAW_MODE_RELATIVE,
                        angle_ddeg=int(round(post_dyaw * 10.0)),
                        telemetry=telemetry,
                        now=cur_t,
                        skill_id=self.last_skill_id or int(CmdID.POSE_REL_4D),
                    )
                else:
                    self._set_nav_status(
                        self.last_skill_id or int(CmdID.POS_VERT),
                        NAV_STATE_ARRIVED,
                        urgent=True,
                    )

    def _tick_yaw_turn(self, telemetry: "TelemetryData", now: float, dt: float) -> None:
        cw_heading = extract_cw_heading_deg(telemetry)
        if cw_heading is None or (now > 0.0 and (now - self._yaw_start_t) > YAW_TURN_TIMEOUT_S):
            self.yaw_active = False
            self.cmd_yaw_rate_dps = 0.0
            self._post_yaw_forward_cm = 0
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self._set_nav_status(self.last_skill_id or int(CmdID.YAW_TURN), NAV_STATE_STOPPED, urgent=True)
            return

        if self._yaw_prev_cw_deg is not None:
            step_turned = wrap_deg_180(cw_heading - self._yaw_prev_cw_deg)
            self.yaw_remaining_deg -= step_turned
        self._yaw_prev_cw_deg = cw_heading
        self._rem_yaw_ddeg = int(round(self.yaw_remaining_deg * 10.0))

        if abs(self.yaw_remaining_deg) <= YAW_TURN_TOLERANCE_DEG and abs(self.cmd_yaw_rate_dps) <= YAW_TURN_SETTLE_DPS:
            fwd_cm = self._post_yaw_forward_cm
            skill_done = self.last_skill_id or int(CmdID.YAW_TURN)
            self.yaw_active = False
            self.yaw_remaining_deg = 0.0
            self.cmd_yaw_rate_dps = 0.0
            self._post_yaw_forward_cm = 0
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            sys.stdout.write(f"\n[Python] YAW_TURN reached target heading (cw={cw_heading:+.1f}deg)\n")
            sys.stdout.flush()
            if fwd_cm > 0:
                self.start_horiz(fwd_cm, 0, telemetry, raw_hex="chain_fwd", now=now, skill_id=skill_done)
            else:
                self._set_nav_status(skill_done, NAV_STATE_ARRIVED, urgent=True)
            return

        desired_rate = _clamp(
            self.yaw_remaining_deg * YAW_TURN_KP_DPS_PER_DEG,
            -self._yaw_max_rate_dps,
            self._yaw_max_rate_dps,
        )
        self.cmd_yaw_rate_dps = slew_limit(self.cmd_yaw_rate_dps, desired_rate, YAW_TURN_SLEW_DPS2, dt)
        apm.set_speed(0.0, 0.0, 0.0, float(self.cmd_yaw_rate_dps))

    def _tick_timed_velocity(self, telemetry: "TelemetryData", now: float, dt: float) -> None:
        if now >= self.vel_deadline_t:
            self.vel_active = False
            self.cmd_vx_cms = 0.0
            self.cmd_vy_cms = 0.0
            self.cmd_vz_cms = 0.0
            self.cmd_yaw_rate_dps = 0.0
            self.low_agl_guard_active = False
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self._set_nav_status(int(CmdID.TIMED_VELOCITY), NAV_STATE_ARRIVED, urgent=True)
            return

        tgt_vx = self._tgt_vx_cms
        tgt_vy = self._tgt_vy_cms
        tgt_vz = self._tgt_vz_cms
        tgt_vyaw = self._tgt_vyaw_dps

        # Low-AGL (< 25 cm sonar) ground-proximity safety inhibit: block XY drift & downward descent
        sonar = telemetry.get("rangefinder_agl_alt_cm")
        low_agl = False
        if sonar is not None:
            try:
                sval = float(sonar)
                if math.isfinite(sval) and 0.0 < sval < LOW_AGL_GUARD_CM:
                    low_agl = True
            except (TypeError, ValueError):
                pass
        self.low_agl_guard_active = low_agl
        if low_agl:
            tgt_vx = 0.0
            tgt_vy = 0.0
            tgt_vz = min(0.0, tgt_vz)

        self.cmd_vx_cms = slew_limit(self.cmd_vx_cms, tgt_vx, VEL_SLEW_XY_CM_S2, dt)
        self.cmd_vy_cms = slew_limit(self.cmd_vy_cms, tgt_vy, VEL_SLEW_XY_CM_S2, dt)
        self.cmd_vz_cms = slew_limit(self.cmd_vz_cms, tgt_vz, VEL_SLEW_Z_CM_S2, dt)
        self.cmd_yaw_rate_dps = slew_limit(self.cmd_yaw_rate_dps, tgt_vyaw, VEL_SLEW_YAW_DPS2, dt)

        rem_ms = max(0, int(round((self.vel_deadline_t - now) * 1000.0)))
        self._rem_x = int(round(self.cmd_vx_cms))
        self._rem_y = int(round(self.cmd_vy_cms))
        self._rem_z = int(round(self.cmd_vz_cms))
        self._rem_yaw_ddeg = rem_ms // 10

        apm.set_speed(
            float(self.cmd_vx_cms),
            float(self.cmd_vy_cms),
            float(self.cmd_vz_cms),
            float(self.cmd_yaw_rate_dps),
        )

    def tick_landing(self, telemetry: Optional["TelemetryData"], current_time: float) -> None:
        """Execute descent at 50 cm/s until ground touch-down holds for 2.0 s, then disarm."""
        if not self.landing_active:
            return

        apm.set_speed(0, 0, LANDING_DESCENT_CM_S, 0.0)

        nav_relative_pos = telemetry.get("nav_relative_pos") if telemetry else None
        if nav_relative_pos and len(nav_relative_pos) >= 3 and nav_relative_pos[2] is not None:
            current_alt = nav_relative_pos[2]
            self._rem_z = int(round(current_alt))
            if current_alt <= LANDING_TOUCHDOWN_ALT_CM:
                if self.landing_start_time is None:
                    self.landing_start_time = current_time
                elif (current_time - self.landing_start_time) >= LANDING_TOUCHDOWN_HOLD_S:
                    sys.stdout.write(
                        f"\n[Python] Landing complete (Alt={current_alt:.1f}cm <= 3cm for 2s). Auto-Disarming.\n"
                    )
                    sys.stdout.flush()
                    apm.disarm()
                    self.landing_active = False
                    self.landing_start_time = None
                    self._set_nav_status(int(CmdID.LAND), NAV_STATE_ARRIVED, urgent=True)
            else:
                self.landing_start_time = None

    # ------------------------------------------------------------------
    # 7. Downlink 0xFD 0x07 Skill Status Publisher (TDM-friendly)
    # ------------------------------------------------------------------
    def maybe_publish_nav_status(self, now: float, telemetry: Optional["TelemetryData"]) -> bool:
        """
        Publish `0xFD 0x07` (`12B` LE):
          - Urgent 2-packet burst on any skill start / arrival / stop / rejection.
          - Periodic `4 Hz` progress while a navigation skill is actively `RUNNING`.
          - Zero packets (`0 Hz`) when idle, keeping downlink clean.
        """
        force = False
        if self._urgent_nav_burst > 0:
            force = True
            self._urgent_nav_burst -= 1
        elif self.skill_state == NAV_STATE_RUNNING and self.is_motion_active:
            if self._last_nav_pub_t is not None and (now - self._last_nav_pub_t) < NAV_STATUS_INTERVAL_S:
                return False
            force = True
        else:
            return False

        self._last_nav_pub_t = now
        armed = bool(telemetry and (telemetry.get("sys_disarm_flag") is False))
        state_flags = (self.skill_state & 0x0F)
        if armed:
            state_flags |= NAV_FLAG_ARMED
        if self.low_agl_guard_active:
            state_flags |= NAV_FLAG_LOW_AGL

        try:
            apm.push_broadcast(
                pack_nav_status(
                    skill_id=self.last_skill_id,
                    state_flags=state_flags,
                    rem_x=self._rem_x,
                    rem_y=self._rem_y,
                    rem_z=self._rem_z,
                    rem_yaw_ddeg=self._rem_yaw_ddeg,
                )
            )
            return True
        except Exception:
            return False


g_flight_controller = FlightController()
