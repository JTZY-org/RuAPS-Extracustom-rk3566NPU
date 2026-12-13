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
import time
from typing import TYPE_CHECKING, List, Optional, Tuple

import apm
from action_supervisor import ActionSupervisor, LOW_AGL_GUARD_CM, SafetyShield, TERMINAL_STATES
from protocol import (
    ACTIVE_MODE_LANDING,
    ACTIVE_MODE_NAV_POS,
    ACTIVE_MODE_NONE,
    ACTIVE_MODE_TIMED_VEL,
    ACTIVE_MODE_YAW_TURN,
    CmdID,
    NAV_FAULT_FAILSAFE_OR_DISARM,
    NAV_STATE_ARRIVED,
    NAV_STATE_IDLE,
    NAV_STATE_REJECTED,
    NAV_STATE_RUNNING,
    NAV_STATE_SENSOR_DEGRADED,
    NAV_STATE_STOPPED,
    YAW_MODE_ABSOLUTE,
    YAW_MODE_RELATIVE,
    YAW_MODE_STOP,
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
HORIZ_ARRIVAL_RADIUS_CM = 12.0
VERT_ARRIVAL_TOLERANCE_CM = 6.0
HOME_RESET_SETTLE_S = 0.060  # Gate arrival check briefly after reset_home=True so _NAV_Relative_Pos updates

# Closed-Loop Yaw Turn Parameters (+CW right, matching APMControllerSpeed yawdegs > 0)
MAX_REL_YAW_TURN_DEG = 360.0
YAW_TURN_KP_DPS_PER_DEG = 1.8
YAW_TURN_DEFAULT_MAX_DPS = 45.0
YAW_TURN_MIN_MAX_DPS = 10.0
YAW_TURN_HARD_CAP_DPS = 60.0
YAW_TURN_SLEW_DPS2 = 160.0
YAW_TURN_TOLERANCE_DEG = 3.0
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
            _si = lambda v: int(v) if (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) else 0
            cur_x, cur_y, cur_alt = _si(nav_pos[0]), _si(nav_pos[1]), _si(nav_pos[2])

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
        self.safety_shield: SafetyShield = SafetyShield(low_agl_cm=LOW_AGL_GUARD_CM)
        self.supervisor: ActionSupervisor = ActionSupervisor(shield=self.safety_shield)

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
        self.vel_braking: bool = False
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
        self._last_tick_t: Optional[float] = None

    @property
    def last_skill_id(self) -> int:
        return self.supervisor.last_skill_id

    @property
    def skill_state(self) -> int:
        return self.supervisor.skill_state

    @property
    def action_seq(self) -> int:
        return self.supervisor.action_seq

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
        return self.supervisor._burst > 0

    def is_urgent_nav_due(self, now: float) -> bool:
        return self.supervisor.is_urgent_due(now)

    def _clear_non_landing_states(self) -> None:
        self.horiz_active = self.vert_active = self.yaw_active = self.vel_active = self.vel_braking = False
        self._pos_home_reset_t = self._yaw_prev_cw_deg = None
        self._post_pos_dyaw_deg = self.yaw_remaining_deg = self.cmd_yaw_rate_dps = self.vel_deadline_t = 0.0
        self._post_yaw_forward_cm = 0
        self._tgt_vx_cms = self._tgt_vy_cms = self._tgt_vz_cms = self._tgt_vyaw_dps = 0.0
        self.cmd_vx_cms = self.cmd_vy_cms = self.cmd_vz_cms = 0.0
        self.low_agl_guard_active = self.safety_shield.low_agl_active = False

    def clear_position_targets(self) -> None:
        """Disable active navigation/yaw/velocity skills so visual tracking speed loops are not fought."""
        was_running = self.horiz_active or self.vert_active or self.yaw_active or self.vel_active
        self._clear_non_landing_states()
        self.supervisor.clear(reset_idle=(was_running and not self.landing_active))

    def on_disarm(self, telemetry: Optional["TelemetryData"] = None, now: Optional[float] = None) -> None:
        _ = now
        was_running = self.horiz_active or self.vert_active or self.yaw_active or self.vel_active
        sid = self.last_skill_id
        self._clear_non_landing_states()
        if was_running and not self.landing_active:
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self.supervisor.finish(sid or int(CmdID.HOVER_STOP), NAV_STATE_SENSOR_DEGRADED, telemetry, NAV_FAULT_FAILSAFE_OR_DISARM)
        else:
            self.supervisor.clear(reset_idle=False)

    def reset_all(self) -> None:
        """Clear all navigation, yaw, velocity, and landing states (e.g., entering Box Mode or Disarm)."""
        self._clear_non_landing_states()
        self.landing_active = False
        self.landing_start_time = None
        self.supervisor.clear(reset_idle=True)

    # ------------------------------------------------------------------
    # 1. Universal E-Stop / Hover Brake (0xCF)
    # ------------------------------------------------------------------
    def hover_stop(self, reason: str = "0xCF", telemetry: Optional["TelemetryData"] = None) -> None:
        """Immediately halt all flight motion/landing and latch zero-speed hover (`YawHold` ON)."""
        self.reset_all()
        apm.set_speed(0.0, 0.0, 0.0, 0.0)
        self.supervisor.finish(int(CmdID.HOVER_STOP), NAV_STATE_STOPPED, telemetry, increment_seq=True)
        sys.stdout.write(f"\n[Python] HOVER_STOP ({reason}): all motion canceled, speed zeroed\n")
        sys.stdout.flush()

    # ------------------------------------------------------------------
    # 2. 3D / 4D Closed-Loop Position & Altitude Moves (0xD1 5B, 0xD2, 0xD9)
    # ------------------------------------------------------------------
    def start_horiz(
        self, target_x: int, target_y: int, telemetry: Optional["TelemetryData"],
        raw_hex: str = "", now: Optional[float] = None, skill_id: int = int(CmdID.POS_REL_HORIZ), preserve_seq: bool = False,
    ) -> None:
        """Start relative XY move (`0xD1` 5B), latching current altitude and resetting drifted XY home if needed."""
        self._clear_non_landing_states()
        self.landing_active, self.landing_start_time = False, None
        cur_t = now if now is not None else time.perf_counter()

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        self.target_x = int(_clamp(float(target_x), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        self.target_y = int(_clamp(float(target_y), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        self.target_horiz_alt, self.horiz_active = cur_alt, True

        did_reset = abs(cur_x) > 15 or abs(cur_y) > 15
        if did_reset:
            apm.set_position(0, 0, self.target_horiz_alt, cur_yaw, True)
            self._pos_home_reset_t = cur_t

        sys.stdout.write(
            f"\n[Python] Received D1 raw={raw_hex} unpack=({self.target_x},{self.target_y}) cm | "
            f"nav=({cur_x},{cur_y},{cur_alt}) hold_alt={self.target_horiz_alt} yaw={cur_yaw:.1f} | "
            f"set_position({self.target_x},{self.target_y},{self.target_horiz_alt},{cur_yaw:.1f},reset=False)\n"
        )
        sys.stdout.flush()
        apm.set_position(self.target_x, self.target_y, self.target_horiz_alt, cur_yaw, False)
        self.supervisor.start(skill_id, telemetry, cur_t, (self.target_x, self.target_y, 0, 0), axes=(1, 0, 0), v_max=self.max_xy_speed_cm_s, settle_s=HOME_RESET_SETTLE_S if did_reset else 0.0, increment_seq=not preserve_seq, urgent=not preserve_seq)

    def start_vert(
        self, raw_cmd: int, target_alt: int, telemetry: Optional["TelemetryData"],
        raw_hex: str = "", raw_bytes: Optional[List[int]] = None, now: Optional[float] = None,
    ) -> None:
        """Start vertical altitude move (`0xD2` 3B), latching current XY within safe altitude bounds."""
        self._clear_non_landing_states()
        self.landing_active, self.landing_start_time = False, None
        cur_t = now if now is not None else time.perf_counter()

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        self.target_alt = int(_clamp(float(target_alt), MIN_TARGET_ALT_CM, MAX_TARGET_ALT_CM))
        self.target_vert_x, self.target_vert_y, self.vert_active = cur_x, cur_y, True

        sys.stdout.write(
            f"\n[Python] Received D2 raw={raw_hex} bytes={raw_bytes if raw_bytes is not None else []} "
            f"unpack=(cmd=0x{raw_cmd:02X}, alt={self.target_alt}) | "
            f"nav=({cur_x},{cur_y},alt={cur_alt}) yaw={cur_yaw:.1f} | "
            f"set_position({self.target_vert_x},{self.target_vert_y},{self.target_alt},{cur_yaw:.1f},reset=False)\n"
        )
        sys.stdout.flush()
        apm.set_position(self.target_vert_x, self.target_vert_y, self.target_alt, cur_yaw, False)
        self.supervisor.start(int(CmdID.POS_VERT), telemetry, cur_t, (0, 0, self.target_alt - cur_alt, 0), axes=(0, 1, 0))

    def start_pose_rel(self, dx_cm: int, dy_cm: int, dz_cm: int, dyaw_ddeg: int, telemetry: Optional["TelemetryData"], now: float) -> None:
        """Coordinated 4D Relative Pose Move (`0xD9` 9B: Stage 1 translate, Stage 2 yaw turn)."""
        self._clear_non_landing_states()
        self.landing_active, self.landing_start_time = False, None

        cur_x, cur_y, cur_alt, cur_yaw = get_current_nav(telemetry)
        clamped_dx = int(_clamp(float(dx_cm), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        clamped_dy = int(_clamp(float(dy_cm), -MAX_STEP_XY_CM, MAX_STEP_XY_CM))
        target_alt = int(_clamp(float(cur_alt + int(dz_cm)), MIN_TARGET_ALT_CM, MAX_TARGET_ALT_CM)) if int(dz_cm) != 0 else cur_alt
        dyaw_deg = _clamp(float(dyaw_ddeg) * 0.1, -MAX_REL_YAW_TURN_DEG, MAX_REL_YAW_TURN_DEG)
        has_xy = abs(clamped_dx) > 0 or abs(clamped_dy) > 0
        has_z = abs(target_alt - cur_alt) > int(VERT_ARRIVAL_TOLERANCE_CM)
        has_post_yaw = abs(dyaw_deg) > YAW_TURN_TOLERANCE_DEG

        if not has_xy and not has_z:
            if has_post_yaw:
                self.start_yaw_turn(YAW_MODE_RELATIVE, int(round(dyaw_deg * 10.0)), telemetry, now=now, skill_id=int(CmdID.POSE_REL_4D))
            else:
                apm.set_speed(0.0, 0.0, 0.0, 0.0)
                self.supervisor.finish(int(CmdID.POSE_REL_4D), NAV_STATE_ARRIVED, telemetry, increment_seq=True)
            return

        self._post_pos_dyaw_deg = dyaw_deg if has_post_yaw else 0.0
        did_reset = False
        if has_xy:
            self.target_x, self.target_y, self.target_horiz_alt, self.horiz_active, self.vert_active, self.target_alt = clamped_dx, clamped_dy, target_alt, True, has_z, target_alt
            if abs(cur_x) > 5 or abs(cur_y) > 5:
                apm.set_position(0, 0, target_alt, cur_yaw, True)
                self._pos_home_reset_t, did_reset = now, True
            apm.set_position(self.target_x, self.target_y, target_alt, cur_yaw, False)
        else:
            self.target_alt, self.target_vert_x, self.target_vert_y, self.vert_active = target_alt, cur_x, cur_y, True
            apm.set_position(cur_x, cur_y, target_alt, cur_yaw, False)

        sys.stdout.write(f"\n[Python] POSE_REL_4D start: dx={clamped_dx}cm dy={clamped_dy}cm alt={cur_alt}->{target_alt}cm post_dyaw={dyaw_deg:+.1f}deg\n")
        sys.stdout.flush()
        self.supervisor.start(int(CmdID.POSE_REL_4D), telemetry, now, (clamped_dx, clamped_dy, target_alt - cur_alt, int(round(dyaw_deg * 10.0))), axes=(int(has_xy), int(has_z), 0), v_max=self.max_xy_speed_cm_s if has_xy else None, settle_s=HOME_RESET_SETTLE_S if did_reset else 0.0, is_final=not has_post_yaw)

    # ------------------------------------------------------------------
    # 3. Closed-Loop Yaw Turn (0xD7 / 0xD9 Stage 2 / 0xDA Stage 1)
    # ------------------------------------------------------------------
    def start_yaw_turn(
        self, mode: int, angle_ddeg: int, telemetry: Optional["TelemetryData"], now: float,
        max_rate_dps: Optional[int] = None, post_forward_cm: int = 0, skill_id: int = int(CmdID.YAW_TURN), preserve_seq: bool = False,
    ) -> None:
        if mode == YAW_MODE_STOP:
            self._clear_non_landing_states()
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self.supervisor.finish(skill_id, NAV_STATE_STOPPED, telemetry, increment_seq=not preserve_seq)
            return

        cw_heading = extract_cw_heading_deg(telemetry)
        if cw_heading is None:
            self.supervisor.finish(skill_id, NAV_STATE_REJECTED, telemetry, increment_seq=not preserve_seq)
            return

        self._clear_non_landing_states()
        self.landing_active, self.landing_start_time = False, None
        rem_deg = wrap_deg_180(wrap_deg_180(float(angle_ddeg) * 0.1) - cw_heading) if mode == YAW_MODE_ABSOLUTE else _clamp(float(angle_ddeg) * 0.1, -MAX_REL_YAW_TURN_DEG, MAX_REL_YAW_TURN_DEG)
        fwd_cm = int(_clamp(float(post_forward_cm), 0.0, MAX_STEP_XY_CM))
        if abs(rem_deg) <= YAW_TURN_TOLERANCE_DEG:
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            if fwd_cm > 0:
                self.start_horiz(fwd_cm, 0, telemetry, raw_hex="chain_fwd", now=now, skill_id=skill_id, preserve_seq=preserve_seq)
            else:
                self.supervisor.finish(skill_id, NAV_STATE_ARRIVED, telemetry, increment_seq=not preserve_seq)
            return

        rate_cap = _clamp(float(max_rate_dps), YAW_TURN_MIN_MAX_DPS, YAW_TURN_HARD_CAP_DPS) if (max_rate_dps is not None and max_rate_dps > 0) else YAW_TURN_DEFAULT_MAX_DPS
        self.yaw_active, self.yaw_remaining_deg, self._yaw_prev_cw_deg, self.cmd_yaw_rate_dps, self._yaw_max_rate_dps, self._yaw_start_t, self._post_yaw_forward_cm = True, rem_deg, cw_heading, 0.0, rate_cap, now, fwd_cm
        sys.stdout.write(f"\n[Python] YAW_TURN start (mode={mode}, cur_cw={cw_heading:+.1f}deg, rem={rem_deg:+.1f}deg, max_rate={rate_cap:.0f}dps, post_fwd={fwd_cm}cm)\n")
        sys.stdout.flush()
        self.supervisor.start(skill_id, telemetry, now, (fwd_cm, 0, 0, int(round(rem_deg * 10.0))), axes=(0, 0, 1), v_max=rate_cap, is_final=(fwd_cm <= 0), increment_seq=not preserve_seq, urgent=not preserve_seq)

    # ------------------------------------------------------------------
    # 4. Watchdog-Protected 4D Timed Velocity (0xD8)
    # ------------------------------------------------------------------
    def start_timed_velocity(self, vx_cms: int, vy_cms: int, vz_cms: int, yaw_rate_ddps: int, duration_ms: int, now: float, telemetry: Optional["TelemetryData"] = None) -> None:
        if duration_ms <= 0 or (vx_cms == 0 and vy_cms == 0 and vz_cms == 0 and yaw_rate_ddps == 0):
            self._clear_non_landing_states()
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self.supervisor.finish(int(CmdID.TIMED_VELOCITY), NAV_STATE_STOPPED, telemetry)
            return

        was_vel = self.vel_active
        prev = (self.cmd_vx_cms, self.cmd_vy_cms, self.cmd_vz_cms, self.cmd_yaw_rate_dps) if was_vel else (0.0, 0.0, 0.0, 0.0)
        self._clear_non_landing_states()
        self.landing_active, self.landing_start_time = False, None
        xy_cap = self.max_xy_speed_cm_s
        self.vel_active, self.vel_braking = True, False
        self._tgt_vx_cms, self._tgt_vy_cms = _clamp(float(vx_cms), -xy_cap, xy_cap), _clamp(float(vy_cms), -xy_cap, xy_cap)
        self._tgt_vz_cms, self._tgt_vyaw_dps = _clamp(float(vz_cms), -MAX_VZ_SPEED_CM_S, MAX_VZ_SPEED_CM_S), _clamp(float(yaw_rate_ddps) * 0.1, -MAX_VEL_YAW_DPS, MAX_VEL_YAW_DPS)
        self.cmd_vx_cms, self.cmd_vy_cms, self.cmd_vz_cms, self.cmd_yaw_rate_dps = prev
        dur_ms = int(_clamp(float(duration_ms), VEL_MIN_DURATION_MS, VEL_MAX_DURATION_MS))
        self.vel_deadline_t = now + (dur_ms / 1000.0)
        self.supervisor.start(int(CmdID.TIMED_VELOCITY), telemetry, now, (int(round(self._tgt_vx_cms)), int(round(self._tgt_vy_cms)), int(round(self._tgt_vz_cms)), dur_ms // 10), increment_seq=not was_vel, urgent=not was_vel)

    # ------------------------------------------------------------------
    # 5. Standalone Speed Landing (0xB0 / 0xB1)
    # ------------------------------------------------------------------
    def start_landing(self, cmd_id: int, telemetry: Optional["TelemetryData"] = None, now: Optional[float] = None) -> None:
        self._clear_non_landing_states()
        if not self.landing_active:
            sys.stdout.write(f"\n[Python] Received {cmd_id:02X} 01: Starting speed landing (50cm/s descent)\n")
            sys.stdout.flush()
            self.landing_active, self.landing_start_time = True, None
            self.supervisor.start(int(cmd_id), telemetry, now if now is not None else time.perf_counter(), (0, 0, LANDING_DESCENT_CM_S, 0))

    def cancel_landing(self, cmd_id: int, telemetry: Optional["TelemetryData"] = None) -> None:
        sys.stdout.write(f"\n[Python] Received {cmd_id:02X} 00: Canceling speed landing\n")
        sys.stdout.flush()
        was_landing, self.landing_active, self.landing_start_time = self.landing_active, False, None
        if was_landing:
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self.supervisor.finish(int(cmd_id), NAV_STATE_STOPPED, telemetry)

    # ------------------------------------------------------------------
    # 6. 200 Hz Closed-Loop Execution Ticks
    # ------------------------------------------------------------------
    def tick_position(self, telemetry: Optional["TelemetryData"], tracking_active: bool, now: Optional[float] = None) -> None:
        cur_t = now if now is not None else time.perf_counter()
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
        raw_pos = telemetry.get("nav_relative_pos")
        raw_valid = isinstance(raw_pos, (list, tuple)) and len(raw_pos) >= 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw_pos[:3])
        if self.horiz_active:
            rem_dx, rem_dy = (float(self.target_x - raw_pos[0]), float(self.target_y - raw_pos[1])) if raw_valid else (math.nan, math.nan)
            hold_alt = self.target_horiz_alt if self.target_horiz_alt is not None else cur_alt
            rem_dz = float(hold_alt - raw_pos[2]) if raw_valid else math.nan
            state, done = self.supervisor.step(telemetry, cur_t, dt, rem_dx, rem_dy, rem_dz, self._post_pos_dyaw_deg)
            if done and state in (NAV_STATE_RUNNING, NAV_STATE_ARRIVED):
                sys.stdout.write(f"\n[Python] Destination reached (dist={math.hypot(rem_dx, rem_dy):.1f}cm, alt={cur_alt}cm, dwell={self.supervisor.dwell_ms}ms). Resetting home origin.\n")
                sys.stdout.flush()
                apm.set_position(0, 0, hold_alt, cur_yaw, True)
                self.horiz_active = self.vert_active = False
                self._pos_home_reset_t = None
                apm.set_position(0, 0, hold_alt, cur_yaw, False)
                post_dyaw, self._post_pos_dyaw_deg = self._post_pos_dyaw_deg, 0.0
                if state == NAV_STATE_RUNNING and abs(post_dyaw) > YAW_TURN_TOLERANCE_DEG:
                    self.start_yaw_turn(YAW_MODE_RELATIVE, int(round(post_dyaw * 10.0)), telemetry, cur_t, skill_id=self.last_skill_id or int(CmdID.POSE_REL_4D), preserve_seq=True)
            elif done:
                self.horiz_active = self.vert_active = False
                self._pos_home_reset_t, self._post_pos_dyaw_deg = None, 0.0
                apm.set_speed(0.0, 0.0, 0.0, 0.0)
                sys.stdout.write(f"\n[Python] Position move terminated: state={state} faults=0x{self.supervisor.fault_flags:02X} rem=({rem_dx:.1f},{rem_dy:.1f},{rem_dz:.1f})cm\n")
                sys.stdout.flush()
            else:
                apm.set_position(self.target_x, self.target_y, hold_alt, cur_yaw, False)

        elif self.vert_active and self.target_alt is not None:
            rem_dz = float(self.target_alt - raw_pos[2]) if raw_valid else math.nan
            state, done = self.supervisor.step(telemetry, cur_t, dt, 0.0, 0.0, rem_dz, self._post_pos_dyaw_deg)
            if done and state in (NAV_STATE_RUNNING, NAV_STATE_ARRIVED):
                sys.stdout.write(f"\n[Python] Vertical altitude reached: cur={cur_alt}cm target={self.target_alt}cm dwell={self.supervisor.dwell_ms}ms\n")
                sys.stdout.flush()
                self.vert_active = False
                post_dyaw, self._post_pos_dyaw_deg = self._post_pos_dyaw_deg, 0.0
                if state == NAV_STATE_RUNNING and abs(post_dyaw) > YAW_TURN_TOLERANCE_DEG:
                    self.start_yaw_turn(YAW_MODE_RELATIVE, int(round(post_dyaw * 10.0)), telemetry, cur_t, skill_id=self.last_skill_id or int(CmdID.POSE_REL_4D), preserve_seq=True)
            elif done:
                self.vert_active, self._post_pos_dyaw_deg = False, 0.0
                apm.set_speed(0.0, 0.0, 0.0, 0.0)
            else:
                apm.set_position(self.target_vert_x, self.target_vert_y, self.target_alt, cur_yaw, False)

    def _tick_yaw_turn(self, telemetry: "TelemetryData", now: float, dt: float) -> None:
        cw_heading = extract_cw_heading_deg(telemetry)
        if cw_heading is None:
            sid = self.last_skill_id or int(CmdID.YAW_TURN)
            self._clear_non_landing_states()
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            self.supervisor.finish(sid, NAV_STATE_SENSOR_DEGRADED, telemetry)
            return
        if self._yaw_prev_cw_deg is not None:
            self.yaw_remaining_deg -= wrap_deg_180(cw_heading - self._yaw_prev_cw_deg)
        self._yaw_prev_cw_deg = cw_heading

        state, done = self.supervisor.step(telemetry, now, dt, float(self._post_yaw_forward_cm), 0.0, 0.0, self.yaw_remaining_deg)
        if done:
            fwd_cm, sid = self._post_yaw_forward_cm, self.last_skill_id or int(CmdID.YAW_TURN)
            self.yaw_active, self.yaw_remaining_deg, self.cmd_yaw_rate_dps, self._post_yaw_forward_cm = False, 0.0, 0.0, 0
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            if state in (NAV_STATE_RUNNING, NAV_STATE_ARRIVED):
                sys.stdout.write(f"\n[Python] YAW_TURN reached target heading (cw={cw_heading:+.1f}deg, dwell={self.supervisor.dwell_ms}ms)\n")
                sys.stdout.flush()
                if state == NAV_STATE_RUNNING and fwd_cm > 0:
                    self.start_horiz(fwd_cm, 0, telemetry, raw_hex="chain_fwd", now=now, skill_id=sid, preserve_seq=True)
            else:
                sys.stdout.write(f"\n[Python] YAW_TURN terminated: state={state} faults=0x{self.supervisor.fault_flags:02X}\n")
                sys.stdout.flush()
            return

        desired_rate = 0.0 if abs(self.yaw_remaining_deg) <= 1.0 else _clamp(self.yaw_remaining_deg * YAW_TURN_KP_DPS_PER_DEG, -self._yaw_max_rate_dps, self._yaw_max_rate_dps)
        _, _, _, safe_rate, _ = self.safety_shield.filter_speed(0.0, 0.0, 0.0, desired_rate, telemetry, self.max_xy_speed_cm_s, MAX_VZ_SPEED_CM_S, self._yaw_max_rate_dps)
        self.cmd_yaw_rate_dps = slew_limit(self.cmd_yaw_rate_dps, safe_rate, YAW_TURN_SLEW_DPS2, dt)
        apm.set_speed(0.0, 0.0, 0.0, float(self.cmd_yaw_rate_dps))

    def _tick_timed_velocity(self, telemetry: "TelemetryData", now: float, dt: float) -> None:
        if now >= self.vel_deadline_t:
            self.vel_braking, self.low_agl_guard_active = True, False
            self.cmd_vx_cms = self.cmd_vy_cms = self.cmd_vz_cms = self.cmd_yaw_rate_dps = 0.0
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            _, done = self.supervisor.step(telemetry, now, dt, vel_braking=True)
            if done:
                self.vel_active = self.vel_braking = False
            return

        tgt_vx, tgt_vy, tgt_vz, tgt_vyaw, low_agl = self.safety_shield.filter_speed(self._tgt_vx_cms, self._tgt_vy_cms, self._tgt_vz_cms, self._tgt_vyaw_dps, telemetry, self.max_xy_speed_cm_s, MAX_VZ_SPEED_CM_S, MAX_VEL_YAW_DPS)
        self.low_agl_guard_active = low_agl
        self.cmd_vx_cms = slew_limit(self.cmd_vx_cms, tgt_vx, VEL_SLEW_XY_CM_S2, dt)
        self.cmd_vy_cms = slew_limit(self.cmd_vy_cms, tgt_vy, VEL_SLEW_XY_CM_S2, dt)
        self.cmd_vz_cms = slew_limit(self.cmd_vz_cms, tgt_vz, VEL_SLEW_Z_CM_S2, dt)
        if low_agl and self.cmd_vz_cms > 0.0:
            self.cmd_vz_cms = 0.0
        self.cmd_yaw_rate_dps = slew_limit(self.cmd_yaw_rate_dps, tgt_vyaw, VEL_SLEW_YAW_DPS2, dt)

        rem_ms = max(0, int(round((self.vel_deadline_t - now) * 1000.0)))
        state, done = self.supervisor.step(telemetry, now, dt, self.cmd_vx_cms, self.cmd_vy_cms, self.cmd_vz_cms, float(rem_ms) / 100.0, vel_braking=False)
        if done and state in TERMINAL_STATES:
            self._clear_non_landing_states()
            apm.set_speed(0.0, 0.0, 0.0, 0.0)
            return
        apm.set_speed(float(self.cmd_vx_cms), float(self.cmd_vy_cms), float(self.cmd_vz_cms), float(self.cmd_yaw_rate_dps))

    def tick_landing(self, telemetry: Optional["TelemetryData"], current_time: float) -> None:
        if not self.landing_active:
            return
        apm.set_speed(0, 0, LANDING_DESCENT_CM_S, 0.0)
        nav_relative_pos = telemetry.get("nav_relative_pos") if telemetry else None
        if nav_relative_pos and len(nav_relative_pos) >= 3 and nav_relative_pos[2] is not None:
            current_alt = nav_relative_pos[2]
            self.supervisor._rem[2] = int(round(current_alt))
            if current_alt <= LANDING_TOUCHDOWN_ALT_CM:
                if self.landing_start_time is None:
                    self.landing_start_time = current_time
                elif (current_time - self.landing_start_time) >= LANDING_TOUCHDOWN_HOLD_S:
                    sys.stdout.write(f"\n[Python] Landing complete (Alt={current_alt:.1f}cm <= 3cm for 2s). Auto-Disarming.\n")
                    sys.stdout.flush()
                    apm.disarm()
                    self.landing_active, self.landing_start_time = False, None
                    self.supervisor.finish(int(CmdID.LAND), NAV_STATE_ARRIVED, telemetry, dwell_ok=True)
            else:
                self.landing_start_time = None

    # ------------------------------------------------------------------
    # 7. Downlink 0xFD 0x07 v2 Rev 2 (20B LE) Skill Status Publisher
    # ------------------------------------------------------------------
    def maybe_publish_nav_status(self, now: float, telemetry: Optional["TelemetryData"]) -> bool:
        return self.supervisor.maybe_publish(now, telemetry, self.is_motion_active, apm.push_broadcast)


g_flight_controller = FlightController()
