# /etc/rknn/box_mode.py
"""
Teaching PID Box Mode (Pure-Yaw Tracking `box-yaw-track-v2`) Controller.

Root-cause alignment with `Ru_APM` `APMControllerCBTRSet`:
  1. In `APSconfig.json`, `"YawHold"` (`[11]`) is disabled (`[0, 0, 0]`), so `CBTR` Yaw is driven
     by **`angle_rate_yaw` (`PF._uORB_PID_UserAngleRate___Yaw`, deg/s)** rather than `angle_yaw`!
     We output both `angle_rate_yaw` (from pure-P outer heading/visual loop) and `angle_yaw`.
  2. In Pure-Yaw Box Mode, Pitch & Roll PID multipliers (`angle_gain_pitch/roll`, `p/i/d_set_pitch/roll`)
     are zeroed via `apm.set_pid()` while enabled so static rig tilt never fights Pitch/Roll or triggers
     Airmode to boost motor throttle above `idle_throttle` (`1000..1450 us`), and restored to `1.0` on exit.
  3. Re-sending `0xE0 01 <idle_u16>` while already enabled updates `idle_throttle_target` smoothly in-place
     without resetting throttle ramp or yaw state.
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Dict, Optional, Tuple

import apm
from protocol import (
    BOX_FLAG_ARMED,
    BOX_FLAG_HAS_VISUAL_TARGET,
    BOX_FLAG_MANUAL_YAW,
    BOX_FLAG_ON,
    BOX_FLAG_PID_APPLIED,
    BOX_FLAG_YAW_ONLY,
    BOX_STATUS_VERSION_YAW,
    pack_box_status,
)
from target_perception import TargetState, slew_limit, soft_deadzone

# ==============================================================================
# Configuration & Safe Defaults
# ==============================================================================
APS_CONFIG_CANDIDATE_PATHS = (
    "/etc/APSconfig.json",
    "/usr/etc/APSconfig.json",
    "/etc/rknn/APSconfig.json",
)

# APMControllerPIDSet takes post-multipliers (baseline = 1.0 for all 15 parameters!)
DEFAULT_BASE_PID: Dict[str, float] = {
    "angle_lim_gain_pitch": 1.0,
    "angle_lim_gain_roll": 1.0,
    "angle_lim_gain_yaw": 1.0,
    "angle_gain_pitch": 1.0,
    "angle_gain_roll": 1.0,
    "angle_gain_yaw": 1.0,
    "p_set_pitch": 1.0,
    "p_set_roll": 1.0,
    "p_set_yaw": 1.0,
    "i_set_pitch": 1.0,
    "i_set_roll": 1.0,
    "i_set_yaw": 1.0,
    "d_set_pitch": 1.0,
    "d_set_roll": 1.0,
    "d_set_yaw": 1.0,
}

# Pure-Yaw Box Mode PID post-multipliers:
#   - Zero Roll & Pitch gains so static rig tilt never fights Pitch/Roll or inflates Airmode throttle!
#   - Keep Yaw inner-loop gains at clean 1.0x baseline (or teaching scale).
BOX_YAW_P_SCALE = 1.0
BOX_YAW_I_SCALE = 1.0
BOX_YAW_D_SCALE = 1.0

# Idle throttle bounds (us)
BOX_THROTTLE_MIN = 1000.0
BOX_IDLE_THROTTLE_DEFAULT = 1200.0
BOX_THROTTLE_CAP = 1450.0
BOX_THROTTLE_RAMP_S = 1.5
BOX_THROTTLE_SLEW_US_S = 250.0        # Smooth live throttle adjustment rate (us/s)

# Pure Heading (Yaw) Outer-Loop Pure-P Parameters (NO outer D — inner 4~8kHz gyro PID damps rate!)
BOX_YAW_DEADZONE_PX = 24
BOX_YAW_KP_DEG_S_PER_PX = 0.080       # Pure P: pixel error -> desired yaw rate (deg/s)
BOX_HEADING_HOLD_KP = 2.0             # Pure P: heading error (deg) -> yaw rate (deg/s) for hold & E0 02 step
BOX_MAX_YAW_RATE_DEG_S = 55.0         # Max yaw angular velocity command (deg/s)
BOX_YAW_SLEW_DEG_S2 = 150.0           # Smooth yaw angular acceleration limit (deg/s^2)
BOX_YAW_SIGN = 1                      # +X (target right of center) -> +Yaw rate (clockwise right)
BOX_MAX_YAW_LEAD_DEG = 25.0           # Anti-windup max target_yaw lead ahead of actual_yaw
BOX_MAX_MANUAL_YAW_DEG = 90.0         # Max manual step-response yaw offset (deg)
BOX_STATUS_INTERVAL_S = 0.125         # 8 Hz downlink 0xFD 0x05 rate


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def wrap_deg_180(deg: float) -> float:
    """Wrap angle in degrees to [-180.0, +180.0)."""
    res = math.fmod(deg + 180.0, 360.0)
    if res < 0.0:
        res += 360.0
    return res - 180.0


def load_aps_baseline(config_paths=APS_CONFIG_CANDIDATE_PATHS) -> Tuple[Dict[str, float], float, Optional[str]]:
    base_pid = dict(DEFAULT_BASE_PID)
    idle_throttle = BOX_IDLE_THROTTLE_DEFAULT
    loaded_path: Optional[str] = None

    for path in config_paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
        except Exception:
            continue

        apm_cfg = cfg.get("APMConfig", cfg) if isinstance(cfg, dict) else {}
        if not isinstance(apm_cfg, dict):
            apm_cfg = {}

        out_cfg = apm_cfg.get("OutputConfig", {})
        if isinstance(out_cfg, dict):
            lazy_per = out_cfg.get("_flag_ESC_Lazy_Per")
            if lazy_per is not None:
                try:
                    lval = float(lazy_per)
                    if math.isfinite(lval) and 0.0 <= lval <= 0.5:
                        idle_throttle = _clamp(1000.0 + lval * 1000.0, BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)
                except (TypeError, ValueError):
                    pass

        loaded_path = path
        break

    return base_pid, idle_throttle, loaded_path


def compute_box_pid(base_pid: Dict[str, float]) -> Dict[str, float]:
    """Keep Roll/Pitch 1.0x active for flat 0-deg stabilization; apply Yaw scale multipliers."""
    box_pid = dict(base_pid)
    box_pid["p_set_yaw"] = base_pid["p_set_yaw"] * BOX_YAW_P_SCALE
    box_pid["i_set_yaw"] = base_pid["i_set_yaw"] * BOX_YAW_I_SCALE
    box_pid["d_set_yaw"] = base_pid["d_set_yaw"] * BOX_YAW_D_SCALE
    return box_pid


class BoxModeController:
    def __init__(self, config_paths=APS_CONFIG_CANDIDATE_PATHS):
        self._config_paths = config_paths
        self.enabled: bool = False
        self.pid_applied: bool = False
        self.base_pid: Dict[str, float] = dict(DEFAULT_BASE_PID)
        self.box_pid: Dict[str, float] = compute_box_pid(self.base_pid)
        self.idle_throttle_target: float = BOX_IDLE_THROTTLE_DEFAULT
        self.current_throttle: float = BOX_THROTTLE_MIN

        self._ramp_done: bool = False
        self._last_tick_t: Optional[float] = None
        self._last_status_t: Optional[float] = None
        self._force_status_pub: bool = False
        self._base_yaw_deg: Optional[float] = None
        self._was_armed: bool = False
        self._was_visual_moving: bool = False

        # Manual yaw step-response override (E0 02 <yaw_offset_cdeg>)
        self.manual_yaw_mode: bool = False
        self.manual_yaw_offset_deg: float = 0.0
        self._reanchor_yaw_on_next_tick: bool = False

        # Pure-Yaw tracking state (Roll = 0.0 deg, Pitch = 0.0 deg, pure angle_rate_yaw output)
        self.target_yaw_deg: float = 0.0
        self.cmd_yaw_rate_deg_s: float = 0.0
        self.last_err_x: int = 0
        self.has_visual_target: bool = False

    def _apply_pid_dict(self, pid_dict: Dict[str, float]) -> bool:
        try:
            apm.set_pid(
                pid_dict["angle_lim_gain_pitch"],
                pid_dict["angle_lim_gain_roll"],
                pid_dict["angle_lim_gain_yaw"],
                pid_dict["angle_gain_pitch"],
                pid_dict["angle_gain_roll"],
                pid_dict["angle_gain_yaw"],
                pid_dict["p_set_pitch"],
                pid_dict["p_set_roll"],
                pid_dict["p_set_yaw"],
                pid_dict["i_set_pitch"],
                pid_dict["i_set_roll"],
                pid_dict["i_set_yaw"],
                pid_dict["d_set_pitch"],
                pid_dict["d_set_roll"],
                pid_dict["d_set_yaw"],
            )
            return True
        except Exception:
            return False

    def enable(self, custom_idle_throttle: Optional[float] = None) -> None:
        # In-place live throttle update when Box Mode is already active!
        if self.enabled:
            if custom_idle_throttle is not None and math.isfinite(custom_idle_throttle):
                self.idle_throttle_target = _clamp(float(custom_idle_throttle), BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)
            self._force_status_pub = True
            sys.stdout.write(f"\n[Python] Box mode live throttle updated -> {self.idle_throttle_target:.0f}us\n")
            sys.stdout.flush()
            return

        base_pid, cfg_idle, loaded_path = load_aps_baseline(self._config_paths)
        self.base_pid = base_pid
        self.box_pid = compute_box_pid(base_pid)
        if custom_idle_throttle is not None and math.isfinite(custom_idle_throttle):
            self.idle_throttle_target = _clamp(float(custom_idle_throttle), BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)
        else:
            self.idle_throttle_target = _clamp(cfg_idle, BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)

        self.enabled = True
        self.manual_yaw_mode = False
        self.manual_yaw_offset_deg = 0.0
        self._reanchor_yaw_on_next_tick = False
        self.target_yaw_deg = 0.0
        self.cmd_yaw_rate_deg_s = 0.0
        self.current_throttle = BOX_THROTTLE_MIN
        self._ramp_done = False
        self._last_tick_t = None
        self._last_status_t = None
        self._force_status_pub = True
        self._base_yaw_deg = None
        self._was_armed = False
        self._was_visual_moving = False
        self.last_err_x = 0
        self.has_visual_target = False

        self.pid_applied = self._apply_pid_dict(self.box_pid)
        src = loaded_path if loaded_path else "defaults"
        sys.stdout.write(
            f"\n[Python] Box mode (Pure-Yaw v2) ON (src={src}, pid_applied={int(self.pid_applied)}, "
            f"idle={self.idle_throttle_target:.0f}us, "
            f"Yaw mul_P={self.box_pid['p_set_yaw']:.2f}, "
            f"mul_I={self.box_pid['i_set_yaw']:.2f}, "
            f"mul_D={self.box_pid['d_set_yaw']:.2f})\n"
        )
        sys.stdout.flush()

    def disable(self, telemetry: Optional[Dict[str, Any]] = None) -> None:
        was_enabled = self.enabled
        self.enabled = False
        self.manual_yaw_mode = False
        self.manual_yaw_offset_deg = 0.0
        self._reanchor_yaw_on_next_tick = False
        self.cmd_yaw_rate_deg_s = 0.0
        self.current_throttle = BOX_THROTTLE_MIN
        self._ramp_done = False
        self._last_tick_t = None
        self._base_yaw_deg = None
        self._was_armed = False
        self._was_visual_moving = False
        self.last_err_x = 0
        self.has_visual_target = False

        restored = False
        if self.pid_applied:
            restored = self._apply_pid_dict(self.base_pid)
            self.pid_applied = False

        if was_enabled:
            self._push_status(telemetry, armed=False)
            sys.stdout.write(f"\n[Python] Box mode OFF (baseline PID restored={int(restored)})\n")
            sys.stdout.flush()

    def set_manual_yaw_cdeg(self, yaw_offset_cdeg: int) -> None:
        if not self.enabled:
            return
        self.manual_yaw_mode = True
        self.manual_yaw_offset_deg = _clamp(
            float(yaw_offset_cdeg) / 100.0,
            -BOX_MAX_MANUAL_YAW_DEG,
            BOX_MAX_MANUAL_YAW_DEG,
        )
        self._force_status_pub = True

    def clear_manual_yaw(self) -> None:
        if not self.enabled:
            return
        self.manual_yaw_mode = False
        self.manual_yaw_offset_deg = 0.0
        self.cmd_yaw_rate_deg_s = 0.0
        self._reanchor_yaw_on_next_tick = True
        self._force_status_pub = True

    def set_manual_xy_cdeg(self, roll_cdeg: int, _pitch_cdeg: int = 0) -> None:
        self.set_manual_yaw_cdeg(roll_cdeg)

    def clear_manual_xy(self) -> None:
        self.clear_manual_yaw()

    def on_disarm(self) -> None:
        self._ramp_done = False
        self.current_throttle = BOX_THROTTLE_MIN
        self.cmd_yaw_rate_deg_s = 0.0
        self._base_yaw_deg = None
        self._was_armed = False
        self._was_visual_moving = False

    def _get_actual_yaw_and_rate(self, telemetry: Optional[Dict[str, Any]]) -> Tuple[float, float]:
        yaw_deg = 0.0
        yaw_rate_deg_s = 0.0
        if telemetry:
            yaw_v = telemetry.get("att_euler_angle_yaw_v")
            euler = telemetry.get("att_euler_angle")
            if yaw_v is not None and math.isfinite(float(yaw_v)):
                yaw_deg = wrap_deg_180(float(yaw_v))
            elif isinstance(euler, (list, tuple)) and len(euler) >= 3 and euler[2] is not None:
                val = float(euler[2])
                if math.isfinite(val):
                    yaw_deg = wrap_deg_180(val)

            gyro = telemetry.get("gyro_angle_rate")
            if isinstance(gyro, (list, tuple)) and len(gyro) >= 3 and gyro[2] is not None:
                gval = float(gyro[2])
                if math.isfinite(gval):
                    yaw_rate_deg_s = gval
        return yaw_deg, yaw_rate_deg_s

    def _push_status(self, telemetry: Optional[Dict[str, Any]], armed: bool) -> None:
        actual_yaw, actual_yaw_rate = self._get_actual_yaw_and_rate(telemetry)
        disp_target_yaw = self.target_yaw_deg if armed else actual_yaw
        yaw_err_deg = wrap_deg_180(disp_target_yaw - actual_yaw) if armed else 0.0
        reported_thr = self.current_throttle if armed else self.idle_throttle_target

        flags = BOX_FLAG_YAW_ONLY
        if self.enabled:
            flags |= BOX_FLAG_ON
        if armed:
            flags |= BOX_FLAG_ARMED
        if self.has_visual_target:
            flags |= BOX_FLAG_HAS_VISUAL_TARGET
        if self.manual_yaw_mode:
            flags |= BOX_FLAG_MANUAL_YAW
        if self.pid_applied:
            flags |= BOX_FLAG_PID_APPLIED

        packet = pack_box_status(
            flags=flags,
            target_yaw_cdeg=int(round(disp_target_yaw * 100.0)),
            actual_yaw_cdeg=int(round(actual_yaw * 100.0)),
            yaw_rate_cmd_cdps=int(round(self.cmd_yaw_rate_deg_s * 100.0)),
            actual_yaw_rate_cdps=int(round(actual_yaw_rate * 100.0)),
            idle_throttle_us=int(round(reported_thr)),
            err_x_px=self.last_err_x,
            yaw_err_cdeg=int(round(yaw_err_deg * 100.0)),
            version=BOX_STATUS_VERSION_YAW,
        )
        try:
            apm.push_broadcast(packet)
        except Exception:
            pass

    def tick(
        self,
        now: float,
        frame_w: int,
        frame_h: int,
        telemetry: Optional[Dict[str, Any]],
        target_state: Optional[TargetState] = None,
    ) -> None:
        if not self.enabled:
            return

        armed = bool(telemetry and (telemetry.get("sys_disarm_flag") is False))
        dt = 0.005 if self._last_tick_t is None else _clamp(now - self._last_tick_t, 0.001, 0.25)
        self._last_tick_t = now

        actual_yaw, _ = self._get_actual_yaw_and_rate(telemetry)

        has_vis = bool(target_state is not None and target_state.visible and frame_w > 0 and frame_h > 0)
        err_x = int(round(target_state.raw_err_x)) if (has_vis and target_state is not None) else 0
        self.has_visual_target = has_vis
        self.last_err_x = err_x

        if not armed:
            if self._was_armed:
                self.on_disarm()
            else:
                self.current_throttle = BOX_THROTTLE_MIN
                self.cmd_yaw_rate_deg_s = 0.0
                self.target_yaw_deg = actual_yaw
        else:
            if not self._was_armed:
                self._was_armed = True
                self._ramp_done = False
                self.current_throttle = BOX_THROTTLE_MIN
                self._base_yaw_deg = actual_yaw
                self.target_yaw_deg = actual_yaw
                self.cmd_yaw_rate_deg_s = 0.0
                self._was_visual_moving = False

            # 1. Smooth throttle ramp on initial arm, then slew-track live idle_throttle_target updates!
            ramp_rate = (
                max(80.0, (self.idle_throttle_target - BOX_THROTTLE_MIN) / max(0.2, BOX_THROTTLE_RAMP_S))
                if not self._ramp_done
                else BOX_THROTTLE_SLEW_US_S
            )
            self.current_throttle = slew_limit(self.current_throttle, self.idle_throttle_target, ramp_rate, dt)
            self.current_throttle = _clamp(self.current_throttle, BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)
            if abs(self.current_throttle - self.idle_throttle_target) < 1.0:
                self._ramp_done = True

            # 2. Pure-Yaw angle setpoint update (`angle_yaw`, with `angle_rate_yaw = 0.0` since YawHold is ON!)
            if self._reanchor_yaw_on_next_tick:
                self.target_yaw_deg = actual_yaw
                self._base_yaw_deg = actual_yaw
                self._was_visual_moving = False
                self._reanchor_yaw_on_next_tick = False

            if self.manual_yaw_mode:
                base_yaw = self._base_yaw_deg if self._base_yaw_deg is not None else actual_yaw
                self.cmd_yaw_rate_deg_s = 0.0
                self.target_yaw_deg = wrap_deg_180(base_yaw + self.manual_yaw_offset_deg)
                self._was_visual_moving = False
            else:
                desired_rate = 0.0
                if has_vis and target_state is not None:
                    soft_ex = soft_deadzone(target_state.comp_err_x, BOX_YAW_DEADZONE_PX)
                    if soft_ex != 0.0:
                        # Pure P outer loop (no visual Kd; inner 4~8kHz YawHold+Rate PID handles damping)
                        desired_rate = _clamp(
                            soft_ex * BOX_YAW_KP_DEG_S_PER_PX * BOX_YAW_SIGN,
                            -BOX_MAX_YAW_RATE_DEG_S,
                            BOX_MAX_YAW_RATE_DEG_S,
                        )

                if target_state is not None and target_state.selected_track_id <= 0:
                    self.cmd_yaw_rate_deg_s = 0.0
                else:
                    self.cmd_yaw_rate_deg_s = slew_limit(
                        self.cmd_yaw_rate_deg_s,
                        desired_rate,
                        BOX_YAW_SLEW_DEG_S2,
                        dt,
                    )
                    if abs(self.cmd_yaw_rate_deg_s) < 0.05 and desired_rate == 0.0:
                        self.cmd_yaw_rate_deg_s = 0.0

                if abs(self.cmd_yaw_rate_deg_s) < 0.05 and desired_rate == 0.0:
                    self.cmd_yaw_rate_deg_s = 0.0

                # Align with host CBTR Yaw mux (`AngleRate___Yaw != 0` -> rate mode, `== 0` -> locks `Angle___Yaw`):
                # While rotating (`cmd_yaw_rate != 0`), track `actual_yaw` with zero lead so the instant
                # `cmd_yaw_rate` hits 0.0, `target_yaw_deg` latches cleanly at the exact stopped heading!
                if self.cmd_yaw_rate_deg_s != 0.0 or (target_state is not None and target_state.selected_track_id <= 0):
                    self.target_yaw_deg = actual_yaw
                    self._was_visual_moving = (self.cmd_yaw_rate_deg_s != 0.0)
                elif self._was_visual_moving:
                    self.target_yaw_deg = actual_yaw
                    self._was_visual_moving = False

                self._base_yaw_deg = actual_yaw

            out_rate_yaw = 0.0 if self.manual_yaw_mode else float(self.cmd_yaw_rate_deg_s)
            try:
                apm.set_cbtr(
                    angle_rate_pitch=0.0,
                    angle_rate_roll=0.0,
                    angle_rate_yaw=out_rate_yaw,
                    angle_pitch=0.0,
                    angle_roll=0.0,
                    angle_yaw=float(self.target_yaw_deg),
                    throttle=float(self.current_throttle),
                )
            except Exception:
                pass

        # Throttled 0xFD 0x05 status broadcast (~8 Hz + immediate on parameter change)
        if self._force_status_pub or self._last_status_t is None or (now - self._last_status_t) >= BOX_STATUS_INTERVAL_S:
            self._force_status_pub = False
            self._push_status(telemetry, armed=armed)
            self._last_status_t = now


g_box_mode_controller = BoxModeController()
