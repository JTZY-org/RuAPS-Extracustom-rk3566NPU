# /etc/rknn/box_mode.py
"""
Teaching PID Box Mode (箱体模式) Controller.

When enabled (0xE0 01):
  1. Reads idle throttle (_flag_ESC_Lazy_Per) from APSconfig.json if available.
  2. Applies teaching Box Mode PID post-multipliers via apm.set_pid() (baseline = 1.0):
     - AngleLimGain = (1.0, 1.0, 1.0)
     - AngleGain    = (1.0, 1.0, 1.0)
     - P            = (BOX_P_SCALE, BOX_P_SCALE, BOX_P_SCALE)
     - I            = (BOX_I_SCALE, BOX_I_SCALE, BOX_I_SCALE)
     - D            = (BOX_D_SCALE, BOX_D_SCALE, BOX_D_SCALE)
  3. While ARMED (sys_disarm_flag is False), drives apm.set_cbtr() at a safe,
     hard-capped idle throttle (smooth ramp 1000 -> idle_throttle <= 1280 us)
     with Roll/Pitch following XY target offset (visual YOLO/red-target or manual
     0xE0 02 centidegree setpoint) through a 1st-order low-pass filter.
  4. Emits 18-byte 0xFD 0x05 Box Mode status packets at ~8 Hz while active (and
     one final OFF frame on exit).
When disabled (0xE0 00):
  Restores all 15 PID post-multipliers to baseline 1.0 via apm.set_pid() and resets all states.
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
    BOX_FLAG_MANUAL_XY,
    BOX_FLAG_ON,
    BOX_FLAG_PID_APPLIED,
    pack_box_status,
)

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

# Teaching Box Mode PID post-multipliers (applied on top of baseline 1.0)
BOX_P_SCALE = 1.0    # 1.0 = unchanged (set 1.30 for +30%)
BOX_I_SCALE = 1.0    # 1.0 = unchanged (set 0.0 to zero integral term)
BOX_D_SCALE = 1.0    # 1.0 = unchanged (set 1.25 for +25%)

# Idle throttle bounds (us) - strictly below takeoff thrust
BOX_THROTTLE_MIN = 1000.0
BOX_IDLE_THROTTLE_DEFAULT = 1200.0
BOX_THROTTLE_CAP = 1280.0
BOX_THROTTLE_RAMP_S = 2.0

# XY -> Roll/Pitch visual mapping & smoothing
BOX_MAX_TILT_DEG = 15.0
BOX_DEADZONE_PX = 24
BOX_ROLL_DEG_PER_PX = 0.025
BOX_PITCH_DEG_PER_PX = 0.025
BOX_ROLL_SIGN = 1    # +X (target right of center) -> +Roll
BOX_PITCH_SIGN = -1  # +Y (target below center) -> -Pitch
BOX_LPF_CUTOFF_HZ = 3.0
BOX_STATUS_INTERVAL_S = 0.125  # 8 Hz


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def load_aps_baseline(config_paths=APS_CONFIG_CANDIDATE_PATHS) -> Tuple[Dict[str, float], float, Optional[str]]:
    """
    Return baseline PID post-multipliers (all 1.0) and read _flag_ESC_Lazy_Per
    from APSconfig.json if available.
    Returns (base_pid_multipliers_dict, idle_throttle_us, loaded_path_or_None).
    """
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
    """Derive teaching Box Mode PID: I=0, P*BOX_P_SCALE(1.0), D*BOX_D_SCALE(1.0), AngleLimGain/AngleGain unchanged."""
    box_pid = dict(base_pid)
    for axis in ("pitch", "roll", "yaw"):
        box_pid[f"p_set_{axis}"] = base_pid[f"p_set_{axis}"] * BOX_P_SCALE
        box_pid[f"i_set_{axis}"] = base_pid[f"i_set_{axis}"] * BOX_I_SCALE
        box_pid[f"d_set_{axis}"] = base_pid[f"d_set_{axis}"] * BOX_D_SCALE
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

        self._ramp_start_t: Optional[float] = None
        self._last_tick_t: Optional[float] = None
        self._last_status_t: Optional[float] = None
        self._hold_yaw: Optional[float] = None
        self._was_armed: bool = False

        # Manual XY override (E0 02 <roll_cdeg> <pitch_cdeg>)
        self.manual_xy_mode: bool = False
        self.manual_roll_deg: float = 0.0
        self.manual_pitch_deg: float = 0.0

        # Filtered attitude commands (deg)
        self.filtered_roll_deg: float = 0.0
        self.filtered_pitch_deg: float = 0.0
        self.last_err_x: int = 0
        self.last_err_y: int = 0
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
        base_pid, cfg_idle, loaded_path = load_aps_baseline(self._config_paths)
        self.base_pid = base_pid
        self.box_pid = compute_box_pid(base_pid)
        if custom_idle_throttle is not None and math.isfinite(custom_idle_throttle):
            self.idle_throttle_target = _clamp(float(custom_idle_throttle), BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)
        else:
            self.idle_throttle_target = _clamp(cfg_idle, BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)

        self.enabled = True
        self.manual_xy_mode = False
        self.manual_roll_deg = 0.0
        self.manual_pitch_deg = 0.0
        self.filtered_roll_deg = 0.0
        self.filtered_pitch_deg = 0.0
        self.current_throttle = BOX_THROTTLE_MIN
        self._ramp_start_t = None
        self._last_tick_t = None
        self._hold_yaw = None
        self._was_armed = False
        self.last_err_x = 0
        self.last_err_y = 0
        self.has_visual_target = False

        self.pid_applied = self._apply_pid_dict(self.box_pid)
        src = loaded_path if loaded_path else "defaults"
        sys.stdout.write(
            f"\n[Python] Box mode ON (src={src}, pid_applied={int(self.pid_applied)}, "
            f"idle={self.idle_throttle_target:.0f}us, "
            f"mul_P={self.box_pid['p_set_pitch']:.2f}, "
            f"mul_I={self.box_pid['i_set_pitch']:.2f}, "
            f"mul_D={self.box_pid['d_set_pitch']:.2f})\n"
        )
        sys.stdout.flush()

    def disable(self, telemetry: Optional[Dict[str, Any]] = None) -> None:
        was_enabled = self.enabled
        self.enabled = False
        self.manual_xy_mode = False
        self.manual_roll_deg = 0.0
        self.manual_pitch_deg = 0.0
        self.filtered_roll_deg = 0.0
        self.filtered_pitch_deg = 0.0
        self.current_throttle = BOX_THROTTLE_MIN
        self._ramp_start_t = None
        self._last_tick_t = None
        self._hold_yaw = None
        self._was_armed = False
        self.last_err_x = 0
        self.last_err_y = 0
        self.has_visual_target = False

        restored = False
        if self.pid_applied:
            restored = self._apply_pid_dict(self.base_pid)
            self.pid_applied = False

        if was_enabled:
            self._push_status(telemetry, armed=False)
            sys.stdout.write(f"\n[Python] Box mode OFF (baseline PID restored={int(restored)})\n")
            sys.stdout.flush()

    def set_manual_xy_cdeg(self, roll_cdeg: int, pitch_cdeg: int) -> None:
        if not self.enabled:
            return
        self.manual_xy_mode = True
        self.manual_roll_deg = _clamp(float(roll_cdeg) / 100.0, -BOX_MAX_TILT_DEG, BOX_MAX_TILT_DEG)
        self.manual_pitch_deg = _clamp(float(pitch_cdeg) / 100.0, -BOX_MAX_TILT_DEG, BOX_MAX_TILT_DEG)

    def clear_manual_xy(self) -> None:
        if not self.enabled:
            return
        self.manual_xy_mode = False
        self.manual_roll_deg = 0.0
        self.manual_pitch_deg = 0.0

    def on_disarm(self) -> None:
        self._ramp_start_t = None
        self.current_throttle = BOX_THROTTLE_MIN
        self.filtered_roll_deg = 0.0
        self.filtered_pitch_deg = 0.0
        self._hold_yaw = None
        self._was_armed = False

    def _select_visual_error(
        self,
        telemetry: Optional[Dict[str, Any]],
        frame_w: int,
        frame_h: int,
        red_target: Optional[Tuple[int, int, float]] = None,
    ) -> Tuple[bool, int, int]:
        if frame_w <= 0 or frame_h <= 0:
            return False, 0, 0

        cx_mid = frame_w / 2.0
        cy_mid = frame_h / 2.0

        # Priority 1: YOLO detections (prefer highest-confidence valid box)
        dets = telemetry.get("detections") if telemetry else None
        best_box = None
        best_conf = -1.0
        if isinstance(dets, list):
            for det in dets:
                if not isinstance(det, dict):
                    continue
                box = det.get("box")
                if not isinstance(box, (list, tuple)) or len(box) < 4:
                    continue
                if any(v is None for v in box[:4]):
                    continue
                conf = float(det.get("confidence") or 0.0)
                if conf > best_conf:
                    best_conf = conf
                    best_box = box

        if best_box is not None:
            cx = (float(best_box[0]) + float(best_box[2])) / 2.0
            cy = (float(best_box[1]) + float(best_box[3])) / 2.0
            return True, int(round(cx - cx_mid)), int(round(cy - cy_mid))

        # Priority 2: Optional red target fallback
        if red_target is not None and red_target[0] >= 0 and red_target[1] >= 0:
            return True, int(round(float(red_target[0]) - cx_mid)), int(round(float(red_target[1]) - cy_mid))

        return False, 0, 0

    def _get_actual_euler(self, telemetry: Optional[Dict[str, Any]]) -> Tuple[float, float, float]:
        """Returns (roll_deg, pitch_deg, yaw_v_deg)."""
        roll_deg = 0.0
        pitch_deg = 0.0
        yaw_deg = 0.0
        if telemetry:
            euler = telemetry.get("att_euler_angle")
            if isinstance(euler, (list, tuple)) and len(euler) >= 2:
                if euler[0] is not None and math.isfinite(float(euler[0])):
                    roll_deg = float(euler[0])
                if euler[1] is not None and math.isfinite(float(euler[1])):
                    pitch_deg = float(euler[1])
            yaw_v = telemetry.get("att_euler_angle_yaw_v")
            if yaw_v is not None and math.isfinite(float(yaw_v)):
                yaw_deg = float(yaw_v)
            elif isinstance(euler, (list, tuple)) and len(euler) >= 3 and euler[2] is not None:
                val = float(euler[2])
                if math.isfinite(val):
                    yaw_deg = val - 360.0 if val > 180.0 else val
        return roll_deg, pitch_deg, yaw_deg

    def _push_status(self, telemetry: Optional[Dict[str, Any]], armed: bool) -> None:
        actual_roll, actual_pitch, _ = self._get_actual_euler(telemetry)
        flags = 0
        if self.enabled:
            flags |= BOX_FLAG_ON
        if armed:
            flags |= BOX_FLAG_ARMED
        if self.has_visual_target:
            flags |= BOX_FLAG_HAS_VISUAL_TARGET
        if self.manual_xy_mode:
            flags |= BOX_FLAG_MANUAL_XY
        if self.pid_applied:
            flags |= BOX_FLAG_PID_APPLIED

        packet = pack_box_status(
            flags=flags,
            target_roll_cdeg=int(round(self.filtered_roll_deg * 100.0)),
            target_pitch_cdeg=int(round(self.filtered_pitch_deg * 100.0)),
            actual_roll_cdeg=int(round(actual_roll * 100.0)),
            actual_pitch_cdeg=int(round(actual_pitch * 100.0)),
            idle_throttle_us=int(round(self.current_throttle)),
            err_x_px=self.last_err_x,
            err_y_px=self.last_err_y,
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
        red_target: Optional[Tuple[int, int, float]] = None,
    ) -> None:
        if not self.enabled:
            return

        armed = bool(telemetry and (telemetry.get("sys_disarm_flag") is False))
        dt = 0.0 if self._last_tick_t is None else max(0.0, min(0.5, now - self._last_tick_t))
        self._last_tick_t = now

        # Visual error computation (always updated for telemetry even while disarmed)
        has_vis, err_x, err_y = self._select_visual_error(telemetry, frame_w, frame_h, red_target)
        self.has_visual_target = has_vis
        self.last_err_x = err_x
        self.last_err_y = err_y

        if not armed:
            if self._was_armed:
                self.on_disarm()
            else:
                self.current_throttle = BOX_THROTTLE_MIN
                self.filtered_roll_deg = 0.0
                self.filtered_pitch_deg = 0.0
        else:
            if not self._was_armed:
                self._was_armed = True
                self._ramp_start_t = now
                _, _, cur_yaw = self._get_actual_euler(telemetry)
                self._hold_yaw = cur_yaw
                self.filtered_roll_deg = 0.0
                self.filtered_pitch_deg = 0.0

            # Compute smooth idle throttle ramp (strictly capped <= BOX_THROTTLE_CAP)
            if self._ramp_start_t is None:
                self._ramp_start_t = now
            elapsed = max(0.0, now - self._ramp_start_t)
            if BOX_THROTTLE_RAMP_S > 0.0 and elapsed < BOX_THROTTLE_RAMP_S:
                ratio = elapsed / BOX_THROTTLE_RAMP_S
                thr = BOX_THROTTLE_MIN + (self.idle_throttle_target - BOX_THROTTLE_MIN) * ratio
            else:
                thr = self.idle_throttle_target
            self.current_throttle = _clamp(thr, BOX_THROTTLE_MIN, BOX_THROTTLE_CAP)

            # Determine raw target roll/pitch
            if self.manual_xy_mode:
                raw_roll = self.manual_roll_deg
                raw_pitch = self.manual_pitch_deg
            elif has_vis:
                eff_x = err_x if abs(err_x) > BOX_DEADZONE_PX else 0
                eff_y = err_y if abs(err_y) > BOX_DEADZONE_PX else 0
                raw_roll = _clamp(eff_x * BOX_ROLL_SIGN * BOX_ROLL_DEG_PER_PX, -BOX_MAX_TILT_DEG, BOX_MAX_TILT_DEG)
                raw_pitch = _clamp(eff_y * BOX_PITCH_SIGN * BOX_PITCH_DEG_PER_PX, -BOX_MAX_TILT_DEG, BOX_MAX_TILT_DEG)
            else:
                raw_roll = 0.0
                raw_pitch = 0.0

            # First-order low-pass filter to prevent box-jitter rig vibration
            if dt > 0.0 and BOX_LPF_CUTOFF_HZ > 0.0:
                tau = 1.0 / (2.0 * math.pi * BOX_LPF_CUTOFF_HZ)
                alpha = dt / (tau + dt)
                self.filtered_roll_deg += alpha * (raw_roll - self.filtered_roll_deg)
                self.filtered_pitch_deg += alpha * (raw_pitch - self.filtered_pitch_deg)
            else:
                self.filtered_roll_deg = raw_roll
                self.filtered_pitch_deg = raw_pitch

            self.filtered_roll_deg = _clamp(self.filtered_roll_deg, -BOX_MAX_TILT_DEG, BOX_MAX_TILT_DEG)
            self.filtered_pitch_deg = _clamp(self.filtered_pitch_deg, -BOX_MAX_TILT_DEG, BOX_MAX_TILT_DEG)

            hold_yaw = self._hold_yaw if self._hold_yaw is not None else 0.0
            try:
                apm.set_cbtr(
                    angle_rate_pitch=0.0,
                    angle_rate_roll=0.0,
                    angle_rate_yaw=0.0,
                    angle_pitch=float(self.filtered_pitch_deg),
                    angle_roll=float(self.filtered_roll_deg),
                    angle_yaw=float(hold_yaw),
                    throttle=float(self.current_throttle),
                )
            except Exception:
                pass

        # Throttled 0xFD 0x05 status broadcast (~8 Hz)
        if self._last_status_t is None or (now - self._last_status_t) >= BOX_STATUS_INTERVAL_S:
            self._push_status(telemetry, armed=armed)
            self._last_status_t = now


g_box_mode_controller = BoxModeController()
