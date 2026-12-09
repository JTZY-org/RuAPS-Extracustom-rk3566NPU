# /etc/rknn/visual_tracker.py
"""
Airborne Visual Servoing Controllers (consuming shared `target_perception.py` upstream).

Modes:
  1. Yaw Track (`0xD1` 2B -> `0xFD 0x01`, 11B):
     Continuous soft-deadzone PD + angular slew-rate limiter on IMU-decoupled `comp_err_x`.
  2. Flight Pan Follow (`0xD3` 2B -> `0xFD 0x02`, 17B):
     Continuous soft-deadzone PD + translational slew-rate limiter on IMU-decoupled `(comp_err_x, comp_err_y)`.
  3. Range-Hold / Retreat (`0xD4` 2B -> `0xFD 0x03`, 11B):
     Locks smoothed target scale `side_px` with FOV border-clip forward-motion guard + slew-rate limiter.

Strict target rule:
  Requires a non-zero `selected_track_id` locked via `0xD6` in `target_perception`.
  When unlocked or occluded, smoothly decelerates to zero speed (never hijacks onto other boxes).
"""
from __future__ import annotations

import sys
import time
from typing import Optional, Tuple

import apm
import target_perception
from protocol import (
    ACTIVE_MODE_NONE,
    ACTIVE_MODE_PAN_FOLLOW,
    ACTIVE_MODE_RANGE_ONLY,
    ACTIVE_MODE_YAW_TRACK,
    RANGE_FLAG_HAS_REF,
    TRACK_AXIS_YAW,
    TRACK_FLAG_COMMANDED,
    TRACK_FLAG_HAS_PERSON,
    TRACK_FLAG_ON,
    pack_flight_feedback,
    pack_range_feedback,
    pack_track_feedback,
)
from target_perception import TargetState, slew_limit, soft_deadzone

# ==============================================================================
# Visual Servoing Tuning Parameters (1920x1080 normalized gains)
# ==============================================================================
TRACK_DEADZONE_PX = 24

# 1. Yaw Track Pure-P & Slew Limit (Inner 4~8kHz gyro PID handles rate damping!)
TRACK_YAW_KP_DEG_S_PER_PX = 0.085     # ~800px edge -> ~60 deg/s smoothly across half-screen
TRACK_YAW_LIMIT_DEG_S = 60
TRACK_YAW_SLEW_DEG_S2 = 160.0         # Max yaw angular acceleration (deg/s^2)
TRACK_YAW_SIGN = 1                    # Must be int 1 or -1

# 2. Flight Pan Follow Pure-P & Slew Limit (+Y = left, -Y = right; +Z = descent)
TRACK_PAN_KP_CM_S_PER_PX = 0.055      # ~450px offset -> 25 cm/s smoothly across half-screen
TRACK_PAN_LIMIT_CM_S = 25
TRACK_PAN_SLEW_CM_S2 = 75.0           # Max lateral/vertical acceleration (cm/s^2)
TRACK_PAN_Y_SIGN = -1
TRACK_PAN_Z_SIGN = 1

# 3. Range-Hold / Retreat (+X = forward, -X = backward; bigger box -> retreat)
TRACK_RANGE_KP_CM_S_PER_PX = 0.22
TRACK_RANGE_LIMIT_CM_S = 25
TRACK_RANGE_DEADZONE_PX = 16
TRACK_RANGE_SLEW_CM_S2 = 65.0         # Smooth fore/aft acceleration
TRACK_RANGE_X_SIGN = -1

# Downlink UI feedback throttle (~15 Hz so 200 Hz control loop never floods MSP downlink)
TRACK_FEEDBACK_INTERVAL_S = 0.065


def _yaw_sign_ready() -> Tuple[bool, int]:
    sign = TRACK_YAW_SIGN
    if type(sign) is not int or sign not in (1, -1):
        return False, 0
    return True, sign


def _pan_signs_ready() -> Tuple[bool, int, int]:
    y_sign = TRACK_PAN_Y_SIGN
    z_sign = TRACK_PAN_Z_SIGN
    if type(y_sign) is not int or y_sign not in (1, -1):
        return False, 0, 0
    if type(z_sign) is not int or z_sign not in (1, -1):
        return False, 0, 0
    return True, y_sign, z_sign


def _range_sign_ready() -> Tuple[bool, int]:
    sign = TRACK_RANGE_X_SIGN
    if type(sign) is not int or sign not in (1, -1):
        return False, 0
    return True, sign


def _clamp_val(raw: float, limit: float) -> float:
    if raw > limit:
        return limit
    if raw < -limit:
        return -limit
    return raw


class VisualTracker:
    """Stateful PD + Slew-Limited visual tracking controller backed by `SharedTargetPerception`."""

    def __init__(self) -> None:
        self.person_track_enabled: bool = False
        self.flight_follow_enabled: bool = False
        self.range_hold_enabled: bool = False

        self.range_hold_ref_px: Optional[float] = None
        self._pending_range_scale: float = 1.0
        self._last_selection_version: int = -1

        self._cmd_x_cm_s: float = 0.0
        self._cmd_y_cm_s: float = 0.0
        self._cmd_z_cm_s: float = 0.0
        self._cmd_yaw_deg_s: float = 0.0

        self._last_track_fb_t: Optional[float] = None
        self._last_flight_fb_t: Optional[float] = None
        self._last_range_fb_t: Optional[float] = None

        self.last_frame_width: int = 1920
        self.last_frame_height: int = 1080

    @property
    def is_any_active(self) -> bool:
        return self.person_track_enabled or self.flight_follow_enabled or self.range_hold_enabled

    @property
    def active_mode_code(self) -> int:
        if self.person_track_enabled:
            return ACTIVE_MODE_YAW_TRACK
        if self.flight_follow_enabled:
            return ACTIVE_MODE_PAN_FOLLOW
        if self.range_hold_enabled:
            return ACTIVE_MODE_RANGE_ONLY
        return ACTIVE_MODE_NONE

    def update_frame_size(self, width: int, height: int) -> None:
        if width and width > 0:
            self.last_frame_width = int(width)
        if height and height > 0:
            self.last_frame_height = int(height)

    # ------------------------------------------------------------------
    # Mode Start / Stop Transitions
    # ------------------------------------------------------------------
    def start_person_track(self) -> bool:
        self.stop_flight_follow("yaw track", always_zero_speed=False)
        self.person_track_enabled = True
        self._cmd_y_cm_s = 0.0
        self._cmd_z_cm_s = 0.0
        self._cmd_yaw_deg_s = 0.0
        target_perception.g_target_perception.reset_attitude_reference()
        ready, sign = _yaw_sign_ready()
        tid = target_perception.g_target_perception.selected_track_id
        msg = f"yaw sign={sign:+d}, target_id={tid}" if ready else "TRACK_YAW_SIGN invalid, feedback only"
        sys.stdout.write(f"\n[Python] Yaw track ON ({msg})\n")
        sys.stdout.flush()
        return True

    def stop_person_track(self, reason: str, always_zero_speed: bool) -> None:
        was_on = self.person_track_enabled
        self.person_track_enabled = False
        self._cmd_yaw_deg_s = 0.0

        did_speed = False
        if (was_on or always_zero_speed) and not self.flight_follow_enabled and not self.range_hold_enabled:
            self._cmd_x_cm_s = 0.0
            apm.set_speed(0, 0, 0, 0)
            did_speed = True

        if was_on:
            flags = TRACK_FLAG_COMMANDED if did_speed else 0x00
            apm.push_broadcast(pack_track_feedback(flags, 0, 0, TRACK_AXIS_YAW, 0, self.last_frame_width))
            sys.stdout.write(f"\n[Python] Yaw track OFF ({reason}), speed zeroed\n")
            sys.stdout.flush()

    def start_flight_follow(self, box_mode_on: bool = False, landing_active: bool = False) -> bool:
        if box_mode_on:
            sys.stdout.write("\n[Python] Flight follow ignored: fixed-box mode is on\n")
            sys.stdout.flush()
            return False
        if landing_active:
            sys.stdout.write("\n[Python] Flight follow ignored: landing\n")
            sys.stdout.flush()
            return False

        self.stop_person_track("flight follow", always_zero_speed=False)
        self.flight_follow_enabled = True
        self._cmd_y_cm_s = 0.0
        self._cmd_z_cm_s = 0.0
        target_perception.g_target_perception.reset_attitude_reference()
        ready, y_sign, z_sign = _pan_signs_ready()
        tid = target_perception.g_target_perception.selected_track_id
        msg = f"y_sign={y_sign:+d} z_sign={z_sign:+d}, target_id={tid}" if ready else "pan signs invalid"
        sys.stdout.write(f"\n[Python] Flight follow ON ({msg})\n")
        sys.stdout.flush()
        return True

    def stop_flight_follow(self, reason: str, always_zero_speed: bool) -> None:
        was_on = self.flight_follow_enabled
        self.flight_follow_enabled = False
        self._cmd_y_cm_s = 0.0
        self._cmd_z_cm_s = 0.0

        did_speed = False
        if (was_on or always_zero_speed) and not self.person_track_enabled and not self.range_hold_enabled:
            self._cmd_x_cm_s = 0.0
            apm.set_speed(0, 0, 0, 0)
            did_speed = True

        if was_on:
            flags = TRACK_FLAG_COMMANDED if did_speed else 0x00
            apm.push_broadcast(
                pack_flight_feedback(flags, 0, 0, 0, 0, 0, 0, self.last_frame_width, self.last_frame_height)
            )
            sys.stdout.write(f"\n[Python] Flight follow OFF ({reason}), speed zeroed\n")
            sys.stdout.flush()

    def start_range_hold(self, box_mode_on: bool = False, landing_active: bool = False) -> bool:
        if box_mode_on:
            sys.stdout.write("\n[Python] Range hold ignored: fixed-box mode is on\n")
            sys.stdout.flush()
            return False
        if landing_active:
            sys.stdout.write("\n[Python] Range hold ignored: landing\n")
            sys.stdout.flush()
            return False

        self.range_hold_enabled = True
        self.range_hold_ref_px = None
        self._pending_range_scale = 1.0
        self._cmd_x_cm_s = 0.0
        ready, sign = _range_sign_ready()
        tid = target_perception.g_target_perception.selected_track_id
        msg = f"x_sign={sign:+d}, target_id={tid}" if ready else "TRACK_RANGE_X_SIGN invalid"
        sys.stdout.write(f"\n[Python] Range hold ON ({msg})\n")
        sys.stdout.flush()
        return True

    def set_range_ref_px(
        self,
        ref_px: float,
        box_mode_on: bool = False,
        landing_active: bool = False,
    ) -> bool:
        """Enable Range-Hold with an explicit target apparent scale `ref_px` (`0xD4 02 <i16>`)."""
        if box_mode_on or landing_active:
            return False
        clamped = max(60.0, min(950.0, float(ref_px)))
        if not self.range_hold_enabled:
            self.range_hold_enabled = True
            self._cmd_x_cm_s = 0.0
        self.range_hold_ref_px = clamped
        self._pending_range_scale = 1.0
        self._last_selection_version = target_perception.g_target_perception.selection_version
        sys.stdout.write(f"\n[Python] Range hold target ref_px set -> {clamped:.0f}px\n")
        sys.stdout.flush()
        return True

    def adjust_range_ref_pct(
        self,
        delta_pct: int,
        current_side_px: float = 0.0,
        box_mode_on: bool = False,
        landing_active: bool = False,
    ) -> bool:
        """
        Step Range-Hold distance closer (`delta_pct > 0`, larger box) or further (`delta_pct < 0`, smaller box)
        via `0xD4 03 <i16 delta_pct>`.
        """
        if box_mode_on or landing_active:
            return False
        if not self.range_hold_enabled:
            self.range_hold_enabled = True
            self._cmd_x_cm_s = 0.0
        pct = max(-60.0, min(100.0, float(delta_pct)))
        mult = 1.0 + (pct / 100.0)
        cur_sel_ver = target_perception.g_target_perception.selection_version
        if self._last_selection_version != cur_sel_ver:
            self._last_selection_version = cur_sel_ver
            self.range_hold_ref_px = None

        base = self.range_hold_ref_px
        if base is None or base <= 0.0:
            if current_side_px > 0.0:
                base = current_side_px
            else:
                self._pending_range_scale = max(0.4, min(2.5, self._pending_range_scale * mult))
                sys.stdout.write(
                    f"\n[Python] Range hold pending scale queued ({pct:+.0f}%, mult={self._pending_range_scale:.2f}x)\n"
                )
                sys.stdout.flush()
                return True
        new_ref = max(60.0, min(950.0, base * mult))
        self.range_hold_ref_px = new_ref
        self._pending_range_scale = 1.0
        sys.stdout.write(
            f"\n[Python] Range hold ref_px adjusted ({pct:+.0f}%) -> {new_ref:.0f}px (base={base:.0f}px)\n"
        )
        sys.stdout.flush()
        return True

    def stop_range_hold(self, reason: str, always_zero_speed: bool) -> None:
        was_on = self.range_hold_enabled
        self.range_hold_enabled = False
        self.range_hold_ref_px = None
        self._cmd_x_cm_s = 0.0

        did_speed = False
        if (was_on or always_zero_speed) and not self.person_track_enabled and not self.flight_follow_enabled:
            apm.set_speed(0, 0, 0, 0)
            did_speed = True

        if was_on:
            flags = TRACK_FLAG_COMMANDED if did_speed else 0x00
            apm.push_broadcast(pack_range_feedback(flags, 0, 0, 0, 0))
            sys.stdout.write(f"\n[Python] Range hold OFF ({reason})\n")
            sys.stdout.flush()

    def stop_all(self, reason: str, always_zero_speed: bool) -> None:
        self.stop_flight_follow(reason, always_zero_speed=always_zero_speed)
        self.stop_person_track(reason, always_zero_speed=always_zero_speed)
        self.stop_range_hold(reason, always_zero_speed=always_zero_speed)

    # ------------------------------------------------------------------
    # Per-Frame Closed-Loop Execution
    # ------------------------------------------------------------------
    def _range_command(self, state: TargetState) -> Tuple[float, int, int, bool, bool]:
        if state.selection_version != self._last_selection_version:
            self._last_selection_version = state.selection_version
            self.range_hold_ref_px = None
            self._pending_range_scale = 1.0

        ready, sign = _range_sign_ready()
        used_box = state.visible and state.side_px > 0.0
        side = state.side_px if used_box else 0.0

        if used_box and self.range_hold_ref_px is None and not state.border_clipped:
            scaled_ref = max(60.0, min(950.0, side * self._pending_range_scale))
            self.range_hold_ref_px = scaled_ref
            self._pending_range_scale = 1.0
            sys.stdout.write(
                f"\n[Python] Range hold locked ref={scaled_ref:.0f}px on track_id=#{state.selected_track_id}\n"
            )
            sys.stdout.flush()

        has_ref = self.range_hold_ref_px is not None and self.range_hold_ref_px > 0.0
        size_err = 0
        target_x_cm_s = 0.0
        if has_ref and used_box and self.range_hold_ref_px is not None:
            raw_size_err = side - self.range_hold_ref_px
            size_err = int(round(raw_size_err))
            soft_size_err = soft_deadzone(raw_size_err, TRACK_RANGE_DEADZONE_PX)
            if ready and soft_size_err != 0.0:
                target_x_cm_s = _clamp_val(
                    soft_size_err * sign * TRACK_RANGE_KP_CM_S_PER_PX,
                    TRACK_RANGE_LIMIT_CM_S,
                )
                # Border-clip guard: if target touches image borders (too close / half-body cropped),
                # NEVER command forward (+X > 0) approach! Retreat (-X < 0) remains allowed.
                if state.border_clipped and target_x_cm_s > 0.0:
                    target_x_cm_s = 0.0

        if state.selected_track_id <= 0:
            self._cmd_x_cm_s = 0.0
        elif state.border_clipped and target_x_cm_s >= 0.0 and self._cmd_x_cm_s > 0.0:
            # Immediate forward brake when target touches image border (never coast forward into person)
            self._cmd_x_cm_s = 0.0
        else:
            self._cmd_x_cm_s = slew_limit(self._cmd_x_cm_s, target_x_cm_s, TRACK_RANGE_SLEW_CM_S2, state.dt)
            if abs(self._cmd_x_cm_s) < 0.05 and target_x_cm_s == 0.0:
                self._cmd_x_cm_s = 0.0

        return self._cmd_x_cm_s, size_err, int(round(side)), has_ref, ready

    def _emit_range_feedback(
        self,
        now: float,
        used_box: bool,
        commanded_range: bool,
        has_ref: bool,
        x_cm_s: int,
        size_err: int,
        side_px: int,
    ) -> None:
        if self._last_range_fb_t is not None and (now - self._last_range_fb_t) < TRACK_FEEDBACK_INTERVAL_S:
            return
        self._last_range_fb_t = now
        range_flags = TRACK_FLAG_ON
        if used_box:
            range_flags |= TRACK_FLAG_HAS_PERSON
        if commanded_range:
            range_flags |= TRACK_FLAG_COMMANDED
        if has_ref:
            range_flags |= RANGE_FLAG_HAS_REF
        ref_px = int(round(self.range_hold_ref_px)) if self.range_hold_ref_px else 0
        apm.push_broadcast(pack_range_feedback(range_flags, x_cm_s, size_err, ref_px, side_px))

    def _tick_person_track(self, width: int, state: TargetState) -> None:
        frame_w = int(width) if width and width > 0 else self.last_frame_width
        used_box = state.visible and frame_w > 0
        error_px = int(round(state.comp_err_x)) if used_box else 0
        turn = 0
        if used_box:
            if error_px > TRACK_DEADZONE_PX:
                turn = 1
            elif error_px < -TRACK_DEADZONE_PX:
                turn = -1

        ready, sign = _yaw_sign_ready()
        target_yaw = 0.0
        if ready and used_box and turn != 0:
            soft_ex = soft_deadzone(state.comp_err_x, TRACK_DEADZONE_PX)
            target_yaw = _clamp_val(soft_ex * TRACK_YAW_KP_DEG_S_PER_PX * sign, TRACK_YAW_LIMIT_DEG_S)

        if state.selected_track_id <= 0:
            self._cmd_yaw_deg_s = 0.0
        else:
            self._cmd_yaw_deg_s = slew_limit(self._cmd_yaw_deg_s, target_yaw, TRACK_YAW_SLEW_DEG_S2, state.dt)
            if abs(self._cmd_yaw_deg_s) < 0.05 and target_yaw == 0.0:
                self._cmd_yaw_deg_s = 0.0
        yaw_rate_f = self._cmd_yaw_deg_s
        yaw_rate_i = int(round(yaw_rate_f))

        x_cm_s_f, size_err, side_px, has_ref, range_ready = (0.0, 0, 0, False, False)
        if self.range_hold_enabled:
            x_cm_s_f, size_err, side_px, has_ref, range_ready = self._range_command(state)
            if not range_ready:
                x_cm_s_f = 0.0
        x_cm_s_i = int(round(x_cm_s_f))

        commanded = False
        if ready:
            apm.set_speed(float(x_cm_s_f), 0.0, 0.0, float(yaw_rate_f))
            commanded = True
        elif self.range_hold_enabled and range_ready:
            apm.set_speed(float(x_cm_s_f), 0.0, 0.0, 0.0)
            commanded = True

        now = time.perf_counter()
        if self._last_track_fb_t is None or (now - self._last_track_fb_t) >= TRACK_FEEDBACK_INTERVAL_S:
            self._last_track_fb_t = now
            flags = TRACK_FLAG_ON
            if used_box:
                flags |= TRACK_FLAG_HAS_PERSON
            if commanded:
                flags |= TRACK_FLAG_COMMANDED
            apm.push_broadcast(
                pack_track_feedback(
                    flags,
                    turn,
                    yaw_rate_i if commanded else 0,
                    TRACK_AXIS_YAW,
                    error_px if used_box else 0,
                    frame_w,
                )
            )
        if self.range_hold_enabled:
            self._emit_range_feedback(
                now=now,
                used_box=used_box,
                commanded_range=bool(commanded and range_ready),
                has_ref=has_ref,
                x_cm_s=x_cm_s_i if range_ready else 0,
                size_err=size_err,
                side_px=side_px,
            )

    def _tick_flight_follow(self, width: int, height: int, state: TargetState) -> None:
        follow_on = self.flight_follow_enabled
        range_on = self.range_hold_enabled
        if not follow_on and not range_on:
            return

        frame_w = int(width) if width and width > 0 else self.last_frame_width
        frame_h = int(height) if height and height > 0 else self.last_frame_height
        used_box = state.visible and frame_w > 0 and frame_h > 0

        err_x = int(round(state.comp_err_x)) if used_box else 0
        err_y = int(round(state.comp_err_y)) if used_box else 0
        pan = 0
        vert = 0
        if used_box:
            if err_x > TRACK_DEADZONE_PX:
                pan = 1
            elif err_x < -TRACK_DEADZONE_PX:
                pan = -1
            if err_y > TRACK_DEADZONE_PX:
                vert = 1
            elif err_y < -TRACK_DEADZONE_PX:
                vert = -1

        ready, y_sign, z_sign = _pan_signs_ready()
        target_y_cm_s = 0.0
        target_z_cm_s = 0.0
        if follow_on and ready and used_box:
            if pan != 0:
                soft_ex = soft_deadzone(state.comp_err_x, TRACK_DEADZONE_PX)
                target_y_cm_s = _clamp_val(soft_ex * TRACK_PAN_KP_CM_S_PER_PX * y_sign, TRACK_PAN_LIMIT_CM_S)
            if vert != 0:
                soft_ey = soft_deadzone(state.comp_err_y, TRACK_DEADZONE_PX)
                target_z_cm_s = _clamp_val(soft_ey * TRACK_PAN_KP_CM_S_PER_PX * z_sign, TRACK_PAN_LIMIT_CM_S)

        if state.selected_track_id <= 0:
            self._cmd_y_cm_s = 0.0
            self._cmd_z_cm_s = 0.0
        else:
            self._cmd_y_cm_s = slew_limit(self._cmd_y_cm_s, target_y_cm_s, TRACK_PAN_SLEW_CM_S2, state.dt)
            self._cmd_z_cm_s = slew_limit(self._cmd_z_cm_s, target_z_cm_s, TRACK_PAN_SLEW_CM_S2, state.dt)
            if abs(self._cmd_y_cm_s) < 0.05 and target_y_cm_s == 0.0:
                self._cmd_y_cm_s = 0.0
            if abs(self._cmd_z_cm_s) < 0.05 and target_z_cm_s == 0.0:
                self._cmd_z_cm_s = 0.0

        y_cm_s_f = self._cmd_y_cm_s if (follow_on and ready) else 0.0
        z_cm_s_f = self._cmd_z_cm_s if (follow_on and ready) else 0.0
        y_cm_s_i = int(round(y_cm_s_f))
        z_cm_s_i = int(round(z_cm_s_f))

        x_cm_s_f, size_err, side_px, has_ref, range_ready = (0.0, 0, 0, False, False)
        if range_on:
            x_cm_s_f, size_err, side_px, has_ref, range_ready = self._range_command(state)
            if not range_ready:
                x_cm_s_f = 0.0
        x_cm_s_i = int(round(x_cm_s_f))

        commanded = False
        if (follow_on and ready) or (range_on and range_ready):
            apm.set_speed(
                float(x_cm_s_f if range_on and range_ready else 0.0),
                float(y_cm_s_f),
                float(z_cm_s_f),
                0.0,
            )
            commanded = True

        now = time.perf_counter()
        if follow_on and (self._last_flight_fb_t is None or (now - self._last_flight_fb_t) >= TRACK_FEEDBACK_INTERVAL_S):
            self._last_flight_fb_t = now
            flags = TRACK_FLAG_ON
            if used_box:
                flags |= TRACK_FLAG_HAS_PERSON
            if commanded and ready:
                flags |= TRACK_FLAG_COMMANDED
            apm.push_broadcast(
                pack_flight_feedback(
                    flags,
                    pan,
                    vert,
                    y_cm_s_i if ready else 0,
                    z_cm_s_i if ready else 0,
                    err_x if used_box else 0,
                    err_y if used_box else 0,
                    frame_w,
                    frame_h,
                )
            )
        if range_on:
            self._emit_range_feedback(
                now=now,
                used_box=used_box,
                commanded_range=bool(range_ready),
                has_ref=has_ref,
                x_cm_s=x_cm_s_i if range_ready else 0,
                size_err=size_err,
                side_px=side_px,
            )

    def tick(
        self,
        width: int,
        height: int,
        state: TargetState,
        landing_active: bool = False,
        box_mode_on: bool = False,
    ) -> None:
        self.update_frame_size(width, height)
        if landing_active or box_mode_on:
            return
        if self.person_track_enabled:
            self._tick_person_track(width, state)
        elif self.flight_follow_enabled or self.range_hold_enabled:
            self._tick_flight_follow(width, height, state)


g_visual_tracker = VisualTracker()
