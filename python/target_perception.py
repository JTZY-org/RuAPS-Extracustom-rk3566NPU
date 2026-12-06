# /etc/rknn/target_perception.py
"""
Shared Visual Target Lock & Attitude-Decoupled Perception Upstream.

Consumed uniformly by all visual flight/bench controllers:
  - `visual_tracker.py` : 0xD1 Yaw Track, 0xD3 Flight Pan Follow, 0xD4 Range-Hold
  - `box_mode.py`       : 0xE0 Teaching PID Box Mode

Key guarantees:
  1. Strict `track_id` selection (`0xD6`): NEVER auto-locks or hijacks onto unselected boxes.
  2. Grace hold window (`HOLD_GRACE_S = 1.5s`): maintains smooth hold state across brief occlusions.
  3. IMU Roll/Pitch attitude de-rotation for airborne modes: cancels apparent target pixel shift
     when the body pitches (fore/aft accel/retreat) or rolls (lateral pan).
  4. Filtered pixel velocity (`vel_x_px_s`, `vel_y_px_s`) for clean PD damping, plus median+EMA
     bounding-box scale filtering and FOV border-clip detection for safe Range-Hold.
  5. Publishes 8 Hz `0xFD 0x06` target lock telemetry (and immediate ACK on `0xD6` commands).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import apm
from protocol import (
    ACTIVE_MODE_NONE,
    LOCK_FLAG_ACTIVE_CTRL,
    LOCK_FLAG_HOLDING,
    LOCK_FLAG_SELECTED,
    LOCK_FLAG_VISIBLE,
    pack_target_lock_status,
)

if TYPE_CHECKING:
    from apm import TelemetryData

# ==============================================================================
# Perception & Filtering Hyperparameters
# ==============================================================================
CAMERA_HFOV_DEG = 82.0          # IMX415 horizontal FOV (degrees) for focal length estimation
ATT_COMP_PITCH_WEIGHT = 0.80    # Fraction of dynamic pitch pixel shift compensated
ATT_COMP_MAX_ANGLE_DEG = 25.0   # Clamp attitude angles used in trig projection
PITCH_REF_ADAPT_RATE_HZ = 0.15  # Slow adaptation of neutral hover pitch angle (~6.5s tau)

ERROR_LPF_CUTOFF_HZ = 8.0       # Low-pass cutoff for pixel position error
VEL_LPF_CUTOFF_HZ = 4.0         # Low-pass cutoff for pixel error derivative (D term)
MAX_VEL_PX_S = 1800.0           # Spike clamp on pixel derivative (px/s)

SCALE_EMA_ALPHA = 0.35          # Smoothing weight for sqrt(w*h) bounding-box scale
BORDER_MARGIN_PX = 18           # Margin from image edge indicating target overflows FOV
HOLD_GRACE_S = 1.5              # Seconds after target occlusion considered active HOLDING
LOCK_STATUS_INTERVAL_S = 0.125  # 8 Hz downlink 0xFD 0x06 status rate


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def soft_deadzone(error: float, deadzone: float) -> float:
    """Continuous deadzone: zero inside [-dz, +dz], linear without step jump outside."""
    if abs(error) <= deadzone:
        return 0.0
    return error - math.copysign(deadzone, error)


def slew_limit(current: float, target: float, max_rate_per_s: float, dt: float) -> float:
    """Rate-limit control command changes to prevent jerky body jolts."""
    if dt <= 0.0 or max_rate_per_s <= 0.0:
        return target
    max_step = max_rate_per_s * dt
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + math.copysign(max_step, delta)


@dataclass
class TargetState:
    selected_track_id: int = 0
    selection_version: int = 0
    visible: bool = False
    holding: bool = False
    lost_ms: int = 0
    class_id: int = -1
    confidence: float = 0.0
    box: Optional[Tuple[float, float, float, float]] = None

    # Raw camera-frame pixel offsets from center (W/2, H/2) — used by bench Box Mode
    raw_err_x: float = 0.0
    raw_err_y: float = 0.0

    # IMU-attitude-decoupled & low-pass-filtered horizon offsets — used by airborne tracking
    comp_err_x: float = 0.0
    comp_err_y: float = 0.0
    vel_x_px_s: float = 0.0
    vel_y_px_s: float = 0.0

    # Smoothed sqrt(w*h) scale & FOV border-clip guard for Range-Hold
    side_px: float = 0.0
    border_clipped: bool = False
    dt: float = 0.0


class SharedTargetPerception:
    def __init__(self) -> None:
        self.selected_track_id: int = 0
        self.selection_version: int = 0

        self._last_update_t: Optional[float] = None
        self._last_seen_t: Optional[float] = None
        self._last_status_t: Optional[float] = None
        self._last_visible: bool = False
        self._urgent_burst_remaining: int = 0
        self._last_active_mode: int = ACTIVE_MODE_NONE

        self._pitch_ref_deg: Optional[float] = None
        self._filt_comp_x: Optional[float] = None
        self._filt_comp_y: Optional[float] = None
        self._vel_x_px_s: float = 0.0
        self._vel_y_px_s: float = 0.0

        self._side_window: List[float] = []
        self._filt_side_px: float = 0.0
        self._last_raw_box: Optional[Tuple[float, float, float, float]] = None
        self._last_state: TargetState = TargetState()

    def _reset_filters(self) -> None:
        self._last_seen_t = None
        self._last_visible = False
        self._filt_comp_x = None
        self._filt_comp_y = None
        self._vel_x_px_s = 0.0
        self._vel_y_px_s = 0.0
        self._side_window.clear()
        self._filt_side_px = 0.0
        self._last_raw_box = None

    def reset_attitude_reference(self) -> None:
        """Re-capture neutral hover pitch on next frame when an airborne mode starts."""
        self._pitch_ref_deg = None

    @property
    def has_urgent_status(self) -> bool:
        return self._urgent_burst_remaining > 0

    def select_target(self, track_id: int, now: Optional[float] = None) -> int:
        tid = int(track_id)
        if tid <= 0 or tid > 65535:
            self.clear_target(now=now)
            return 0
        self._urgent_burst_remaining = 2
        if tid != self.selected_track_id:
            self.selected_track_id = tid
            self.selection_version += 1
            self._reset_filters()
            sys.stdout.write(f"\n[Python] Target LOCKED onto track_id=#{tid}\n")
            sys.stdout.flush()
        return self.selected_track_id

    def clear_target(self, now: Optional[float] = None, reason: str = "cmd") -> None:
        was_selected = self.selected_track_id
        self.selected_track_id = 0
        self.selection_version += 1
        self._urgent_burst_remaining = 2
        self._reset_filters()
        if was_selected > 0:
            sys.stdout.write(f"\n[Python] Target UNLOCKED (cleared #{was_selected}, reason={reason})\n")
            sys.stdout.flush()

    @staticmethod
    def _extract_roll_pitch(telemetry: Optional["TelemetryData"]) -> Tuple[float, float]:
        if not telemetry:
            return 0.0, 0.0
        euler = telemetry.get("att_euler_angle")
        if not isinstance(euler, (list, tuple)) or len(euler) < 2:
            return 0.0, 0.0
        r = float(euler[0]) if euler[0] is not None and math.isfinite(float(euler[0])) else 0.0
        p = float(euler[1]) if euler[1] is not None and math.isfinite(float(euler[1])) else 0.0
        return r, p

    def _find_selected_detection(self, telemetry: Optional["TelemetryData"]) -> Optional[Dict[str, Any]]:
        if self.selected_track_id <= 0 or not telemetry:
            return None
        dets = telemetry.get("detections")
        if not isinstance(dets, list):
            return None
        for det in dets:
            if not isinstance(det, dict):
                continue
            if int(det.get("track_id") or 0) != self.selected_track_id:
                continue
            box = det.get("box")
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            if any(v is None for v in box[:4]):
                continue
            return det
        return None

    def update(
        self,
        now: float,
        width: int,
        height: int,
        telemetry: Optional["TelemetryData"],
        active_mode: int = ACTIVE_MODE_NONE,
    ) -> TargetState:
        dt = 0.033 if self._last_update_t is None else _clamp(now - self._last_update_t, 0.002, 0.25)
        self._last_update_t = now

        roll_deg, pitch_deg = self._extract_roll_pitch(telemetry)
        if self._pitch_ref_deg is None:
            self._pitch_ref_deg = pitch_deg
        else:
            # Very slow adaptation tracks static trim while preserving fast dynamic pitch decoupling
            alpha_ref = _clamp(dt * PITCH_REF_ADAPT_RATE_HZ, 0.0, 0.05)
            self._pitch_ref_deg += alpha_ref * (pitch_deg - self._pitch_ref_deg)

        if active_mode != self._last_active_mode:
            self._last_active_mode = active_mode
            self._urgent_burst_remaining = max(self._urgent_burst_remaining, 2)

        if self.selected_track_id <= 0 or width <= 0 or height <= 0:
            if self._last_visible:
                self._last_visible = False
                self._urgent_burst_remaining = max(self._urgent_burst_remaining, 2)
            state = TargetState(
                selected_track_id=self.selected_track_id,
                selection_version=self.selection_version,
                dt=dt,
            )
            self._last_state = state
            return state

        matched = self._find_selected_detection(telemetry)
        if matched is None:
            if self._last_seen_t is not None:
                lost_s = max(0.0, now - self._last_seen_t)
                lost_ms = min(65535, int(round(lost_s * 1000.0)))
                holding = lost_s <= HOLD_GRACE_S
            else:
                lost_ms = 65535
                holding = False

            # Decay cached velocity gently while occluded (dt-invariant across 30~200 Hz)
            vel_decay = math.exp(-dt / 0.08)
            self._vel_x_px_s *= vel_decay
            self._vel_y_px_s *= vel_decay
            if not holding:
                self._filt_comp_x = None
                self._filt_comp_y = None

            if self._last_visible:
                self._urgent_burst_remaining = max(self._urgent_burst_remaining, 2)
            self._last_visible = False
            state = TargetState(
                selected_track_id=self.selected_track_id,
                selection_version=self.selection_version,
                visible=False,
                holding=holding,
                lost_ms=lost_ms,
                comp_err_x=self._filt_comp_x or 0.0,
                comp_err_y=self._filt_comp_y or 0.0,
                vel_x_px_s=self._vel_x_px_s,
                vel_y_px_s=self._vel_y_px_s,
                side_px=self._filt_side_px,
                dt=dt,
            )
            self._last_state = state
            return state

        # Target is visible!
        box_raw = matched["box"]
        x1, y1, x2, y2 = float(box_raw[0]), float(box_raw[1]), float(box_raw[2]), float(box_raw[3])
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        raw_ex = cx - (width * 0.5)
        raw_ey = cy - (height * 0.5)

        # 1. Forward-camera IMU Roll/Pitch attitude decoupling:
        #    - De-rotate (raw_ex, raw_ey) by body roll angle around optical axis
        #    - Subtract dynamic pitch shift focal_px * tan(pitch - hover_pitch_ref)
        clamped_roll_rad = math.radians(_clamp(roll_deg, -ATT_COMP_MAX_ANGLE_DEG, ATT_COMP_MAX_ANGLE_DEG))
        dyn_pitch_deg = _clamp(pitch_deg - (self._pitch_ref_deg or 0.0), -ATT_COMP_MAX_ANGLE_DEG, ATT_COMP_MAX_ANGLE_DEG)
        dyn_pitch_rad = math.radians(dyn_pitch_deg)

        cos_r = math.cos(clamped_roll_rad)
        sin_r = math.sin(clamped_roll_rad)
        derot_x = raw_ex * cos_r - raw_ey * sin_r
        derot_y = raw_ex * sin_r + raw_ey * cos_r

        focal_px = (width * 0.5) / math.tan(math.radians(CAMERA_HFOV_DEG * 0.5))
        pitch_shift_px = ATT_COMP_PITCH_WEIGHT * focal_px * math.tan(dyn_pitch_rad)
        inst_comp_x = derot_x
        inst_comp_y = derot_y - pitch_shift_px

        # 2. Low-pass filter position error & compute filtered pixel velocity (D term)
        tau_pos = 1.0 / (2.0 * math.pi * ERROR_LPF_CUTOFF_HZ)
        alpha_pos = dt / (tau_pos + dt)
        tau_vel = 1.0 / (2.0 * math.pi * VEL_LPF_CUTOFF_HZ)
        alpha_vel = dt / (tau_vel + dt)

        if self._filt_comp_x is None or self._filt_comp_y is None or not self._last_visible:
            self._filt_comp_x = inst_comp_x
            self._filt_comp_y = inst_comp_y
            self._vel_x_px_s = 0.0
            self._vel_y_px_s = 0.0
        else:
            prev_x = self._filt_comp_x
            prev_y = self._filt_comp_y
            self._filt_comp_x = prev_x + alpha_pos * (inst_comp_x - prev_x)
            self._filt_comp_y = prev_y + alpha_pos * (inst_comp_y - prev_y)

            raw_vx = _clamp((self._filt_comp_x - prev_x) / dt, -MAX_VEL_PX_S, MAX_VEL_PX_S)
            raw_vy = _clamp((self._filt_comp_y - prev_y) / dt, -MAX_VEL_PX_S, MAX_VEL_PX_S)
            self._vel_x_px_s += alpha_vel * (raw_vx - self._vel_x_px_s)
            self._vel_y_px_s += alpha_vel * (raw_vy - self._vel_y_px_s)

        # 3. Median-of-3 (on distinct NPU box updates) + dt-invariant EMA scale filter
        cur_box_tuple = (x1, y1, x2, y2)
        inst_side = math.sqrt(bw * bh)
        if cur_box_tuple != self._last_raw_box or not self._side_window:
            self._last_raw_box = cur_box_tuple
            self._side_window.append(inst_side)
            if len(self._side_window) > 3:
                self._side_window.pop(0)
        med_side = sorted(self._side_window)[len(self._side_window) // 2]
        if self._filt_side_px <= 0.0:
            self._filt_side_px = med_side
        else:
            alpha_scale = dt / (0.065 + dt)
            self._filt_side_px += alpha_scale * (med_side - self._filt_side_px)

        border_clipped = (
            x1 <= BORDER_MARGIN_PX
            or y1 <= BORDER_MARGIN_PX
            or x2 >= (width - BORDER_MARGIN_PX)
            or y2 >= (height - BORDER_MARGIN_PX)
        )

        if not self._last_visible:
            self._urgent_burst_remaining = max(self._urgent_burst_remaining, 2)
        self._last_visible = True
        self._last_seen_t = now

        state = TargetState(
            selected_track_id=self.selected_track_id,
            selection_version=self.selection_version,
            visible=True,
            holding=False,
            lost_ms=0,
            class_id=int(matched.get("class_id") or 0),
            confidence=float(matched.get("confidence") or 0.0),
            box=(x1, y1, x2, y2),
            raw_err_x=raw_ex,
            raw_err_y=raw_ey,
            comp_err_x=self._filt_comp_x,
            comp_err_y=self._filt_comp_y,
            vel_x_px_s=self._vel_x_px_s,
            vel_y_px_s=self._vel_y_px_s,
            side_px=self._filt_side_px,
            border_clipped=border_clipped,
            dt=dt,
        )
        self._last_state = state
        return state

    def maybe_publish_lock_status(
        self,
        now: float,
        state: Optional[TargetState] = None,
        active_mode: int = ACTIVE_MODE_NONE,
        force: bool = False,
    ) -> bool:
        if self._urgent_burst_remaining > 0:
            force = True
            self._urgent_burst_remaining -= 1
        if active_mode != self._last_active_mode:
            self._last_active_mode = active_mode
            force = True

        if not force:
            if self._last_status_t is None:
                # Half-period stagger (~62.5 ms) relative to 8 Hz motor telemetry (0xFD 0x04)
                self._last_status_t = now - 0.5 * LOCK_STATUS_INTERVAL_S
                return False
            if (now - self._last_status_t) < LOCK_STATUS_INTERVAL_S:
                return False
        self._last_status_t = now

        st = state if state is not None else self._last_state
        flags = 0
        if st.selected_track_id > 0:
            flags |= LOCK_FLAG_SELECTED
            if st.visible:
                flags |= LOCK_FLAG_VISIBLE
            elif st.holding:
                flags |= LOCK_FLAG_HOLDING
        if active_mode != ACTIVE_MODE_NONE:
            flags |= LOCK_FLAG_ACTIVE_CTRL

        try:
            apm.push_broadcast(
                pack_target_lock_status(
                    flags=flags,
                    active_mode=active_mode,
                    selected_track_id=st.selected_track_id,
                    lost_ms=st.lost_ms if st.selected_track_id > 0 else 0,
                )
            )
            return True
        except Exception:
            return False


g_target_perception = SharedTargetPerception()
