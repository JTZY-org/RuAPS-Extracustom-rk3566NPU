# /etc/rknn/user_app.py
"""
UserApp Python Entrypoint, Uplink Command Router & Shared Perception Coordinator.

C++ `PythonEngine` invokes:
  - `init(width, height, pixfmt)` once at startup / hot-reload
  - `exchange(frame_bytes, width, height, pixfmt, telemetry)` every camera frame (~30 Hz)

Submodules in `/etc/rknn/`:
  - `protocol.py`          : Uplink `CmdID` / `FMT_*` & unified `0xFD 0x01..0x06` binary packers
  - `target_perception.py` : Shared `track_id` lock (`0xD6`), IMU attitude de-rotation & filters (`0xFD 0x06`)
  - `flight_control.py`    : Relative XY (`0xD1` 5B), altitude (`0xD2`), and 50 cm/s landing (`0xB0/0xB1`)
  - `visual_tracker.py`    : Yaw Track (`0xD1` 2B), Pan Follow (`0xD3`), Range-Hold (`0xD4`) PD controllers
  - `box_mode.py`          : Teaching PID Box Mode (`0xE0` -> `set_pid`, `set_cbtr`, `0xFD 0x05`)
  - `servo_controller.py`  : Gimbal servo Pin 4 rate-limited controller (`0x00 0xFB`)
  - `telemetry_monitor.py` : 8 Hz `0xFD 0x04` motor PWM telemetry & optional CLI monitor
"""
from __future__ import annotations

import sys


def _ensure_utf8_stdio() -> None:
    """Aircraft locale is often C/POSIX (ascii); reconfigure stdout/stderr so non-ASCII never raises."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None or getattr(stream, "encoding", None) == "utf-8":
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, OSError, ValueError):
            continue


_ensure_utf8_stdio()

import math
import struct
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import apm
import box_mode
import flight_control
import servo_controller
import target_perception
import telemetry_monitor
import visual_tracker
from protocol import (
    ACTIVE_MODE_BOX,
    ACTIVE_MODE_NAV_POS,
    ACTIVE_MODE_NONE,
    ACTIVE_MODE_TIMED_VEL,
    ACTIVE_MODE_YAW_TURN,
    CmdID,
    FMT_ARM,
    FMT_BOX_ENABLE_IDLE,
    FMT_BOX_MANUAL_XY,
    FMT_BOX_MANUAL_YAW,
    FMT_GIMBAL_ACTION,
    FMT_GIMBAL_CONTROL,
    FMT_HOVER_STOP,
    FMT_LAND,
    FMT_LOOK_AT_POINT,
    FMT_POSE_REL_4D,
    FMT_POS_REL_HORIZ,
    FMT_POS_VERT,
    FMT_RANGE_ADJUST,
    FMT_SELECT_TARGET,
    FMT_SELECT_TARGET_3B,
    FMT_TIMED_VELOCITY,
    FMT_YAW_TURN,
    FMT_YAW_TURN_RATE,
    GIMBAL_MODE_ABS_ANGLE,
    GIMBAL_MODE_RAW_PWM,
    GIMBAL_MODE_RECENTER,
    GIMBAL_MODE_REL_ANGLE,
    GIMBAL_MODE_REL_PWM,
    LOOK_MODE_ALIGN_GIMBAL,
    LOOK_MODE_ALIGN_STEP,
    LOOK_MODE_TRACK_OR_ALIGN,
    LOOK_TRACK_PAN,
    LOOK_TRACK_RANGE,
    LOOK_TRACK_YAW,
    RANGE_SUBCMD_ADJUST_PCT,
    RANGE_SUBCMD_OFF,
    RANGE_SUBCMD_ON,
    RANGE_SUBCMD_SET_REF_PX,
    YAW_MODE_RELATIVE,
)

if TYPE_CHECKING:
    from apm import TelemetryData

# ==============================================================================
# Runtime State
# ==============================================================================
ENABLE_TELEMETRY_MONITOR = False  # Set True only for interactive terminal debugging

FRAME_COUNTER = 0
INITIAL_STATUS_CHECKED = False
BOX_MODE_ACTIVE = False
LAST_DISARM_FLAG: Optional[bool] = None

_LAST_EXCHANGE_ERR_LOG_T: float = 0.0
_EXCHANGE_ERR_SUPPRESSED: int = 0


# ==============================================================================
# Lifecycle Entrypoint
# ==============================================================================
def init(width: int, height: int, pixfmt: int) -> int:
    """Called once during `UserAppInit` (and after ground hot-reload)."""
    _ensure_utf8_stdio()
    print(f"[Python] init() called: width={width}, height={height}, pixfmt={pixfmt}")
    return 0


# ==============================================================================
# Mode Transitions & Uplink Command Routing
# ==============================================================================
def _current_active_mode_code() -> int:
    if BOX_MODE_ACTIVE:
        return ACTIVE_MODE_BOX
    vt_mode = visual_tracker.g_visual_tracker.active_mode_code
    if vt_mode != ACTIVE_MODE_NONE:
        return vt_mode
    return flight_control.g_flight_controller.active_mode_code


def _record_user_blackbox(target_state: target_perception.TargetState, active_mode: int) -> None:
    """
    Stream 200 Hz visual perception & outer-loop setpoints into Betaflight Blackbox `userApp[0..5]`
    (while `userApp[6..7]` are written at 1000 Hz directly by C++ `RealtimeControlSmoother`):
      - userApp[0]: mode*100 + lock_flags (bit0=selected, bit1=visible, bit2=holding, bit3=manual_yaw)
      - userApp[1]: selected_track_id (0 if unlocked)
      - userApp[2]: raw_err_x_px (raw 33 Hz YOLO horizontal pixel offset)
      - userApp[3]: comp_err_x_px (8 Hz filtered & IMU-decoupled horizontal pixel offset)
      - userApp[4]: py_yaw_rate_cdps (200 Hz Python yaw rate command * 100, or pan_y_cm_s * 100)
      - userApp[5]: py_target_yaw_cdeg (200 Hz Python target yaw * 100 in 0.01 deg matching attitude[2], or range_x * 100)
    """
    set_bbx = getattr(apm, "set_blackbox", None)
    if set_bbx is None:
        return

    bm = box_mode.g_box_mode_controller
    vt = visual_tracker.g_visual_tracker
    fc = flight_control.g_flight_controller

    flags = 0
    if target_state.selected_track_id > 0:
        flags |= 0x01
        if target_state.visible:
            flags |= 0x02
        elif target_state.holding:
            flags |= 0x04
    if BOX_MODE_ACTIVE and bm.manual_yaw_mode:
        flags |= 0x08

    ch0 = int(active_mode) * 100 + flags
    ch1 = int(target_state.selected_track_id)
    ch2 = int(round(target_state.raw_err_x)) if target_state.visible else 0
    ch3 = int(round(target_state.comp_err_x)) if (target_state.visible or target_state.holding) else 0

    if BOX_MODE_ACTIVE:
        ch4 = 0 if bm.manual_yaw_mode else int(round(bm.cmd_yaw_rate_deg_s * 100.0))
        ch5 = int(round(bm.target_yaw_deg * 100.0))
    elif vt.person_track_enabled:
        ch4 = int(round(vt._cmd_yaw_deg_s * 100.0))
        ch5 = int(round(vt._cmd_x_cm_s * 100.0))
    elif vt.flight_follow_enabled or vt.range_hold_enabled:
        ch4 = int(round(vt._cmd_y_cm_s * 100.0))
        ch5 = int(round(vt._cmd_x_cm_s * 100.0))
    elif active_mode == ACTIVE_MODE_YAW_TURN:
        ch4 = int(round(fc.cmd_yaw_rate_dps * 100.0))
        ch5 = int(round(fc.yaw_remaining_deg * 100.0))
    elif active_mode == ACTIVE_MODE_TIMED_VEL:
        ch4 = int(round(fc.cmd_vy_cms * 100.0))
        ch5 = int(round(fc.cmd_vx_cms * 100.0))
    elif active_mode == ACTIVE_MODE_NAV_POS:
        ch4 = int(fc.target_y * 100)
        ch5 = int(fc.target_x * 100)
    else:
        ch4 = 0
        ch5 = 0

    try:
        set_bbx(ch0, ch1, ch2, ch3, ch4, ch5)
    except Exception:
        pass


def _set_box_mode(
    enabled: bool,
    custom_idle_throttle: Optional[float] = None,
    telemetry: Optional["TelemetryData"] = None,
) -> None:
    """Switch Teaching PID Box Mode (`0xE0 01` / `0xE0 00`), enforcing mutual exclusion with free-flight."""
    global BOX_MODE_ACTIVE
    BOX_MODE_ACTIVE = enabled
    if enabled:
        flight_control.g_flight_controller.reset_all()
        visual_tracker.g_visual_tracker.stop_all("box mode", always_zero_speed=True)
        box_mode.g_box_mode_controller.enable(custom_idle_throttle=custom_idle_throttle)
    else:
        box_mode.g_box_mode_controller.disable(telemetry=telemetry)


def _try_apply_gimbal_control(packet: bytes) -> bool:
    """Parse `0x00 0xFB <servo_u16> <laser_u16>` CONTROLDATA and update Servo Pin 4 target."""
    size = struct.calcsize(FMT_GIMBAL_CONTROL)
    if len(packet) < size:
        return False
    reverse, mark, servo_pwm, laser_pwm = struct.unpack(FMT_GIMBAL_CONTROL, packet[:size])
    if reverse != 0 or mark != CmdID.GIMBAL_CONTROL:
        return False
    servo_controller.g_servo_controller.set_target(int(servo_pwm), laser_pwm=int(laser_pwm))
    return True


def _match_detection_at_point(
    px_x: float,
    px_y: float,
    width: int,
    telemetry: Optional["TelemetryData"],
) -> int:
    """Find best on-board SORT `track_id` containing `(px_x, px_y)` (or nearest center within 8% frame width)."""
    if not telemetry:
        return 0
    dets = telemetry.get("detections")
    if not isinstance(dets, list):
        return 0

    pad = 24.0
    best_inside_tid = 0
    best_inside_dist = float("inf")
    best_near_tid = 0
    best_near_dist = 0.08 * max(640.0, float(width))

    for det in dets:
        if not isinstance(det, dict):
            continue
        tid = int(det.get("track_id") or 0)
        box = det.get("box")
        if tid <= 0 or not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        if any(v is None for v in box[:4]):
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        dist = math.hypot(px_x - cx, px_y - cy)
        if (x1 - pad) <= px_x <= (x2 + pad) and (y1 - pad) <= px_y <= (y2 + pad):
            if dist < best_inside_dist:
                best_inside_dist = dist
                best_inside_tid = tid
        elif dist < best_near_dist:
            best_near_dist = dist
            best_near_tid = tid

    return best_inside_tid if best_inside_tid > 0 else best_near_tid


def _handle_look_at_point(
    mode: int,
    x_norm: int,
    y_norm: int,
    param: int,
    telemetry: Optional["TelemetryData"],
    now: float,
) -> None:
    """
    Ground Gemini Robotics-ER 2 `[0..1000]` spatial coordinates (`x_norm`, `y_norm`) directly on aircraft:
      - `LOOK_MODE_ALIGN_STEP` (`0x01`): IMU-derotated bearing turn to center `x_norm` + optional `param` forward_cm.
      - `LOOK_MODE_TRACK_OR_ALIGN` (`0x02`): auto-lock matching on-board `0xFE` `track_id` & start tracking
        (`param` flags: `0x01`=YawTrack, `0x02`=PanFollow, `0x04`=RangeHold); fallback to bearing align if unmatched.
      - `LOOK_MODE_ALIGN_GIMBAL` (`0x03`): turn aircraft Yaw horizontally AND step Gimbal pitch vertically.
    """
    fc = flight_control.g_flight_controller
    vt = visual_tracker.g_visual_tracker
    tp = target_perception.g_target_perception

    w = vt.last_frame_width if vt.last_frame_width > 0 else 1920
    h = vt.last_frame_height if vt.last_frame_height > 0 else 1080
    xn = max(0.0, min(1000.0, float(x_norm)))
    yn = max(0.0, min(1000.0, float(y_norm)))
    px_x = (xn / 1000.0) * float(w)
    px_y = (yn / 1000.0) * float(h)

    if mode == LOOK_MODE_TRACK_OR_ALIGN:
        matched_tid = _match_detection_at_point(px_x, px_y, w, telemetry)
        if matched_tid > 0:
            tp.select_target(matched_tid, now=now)
            fc.clear_position_targets()
            use_pan = bool(param & LOOK_TRACK_PAN)
            use_range = bool(param & LOOK_TRACK_RANGE)
            use_yaw = bool(param & LOOK_TRACK_YAW) or (not use_pan and not use_range)
            if use_pan:
                vt.start_flight_follow(box_mode_on=BOX_MODE_ACTIVE, landing_active=fc.landing_active)
            elif use_yaw:
                vt.start_person_track()
            if use_range:
                vt.start_range_hold(box_mode_on=BOX_MODE_ACTIVE, landing_active=fc.landing_active)
            return

    # Open-vocabulary / unmatched spatial point: compute IMU Roll-decoupled optical bearing angle!
    raw_ex = px_x - (0.5 * float(w))
    raw_ey = px_y - (0.5 * float(h))
    roll_deg, _ = tp._extract_roll_pitch(telemetry)
    r_rad = math.radians(
        max(
            -target_perception.ATT_COMP_MAX_ANGLE_DEG,
            min(target_perception.ATT_COMP_MAX_ANGLE_DEG, roll_deg),
        )
    )
    derot_x = raw_ex * math.cos(r_rad) - raw_ey * math.sin(r_rad)
    derot_y = raw_ex * math.sin(r_rad) + raw_ey * math.cos(r_rad)

    focal_px = (0.5 * float(w)) / math.tan(math.radians(target_perception.CAMERA_HFOV_DEG * 0.5))
    delta_yaw_deg = math.degrees(math.atan2(derot_x, focal_px))
    delta_pitch_deg = math.degrees(math.atan2(derot_y, focal_px))

    if mode == LOOK_MODE_ALIGN_GIMBAL:
        # Center vertically via Gimbal pitch step (+derot_y below center -> tilt camera down)
        servo_controller.g_servo_controller.step_angle_ddeg(int(round(-delta_pitch_deg * 10.0)))

    forward_cm = int(param) if mode == LOOK_MODE_ALIGN_STEP else 0
    vt.stop_all("D9/DA look", always_zero_speed=False)
    fc.start_yaw_turn(
        mode=YAW_MODE_RELATIVE,
        angle_ddeg=int(round(delta_yaw_deg * 10.0)),
        telemetry=telemetry,
        now=now,
        post_forward_cm=forward_cm,
        skill_id=int(CmdID.LOOK_AT_POINT),
    )


def _handle_gimbal_action(mode: int, pitch_param: int, laser_pwm: int) -> None:
    """Execute semantic gimbal actions (`0xDB`: recenter, abs/rel angle in 0.1 deg, raw/rel PWM)."""
    sc = servo_controller.g_servo_controller
    lpwm = int(laser_pwm) if int(laser_pwm) >= 800 else None
    if mode == GIMBAL_MODE_RECENTER:
        sc.recenter(laser_pwm=lpwm)
    elif mode == GIMBAL_MODE_ABS_ANGLE:
        sc.set_angle_ddeg(int(pitch_param), laser_pwm=lpwm)
    elif mode == GIMBAL_MODE_REL_ANGLE:
        sc.step_angle_ddeg(int(pitch_param), laser_pwm=lpwm)
    elif mode == GIMBAL_MODE_RAW_PWM:
        sc.set_target(int(pitch_param), laser_pwm=lpwm)
    elif mode == GIMBAL_MODE_REL_PWM:
        sc.step_pwm(int(pitch_param), laser_pwm=lpwm)


def _check_disarm_edge(telemetry: Optional["TelemetryData"], now: float) -> None:
    """Detect RC unlock -> lock edge (`sys_disarm_flag`: False -> True) when no `0xCB/0xCC` arrived."""
    global LAST_DISARM_FLAG
    if not telemetry:
        return
    flag = telemetry.get("sys_disarm_flag")
    if flag is None:
        return
    locked = bool(flag)
    if LAST_DISARM_FLAG is False and locked:
        flight_control.g_flight_controller.on_disarm(telemetry=telemetry, now=now)
        visual_tracker.g_visual_tracker.stop_all("disarm flag", always_zero_speed=True)
        if BOX_MODE_ACTIVE:
            box_mode.g_box_mode_controller.on_disarm()
    LAST_DISARM_FLAG = locked


def handle_broadcast_packets(packets: List[bytes], telemetry: Optional["TelemetryData"], now: float) -> None:
    """Route incoming MSP CMD 31 broadcast command packets to the appropriate subsystem."""
    fc = flight_control.g_flight_controller
    vt = visual_tracker.g_visual_tracker
    tp = target_perception.g_target_perception

    other_packets: List[bytes] = []
    for p in packets:
        if BOX_MODE_ACTIVE and len(p) >= 2 and p[0] == 0x00 and p[1] == CmdID.GIMBAL_CONTROL:
            continue
        if _try_apply_gimbal_control(p):
            continue
        other_packets.append(p)

    for p in other_packets:
        if not p:
            continue
        cmd_id = p[0]

        # 1. ARM / DISARM (0xCB / 0xCC)
        if cmd_id in (CmdID.ARM, CmdID.ARM_ALT):
            size = struct.calcsize(FMT_ARM)
            if len(p) >= size:
                _, action = struct.unpack(FMT_ARM, p[:size])
                if action == 1:
                    sys.stdout.write(f"\n[Python] Received {cmd_id:02X} 01: Arming flight controller\n")
                    sys.stdout.flush()
                    apm.arm()
                elif action == 0:
                    sys.stdout.write(
                        f"\n[Python] Received {cmd_id:02X} 00: Disarming flight controller and setting speed to 0\n"
                    )
                    sys.stdout.flush()
                    apm.disarm()
                    fc.on_disarm(telemetry=telemetry, now=now)
                    vt.stop_all("disarm cmd", always_zero_speed=True)
                    if BOX_MODE_ACTIVE:
                        box_mode.g_box_mode_controller.on_disarm()

        # 2. Universal E-Stop / Hover Brake (0xCF: 01 = hover brake, 02 = hover + unlock 0xD6)
        elif cmd_id == CmdID.HOVER_STOP:
            if BOX_MODE_ACTIVE:
                continue
            action = p[1] if len(p) >= struct.calcsize(FMT_HOVER_STOP) else 0x01
            vt.stop_all("0xCF hover_stop", always_zero_speed=False)
            fc.hover_stop("0xCF", telemetry=telemetry)
            if action == 0x02:
                tp.clear_target(now=now, reason="0xCF unlock")

        # 2b. Standalone Speed Landing (0xB0 / 0xB1)
        elif cmd_id in (CmdID.LAND, CmdID.LAND_ALT):
            if BOX_MODE_ACTIVE:
                continue
            size = struct.calcsize(FMT_LAND)
            if len(p) >= size:
                _, action = struct.unpack(FMT_LAND, p[:size])
                if action == 1:
                    fc.clear_position_targets()
                    vt.stop_all("land", always_zero_speed=True)
                    fc.start_landing(cmd_id, telemetry=telemetry, now=now)
                elif action == 0:
                    fc.cancel_landing(cmd_id, telemetry=telemetry)

        # 3. 0xD1: 2 bytes = Yaw Track switch; 5+ bytes = Relative Horizontal Move
        elif cmd_id == CmdID.POS_REL_HORIZ:
            if BOX_MODE_ACTIVE:
                continue
            if len(p) == 2:
                action = p[1]
                if action == 0x01:
                    sys.stdout.write(f"\n[Python] Received D1 01: start yaw track raw={p.hex()}\n")
                    sys.stdout.flush()
                    if vt.start_person_track():
                        fc.clear_position_targets()
                elif action == 0x00:
                    sys.stdout.write(f"\n[Python] Received D1 00: stop yaw track raw={p.hex()}\n")
                    sys.stdout.flush()
                    fc.clear_position_targets()
                    vt.stop_person_track("D1 00", always_zero_speed=True)
                else:
                    sys.stdout.write(f"\n[Python] D1 toggle ignored: raw={p.hex()}\n")
                    sys.stdout.flush()
                continue

            size = struct.calcsize(FMT_POS_REL_HORIZ)
            if len(p) >= size:
                vt.stop_all("D1 horiz", always_zero_speed=False)
                _, target_x, target_y = struct.unpack(FMT_POS_REL_HORIZ, p[:size])
                fc.start_horiz(target_x, target_y, telemetry, raw_hex=p.hex(), now=now)
            else:
                sys.stdout.write(f"\n[Python] D1 packet too short: len={len(p)} raw={p.hex()} need={size}\n")
                sys.stdout.flush()

        # 4. Vertical Position Control (0xD2: cmd_u8 + alt_i16_cm)
        elif cmd_id == CmdID.POS_VERT:
            if BOX_MODE_ACTIVE:
                continue
            size = struct.calcsize(FMT_POS_VERT)
            if len(p) >= size:
                if vt.is_any_active:
                    vt.stop_all("D2 vert", always_zero_speed=False)
                raw_cmd, target_alt = struct.unpack(FMT_POS_VERT, p[:size])
                fc.start_vert(raw_cmd, target_alt, telemetry, raw_hex=p.hex(), raw_bytes=list(p[:size]), now=now)
            else:
                sys.stdout.write(
                    f"\n[Python] D2 packet too short / misaligned: len={len(p)} raw={p.hex()} "
                    f"need={size} (expect D2 + int16_le alt_cm)\n"
                )
                sys.stdout.flush()

        # 5. Flight Pan Follow (0xD3: 2 bytes)
        elif cmd_id == CmdID.FLIGHT_FOLLOW and len(p) == 2:
            if BOX_MODE_ACTIVE:
                continue
            action = p[1]
            if action == 0x01:
                sys.stdout.write(f"\n[Python] Received D3 01: start flight follow raw={p.hex()}\n")
                sys.stdout.flush()
                if vt.start_flight_follow(box_mode_on=BOX_MODE_ACTIVE, landing_active=fc.landing_active):
                    fc.clear_position_targets()
            elif action == 0x00:
                sys.stdout.write(f"\n[Python] Received D3 00: stop flight follow raw={p.hex()}\n")
                sys.stdout.flush()
                fc.clear_position_targets()
                vt.stop_flight_follow("D3 00", always_zero_speed=True)
            else:
                sys.stdout.write(f"\n[Python] D3 toggle ignored: raw={p.hex()}\n")
                sys.stdout.flush()

        # 6. Range-Hold / Retreat (0xD4: 2B ON/OFF, or 4B <BBh> set/adjust target scale)
        elif cmd_id == CmdID.RANGE_HOLD and len(p) >= 2:
            if BOX_MODE_ACTIVE:
                continue
            action = p[1]
            if len(p) == 2:
                if action == RANGE_SUBCMD_ON:
                    sys.stdout.write(f"\n[Python] Received D4 01: start range hold raw={p.hex()}\n")
                    sys.stdout.flush()
                    if vt.start_range_hold(box_mode_on=BOX_MODE_ACTIVE, landing_active=fc.landing_active):
                        fc.clear_position_targets()
                elif action == RANGE_SUBCMD_OFF:
                    sys.stdout.write(f"\n[Python] Received D4 00: stop range hold raw={p.hex()}\n")
                    sys.stdout.flush()
                    fc.clear_position_targets()
                    vt.stop_range_hold("D4 00", always_zero_speed=True)
                else:
                    sys.stdout.write(f"\n[Python] D4 toggle ignored: raw={p.hex()}\n")
                    sys.stdout.flush()
            elif len(p) >= struct.calcsize(FMT_RANGE_ADJUST):
                _, subcmd, val = struct.unpack(FMT_RANGE_ADJUST, p[: struct.calcsize(FMT_RANGE_ADJUST)])
                if subcmd == RANGE_SUBCMD_SET_REF_PX:
                    if vt.set_range_ref_px(val, box_mode_on=BOX_MODE_ACTIVE, landing_active=fc.landing_active):
                        fc.clear_position_targets()
                elif subcmd == RANGE_SUBCMD_ADJUST_PCT:
                    cur_side = tp._last_state.side_px if tp._last_state.visible else 0.0
                    if vt.adjust_range_ref_pct(
                        val,
                        current_side_px=cur_side,
                        box_mode_on=BOX_MODE_ACTIVE,
                        landing_active=fc.landing_active,
                    ):
                        fc.clear_position_targets()

        # 7. Legacy VCM Focus Command (0xD5) — safely ignored
        elif cmd_id == CmdID.VCM_LEGACY:
            continue

        # 8. Target SORT track_id Lock / Unlock (0xD6: <BBH> D6 01 <u16 id> or D6 00 00 00)
        elif cmd_id == CmdID.SELECT_TARGET:
            size_4b = struct.calcsize(FMT_SELECT_TARGET)
            size_3b = struct.calcsize(FMT_SELECT_TARGET_3B)
            if len(p) >= size_4b:
                _, action, track_id = struct.unpack(FMT_SELECT_TARGET, p[:size_4b])
                if action == 0x01 and track_id > 0:
                    tp.select_target(track_id, now=now)
                else:
                    tp.clear_target(now=now, reason="D6 unlock")
            elif len(p) == size_3b:
                _, track_id = struct.unpack(FMT_SELECT_TARGET_3B, p[:size_3b])
                if track_id > 0:
                    tp.select_target(track_id, now=now)
                else:
                    tp.clear_target(now=now, reason="D6 unlock")
            elif len(p) == 2 and p[1] == 0x00:
                tp.clear_target(now=now, reason="D6 unlock")

        # 8b. Closed-Loop Yaw Turn (0xD7: 4B <BBh> or 6B <BBhH> with max_rate_dps)
        elif cmd_id == CmdID.YAW_TURN:
            if BOX_MODE_ACTIVE:
                continue
            size_6b = struct.calcsize(FMT_YAW_TURN_RATE)
            size_4b = struct.calcsize(FMT_YAW_TURN)
            if len(p) >= size_6b:
                _, ymode, angle_ddeg, max_dps = struct.unpack(FMT_YAW_TURN_RATE, p[:size_6b])
                vt.stop_all("D7 yaw_turn", always_zero_speed=False)
                fc.start_yaw_turn(ymode, angle_ddeg, telemetry, now=now, max_rate_dps=max_dps)
            elif len(p) >= size_4b:
                _, ymode, angle_ddeg = struct.unpack(FMT_YAW_TURN, p[:size_4b])
                vt.stop_all("D7 yaw_turn", always_zero_speed=False)
                fc.start_yaw_turn(ymode, angle_ddeg, telemetry, now=now)
            elif len(p) == 2 and p[1] == 0x00:
                vt.stop_all("D7 stop", always_zero_speed=False)
                fc.start_yaw_turn(0, 0, telemetry, now=now)

        # 8c. Watchdog-Protected 4D Timed Velocity (0xD8: 11B <BhhhhH>)
        elif cmd_id == CmdID.TIMED_VELOCITY:
            if BOX_MODE_ACTIVE:
                continue
            size = struct.calcsize(FMT_TIMED_VELOCITY)
            if len(p) >= size:
                _, vx_cms, vy_cms, vz_cms, yaw_ddps, duration_ms = struct.unpack(FMT_TIMED_VELOCITY, p[:size])
                vt.stop_all("D8 timed_vel", always_zero_speed=False)
                fc.start_timed_velocity(vx_cms, vy_cms, vz_cms, yaw_ddps, duration_ms, now=now, telemetry=telemetry)

        # 8d. Coordinated 4D Relative Pose Move (0xD9: 9B <Bhhhh>)
        elif cmd_id == CmdID.POSE_REL_4D:
            if BOX_MODE_ACTIVE:
                continue
            size = struct.calcsize(FMT_POSE_REL_4D)
            if len(p) >= size:
                _, dx_cm, dy_cm, dz_cm, dyaw_ddeg = struct.unpack(FMT_POSE_REL_4D, p[:size])
                vt.stop_all("D9 pose_4d", always_zero_speed=False)
                fc.start_pose_rel(dx_cm, dy_cm, dz_cm, dyaw_ddeg, telemetry, now=now)

        # 8e. ER2 Spatial Pointing [0..1000] Grounding (0xDA: 8B <BBhhH>)
        elif cmd_id == CmdID.LOOK_AT_POINT:
            if BOX_MODE_ACTIVE:
                continue
            size = struct.calcsize(FMT_LOOK_AT_POINT)
            if len(p) >= size:
                _, lmode, x_norm, y_norm, param = struct.unpack(FMT_LOOK_AT_POINT, p[:size])
                _handle_look_at_point(lmode, x_norm, y_norm, param, telemetry, now=now)

        # 8f. Semantic Gimbal Action (0xDB: 6B <BBhh>)
        elif cmd_id == CmdID.GIMBAL_ACTION:
            if BOX_MODE_ACTIVE:
                continue
            size = struct.calcsize(FMT_GIMBAL_ACTION)
            if len(p) >= size:
                _, gmode, pitch_param, laser_pwm = struct.unpack(FMT_GIMBAL_ACTION, p[:size])
                _handle_gimbal_action(gmode, pitch_param, laser_pwm)

        # 9. Teaching PID Box Mode (0xE0)
        elif cmd_id == CmdID.FIXED_BOX and len(p) >= 2:
            subcmd = p[1]
            if subcmd == 0x01:
                custom_idle = None
                size_idle = struct.calcsize(FMT_BOX_ENABLE_IDLE)
                if len(p) >= size_idle:
                    _, _, idle_u16 = struct.unpack(FMT_BOX_ENABLE_IDLE, p[:size_idle])
                    custom_idle = float(idle_u16)
                _set_box_mode(True, custom_idle_throttle=custom_idle, telemetry=telemetry)
            elif subcmd == 0x00:
                _set_box_mode(False, telemetry=telemetry)
            elif subcmd == 0x02:
                size_6b = struct.calcsize(FMT_BOX_MANUAL_XY)
                size_4b = struct.calcsize(FMT_BOX_MANUAL_YAW)
                if len(p) >= size_6b:
                    _, _, yaw_offset_cdeg, _unused = struct.unpack(FMT_BOX_MANUAL_XY, p[:size_6b])
                    box_mode.g_box_mode_controller.set_manual_yaw_cdeg(yaw_offset_cdeg)
                elif len(p) >= size_4b:
                    _, _, yaw_offset_cdeg = struct.unpack(FMT_BOX_MANUAL_YAW, p[:size_4b])
                    box_mode.g_box_mode_controller.set_manual_yaw_cdeg(yaw_offset_cdeg)
            elif subcmd == 0x03:
                box_mode.g_box_mode_controller.clear_manual_yaw()


# ==============================================================================
# Main Per-Frame Exchange Entrypoint
# ==============================================================================
def exchange(frame_bytes: bytes, width: int, height: int, pixfmt: int, telemetry: "TelemetryData") -> int:
    global FRAME_COUNTER, INITIAL_STATUS_CHECKED
    global _LAST_EXCHANGE_ERR_LOG_T, _EXCHANGE_ERR_SUPPRESSED

    _ensure_utf8_stdio()
    start_time = time.perf_counter()
    fc = flight_control.g_flight_controller
    vt = visual_tracker.g_visual_tracker
    tp = target_perception.g_target_perception
    vt.update_frame_size(width, height)

    # 1. One-time initial arm/disarm status log
    if telemetry and not INITIAL_STATUS_CHECKED:
        is_disarmed = telemetry.get("sys_disarm_flag")
        status = "LOCKED (DISARMED)" if is_disarmed is True else "UNLOCKED (ARMED)"
        sys.stdout.write(f"\n[Python] Initial lock status: {status}\n")
        sys.stdout.flush()
        INITIAL_STATUS_CHECKED = True

    # 2. Optional full-screen CLI telemetry monitor
    if ENABLE_TELEMETRY_MONITOR and telemetry and FRAME_COUNTER % 5 == 0:
        telemetry_monitor.debug_print_telemetry(
            telemetry,
            landing_active=fc.landing_active,
            horiz_active=fc.horiz_active,
            vert_active=fc.vert_active,
            person_track_on=vt.person_track_enabled,
        )

    try:
        FRAME_COUNTER += 1

        # 3. Route uplink broadcast commands & update Gimbal Servo Pin 4
        if telemetry and "BroadcastRecv" in telemetry:
            broadcast_packets = telemetry["BroadcastRecv"]
            if broadcast_packets:
                handle_broadcast_packets(broadcast_packets, telemetry, start_time)
        if not BOX_MODE_ACTIVE:
            servo_controller.g_servo_controller.update()

        # 4. Handle RC disarm edge (stop active tracking / release box mode ramp)
        _check_disarm_edge(telemetry, start_time)

        # 5. Run shared visual target perception upstream once per frame
        active_mode_now = _current_active_mode_code()
        target_state = tp.update(
            now=start_time,
            width=width,
            height=height,
            telemetry=telemetry,
            active_mode=active_mode_now,
        )

        # 6. Execute active flight control mode (Box Mode vs Free-Flight) consuming shared TargetState
        if BOX_MODE_ACTIVE:
            box_mode.g_box_mode_controller.tick(
                start_time,
                width,
                height,
                telemetry,
                target_state=target_state,
            )
        else:
            fc.tick_position(telemetry, tracking_active=vt.is_any_active, now=start_time)
            fc.tick_landing(telemetry, start_time)
            vt.tick(
                width,
                height,
                target_state,
                landing_active=fc.landing_active,
                box_mode_on=BOX_MODE_ACTIVE,
            )

        # 6b. Refresh active mode after Step 6 state transitions & record 200 Hz Blackbox userApp[0..5]
        active_mode_now = _current_active_mode_code()
        _record_user_blackbox(target_state, active_mode_now)

        # 7. Time-division multiplexed downlink telemetry (`0xFD 0x06`, `0xFD 0x07`, `0xFD 0x04`)
        #    Placed at the end of exchange() and mutually exclusive per frame so neither
        #    overwrites the other (or gets overwritten by Step 6) in single-slot host buffers.
        if tp.has_urgent_status:
            tp.maybe_publish_lock_status(start_time, target_state, active_mode=active_mode_now)
        elif fc.is_urgent_nav_due(start_time):
            fc.maybe_publish_nav_status(start_time, telemetry)
        else:
            pushed_motor = telemetry_monitor.g_motor_telemetry.maybe_publish(telemetry, start_time)
            if not pushed_motor:
                pushed_lock = tp.maybe_publish_lock_status(start_time, target_state, active_mode=active_mode_now)
                if not pushed_lock:
                    fc.maybe_publish_nav_status(start_time, telemetry)
    except Exception as exc:
        now_err = time.perf_counter()
        if (now_err - _LAST_EXCHANGE_ERR_LOG_T) >= 5.0:
            import traceback

            suppressed = _EXCHANGE_ERR_SUPPRESSED
            _EXCHANGE_ERR_SUPPRESSED = 0
            _LAST_EXCHANGE_ERR_LOG_T = now_err
            suffix = f" (+{suppressed} suppressed)" if suppressed else ""
            sys.stdout.write(f"\n[Python Error] Exception in exchange{suffix}: {exc}\n")
            traceback.print_exc()
            sys.stdout.flush()
        else:
            _EXCHANGE_ERR_SUPPRESSED += 1

    return 0
