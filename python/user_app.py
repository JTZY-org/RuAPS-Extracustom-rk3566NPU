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

import struct
import time
from typing import TYPE_CHECKING, List, Optional

import apm
import box_mode
import flight_control
import servo_controller
import target_perception
import telemetry_monitor
import visual_tracker
from protocol import (
    ACTIVE_MODE_BOX,
    CmdID,
    FMT_ARM,
    FMT_BOX_ENABLE_IDLE,
    FMT_BOX_MANUAL_XY,
    FMT_BOX_MANUAL_YAW,
    FMT_GIMBAL_CONTROL,
    FMT_LAND,
    FMT_POS_REL_HORIZ,
    FMT_POS_VERT,
    FMT_SELECT_TARGET,
    FMT_SELECT_TARGET_3B,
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
    return visual_tracker.g_visual_tracker.active_mode_code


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
    reverse, mark, servo_pwm, _laser_pwm = struct.unpack(FMT_GIMBAL_CONTROL, packet[:size])
    if reverse != 0 or mark != CmdID.GIMBAL_CONTROL:
        return False
    servo_controller.g_servo_controller.set_target(int(servo_pwm))
    return True


def _check_disarm_edge(telemetry: Optional["TelemetryData"]) -> None:
    """Detect RC unlock -> lock edge (`sys_disarm_flag`: False -> True) when no `0xCB/0xCC` arrived."""
    global LAST_DISARM_FLAG
    if not telemetry:
        return
    flag = telemetry.get("sys_disarm_flag")
    if flag is None:
        return
    locked = bool(flag)
    if LAST_DISARM_FLAG is False and locked:
        flight_control.g_flight_controller.clear_position_targets()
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
                    fc.clear_position_targets()
                    vt.stop_all("disarm cmd", always_zero_speed=True)
                    if BOX_MODE_ACTIVE:
                        box_mode.g_box_mode_controller.on_disarm()

        # 2. Standalone Speed Landing (0xB0 / 0xB1)
        elif cmd_id in (CmdID.LAND, CmdID.LAND_ALT):
            if BOX_MODE_ACTIVE:
                continue
            size = struct.calcsize(FMT_LAND)
            if len(p) >= size:
                _, action = struct.unpack(FMT_LAND, p[:size])
                if action == 1:
                    fc.clear_position_targets()
                    vt.stop_all("land", always_zero_speed=True)
                    fc.start_landing(cmd_id)
                elif action == 0:
                    fc.cancel_landing(cmd_id)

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
                fc.start_horiz(target_x, target_y, telemetry, raw_hex=p.hex())
            else:
                sys.stdout.write(f"\n[Python] D1 packet too short: len={len(p)} raw={p.hex()} need={size}\n")
                sys.stdout.flush()

        # 4. Vertical Position Control (0xD2: cmd_u8 + alt_i16_cm)
        elif cmd_id == CmdID.POS_VERT:
            if BOX_MODE_ACTIVE:
                continue
            if vt.is_any_active:
                sys.stdout.write(
                    f"\n[Python] D2 ignored while tracking raw={p.hex()} (speed loop owns the aircraft)\n"
                )
                sys.stdout.flush()
                continue
            size = struct.calcsize(FMT_POS_VERT)
            if len(p) >= size:
                raw_cmd, target_alt = struct.unpack(FMT_POS_VERT, p[:size])
                fc.start_vert(raw_cmd, target_alt, telemetry, raw_hex=p.hex(), raw_bytes=list(p[:size]))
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

        # 6. Range-Hold / Retreat (0xD4: 2 bytes)
        elif cmd_id == CmdID.RANGE_HOLD and len(p) == 2:
            if BOX_MODE_ACTIVE:
                continue
            action = p[1]
            if action == 0x01:
                sys.stdout.write(f"\n[Python] Received D4 01: start range hold raw={p.hex()}\n")
                sys.stdout.flush()
                if vt.start_range_hold(box_mode_on=BOX_MODE_ACTIVE, landing_active=fc.landing_active):
                    fc.clear_position_targets()
            elif action == 0x00:
                sys.stdout.write(f"\n[Python] Received D4 00: stop range hold raw={p.hex()}\n")
                sys.stdout.flush()
                fc.clear_position_targets()
                vt.stop_range_hold("D4 00", always_zero_speed=True)
            else:
                sys.stdout.write(f"\n[Python] D4 toggle ignored: raw={p.hex()}\n")
                sys.stdout.flush()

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
        _check_disarm_edge(telemetry)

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
            fc.tick_position(telemetry, tracking_active=vt.is_any_active)
            fc.tick_landing(telemetry, start_time)
            vt.tick(
                width,
                height,
                target_state,
                landing_active=fc.landing_active,
                box_mode_on=BOX_MODE_ACTIVE,
            )

        # 6b. Record 200 Hz visual tracking & outer-loop setpoints to Betaflight Blackbox userApp[0..5]
        _record_user_blackbox(target_state, active_mode_now)

        # 7. Time-division multiplexed 8 Hz downlink telemetry (`0xFD 0x06` & `0xFD 0x04`)
        #    Placed at the end of exchange() and mutually exclusive per frame so neither
        #    overwrites the other (or gets overwritten by Step 6) in single-slot host buffers.
        if tp.has_urgent_status:
            tp.maybe_publish_lock_status(start_time, target_state, active_mode=active_mode_now)
        else:
            pushed_motor = telemetry_monitor.g_motor_telemetry.maybe_publish(telemetry, start_time)
            if not pushed_motor:
                tp.maybe_publish_lock_status(start_time, target_state, active_mode=active_mode_now)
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
